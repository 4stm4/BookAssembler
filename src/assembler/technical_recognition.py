"""Recognize tables and Z80 listings from the source raster before replacing OCR."""

import io
import re
from dataclasses import dataclass
from typing import Any, Callable, Literal

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from src.agents.router import call_infer, pick
from src.assembler.diagram_reconstructor import _extract_json_object
from src.assembler.translator import _record_translation, _segment, source_text
from src.krm.models import CodeBlock, ParagraphBlock, StyledTextSpan, TableBlock, TableCell, TextLineInline

TechnicalKind = Literal["table", "z80_listing"]


class UnverifiedRecognition(ValueError):
    """The readings disagree or the transcribed content violates its format."""


class RecognitionUnavailable(RuntimeError):
    """An image reader was unavailable or returned no response."""


@dataclass(frozen=True)
class ListingLine:
    address: str
    machine: str
    label: str
    statement: str
    comment: str

    @property
    def decoded(self) -> tuple[int, bytes] | None:
        if re.fullmatch(r"[0-9A-F]{4}", self.address) and re.fullmatch(r"(?:[0-9A-F]{2}){1,4}", self.machine):
            return int(self.address, 16), bytes.fromhex(self.machine)
        return None


def _visible_text(item: Any, maximum: int) -> str:
    if not isinstance(item, str) or len(item) > maximum or any(ord(c) < 32 or c == "�" for c in item):
        raise UnverifiedRecognition("The scan contains unreadable or malformed text")
    return " ".join(item.split())


def _table_rows(payload: Any) -> list[list[str]]:
    if not isinstance(payload, list) or not 2 <= len(payload) <= 80:
        raise UnverifiedRecognition("Expected a table with at least two readable rows")
    if not isinstance(payload[0], list) or not 2 <= len(payload[0]) <= 20:
        raise UnverifiedRecognition("Expected at least two table columns")
    column_count = len(payload[0])
    if any(not isinstance(row, list) or len(row) != column_count for row in payload):
        raise UnverifiedRecognition("The table is not rectangular")
    rows = [[_visible_text(cell, 240) for cell in row] for row in payload]
    if any(not any(row) for row in rows) or any(not any(column) for column in zip(*rows)):
        raise UnverifiedRecognition("The table contains missing rows or columns")
    return rows


def _technical_values(text: str) -> list[str]:
    return re.findall(
        r"(?<!\w)(?:IX|IY|HL|BC|DE|SP|XOR|0[xX][0-9A-Fa-f]+|[0-9A-Fa-f]*\d[0-9A-Fa-f]*[hH]"
        r"|[+-]?\d+(?:[.,]\d+)?)(?!\w)", text,
    )


def _table_block(first: dict, second: dict, lang: str, model: str) -> TableBlock:
    original = _table_rows(first.get("rows"))
    if original != _table_rows(second.get("rows")):
        raise UnverifiedRecognition("The two readings disagree on one or more table cells")
    translated = _table_rows(second.get("translated_rows")) if lang else original
    if len(original) != len(translated) or len(original[0]) != len(translated[0]):
        raise UnverifiedRecognition("Translation changed the table dimensions")
    grid = []
    for row, localized in zip(original, translated):
        cells = []
        for value, text in zip(row, localized):
            literal = bool(re.fullmatch(r"[A-Za-z]|[A-F0-9]{1,8}|[\s.,+-]*\d[\d\s.,+-]*", value))
            if ((not value) != (not text) or (literal and value != text)
                    or _technical_values(value) != _technical_values(text)):
                raise UnverifiedRecognition("Translation changed a table value")
            paragraph = ParagraphBlock(inlines=[TextLineInline(spans=[StyledTextSpan(text=value)])])
            if lang and value:
                _record_verified_translation(paragraph, source_text("table_cell", paragraph), text, lang, model)
            cells.append(TableCell(content=[paragraph]))
        grid.append(cells)
    return TableBlock(grid=grid, row_count=len(grid), column_count=len(grid[0]))


_DIRECTIVES = {"ORG", "DB", "DW", "DL", "DS", "DEFB", "DEFW", "DEFS", "EQU", "END"}
_CONDITIONS = ("NZ", "Z", "NC", "C", "PO", "PE", "P", "M")
_BRANCH_OPCODES = {
    "JP": {"": 0xC3, **{cond: 0xC2 + 8 * i for i, cond in enumerate(_CONDITIONS)}},
    "CALL": {"": 0xCD, **{cond: 0xC4 + 8 * i for i, cond in enumerate(_CONDITIONS)}},
    "JR": {"": 0x18, **{cond: 0x20 + 8 * i for i, cond in enumerate(_CONDITIONS[:4])}},
    "DJNZ": {"": 0x10},
}


def _listing_rows(payload: Any) -> list[ListingLine]:
    if not isinstance(payload, list) or not 1 <= len(payload) <= 160:
        raise UnverifiedRecognition("Expected an assembly listing")
    rows = []
    for row in payload:
        if not isinstance(row, list) or len(row) not in (4, 5, 6):
            raise UnverifiedRecognition("A listing row must have five fields")
        fields = [_visible_text(text, 150) for text in row]
        if len(fields) == 4:
            fields.append("")
        if len(fields) == 6:
            fields[3:5] = [" ".join(fields[3:5]).strip()]
        address, machine, label, statement, comment = fields
        if address in (":", ";") and not any(fields[1:]):
            continue
        address = address.upper()
        machine = machine.replace(" ", "").upper()
        label = label.removesuffix(":").upper()
        statement = re.sub(r"\s*([,()+-])\s*", r"\1", statement.upper())
        # Preserve the separator between the mnemonic and its first operand.
        statement = re.sub(r"^([A-Z]+)\(", r"\1 (", statement)
        line = ListingLine(address, machine, label, statement, comment.removeprefix(";").strip())
        directive = statement.split(" ", 1)[0] in _DIRECTIVES
        if directive and re.fullmatch(r"\([0-9A-F]{4}\)", address) and not machine:
            line = ListingLine("", address, label, statement, line.comment)
        if (not re.fullmatch(r"[A-Z_][A-Z_0-9]*|", label)
                or not re.fullmatch(r"[0-9A-F]{4}|", line.address)
                or not re.fullmatch(r"(?:[0-9A-F]{2}){1,4}|\([0-9A-F]{4}\)|", line.machine)
                or (statement and not directive and not line.decoded)):
            raise UnverifiedRecognition("A listing row is missing a valid address, bytes or mnemonic")
        if line.decoded and not statement:
            raise UnverifiedRecognition("A machine-code row has no instruction")
        if statement or label or line.comment:
            rows.append(line)
    return rows


def _listing_key(line: ListingLine) -> tuple[str, str, str, str]:
    return line.address, line.machine, line.label, line.statement


def _validate_listing(lines: list[ListingLine]) -> int:
    machine_rows = [(line, decoded) for line in lines if (decoded := line.decoded)]
    if len(machine_rows) < 2:
        raise UnverifiedRecognition("Too few readable machine-code rows")
    labels: dict[str, int] = {}
    for line, (address, _) in machine_rows:
        if line.label:
            if line.label in labels:
                raise UnverifiedRecognition(f"Duplicate label '{line.label}' in listing")
            labels[line.label] = address
    for (line, (address, code)), (_, (following, _)) in zip(machine_rows, machine_rows[1:]):
        if (address + len(code)) % 65536 != following:
            raise UnverifiedRecognition(f"Non-contiguous machine-code addresses near {line.address}")
    for line, (address, code) in machine_rows:
        op, _, operand = line.statement.partition(" ")
        if op not in _BRANCH_OPCODES or operand.startswith("("):
            continue
        condition, _, target = operand.rpartition(",")
        relative = op in ("JR", "DJNZ")
        if code[0] != _BRANCH_OPCODES[op].get(condition) or len(code) != (2 if relative else 3):
            raise UnverifiedRecognition(f"Branch mnemonic and bytes disagree at {line.address}")
        destination = labels.get(target)
        if re.fullmatch(r"[0-9A-F]{1,4}H", target):
            destination = int(target[:-1], 16)
        if destination is not None:
            encoded = int.from_bytes(code[1:], "little", signed=relative)
            if relative:
                encoded = (address + len(code) + encoded) % 65536
            if encoded != destination:
                raise UnverifiedRecognition(f"Branch target and bytes disagree at {line.address}")
    return len(machine_rows)


def _record_verified_translation(node, source: str, target: str, lang: str, model: str) -> None:
    _record_translation(node, source, target, lang, model=model, agent=model)
    _segment(node, lang)["transformation"]["agent_type"] = "technical_recognition"


def _listing_block(lines: list[ListingLine], comments: list[str], lang: str, model: str) -> CodeBlock:
    def format_listing(notes: list[str]) -> str:
        result = []
        for line, note in zip(lines, notes):
            prefix = f"{line.address:4} {line.machine:8} {line.label:10} {line.statement:19}"
            result.append(prefix + " ; " + note if note else prefix.rstrip())
        return "\n".join(result)

    original = format_listing([line.comment for line in lines])
    block = CodeBlock(code_text=original, programming_language="z80", has_line_numbers=True)
    if lang:
        _record_verified_translation(block, original, format_listing(comments), lang, model)
    return block


def _encode_png(image: Image.Image) -> bytes:
    data = io.BytesIO()
    image.save(data, format="PNG")
    return data.getvalue()


def _listing_bands(image: Image.Image) -> list[Image.Image]:
    """Keep a small group of intact rows readable at the model's image scale."""
    pixels = np.asarray(image.convert("L"))
    occupied = (pixels < 150).sum(axis=1) >= 3
    ink = np.flatnonzero(occupied)
    if not len(ink):
        raise UnverifiedRecognition("No visible listing rows in the source region")
    blank = np.flatnonzero(~occupied)
    stride = max(image.width // 7, 145)
    bands = []
    top, end = max(0, int(ink[0]) - 5), min(image.height, int(ink[-1]) + 6)
    while end - top > stride * 1.25:
        candidates = blank[(blank >= top + stride * .75) & (blank <= top + stride * 1.25)]
        if not len(candidates):
            raise UnverifiedRecognition("No clear gap between listing rows")
        bottom = int(candidates[np.argmin(abs(candidates - top - stride))])
        bands.append(image.crop((0, top, image.width, bottom)))
        top = bottom
    bands.append(image.crop((0, top, image.width, end)))
    return bands


_TABLE_PROMPT = (
    "Transcribe the table in the image, reading each physical row from left to right. "
    "Keep columns aligned. Keep every digit, opcode and symbol. Ignore content outside the table. "
    'Return JSON only: {"rows":[["header","header"],["cell","cell"]]}. '
    "Use an empty string for a truly empty cell and � for an unreadable cell. Do not infer missing values."
)
_LISTING_PROMPT = (
    "Transcribe these visible rows of a Z80 assembler listing from the image. "
    'Return JSON only: {"lines":[["0100","1600","SEARCH","LD D,0","CLEAR D"]]}. '
    "The five fields are printed address, concatenated object bytes, label, assembler statement, and comment. "
    "Every row must contain exactly five strings. Keep rows in printed order, including assembler directives. "
    "An ORG, DL or END directive and its operand belong together in the fourth field. "
    "Use empty strings for absent fields. "
    "Omit comment-only separator rows. Mark unreadable characters �. Read bytes from the paper; never assemble or infer them."
)


def _read_listing_band(
    band: Image.Image, read: Callable[[Image.Image, str], dict], lang: str,
) -> tuple[list[ListingLine], list[str]]:
    translation = (f" Also return translated_comments in {lang} as an array of strings in exactly "
                   "the same order as lines, using an empty string for an absent comment.") if lang else ""
    contrast = ImageOps.autocontrast(band)
    passes = (
        (band, ""),
        (contrast.filter(ImageFilter.MinFilter(3)), "Read the characters with enhanced strokes. "),
        (contrast, "Read each position in the address and object-byte columns independently. "),
    )
    candidate = None
    reason = "Two readable passes are required for every listing band"
    for index, (image, emphasis) in enumerate(passes):
        try:
            result = read(image, emphasis + _LISTING_PROMPT + (translation if index else ""))
            lines = _listing_rows(result.get("lines"))
        except UnverifiedRecognition as exc:
            reason = str(exc)
            continue
        key = tuple(map(_listing_key, lines))
        if candidate is not None and key != candidate:
            raise UnverifiedRecognition("The two readings disagree on an address, bytes or instruction")
        try:
            comments = [] if not lang else None
            if lang and index:
                localized = result.get("translated_comments")
                if not isinstance(localized, list) or len(localized) != len(lines):
                    raise UnverifiedRecognition("Listing comment translation changed the row count")
                comments = [_visible_text(note, 180) for note in localized]
                if any(bool(line.comment) != bool(note) for line, note in zip(lines, comments)):
                    raise UnverifiedRecognition("Listing comment translation added or removed a comment")
        except UnverifiedRecognition as exc:
            reason = str(exc)
            continue
        if candidate is None:
            candidate = key
        elif comments is not None:
            return lines, comments
    raise UnverifiedRecognition(reason)


def recognize_technical_region(image_png: bytes, kind: TechnicalKind, target_lang: str = "") -> CodeBlock | TableBlock:
    """Require two matching readings before emitting typed KRM with provenance."""
    host, model, provider = pick("vision")
    if not host:
        raise RecognitionUnavailable("No vision agent is configured")
    model = model or ""

    def read(image: Image.Image, prompt: str) -> dict:
        answer = call_infer(host, "vision", image_png=_encode_png(image), prompt=prompt,
                            model=model, kind=provider, timeout=150, attempts=1, max_new_tokens=4500)
        if not answer:
            raise RecognitionUnavailable("The vision agent returned no transcription")
        payload = _extract_json_object(answer)
        if payload is None:
            raise UnverifiedRecognition("The vision answer is not structured JSON")
        return payload

    with Image.open(io.BytesIO(image_png)) as raster:
        image = raster.convert("L")
    second_pass = "Read this scan independently. Double-check ambiguous digits against the image. "
    if kind == "table":
        translation = (f" Also return translated_rows in {target_lang}, with identical dimensions "
                       "and unchanged numerical data, register names, opcodes and formulas.") if target_lang else ""
        first = read(image, _TABLE_PROMPT)
        second = read(ImageOps.autocontrast(image), second_pass + _TABLE_PROMPT + translation)
        result = _table_block(first, second, target_lang, model)
        count = result.row_count
    else:
        lines = []
        comments = []
        for band in _listing_bands(image):
            band_lines, band_comments = _read_listing_band(band, read, target_lang)
            lines.extend(band_lines)
            comments.extend(band_comments)
        count = _validate_listing(lines)
        result = _listing_block(lines, comments, target_lang, model)
    result.metadata["technical_recognition"] = {"kind": kind, "confirmed_rows": count, "model": model}
    return result
