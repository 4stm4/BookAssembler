"""DjVuLibre adapter with physical pages and coordinates from the hidden layer."""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np

from src.adapters.base import AdapterCapabilities, BaseSourceAdapter, SourceAdapterParseError
from src.adapters.djvu_ink import DjvuInk
from src.analyzers.access import positioned_text
from src.artifacts.store import sha256_file
from src.krm.identity import derive_source_id
from src.krm.models import (ContainerUnit, KnowledgeDocument, NormalizedRect, ProvenanceInfo,
                            StyledTextSpan, TextLineInline, UnknownBlock, VisualLayout)


def djvu_command(*args: str) -> str:
    try:
        return subprocess.run(
            args,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
            timeout=75,
        ).stdout.strip()
    except FileNotFoundError as exc:
        raise SourceAdapterParseError("DJVULIBRE_UNAVAILABLE") from exc
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise SourceAdapterParseError("DJVU_DECODE_FAILED") from exc


def djvu_page_count(path: Path) -> int:
    raw = djvu_command("djvused", "-e", "n", str(path))
    try:
        count = int(raw)
    except ValueError as exc:
        raise SourceAdapterParseError("DJVU_INVALID_PAGE_COUNT") from exc
    if count <= 0:
        raise SourceAdapterParseError("DJVU_EMPTY_DOCUMENT")
    return count


def djvu_render_pdf(path: Path, index: int, target: Path) -> None:
    djvu_command("ddjvu", "-format=pdf", f"-page={index + 1}", "-size=2400x2400",
                 str(path), str(target))


_TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|[()]|[^\s()]+', re.S)
_ESCAPE = re.compile(rb'\\([0-7]{1,3}|.)', re.S)
_SIZE = re.compile(r"width=(\d+)\s+height=(\d+)")


def _string(token: str) -> str:
    def replace(match: re.Match[bytes]) -> bytes:
        value = match[1]
        if all(48 <= b <= 55 for b in value):
            byte_val = int(value, 8)
            if 0 <= byte_val <= 255:
                return bytes([byte_val])
            return value
        return {b"n": b"\n", b"r": b"\r", b"t": b"\t"}.get(value, value)

    return _ESCAPE.sub(replace, token[1:-1].encode()).decode("utf-8", errors="replace")


def _tree(data: str) -> list:
    stack: list[list] = [[]]
    for token in _TOKEN.findall(data):
        if token == "(":
            if len(stack) > 16:
                raise SourceAdapterParseError("DJVU_TEXT_DEPTH")
            expression: list = []
            stack[-1].append(expression)
            stack.append(expression)
        elif token == ")":
            if len(stack) == 1:
                raise SourceAdapterParseError("DJVU_TEXT_STRUCTURE")
            stack.pop()
        else:
            stack[-1].append(_string(token) if token.startswith('"') else token)
    if len(stack) != 1:
        raise SourceAdapterParseError("DJVU_TEXT_STRUCTURE")
    return stack[0][0] if stack[0] else []


@dataclass(frozen=True)
class _Token:
    text: str
    box: tuple[int, int, int, int]
    carried_prefix: str = ""
    separator: str = " "

    @property
    def center(self) -> float:
        return (self.box[1] + self.box[3]) / 2

    @property
    def height(self) -> int:
        return self.box[3] - self.box[1]


def _text(node: list) -> str:
    return "".join(_text(child) if isinstance(child, list) else child for child in node[5:])


def _token(node: list) -> _Token:
    if len(node) < 5:
        raise SourceAdapterParseError("DJVU_TEXT_STRUCTURE")
    try:
        coords = tuple(map(int, node[1:5]))
    except (TypeError, ValueError) as exc:
        raise SourceAdapterParseError("DJVU_TEXT_STRUCTURE") from exc
    return _Token(_text(node), coords)  # type: ignore[arg-type]


def _wrap_box(token: _Token, before: _Token | None, after: _Token | None,
              width: int, height: float) -> _Token:
    """Use the adjoining space for a word whose OCR box wraps across rows."""
    left, top, right, bottom = token.box
    if token.height <= 1.45 * height or right - left < .45 * width:
        return token
    if after and after.text.isspace() and 0 < after.box[0] - left < .45 * width:
        y0, y1 = after.box[1], after.box[3]
        x0 = max(left, before.box[2]) if before and abs(before.center - after.center) < .7 * height else left
        if x0 < after.box[0] and y0 < y1:
            return _Token(token.text, (x0, y0, after.box[0], y1))
    if before and before.text.isspace() and 0 < right - before.box[2] < .45 * width:
        return _Token(token.text, (before.box[2], before.box[1], right, before.box[3]))
    return token


def _split_wrapped_word(token: _Token, adjusted: _Token, before: _Token | None,
                        after: _Token | None, height: float, ink: DjvuInk | None):
    if (ink is None or not before or not after or not token.text.strip().isalpha()
            or not before.text.isspace() or not after.text.isspace()
            or token == adjusted or before.center - after.center < .9 * height
            or not before.box[2] < token.box[2] or adjusted.box[3] > before.box[1]):
        return None
    upper = (before.box[2], before.box[1], token.box[2], token.box[3])
    if split := ink.wrap_split(token.text.strip(), upper, adjusted.box):
        text = token.text.strip()
        return _Token(text[:split] + "-", upper), _Token(text[split:], adjusted.box, carried_prefix=text[:split])
    return None


def _word_boundary(row: list[_Token], token: _Token, before: _Token | None, space: float) -> _Token:
    if not row or before is None:
        return token
    last = row[-1]
    gap = token.box[0] - last.box[2]
    if "\t" in before.text and gap >= 2.5 * space:
        return replace(token, separator="\t")
    # A tiny synthetic space inside one painted word is comparable to a
    # glyph gap, even though the hidden layer labels it as a word break.
    body = token.text.rstrip(".,:;!?")
    if (before.text == " " and 0 <= gap <= .20 * space
            and len(last.text) >= 3 and len(body) >= 2 and last.text.isalpha() and body.isalpha()
            and abs(token.center - last.center) < .45 * min(token.height, last.height)
            and not token.carried_prefix):
        row.pop()
        box = (last.box[0], min(last.box[1], token.box[1]), token.box[2], max(last.box[3], token.box[3]))
        return replace(last, text=last.text + token.text, box=box)
    return token


def _flat_rows(tokens: list[_Token], width: int, ink: DjvuInk | None):
    # Some OCR layers have no line or paragraph zones at all, but retain
    # word/space geometry and put line breaks in the words' strings.
    heights = [t.height for t in tokens if t.text.strip() and t.height > 0]
    if not heights:
        return
    typical = median(heights)
    spaces = [t.box[2] - t.box[0] for t in tokens if t.text == " " and t.box[2] > t.box[0]]
    space = median(spaces) if spaces else typical
    row: list[_Token] = []
    for i, original in enumerate(tokens):
        value = original.text.strip()
        if row and "\n" in original.text[:len(original.text) - len(original.text.lstrip())]:
            yield row
            row = []
        if not value:
            continue
        before = tokens[i - 1] if i else None
        after = tokens[i + 1] if i + 1 < len(tokens) else None
        token = _wrap_box(original, before, after, width, typical)
        if row and (parts := _split_wrapped_word(original, token, before, after, typical, ink)):
            prefix, token = parts
            row.append(prefix)
        if row and abs(token.center - median(t.center for t in row)) > .8 * typical:
            yield row
            row = []
        row.append(_word_boundary(row, replace(token, text=token.text.strip()), before, space))
        if "\n" in original.text[len(original.text.rstrip()):]:
            yield row
            row = []
    if row:
        yield row


def _rows(node: list, width: int, ink: DjvuInk | None):
    if not node or not isinstance(node[0], str):
        raise SourceAdapterParseError("DJVU_TEXT_STRUCTURE")
    children = [c for c in node[5:] if isinstance(c, list) and len(c) >= 6 and isinstance(c[0], str)]
    if node[0] == "line":
        words = [_token(c) for c in children if c[0] == "word" and _text(c).strip()]
        yield words or [_token(node)]
        return
    if not children:
        yield [_token(node)]
        return
    flat = []
    for child in children:
        if child[0] in {"word", "char"}:
            flat.append(_token(child))
        else:
            yield from _flat_rows(flat, width, ink)
            flat = []
            yield from _rows(child, width, ink)
    yield from _flat_rows(flat, width, ink)


def _normalized(token: _Token, width: int, height: int) -> NormalizedRect | None:
    x0, y0, x1, y1 = token.box
    # The page zone describes the extent of recognized text, which can
    # start well inside the physical raster. DjVu coordinates are absolute.
    bounds = [min(1.0, max(0.0, p)) for p in (x0 / width, 1 - y1 / height, x1 / width, 1 - y0 / height)]
    return NormalizedRect(*bounds) if bounds[0] < bounds[2] and bounds[1] < bounds[3] else None


def hidden_blocks(path: Path, index: int, uri: str, parent_id: str,
                  gray: np.ndarray | None = None) -> list[UnknownBlock]:
    raw = djvu_command("djvused", "-u", "-e", f"select {index + 1}; size; print-txt", str(path))
    size, _, layer = raw.partition("\n")
    dimensions = _SIZE.fullmatch(size.strip())
    tree = _tree(layer)
    if dimensions is None or len(tree) < 6 or tree[0] != "page":
        return []
    width, height = map(int, dimensions.groups())
    if width <= 0 or height <= 0:
        return []
    ink = DjvuInk(gray, width, height) if gray is not None else None
    rows = list(_rows(tree, width, ink))
    corrected = ink.read_words([(t.carried_prefix + t.text.strip(), t.box) for row in rows for t in row]) if ink else {}
    result = []
    for ordinal, row in enumerate(rows):
        words = [(t, b) for t in row if t.text.strip() and (b := _normalized(t, width, height))]
        if not words:
            continue
        box = NormalizedRect(min(b.x0 for _, b in words), min(b.y0 for _, b in words),
                             max(b.x1 for _, b in words), max(b.y1 for _, b in words))
        positioned = []
        for t, b in words:
            value = corrected.get(t.box, t.carried_prefix + t.text.strip())
            if not value.startswith(t.carried_prefix):
                value = t.carried_prefix + t.text.strip()
            word = {"bbox": [b.x0, b.y0, b.x1, b.y1], "text": value[len(t.carried_prefix):]}
            if t.separator == "\t":
                word["separator"] = t.separator
            positioned.append(word)
        text = positioned_text(positioned)
        layout = VisualLayout(box, page_or_screen_index=index)
        result.append(UnknownBlock(
            id=derive_source_id("djvu-text", uri, index, box, text, ordinal),
            parent_container_id=parent_id, visual_layout=layout,
            inlines=[TextLineInline(visual_layout=layout, spans=[StyledTextSpan(text=text, visual_layout=layout)],
                                    metadata={"source_words": positioned})],
            metadata={"extraction_method": "djvu_hidden_text"},
        ))
    return result


class DjvuSourceAdapter(BaseSourceAdapter):
    def __init__(self) -> None:
        super().__init__(AdapterCapabilities(
            adapter_name="djvu", supported_extensions=["djvu", "djv"],
            supported_mimeTypes=["image/vnd.djvu", "image/x-djvu"],
            provides_visual_layout=True, provides_reading_order=False,
        ))

    def parse(self, stream, source_uri: str, options=None) -> KnowledgeDocument:
        import os

        if stream is None:
            raise SourceAdapterParseError("Input stream is None")
        max_bytes = int(os.environ.get("KAE_MAX_DJVU_BYTES", str(256 * 1024 * 1024)))
        env_max_pages = os.environ.get("KAE_MAX_PAGES")
        with TemporaryDirectory(prefix="kae-djvu-") as directory:
            path = Path(directory) / "source.djvu"
            total = 0
            try:
                with path.open("wb") as target:
                    while True:
                        chunk = stream.read(65536)
                        if not chunk:
                            break
                        if not isinstance(chunk, bytes):
                            raise SourceAdapterParseError("Stream read did not return bytes")
                        total += len(chunk)
                        if total > max_bytes:
                            raise SourceAdapterParseError("DjVu input exceeds maximum allowed size")
                        target.write(chunk)
            except SourceAdapterParseError:
                raise
            except OSError as exc:
                raise SourceAdapterParseError(f"Failed to read DjVu stream: {exc}") from exc
            count = djvu_page_count(path)
            raw_limit = (options or {}).get("max_pages")
            if raw_limit is None:
                limit = int(env_max_pages) if env_max_pages else count
            elif isinstance(raw_limit, bool) or not isinstance(raw_limit, int) or raw_limit < 0:
                raise SourceAdapterParseError("Invalid max_pages option")
            else:
                limit = raw_limit
            provenance = ProvenanceInfo(
                adapter_name="djvu",
                extraction_timestamp_utc=datetime.now(timezone.utc).isoformat(),
                source_sha256=sha256_file(path),
            )
            root = ContainerUnit(id=derive_source_id("root-container", source_uri, None, None, ""),
                                 level=1)
            for index in range(min(count, limit)):
                root.children.extend(hidden_blocks(path, index, source_uri, root.id))
            return KnowledgeDocument(source_uri=source_uri, source_type="djvu",
                                     provenance_info=provenance, root_containers=[root],
                                     metadata={"page_count": count})
