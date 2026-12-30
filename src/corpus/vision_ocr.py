"""Optional, pinned local vision pass over hard lines in scanned math spreads."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from urllib.parse import urlsplit

import cv2
import numpy as np

from src.agents import call_infer
from src.corpus.math_ocr import positioned_math_words

_PROMPT = (
    "Transcribe the typography in these numbered image strips. The numbers in the left margin are identifiers, "
    "not text to transcribe. Return only a JSON object whose key is each identifier and whose value is the exact "
    "printed text in that strip, or null when the line is unreadable. Copy the content, do not solve the exercises, "
    "guess missing content, or correct the book. Keep Russian spelling, Latin algebra variables, punctuation, "
    "and a hyphen at the end of a line if printed. Use Unicode raised digits for exponents, e.g. x² and x⁵, "
    "and the matching mathematical signs minus (−), times dot (·), equals and approximately equal (≈). "
    "A fraction printed with a horizontal rule may be written as numerator/denominator. "
    "Each identifier contains one line only. If part of another line is visible above or below it, ignore that part. "
    "Do not output descriptions, Markdown, or any identifiers not on the left margin."
)
_PROMPT_HASH = hashlib.sha256(_PROMPT.encode()).hexdigest()
_CYRILLIC = re.compile(r"[а-яё]{3,}", re.I)
_WORDS = re.compile(r"[а-яё]{4,}", re.I)
_EXERCISE = re.compile(r"(?<!\w)\d{2,5}\*?\.(?=\s|$)")
_CHOICE = re.compile(r"(?:\A|(?<=[;:,.\t])|(?<=[;:,.] ))[а-яa-z06]\)(?!\w)", re.I)
_SUSPICIOUS = re.compile(r"[а-яё]{2,}[.:]$|\b[а-яё]{2}[’‘]\b|[а-яё]{2}[’‘](?=\W|$)|\b\w[≈~]\d", re.I)
_MIXED_GLYPHS = re.compile(r"\b(?:cm|km|[xх][mм])[’‘']|\[\s*[=~≈]|\b4\s+и\s+[а-яё]|\bдо\s+[бз][а-яё]{1,2}\b", re.I)
_SIGNS = re.compile(r"[=+−—≈·×]|\d[−-]\d|[⁰¹²³⁴⁵⁶⁷⁸⁹]")
_DISPLAY = re.compile(r"[a-zA-Z\d⁰¹²³⁴⁵⁶⁷⁸⁹ⁿ()+−—*/:=≈·×÷,.;? \-]+$")
_RAISED = str.maketrans("0123456789n", "⁰¹²³⁴⁵⁶⁷⁸⁹ⁿ")
_PRINTED_COMMANDS = {"approx": "≈", "cdot": "·", "times": "×", "div": "÷", "leq": "≤", "geq": "≥"}
_MINUS = str.maketrans("—–-", "−−−")


@dataclass(frozen=True)
class LocalVision:
    url: str
    model: str

    @property
    def cache_identity(self) -> tuple[str, str, str]:
        return self.url, self.model, _PROMPT_HASH


def local_vision(prefix: str = "KAE_CORPUS_VISION") -> LocalVision | None:
    host = os.environ.get(f"{prefix}_URL", "").strip().rstrip("/")
    model = os.environ.get(f"{prefix}_MODEL", "").strip()
    if not host and not model:
        return None
    try:
        url = urlsplit(host)
        address = ipaddress.ip_address(url.hostname or "")
        port = url.port
    except ValueError as exc:
        raise ValueError("CORPUS_VISION_REQUIRES_LOCAL_ENDPOINT") from exc
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    if (url.scheme not in {"http", "https"}
            or not (address.is_private or address.is_loopback)
            or address.is_link_local or address.is_unspecified or address.is_multicast or address.is_reserved
            or url.username or url.password or url.path or url.query or url.fragment or port == 0 or not model):
        raise ValueError("CORPUS_VISION_REQUIRES_LOCAL_ENDPOINT")
    return LocalVision(host, model)


def _candidate(text: str) -> bool:
    if len(text) < 9 or len(text) > 170:
        return False
    return (len(_SIGNS.findall(text)) >= 2 or bool(_CHOICE.match(text))
            or bool(_SUSPICIOUS.search(text)) or bool(_MIXED_GLYPHS.search(text))
            or bool(re.search(r"\b\d[\d, ]*\s*[a-zа-яё]{1,2}[?’‘,]", text, re.I)))


def _answer(response: str, submitted: dict[str, tuple]):
    if isinstance(response, str):
        fenced = re.fullmatch(r"\s*```(?:json)?\s*([\s\S]*?)\s*```\s*", response, re.I)
        response = fenced[1] if fenced else response
    try:
        result = json.loads(response)
    except (ValueError, TypeError):
        return None
    if not isinstance(result, dict) or result.keys() != submitted.keys():
        return None
    return result


def _typography(value: str) -> str:
    """Render an optional formula wrapper emitted by the model as printed text."""
    value = re.sub(r"\$([^$\n]+)\$", lambda match: match[1] if (
        re.search(r"[+=^−*\\]", match[1]) or re.fullmatch(r"[a-zA-Z]", match[1].strip())
    ) else match[0], value)
    value = re.sub(r"\\(approx|cdot|times|div|leq|geq)(?![A-Za-z])",
                   lambda match: _PRINTED_COMMANDS[match[1]], value)
    return re.sub(r"\^(?:\{([0-9n]{1,3})\}|([0-9n]))", lambda match: (match[1] or match[2]).translate(_RAISED), value)


def _accepted(original: str, candidate, *, confirmed: bool = False) -> str | None:
    if not isinstance(candidate, str):
        return None
    value = _typography(candidate.strip())
    markers = _CHOICE.findall(original)
    if len(markers) == 1 and (prefix := _CHOICE.match(original)) and not _CHOICE.search(value):
        value = prefix[0] + " " + value
    if (not value or any(c in value for c in "\r\n\x00\ufffd`$\\{}")
            or len(value) < .60 * len(original)
            or _EXERCISE.findall(original) != _EXERCISE.findall(value)
            or len(markers) != len(_CHOICE.findall(value))):
        return None
    before = "".join(original.split())
    after = "".join(value.split())
    prose = len(_WORDS.findall(original)) >= 2
    if prose:
        if (value.count("(") - value.count(")") != original.count("(") - original.count(")")
                or before.rstrip(".,;?!") == after.rstrip(".,;?!")):
            return None
        if (tail := re.search(r"[а-яё]{2,}-$", original)) and (reply := re.search(r"[а-яё]{2,}-?$", value)):
            if not reply[0].endswith("-") or len(reply[0]) > len(tail[0]):
                value = value[:reply.start()] + tail[0]
        old_words = list(_WORDS.finditer(original))
        new_words = list(_WORDS.finditer(value))
        if [match[0].casefold() for match in old_words] != [match[0].casefold() for match in new_words]:
            # When a display equation is followed by prose, preserve the
            # latter if OCR and vision agree where it begins but vision
            # altered its spelling. Only take the standalone equation.
            if not new_words:
                return None
            old_start, new_start = old_words[0].start(), new_words[0].start()
            raw_formula, read_formula = original[:old_start].strip(), value[:new_start].strip()
            if (not raw_formula.startswith("=") or not read_formula.startswith("=")
                    or not _DISPLAY.fullmatch(read_formula)
                    or SequenceMatcher(None, old_words[0][0], new_words[0][0]).ratio() < .66):
                return None
            value = read_formula + " " + original[old_start:]
            new_words = list(_WORDS.finditer(value))
        for word, match in reversed(list(zip(old_words, new_words, strict=True))):
            value = value[:match.start()] + word[0] + value[match.end():]
        after = "".join(value.split())
    if len(value) > (3 if confirmed else 1.95) * len(original):
        return None
    if SequenceMatcher(None, before, after, autojunk=False).ratio() < (.80 if prose else .36):
        if not confirmed or prose:
            return None
    if confirmed:
        choice = _CHOICE.match(value)
        expression = value[choice.end():].strip() if choice else value
        if (not _DISPLAY.fullmatch(expression) or len(_SIGNS.findall(expression)) < 2
                or expression.count("(") != expression.count(")")):
            return None
    if not prose and not _CYRILLIC.search(original) and _CYRILLIC.search(value):
        return None
    return value


def _same_reading(original, first, second):
    a = _accepted(original, first, confirmed=True)
    b = _accepted(original, second, confirmed=True)
    if not a or not b:
        return False
    if _CHOICE.match(original) and _CHOICE.match(a) and _CHOICE.match(b):
        a, b = _CHOICE.sub("", a, count=1), _CHOICE.sub("", b, count=1)
    return "".join(a.translate(_MINUS).split()) == "".join(b.translate(_MINUS).split())


def _positioned_reply(words: list[dict], text: str):
    """Keep choice markers in their original strips even when the formula changes."""
    markers = [index for index, word in enumerate(words[:-1]) if _CHOICE.fullmatch(word["text"])]
    choices = list(_CHOICE.finditer(text))
    if len(choices) == 1 and choices[0].start() == 0 and markers and markers[0] == 0:
        markers = markers[:1]
    if markers and markers[0] == 0 and len(markers) == len(choices) and choices[0].start() == 0:
        output = []
        for index, end, choice, boundary in zip(markers, [*markers[1:], len(words)], choices,
                                                [*(item.start() for item in choices[1:]), len(text)], strict=True):
            preserved = words[index]["text"]
            label = preserved if re.fullmatch(r"[а-яё]\)", preserved, flags=re.I) else choice[0]
            output.append((label, words[index]["bbox"]))
            value = text[choice.end():boundary].strip()
            bounds = [word["bbox"] for word in words[index + 1:end]]
            if not value or not bounds:
                return []
            output.extend(positioned_math_words([(word["text"], word["bbox"]) for word in words[index + 1:end]], value)
                          or [(value, [min(box[0] for box in bounds), min(box[1] for box in bounds),
                                       max(box[2] for box in bounds), max(box[3] for box in bounds)])])
        return output
    return positioned_math_words([(word["text"], word["bbox"]) for word in words], text)


def _regions(lines, width, height):
    for index, line in enumerate(lines):
        text = line["text"]
        if not _candidate(text) or not line.get("source_words"):
            continue
        x0, y0, x1, y1 = line["bbox"]
        if not (40 <= x0 < x1 <= 970 and 35 <= y0 < y1 <= 925 and 5 <= y1 - y0 <= 34):
            continue
        below = min((b for a, b, c, _ in (row["bbox"] for row in lines)
                     if y0 + 8 <= b <= y1 + 2 and min(c, x1) - max(a, x0) >= .55 * min(c - a, x1 - x0)),
                    default=y1 + 2)
        top = max(0, round((y0 - 2) * height / 1000))
        bottom = min(height, round(below * height / 1000))
        left = max(0, round((x0 - 3) * width / 1000))
        right = min(width, round((x1 + 3) * width / 1000))
        if bottom > top and right - left >= 40:
            yield str(index + 1), (left, top, right, bottom)


def _strip_image(gray, regions, *, contrast=False):
    strips = []
    for key, (x0, y0, x1, y1) in regions.items():
        strip = gray[y0:y1, x0:x1]
        if strip.size == 0:
            continue
        scale = min(1050 / strip.shape[1], 55 / strip.shape[0])
        dsize = (max(1, round(strip.shape[1] * scale)), max(1, round(strip.shape[0] * scale)))
        image = cv2.resize(strip, dsize, interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
        if contrast:
            image = cv2.createCLAHE(clipLimit=2, tileGridSize=(6, 2)).apply(image)
        strips.append((key, image))
    width = max(image.shape[1] for _, image in strips) + 92
    canvas = np.full((sum(image.shape[0] + 22 for _, image in strips), width), 255, np.uint8)
    y = 8
    for key, image in strips:
        height, width = image.shape
        canvas[y:y + height, 82:82 + width] = image
        cv2.putText(canvas, key, (5, y + min(height, 32)), cv2.FONT_HERSHEY_SIMPLEX, .8, 0, 2, cv2.LINE_AA)
        y += height + 22
    encoded, data = cv2.imencode(".png", canvas)
    return data.tobytes() if encoded else b""


def reread_spread(gray, lines, provider: LocalVision) -> dict:
    attempts = []
    regions = list(_regions(lines, gray.shape[1], gray.shape[0]))
    regions.sort(key=lambda item: -len(_SIGNS.findall(lines[int(item[0]) - 1]["text"])))
    updated = 0
    def submit(batch, *, contrast=False):
        image = _strip_image(gray, batch, contrast=contrast)
        response = (call_infer(provider.url, "ocr", image, _PROMPT, kind="ollama", model=provider.model,
                               timeout=100, max_new_tokens=460) if image else None)
        results = _answer(response, batch)
        attempts.append({"image_sha256": hashlib.sha256(image).hexdigest(), "response": response,
                         "lines": list(batch), "contrast": contrast,
                         "status": "received" if results is not None else "unavailable"})
        return results

    for begin in range(0, len(regions), 3):
        batch = dict(regions[begin:begin + 3])
        results = submit(batch)
        if results is None:
            break
        repair = {key: value for key, value in results.items()
                  if not _accepted(lines[int(key) - 1]["text"], value)
                  and _accepted(lines[int(key) - 1]["text"], value, confirmed=True)}
        corroboration = (submit({key: batch[key] for key in repair}, contrast=True) or {}) if repair else {}
        for key, reply in results.items():
            line = lines[int(key) - 1]
            original = line["text"]
            text = _accepted(original, reply) or (_accepted(original, reply, confirmed=True)
                                                   if _same_reading(original, reply, corroboration.get(key)) else None)
            if not text or text == original:
                continue
            words = _positioned_reply(line["source_words"], text)
            if not words:
                words = [(text, line["bbox"])]
            line["source_words"] = [{"text": word, "bbox": box} for word, box in words]
            line["text"] = " ".join(word for word, _ in words)
            updated += 1
    return {"provider": "ollama", "model": provider.model, "prompt_sha256": _PROMPT_HASH,
            "options": {"temperature": 0, "seed": 42, "max_tokens": 460}, "attempts": attempts, "updated": updated}
