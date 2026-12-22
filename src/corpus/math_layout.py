"""Recover reading breaks in positioned OCR of scanned math exercises."""

from __future__ import annotations

import re

from src.analyzers.access import positioned_text

_LABELS = "абвгдежзиклмн"
_LETTERS = str.maketrans("aeo", "аео")
_LATIN = str.maketrans("ахусреокмвАХУСРЕОКМВНТ", "axycpeokmbAXYCPEOKMBHT")
_CHOICE = re.compile(r"^([а-яaeo6b0r])\)$", re.I)
_HEADING = re.compile(r"^\d{2,5}\*?\.(?:\s|$)")
_OPTION = re.compile(r"^[а-я]\)\s")
_WRAP = re.compile(r"([А-Яа-яЁё]{2,})[-\u00ad]$")
_CONTINUATION = re.compile(r"^[а-яё]{2,}(?:\b|$)")
_MATH_UNIT = re.compile(r"(?<=\d)\s*°[CС](?=\W|$)")
_OPERATORS = r"=+−—–≈~·×÷"
_PROSE = re.compile(r"([а-яё]{4,}|(?<!\w)(?:при|что|или|на|до|для|по|из|от|не|за|см|км|мм|то|и)(?!\w)"
                    r"|(?<=[км]м )с\b)", re.I)
_FORMULA_LINE = re.compile(r"^(?:[а-я]\)\s*)?[\dA-Za-zахусреокмвАХУСРЕОКМВНТ(−—-]+[^.!?]*[=+−—≈·]")
_LONG_PROSE = re.compile(r"[а-яё]{4,}", re.I)
_POINT_LABEL = re.compile(r"(\b(?i:точк[аиуе])\s+)([A-ZАВЕКМНОРСТХ])\b(?:\s+и\s+([A-ZАВЕКМНОРСТХ])\b)?")


def _format_equation(value: str) -> str:
    value = value.translate(_LATIN).replace("~", "≈")
    value = re.sub(r"[—–-]", "−", value)
    value = re.sub(r"\s*([=+≈·×÷−])\s*", r" \1 ", value)
    value = re.sub(r"(^|[=(+−≈×÷])\s*−\s+(?=[(\w])", lambda m: m[1] + (" " if m[1] and m[1] != "(" else "") + "−", value)
    value = re.sub(r"(?<=[a-z0-9⁰¹²³⁴⁵⁶⁷⁸⁹)])\s+(?=\([a-z0-9−])", "", value, flags=re.I)
    value = re.sub(r"(?<=\))\s+(?=[a-z0-9])", "", value, flags=re.I)
    return value.strip()


def _format_math(text: str) -> str:
    text = _MATH_UNIT.sub(" °C", text)
    text = re.sub(r"(°C), (?=[А-ЯЁ])", r"\1. ", text)
    text = re.sub(r"\b(если|при)(?=[a-z](?:\s*[=+−—]))", r"\1 ", text, flags=re.I)

    def format_segment(fragment):
        body = fragment.strip()
        if (not body or not re.search(rf"[{_OPERATORS}⁰¹²³⁴⁵⁶⁷⁸⁹ⁿ]", body)
                or not re.search(r"[a-zа-яё0-9]", body, re.I)
                or re.search(r"[бгджзилнпфшщъыьэюяё]", body, re.I)):
            return fragment
        start = len(fragment) - len(fragment.lstrip())
        end = len(fragment.rstrip())
        return fragment[:start] + _format_equation(body) + fragment[end:]

    def display(part):
        marker = _OPTION.match(part)
        start = marker.end() if marker else 0
        fragments = _PROSE.split(part[start:])
        return part[:start] + "".join(fragment if i % 2 else format_segment(fragment)
                                     for i, fragment in enumerate(fragments))

    return "\t".join(display(part) for part in text.split("\t"))


def _choice_slots(words):
    return [(index, "в" if match[1] == "B" else match[1].lower().translate(_LETTERS))
            for index, word in enumerate(words) if (match := _CHOICE.fullmatch(word["text"]))]


def remove_edge_strokes(lines: list[dict]) -> None:
    """Remove repeated narrow page-edge marks, keeping their neighbours."""
    marks = [word for line in lines for word in line.get("source_words", [])
             if word["bbox"][0] >= 965 and word["bbox"][2] - word["bbox"][0] <= 7
             and word["text"] in {"I", "i", "|", "||", "l", ":"}]
    if len(marks) < 5 or max(word["bbox"][0] for word in marks) - min(word["bbox"][0] for word in marks) > 18:
        return
    for line in lines:
        words = line.get("source_words", [])
        if not any(word in marks for word in words):
            continue
        retained = [word for word in words if word not in marks]
        line["text"] = positioned_text(retained)
        line["source_words"] = retained
        if retained:
            boxes = [word["bbox"] for word in retained]
            line["bbox"] = [min(box[0] for box in boxes), min(box[1] for box in boxes),
                            max(box[2] for box in boxes), max(box[3] for box in boxes)]
    lines[:] = [line for line in lines if line["text"]]


def mark_exercise_lines(lines: list[dict]) -> None:
    """Use the positions of printed Cyrillic choice labels to retain tabs."""
    order = sorted((line for line in lines if line.get("source_words")), key=lambda line: line["bbox"][1])
    slots = [_choice_slots(line["source_words"]) for line in order]
    for at, (line, items) in enumerate(zip(order, slots, strict=True)):
        if not items:
            continue
        words = line["source_words"]
        for pos, (index, label) in enumerate(items):
            if label in {"6", "0", "b"}:
                left = items[pos - 1][1] if pos else None
                right = items[pos + 1][1] if pos + 1 < len(items) else None
                x = words[index]["bbox"][0]
                adjacent = [tag for k in range(max(0, at - 3), min(at + 4, len(order))) if k != at
                            and abs(order[k]["bbox"][1] - line["bbox"][1]) <= 66
                            for i, tag in slots[k][:1] if abs(order[k]["source_words"][i]["bbox"][0] - x) <= 8]
                if left == "а" or right == "в" or (pos == 0 and "а" in adjacent):
                    label = "б"
            if label == "r" and pos and items[pos - 1][1] == "в":
                label = "г"
            if label not in _LABELS:
                continue
            words[index]["text"] = label + ")"
            if pos and index > items[pos - 1][0] + 1:
                previous = words[index - 1]
                gap = words[index]["bbox"][0] - previous["bbox"][2]
                if gap >= 9 and (previous["text"].endswith((";", ",", ":")) or gap >= 18):
                    words[index]["separator"] = "\t"
                    if re.fullmatch(r"[−—–-]?\d+(?:,\d+)?[,:]", previous["text"]):
                        previous["text"] = previous["text"][:-1] + ";"
        # Keep geometry-driven tabs out of the OCR input to the table
        # detector. They describe choices, not table cells.
        line["text"] = " ".join(word["text"] for word in words)


def exercise_text(texts: list[str]) -> str:
    """Join soft wraps, retaining numbered items, choices and display equations."""
    output = ""
    for raw in texts:
        line = _format_math(raw)
        if not output:
            output = line
        elif _WRAP.search(output) and _CONTINUATION.match(line):
            output = output[:-1] + line
        else:
            if output.endswith(" °C,") and line[:1].isupper() and line.endswith("?"):
                output = output[:-1] + "."
            previous = output.rsplit("\n", 1)[-1]
            hard = (_HEADING.match(line) or _OPTION.match(line) or line.startswith("=")
                    or (_FORMULA_LINE.search(previous) and not _LONG_PROSE.search(previous))
                    or (re.search(r"=\s*[-−]?\d+\.$", previous) and line[:1].isupper())
                    or (previous.endswith((".", ";")) and _OPTION.match(previous)))
            output += ("\n" if hard else " ") + line
    output = re.sub(r"(\b(?i:точк[аиуе]) +[АВЕКМНОРСТХ])в(?= +\d)", r"\1 в", output)
    output = _POINT_LABEL.sub(lambda m: m[1] + m[2].translate(_LATIN) +
                              (" и " + m[3].translate(_LATIN) if m[3] else ""), output)
    return re.sub(r"(?<=\d) +(cm|km|mm)([²³])\b",
                  lambda m: " " + {"cm": "см", "km": "км", "mm": "мм"}[m[1]] + m[2], output)
