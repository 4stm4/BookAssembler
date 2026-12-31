"""Verify OCR words split into two neighbouring prose blocks."""

import re
from statistics import median

import numpy as np

from src.corpus.inventory import digest
from src.corpus.local_ocr import russian_dictionary
from src.corpus.printed_math import _dash, _ink_at
from src.corpus.text import edit_distance, normalize_block

_LEFT = re.compile(r"(\(?)([а-яё]{2,18})-$", re.I)
_RIGHT = re.compile(r"([a-zа-яё]{2,18})([).,:;]{0,3})$", re.I)
_RUSSIAN = re.compile(r"[а-яё]{5,26}", re.I)
_PROSE_ROLES = {"prose", "problem"}
_PROSE_WORD = re.compile(r"[а-яё]{3,}", re.I)
_HOMOGLYPHS = str.maketrans("abcehkmoptxy", "авсенкмортху")
_ALPHABET = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"


def _candidate(left, right):
    if any(row["role"] != "prose" or row["reason"] or not row["line_geometry"]
           for row in (left, right)):
        return None
    tail, head = left["line_geometry"][-1], right["line_geometry"][0]
    tail_words, head_words = tail.get("source_words"), head.get("source_words")
    if not tail_words or not head_words:
        return None
    word, next_word = tail_words[-1], head_words[0]
    left_match, right_match = _LEFT.fullmatch(word["text"]), _RIGHT.fullmatch(next_word["text"])
    if left_match is None or right_match is None or not left["text"].endswith(word["text"]):
        return None
    if not (right["text"].startswith(next_word["text"]) and right["text"][len(next_word["text"]):][:1] in {"", " "}):
        return None
    x0, y0, x1, y1 = tail["bbox"]
    a, b, c, d = head["bbox"]
    pitch = max(y1 - y0, d - b)
    if not (x1 >= .89 and a <= min(.20, x0 + .012) and .60 * pitch <= b - y0 <= 1.75 * pitch):
        return None
    return word, next_word, left_match[2], right_match[1], right_match[2]


def _tile(ink, boxes):
    left = min(box[0] for box in boxes)
    top = min(box[1] for box in boxes)
    right = max(box[2] for box in boxes)
    bottom = max(box[3] for box in boxes)
    return 255 - 255 * ink[top:bottom, left:right]


def _stitch(left, right, *, baseline=False):
    height = max(left.shape[0], right.shape[0])
    gap = max(2, round(height * .08))
    joined = np.full((height, left.shape[1] + gap + right.shape[1]), 255, np.uint8)
    for fragment, x in ((left, 0), (right, left.shape[1] + gap)):
        h, w = fragment.shape
        y = height - h if baseline else (height - h) // 2
        joined[y:y + h, x:x + w] = fragment
    return joined


def _resolve_disputed_letter(expected, observed, is_word):
    if len(expected) != len(observed) or not _RUSSIAN.fullmatch(expected):
        return None
    difference = [i for i, (a, b) in enumerate(zip(expected, observed, strict=True)) if a != b]
    if len(difference) != 1 or is_word(expected):
        return None
    (index,) = difference
    matches = [candidate for letter in _ALPHABET
               if is_word(candidate := expected[:index] + letter + expected[index + 1:])]
    return matches[0] if len(matches) == 1 else None


def _verify(gray, candidate, read_crop, is_word):
    left, right, stem, ending, punctuation = candidate
    before, tail = _ink_at(gray, [round(x * 1000) for x in left["bbox"]], padding=.20, uniform_background=True)
    after, head = _ink_at(gray, [round(x * 1000) for x in right["bbox"]], padding=.18, uniform_background=True)
    if not _dash(tail) or len(head) < 2:
        return None
    left_tile, right_tile = _tile(before, tail[:-1]), _tile(after, head)
    expected = stem.casefold() + ending.casefold().translate(_HOMOGLYPHS)
    if is_word and is_word(stem.casefold() + "-" + ending.casefold().translate(_HOMOGLYPHS)):
        return None
    for baseline, mode in ((False, 8), (True, 8), (False, 7)) if is_word else ((False, 8),):
        image = _stitch(left_tile, right_tile, baseline=baseline)
        text, score = read_crop(image, mode=mode, language="rus")
        word = text.rstrip(").,:;")
        if not _RUSSIAN.fullmatch(word) or text not in {word, word + punctuation}:
            continue
        if word[0].isupper() != stem[0].isupper() or (not stem.isupper() and word[1:] != word[1:].lower()):
            continue
        # Dictionaries can disambiguate the compound, but cannot supply an
        # unrecognised suffix. Require optical support for any changed letters.
        known = is_word and is_word(word.casefold())
        distance = edit_distance(expected, word.casefold())
        foreign_noise = bool(re.search("[a-z]", expected)) and word.casefold().startswith(stem.casefold())
        if not (distance <= 1 or known and foreign_noise and abs(len(word) - len(expected)) <= 2 and score >= 88):
            continue
        if known:
            if score >= 68:
                return word + punctuation, {}
            continue
        if is_word and score >= 68:
            resolved = _resolve_disputed_letter(expected, word.casefold(), is_word)
            if resolved is not None:
                cased = (resolved.upper() if stem.isupper() else
                         resolved.capitalize() if stem[0].isupper() else resolved)
                return cased + punctuation, {
                    "resolution": "dictionary_single_glyph",
                    "expected": expected,
                    "observed": word.casefold(),
                }
        if score < 91:
            continue
        with_dash, dashed_score = read_crop(_stitch(_tile(before, tail), right_tile), mode=8, language="rus")
        if not with_dash.strip() or dashed_score <= 0:
            continue
        dashed_word = with_dash.rstrip(").,:;")
        if "-" in dashed_word and dashed_score >= min(score - 5, 60):
            continue
        if "-" not in dashed_word and (dashed_score < 68 or edit_distance(dashed_word.casefold(), word.casefold()) > 1):
            continue
        return word + punctuation, {}
    return None


def join_scan_wraps(rows, gray, read_crop):
    if not any(row["role"] in _PROSE_ROLES and (row["text"].endswith("-")
               or any(line.get("text", "").endswith("-") for line in row["line_geometry"]))
               for row in rows):
        return rows
    with russian_dictionary() as is_word:
        repaired = [_join_inline_wraps(row, gray, read_crop, is_word) for row in rows]
        return _join_scan_wraps(repaired, gray, read_crop, is_word)


def render_inline_wraps(lines, transforms):
    """Join only when both physical lines are present in the selected text."""
    repairs = {item["line"]: item for item in transforms if item.get("rule") == "ocr_inline_wrap"}
    previous = None
    output = []
    for index, text in lines:
        if previous is not None and index == previous + 1 and (repair := repairs.get(previous)):
            tail, head = repair["original_words"]
            boundary = text[len(head):len(head) + 1]
            if output[-1].endswith(tail) and text.startswith(head) and boundary in {"", " "}:
                output[-1] = output[-1][:-len(tail)] + repair["text"] + text[len(head):]
                previous = index
                continue
        output.append(text)
        previous = index
    return output


def _confirmed_fragments(gray, word, left, right, known):
    spelling = left + right
    if (not _RUSSIAN.fullmatch(spelling) or not known(spelling.casefold())
            or known(f"{left}-{right}".casefold()) or known(left.casefold()) and known(right.casefold())):
        return False
    bbox = [round(v * 1000) for v in word["bbox"]]
    for uniform in (True, False):
        ink, marks = _ink_at(gray, bbox, padding=.20, uniform_background=uniform)
        if _dash(marks) or _dash_joined_to_letter(ink, marks):
            return True
    return False


def _dash_joined_to_letter(ink, marks):
    if len(marks) < 3:
        return False
    height = median(d - b for _, b, _, d in marks[:-1])
    x0, y0, x1, y1 = marks[-1]
    if x1 - x0 < 1.25 * height or not .65 * height <= y1 - y0 <= 1.25 * height:
        return False
    end = ink[y0:y1, x1 - max(3, round(.34 * height)):x1]
    occupied = np.flatnonzero(end.any(axis=1))
    return (len(occupied) > 0 and occupied[-1] - occupied[0] <= .38 * height
            and .24 * height <= occupied.mean() <= .76 * height
            and end.any(axis=0).mean() >= .85)


def _narrowed_terminal(marks, stem, replacement):
    glyphs = []
    for x, y, u, v in marks:
        if glyphs and x < glyphs[-1][2]:
            a, b, c, d = glyphs.pop()
            glyphs.append((a, min(b, y), max(c, u), max(d, v)))
        else:
            glyphs.append((x, y, u, v))
    if len(glyphs) != len(stem):
        return False
    x, y, u, v = glyphs[-1]
    return any(letter == replacement and .45 <= (u - x) / (c - a) <= .82
               and .79 <= (v - y) / (d - b) <= 1.22
               for letter, (a, b, c, d) in zip(stem[:-1], glyphs[:-1], strict=True))


def _damaged_wrap(gray, a, b, stem, ending, punctuation, read_crop, known):
    left, right = stem.casefold(), ending.casefold()
    expected = left + right
    if not _RUSSIAN.fullmatch(expected) or known(expected) or known(f"{left}-{right}"):
        return None
    choices = [letter for letter in _ALPHABET if letter != left[-1]
               and known(left[:-1] + letter + right) and not known(left[:-1] + letter + "-" + right)]
    if len(choices) != 1 or choices[0] not in left[:-1]:
        return None
    replacement, = choices
    scores = []
    for uniform in (False, True):
        before, tail = _ink_at(gray, [round(v * 1000) for v in a["bbox"]],
                               padding=.30, uniform_background=uniform)
        after, head = _ink_at(gray, [round(v * 1000) for v in b["bbox"]],
                              padding=.20, uniform_background=uniform)
        if not _dash(tail) or not head or not _narrowed_terminal(tail[:-1], left, replacement):
            return None
        before_text, before_score = read_crop(255 - 255 * before, mode=7, language="rus")
        after_text, after_score = read_crop(255 - 255 * after, mode=7, language="rus")
        if (before_text.casefold().strip("(") != left + "-" or before_score < 20
                or after_text.casefold().rstrip(").,:;") != right or after_score < 68):
            return None
        scores.append(before_score)
    if max(scores) < 58:
        return None
    letter = replacement.upper() if stem.isupper() else replacement
    return stem[:-1] + letter + ending + punctuation, {
        "resolution": "dictionary_narrowed_glyph", "expected": expected,
    }


def _join_inline_wraps(row, gray, read_crop, known):
    lines = row["line_geometry"]
    role = row["role"]
    if not known or role not in _PROSE_ROLES or row["reason"] or len(lines) < 2:
        return row
    if role == "problem" and any(line.get("exercise_layout") or not _PROSE_WORD.search(line["text"])
                                 for line in lines):
        return row
    texts = [line["text"] for line in lines]
    if normalize_block("\n".join(texts), soft_lines=role == "prose") != row["text"]:
        return row
    left_edge = min(line["bbox"][0] for line in lines)
    right_edge = max(line["bbox"][2] for line in lines)
    repairs = []
    for index, (left, right) in enumerate(zip(lines, lines[1:])):
        if not (tail := left.get("source_words")) or not (head := right.get("source_words")):
            continue
        a, b = tail[-1], head[0]
        l, r = _LEFT.fullmatch(a["text"]), _RIGHT.fullmatch(b["text"])
        if not l or not r or not r[1][0].islower():
            continue
        x0, y0, x1, y1 = left["bbox"]
        a0, b0, _, b1 = right["bbox"]
        height = max(y1 - y0, b1 - b0)
        if x1 < right_edge - height or a0 > left_edge + .45 * height or not .55 * height <= b0 - y0 <= 1.8 * height:
            continue
        found = _verify(gray, (a, b, l[2], r[1], r[2]), read_crop, known)
        if not found and _confirmed_fragments(gray, a, l[2], r[1], known):
            found = (l[2] + r[1] + r[2], {})
        if not found and role == "problem":
            found = _damaged_wrap(gray, a, b, l[2], r[1], r[2], read_crop, known)
        if found:
            word, resolution = found
            repairs.append({"rule": "ocr_inline_wrap", "version": 1, "line": index,
                            "original_words": [a["text"], b["text"]], "text": l[1] + word,
                            "word_boxes": [a["bbox"], b["bbox"]], **resolution})
    if not repairs:
        return row
    text = " ".join(render_inline_wraps(enumerate(texts), repairs))
    ref = {**row["refs"][0], "output_span": [0, len(text)]}
    flags = sorted(set(row.get("review_flags", [])) | (
        {"dictionary_resolved"} if any("resolution" in repair for repair in repairs) else set()))
    return {**row, "refs": [ref, *row["refs"][1:]], "text": text,
            "unit_id": digest(["kae.corpus.unit.v1", ref, row["krm_text"], text, role]),
            "transforms": [*row["transforms"], *repairs], **({"review_flags": flags} if flags else {})}


def _join_scan_wraps(rows, gray, read_crop, is_word):
    output = []
    for right in rows:
        if not output or not (candidate := _candidate(output[-1], right)):
            output.append(right)
            continue
        left = output[-1]
        verified = _verify(gray, candidate, read_crop, is_word)
        if verified is None:
            output.append(right)
            continue
        word, resolution = verified
        tail, head = candidate[:2]
        if tail["text"].startswith("("):
            word = "(" + word
        text = left["text"][:-len(tail["text"])] + word + right["text"][len(head["text"]):]
        first, second = left["refs"][0], right["refs"][0]
        a, b, c, d = first["bbox"]
        x, y, u, v = second["bbox"]
        source = left["source_text"] + "\n" + right["source_text"]
        value = left["krm_text"] + "\n" + right["krm_text"]
        ref = {**first, "bbox": [min(a, x), min(b, y), max(c, u), max(d, v)],
               "source_span": [0, len(value)], "output_span": [0, len(text)]}
        transform = {"rule": "ocr_line_wrap", "version": 1, "original_words": [tail["text"], head["text"]],
                     "text": word, "word_boxes": [tail["bbox"], head["bbox"]], "next_source": second,
                     **resolution}
        extra_flags = ["dictionary_resolved"] if resolution else []
        flags = sorted(set(left.get("review_flags", []) + right.get("review_flags", []) + extra_flags))
        right_transforms = [{**item, "line": item["line"] + len(left["line_geometry"])}
                            if item.get("rule") == "ocr_inline_wrap" else item for item in right["transforms"]]
        merged = {**left, "refs": [ref], "text": text, "source_text": source, "krm_text": value,
                  "unit_id": digest(["kae.corpus.unit.v1", ref, value, text, "prose"]),
                  "line_geometry": left["line_geometry"] + right["line_geometry"],
                  "transforms": left["transforms"] + right_transforms + [transform]}
        if flags:
            merged["review_flags"] = flags
        else:
            merged.pop("review_flags", None)
        output[-1] = merged
    return output
