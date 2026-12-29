"""Verify OCR words split into two neighbouring prose blocks."""

import re

import numpy as np

from src.corpus.inventory import digest
from src.corpus.local_ocr import russian_dictionary
from src.corpus.printed_math import _dash, _ink_at
from src.corpus.text import edit_distance

_LEFT = re.compile(r"([а-яё]{2,18})-$", re.I)
_RIGHT = re.compile(r"([a-zа-яё]{2,18})([.,:;]?)$", re.I)
_RUSSIAN = re.compile(r"[а-яё]{5,26}", re.I)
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
    return word, next_word, left_match[1], right_match[1], right_match[2]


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
        word = text.rstrip(".,:;")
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
        dashed_word = with_dash.rstrip(".,:;")
        if "-" in dashed_word and dashed_score >= min(score - 5, 60):
            continue
        if "-" not in dashed_word and (dashed_score < 68 or edit_distance(dashed_word.casefold(), word.casefold()) > 1):
            continue
        return word + punctuation, {}
    return None


def join_scan_wraps(rows, gray, read_crop):
    if not any(row["role"] == "prose" and row["text"].endswith("-") for row in rows):
        return rows
    with russian_dictionary() as is_word:
        return _join_scan_wraps(rows, gray, read_crop, is_word)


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
        merged = {**left, "refs": [ref], "text": text, "source_text": source, "krm_text": value,
                  "unit_id": digest(["kae.corpus.unit.v1", ref, value, text, "prose"]),
                  "line_geometry": left["line_geometry"] + right["line_geometry"],
                  "transforms": left["transforms"] + right["transforms"] + [transform]}
        if flags:
            merged["review_flags"] = flags
        else:
            merged.pop("review_flags", None)
        output[-1] = merged
    return output
