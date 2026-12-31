"""Verify damaged Cyrillic letters in isolated scan words."""

import re

import cv2

from src.corpus.local_ocr import read_crop, russian_dictionary
from src.corpus.ocr_layout import flatten_scan_light


_WORD = re.compile(r"([а-яё]{5,24})([.,;:!?]?)$", re.I)
_CONFUSABLE = {"н": "пи", "п": "н", "и": "н"}


def _read_word(gray, box, padding):
    height, width = gray.shape
    x0, y0, x1, y1 = [round(value * size / 1000) for value, size in zip(
        (box[0] - padding, box[1] - padding - 1, box[2] + padding, box[3] + padding + 1),
        (width, height) * 2, strict=True)]
    tile = gray[max(0, y0):y1, max(0, x0):x1]
    if min(tile.shape) < 12:
        return []
    tile = flatten_scan_light(tile)
    return [read_crop(tile, mode=mode, language="rus") for mode in (7, 8)]


def restore_scan_prose(lines, render_detail):
    """Require a dictionary correction and optical agreement on the source crop."""
    detail = reduced = None
    restored = 0
    with russian_dictionary() as known:
        if known is None:
            return 0
        for line in lines:
            words = line.get("source_words", [])
            if sum(bool(_WORD.fullmatch(word["text"])) for word in words) < 3:
                continue
            for word in words:
                match = _WORD.fullmatch(word["text"])
                if not match or known(value := match[1].casefold()):
                    continue
                choices = {value[:i] + alternative + value[i + 1:] for i, letter in enumerate(value)
                           for alternative in _CONFUSABLE.get(letter, "")}
                lexical = [choice for choice in choices if known(choice)]
                if len(lexical) != 1:
                    continue
                expected, = lexical
                if detail is None:
                    detail = render_detail()
                    reduced = cv2.resize(detail, None, fx=.88, fy=.88, interpolation=cv2.INTER_AREA)
                votes = set()
                for image in (detail, reduced):
                    for padding in (1, 2, 3):
                        if any(score >= 38 and text.strip(".,;:!?‘’`").casefold() == expected
                               for text, score in _read_word(image, word["bbox"], padding)):
                            votes.add((image.shape, padding))
                if len(votes) >= 2:
                    word["text"] = (expected.capitalize() if match[1][0].isupper() else expected) + match[2]
                    line["text"] = " ".join(item["text"] for item in words)
                    restored += 1
    return restored
