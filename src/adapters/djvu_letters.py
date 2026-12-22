"""Verify a few historical Cyrillic OCR confusions against the same scan."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

Box = tuple[int, int, int, int]
_WORD = re.compile(r"([а-яёѣіѳѵ]+)([.,:;!?»)]*)", re.IGNORECASE)
_DOTTED_ENDINGS = {"ете": "еніе", "іѳ": "іе"}


@dataclass(frozen=True)
class _Ending:
    mask: np.ndarray
    height: int
    above: int


class _PrintedWord:
    def __init__(self, ink: np.ndarray):
        self.ink = ink
        if not ink.size:
            self.components = []
        else:
            _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
            self.components = sorted(
                (int(x), int(y), int(x + w), int(y + h))
                for x, y, w, h, area in stats[1:] if area >= 4
            )
        self.letters = [box for box in self.components if box[3] - box[1] >= .42 * ink.shape[0]]

    def dotted_before_last(self) -> bool:
        if not self.letters:
            return False
        left, top, _, bottom = self.letters[-1]
        height = bottom - top
        return any(
            left - .8 * height <= (x0 + x1) / 2 <= left - .08 * height
            and top - .65 * height <= y0 < y1 <= top + .12 * height
            and .10 * height <= x1 - x0 <= .50 * height and .10 * height <= y1 - y0 <= .42 * height
            for x0, y0, x1, y1 in self.components
        )

    def ending(self, length: int, *, connected: bool = False) -> _Ending | None:
        if len(self.letters) < length:
            return None
        tail = self.letters[-length:]
        _, top, right, bottom = tail[-1]
        height = bottom - top
        if not connected and any(box[2] - box[0] > 1.4 * height for box in tail):
            return None
        left = max(0, right - round(1.15 * height)) if connected else tail[0][0]
        upper = max(0, top - round(.48 * height))
        return _Ending(self.ink[upper:bottom, left:right], height, top - upper)

    def similarity(self, example: _Ending) -> float:
        if not self.letters:
            return 0.0
        _, top, right, bottom = self.letters[-1]
        scale = (bottom - top) / example.height
        if not .72 <= scale <= 1.38:
            return 0.0
        pad = round((bottom - top) * .65) + 2
        ink = np.pad(self.ink, pad).astype(np.float32)
        height = round(example.mask.shape[0] * scale)
        upper = top - round(example.above * scale) + pad
        best = 0.0
        # Search a few pixels around the last glyph's edge. The OCR box
        # can be slightly skewed, and glyph widths vary at scan resolution.
        for stretch in (.88, .95, 1, 1.05, 1.12):
            width = round(example.mask.shape[1] * scale * stretch)
            left = right + pad - width
            margin = 2
            if left < margin or upper < margin:
                continue
            patch = ink[upper - margin:upper + height + margin, left - margin:left + width + margin]
            if patch.shape[0] < height or patch.shape[1] < width:
                continue
            mask = cv2.resize(example.mask, (width, height), interpolation=cv2.INTER_NEAREST).astype(np.float32)
            shared = cv2.matchTemplate(patch, mask, cv2.TM_CCORR)
            count = cv2.matchTemplate(patch, np.ones_like(mask), cv2.TM_CCORR)
            best = max(best, float((shared / np.maximum(1, count + mask.sum() - shared)).max()))
        return best


def historical_endings(words: list[tuple[str, Box]], crop: Callable[[Box], np.ndarray]) -> dict[Box, str]:
    """Read ambiguous endings with a lexical and independently printed match."""
    inventory = defaultdict(list)
    for text, box in words:
        if match := _WORD.fullmatch(text):
            spelling, punctuation = match.groups()
            inventory[spelling.casefold()].append((spelling, punctuation, box))

    def printed(box):
        x0, y0, x1, y1 = box
        pad = round((y1 - y0) * .10)
        return _PrintedWord(crop((x0, y0 - pad, x1, y1 + pad)))

    repaired = {}
    for spelling, occurrences in inventory.items():
        if len(spelling) < 5:
            continue
        if spelling.endswith("ть"):
            replacement = spelling[:-1] + "ъ"
            peers = inventory.get(replacement, [])
            if len({box for _, _, box in peers}) >= 2:
                examples = [ending for _, _, box in peers if (ending := printed(box).ending(1, connected=True))]
                for original, punctuation, box in occurrences:
                    target = printed(box)
                    if sum(target.similarity(ending) >= .74 for ending in examples) >= 2:
                        sign = "Ъ" if original[-1].isupper() else "ъ"
                        repaired[box] = original[:-1] + sign + punctuation
            continue
        suspect = next((tail for tail in _DOTTED_ENDINGS if spelling.endswith(tail)), None)
        if not suspect:
            continue
        ending = _DOTTED_ENDINGS[suspect]
        stem = spelling[:-len(suspect)] + ending[:-1]
        if not any(peer != spelling and peer.startswith(stem) and len(peer) > len(stem) for peer in inventory):
            continue
        examples = [sample for peer, entries in inventory.items() if peer.endswith(ending)
                    for _, _, box in entries if (sample := printed(box).ending(len(ending)))]
        for original, punctuation, box in occurrences:
            target = printed(box)
            if target.dotted_before_last() and any(target.similarity(sample) >= .67 for sample in examples):
                tail = ending.upper() if original[-len(suspect):].isupper() else ending
                repaired[box] = original[:-len(suspect)] + tail + punctuation
    return repaired
