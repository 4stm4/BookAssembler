import cv2
import numpy as np
import pytest

from src.adapters.djvu_ink import _filled_denominators, _Fraction
from src.adapters.djvu_letters import historical_endings


def test_dense_denominator_needs_a_second_printing_with_the_same_numerator():
    four = np.zeros((24, 16), np.uint8)
    hull = np.array([[6, 0], [12, 0], [15, 17], [13, 23], [5, 23], [0, 17]])
    cv2.polylines(four, [hull], True, 1, 1)
    blur = np.zeros_like(four)
    cv2.fillConvexPoly(blur, hull, 1)
    other = np.ones_like(four)
    samples = {"4": [four.astype(np.float32)], "8": [other.astype(np.float32)]}
    first, second, unrelated = (0, 0, 16, 24), (20, 0, 36, 24), (40, 0, 56, 24)
    filled = _Fraction("2", "3", ",", "", blur, blur)
    different = _Fraction("", "1", "?", "", blur, blur)
    assert _filled_denominators({first: filled, unrelated: different}, samples) == {}
    assert _filled_denominators({first: filled, second: filled, unrelated: different}, samples) == {
        first: "4", second: "4",
    }


def _printed_ending(length, *, dot):
    mask = np.zeros((38, 83), np.uint8)
    for x in range(74 - (length - 1) * 14, 75, 14):
        mask[15:34, x:x + 8] = 1
    if dot:
        mask[8:12, 63:67] = 1
    return mask


@pytest.mark.parametrize(("seen", "reference", "sibling", "result", "length"), [
    ("плетете,", "ученіе", "плетеніи", "плетеніе,", 4),
    ("средствіѳ", "теченіе", "средствія", "средствіе", 2),
    ("СРЕДСТВІѲ", "ТЕЧЕНІЕ", "СРЕДСТВІЯ", "СРЕДСТВІЕ", 2),
])
def test_historical_ending_needs_a_word_stem_and_a_visible_dot(seen, reference, sibling, result, length):
    boxes = [(index * 100, 0, index * 100 + 83, 38) for index in range(4)]
    samples = [_printed_ending(length, dot=True) for _ in boxes]
    samples[3] = _printed_ending(length, dot=False)
    entries = list(zip((seen, reference, sibling, seen), boxes, strict=True))

    def crop(box):
        return samples[box[0] // 100]

    assert historical_endings(entries, crop) == {boxes[0]: result}
    assert historical_endings([entries[0], entries[1], entries[3]], crop) == {}


def test_historical_hard_sign_needs_two_agreeing_same_word_examples():
    boxes = [(index * 100, 0, index * 100 + 83, 38) for index in range(4)]
    samples = [_printed_ending(2, dot=False) for _ in boxes]
    samples[3][15:34, 74:82] = 0
    samples[3][24:34, 67:82] = 1
    entries = list(zip(("НЕСЕТЬ", "НЕСЕТЪ", "НЕСЕТЪ,", "НЕСЕТЬ"), boxes, strict=True))

    def crop(box):
        return samples[box[0] // 100]

    assert historical_endings(entries, crop) == {boxes[0]: "НЕСЕТЪ"}
    assert historical_endings(entries[:2], crop) == {}


def test_joined_verb_ending_uses_printed_hard_sign_and_the_preceding_letter():
    samples = [
        ("глядать", "GLYDRTB"),
        ("трататъ", "TRATATB"),
        ("суть", "SUTU"),
        ("земля", "ZEMLR"),
        ("вода", "VODA"),
        ("гадать", "GADATU"),
        ("побѳда", "POBEDA"),
        ("берег", "BEREG"),
        ("небо", "NEBO"),
        ("ѳома", "OOMA"),
    ]
    page = []
    words = []
    for i, (label, render) in enumerate(samples):
        ink = np.zeros((32, 22 * len(render) + 8), np.uint8)
        for position, char in enumerate(render):
            left = 2 + 22 * position
            if label == "глядать" and position >= len(render) - 2:
                left -= 6
            cv2.putText(ink, char, (left, 26), cv2.FONT_HERSHEY_SIMPLEX, .85, 1, 2)
        page.append(ink)
        words.append((label, (1000 * i, 0, 1000 * i + ink.shape[1], ink.shape[0])))

    def crop(box):
        return page[box[0] // 1000]

    assert historical_endings(words, crop) == {words[0][1]: "глядятъ", words[6][1]: "победа"}
