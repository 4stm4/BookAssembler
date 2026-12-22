import numpy as np

from src.corpus.printed_math import _dash, _decimal, _printed_period, _unit_power, restore_printed_math


def test_tiny_dash_and_decimal_are_supported_by_their_ink_positions():
    word = [(5, 8, 13, 24), (16, 8, 25, 24)]
    assert _dash(word + [(27, 14, 32, 18)])
    assert not _dash(word + [(27, 21, 32, 25)])
    assert _printed_period(word + [(27, 21, 31, 25)])
    assert not _printed_period(word + [(27, 24, 30, 31)])

    digits = [(3, 5, 12, 25), (20, 5, 28, 25), (31, 5, 40, 25)]
    assert _decimal(sorted(digits + [(14, 20, 17, 28)]), 3)
    assert not _decimal(digits, 3)
    assert not _decimal(sorted(digits + [(14, 9, 18, 15)]), 3)


def test_recovery_requires_a_following_physical_line_and_keeps_word_boxes(monkeypatch):
    from src.corpus import printed_math

    line = {"text": "Запишите зна.", "bbox": [90, 200, 610, 220], "source_words": [
        {"text": "Запишите", "bbox": [90, 200, 380, 220]},
        {"text": "зна.", "bbox": [500, 200, 610, 220]},
    ]}
    adjacent = {"text": "чение каждого.", "bbox": [101, 223, 385, 243], "source_words": [
        {"text": "чение", "bbox": [101, 223, 164, 243]},
        {"text": "каждого.", "bbox": [175, 223, 385, 243]},
    ]}
    box = line["source_words"][-1]["bbox"]
    letters = [(4, 8, 12, 24), (15, 8, 24, 24), (27, 8, 35, 24)]
    monkeypatch.setattr(printed_math, "_ink_at", lambda _, __: (None, letters + [(37, 15, 42, 18)]))
    gray = np.full((200, 400), 255, np.uint8)
    assert restore_printed_math(gray, [line]) == 0
    assert restore_printed_math(gray, [line, adjacent]) == 1
    assert line["text"] == "Запишите зна-"
    assert line["source_words"][-1] == {"text": "зна-", "bbox": box}


def test_unit_exponent_is_read_separately_from_the_period():
    ink = np.ones((40, 60), np.uint8)
    boxes = [(8, 15, 16, 29), (18, 15, 27, 29), (29, 7, 36, 20), (38, 26, 41, 29)]

    def recognize(glyph):
        assert glyph.shape == (13, 7)
        return "2"

    assert _unit_power(ink, boxes, {}, recognize) == ("²", ".")
    assert _unit_power(ink, boxes[:2] + boxes[3:], {}, recognize) is None
