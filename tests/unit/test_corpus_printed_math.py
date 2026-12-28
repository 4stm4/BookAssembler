import numpy as np

from src.corpus.printed_math import _dash, _decimal, _pi_shape, _printed_period, _unit_power, restore_printed_math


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


def test_scan_symbols_require_printed_comma_and_pi_crossbar(monkeypatch):
    from src.corpus import printed_math

    pi = np.zeros((16, 15), np.uint8)
    pi[2:5, 1:14] = 1
    pi[4:, 2:5] = pi[4:, 10:13] = 1
    latin = pi.copy()
    latin[2:5, :5] = 0
    latin[2:5, 11:] = 0
    assert _pi_shape(pi)
    assert not _pi_shape(latin)

    decimal_box = [10, 20, 30, 40]
    formula_box = [70, 20, 100, 40]
    decimal = [(4, 3, 16, 21), (19, 16, 24, 23), (27, 4, 38, 20)]
    raster = np.zeros((28, 45), np.uint8)
    raster[4:20, 28:43] = pi
    formula = [(2, 4, 12, 21), (13, 4, 22, 21), (28, 4, 43, 20)]
    monkeypatch.setattr(printed_math, "_ink_at", lambda _, box: (raster, decimal if box == decimal_box else formula))
    lines = [{"text": "0/0,4 s*=0,5n;", "source_words": [
        {"text": "0/0,4", "bbox": decimal_box}, {"text": "s*=0,5n;", "bbox": formula_box},
    ]}]
    assert printed_math.restore_scan_symbols(raster, lines) == 2
    assert lines[0]["text"] == "0,4 s*=0,5π;"
    assert [word["bbox"] for word in lines[0]["source_words"]] == [decimal_box, formula_box]

    decimal.append((17, 5, 19, 20))  # a physical stroke precludes removing a prefix
    raster[4:20, 28:43] = latin
    lines[0]["source_words"][0]["text"] = "0/0,4"
    lines[0]["source_words"][1]["text"] = "s*=0,5n;"
    assert printed_math.restore_scan_symbols(raster, lines) == 0


def test_small_decimal_is_retried_at_higher_resolution(monkeypatch):
    from src.corpus import printed_math

    standard = np.zeros((240, 400), np.uint8)
    detail = np.zeros((480, 800), np.uint8)
    decimal = [(4, 3, 16, 21), (19, 16, 24, 23), (27, 4, 38, 20)]
    monkeypatch.setattr(printed_math, "_ink_at", lambda gray, _: (None, decimal if gray is detail else decimal[:1]))
    calls = []

    def render():
        calls.append(True)
        return detail

    lines = [{"text": "0/0,4", "source_words": [{"text": "0/0,4", "bbox": [20, 20, 48, 39]}]} for _ in range(2)]
    assert printed_math.restore_scan_symbols(standard, lines, render_detail=render) == 2
    assert [line["text"] for line in lines] == ["0,4", "0,4"]
    assert calls == [True]


def test_indexed_assignment_preserves_ocr_and_requires_a_lower_digit_and_matching_star(monkeypatch):
    from src.corpus import printed_math

    gray = np.zeros((90, 200), np.uint8)
    base, star = (10, 24, 23, 44), (28, 11, 37, 20)
    lowered, baseline = (28, 31, 36, 49), (28, 26, 36, 44)
    equals = [(45, 30, 66, 32), (45, 36, 66, 38)]
    rhs = (71, 24, 88, 44)
    glyphs = {
        10: [base, star, *equals, rhs],
        20: [base, star, lowered, *equals, rhs],
        30: [base, star, baseline, *equals, rhs],
        40: [base, star, lowered, (39, 40, 43, 53), *equals, rhs],
        50: [base, star, lowered],
    }
    gray[13:18, 28:37] = 1
    gray[11:20, 31:34] = 1
    monkeypatch.setattr(printed_math, "_ink_at", lambda _, bbox, **kwargs: (gray, glyphs[bbox[0]]))
    lines = [{"text": text, "source_words": [{"text": text, "bbox": [x, 20, x + 30, 40]}]}
             for x, text in ((10, "p*=0,5"), (20, "x4=7"), (30, "z2=8"), (40, "t3=9"))]

    lines.append({"text": "=3+ x} ;", "source_words": [
        {"text": "=3+", "bbox": [45, 20, 49, 40]},
        {"text": "x}", "bbox": [50, 20, 80, 40]},
        {"text": ";", "bbox": [81, 20, 86, 40]},
    ]})

    assert printed_math.restore_scan_indices(gray, lines[1:]) == 0
    assert printed_math.restore_scan_indices(gray, lines) == 2
    assert [line["text"] for line in lines] == ["p*=0,5", "x₄*=7", "z2=8", "t3=9", "=3+ x₄* ;"]
    assert lines[1]["source_words"] == [{
        "text": "x₄*=7", "bbox": [20, 20, 50, 40],
        "ocr_index": {"original_text": "x4=7", "subscript": "4", "superscript": "*"},
    }]
