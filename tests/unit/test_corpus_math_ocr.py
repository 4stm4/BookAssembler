import cv2
import numpy as np

from src.corpus import local_ocr
from src.corpus.math_ocr import (Glyph, Line, _centered_stack, _numeric_marks, _printed_wrap, display_equal_sign,
                                 has_math_layout, hocr_lines, matching_fraction_digits, math_repairs, merge_math_lines,
                                 positioned_math_words,
                                 reread_display_groups, reread_display_symbols, reread_equations)


def test_display_group_retries_local_rows_with_source_geometry():
    source = [
        {"text": "Результаты предыдущего опыта", "bbox": [540, 570, 790, 600]},
        {"text": "A = 5/g", "bbox": [650, 609, 840, 644]},
        {"text": "B = g/g", "bbox": [652, 625, 849, 658]},
        {"text": "C b/h", "bbox": [646, 650, 848, 686]},
        {"text": "Площадь всего многоугольника", "bbox": [556, 695, 865, 727]},
    ]
    image = np.full((1000, 1000), 255, np.uint8)
    rows = [Line(value, (4, top, 175, top + 14), [], [(value, (4, top, 175, top + 14))])
            for value, top in (("A = 5/9", 7), ("B = 8/9", 25), ("C = 6/9", 43))]
    result = reread_display_groups(lambda: image, source, 500, lambda crop: rows)
    assert [line["text"] for line in result[1:4]] == ["A = 5/9", "B = 8/9", "C = 6/9"]
    assert result[0] is source[0] and result[-1] is source[-1]
    assert 630 < result[1]["source_words"][0]["bbox"][0] < 660
    assert reread_display_groups(lambda: image, source, 500, lambda crop: rows[:2]) == source


def test_local_equals_requires_two_isolated_overlapping_bars():
    gray = np.full((60, 300), 255, np.uint8)
    cv2.line(gray, (124, 23), (140, 23), 0, 2)
    assert display_equal_sign(gray) is None
    cv2.line(gray, (124, 31), (140, 31), 0, 2)
    box = display_equal_sign(gray)
    assert box is not None and box[0] <= 124 and box[1] <= 23 and box[2] > 140 and box[3] > 31


def test_tiny_digit_group_recognizes_each_physically_separated_digit(monkeypatch):
    gray = np.full((23, 36), 255, np.uint8)
    gray[4:21, 3:10] = 0
    gray[3:20, 20:30] = 0
    replies = iter([("95", 72), ("2", 87), ("5", 89)])
    monkeypatch.setattr(local_ocr, "read_crop", lambda *args, **kwargs: next(replies))
    assert local_ocr.read_digit_group(gray) == "25"
    gray[13, 9:21] = 0
    replies = iter([("95", 72), ("2", 87), ("5", 89)])
    assert local_ocr.read_digit_group(gray) == "25"


def test_fraction_reader_keeps_the_margin_before_segmenting(monkeypatch):
    roi = np.full((24, 36), 255, np.uint8)
    answers = iter([("25", 85), ("25", 81)])

    def read(gray, **kwargs):
        assert gray is roi
        return next(answers)

    monkeypatch.setattr(local_ocr, "read_crop", read)
    assert local_ocr.read_fraction_digits(roi) == "25"


def test_neighboring_fraction_reads_require_matching_raster_shapes():
    reference = np.full((35, 60), 255, np.uint8)
    different = reference.copy()
    cv2.putText(reference, "25", (8, 27), cv2.FONT_HERSHEY_SIMPLEX, .85, 0, 2)
    cv2.putText(different, "95", (8, 27), cv2.FONT_HERSHEY_SIMPLEX, .85, 0, 2)
    assert matching_fraction_digits(reference, np.pad(reference, 4, constant_values=255))
    assert not matching_fraction_digits(reference, different)


def test_display_indices_require_a_lowered_glyph_after_a_point_name():
    gray = np.full((70, 100), 240, np.uint8)
    box = (9, 11, 44, 39)
    chars = [Glyph("A", (9, 11, 22, 33), 0, 91), Glyph(",", (22, 26, 27, 38), 1, 65),
             Glyph("C", (29, 11, 41, 32), 2, 89), Glyph(",", (42, 29, 44, 34), 3, 78)]
    line = Line("A,C,", box, chars, [("A,C,", box)])
    corrected = reread_display_symbols(gray, line, lambda tile: "1")
    assert corrected.text == "A₁C,"
    assert corrected.words == [("A₁C,", box)]


def test_display_distinguishes_an_outline_triangle_from_the_letter_a():
    gray = np.full((45, 80), 255, np.uint8)
    points = np.array([[14, 9], [4, 30], [24, 30]])
    cv2.polylines(gray, [points], True, 0, 2)
    cv2.polylines(gray, [points + [37, 0]], False, 0, 2)
    cv2.line(gray, (46, 21), (57, 21), 0, 2)
    triangle, letter = (3, 8, 26, 33), (40, 8, 63, 33)
    glyphs = [Glyph("A", triangle, 0, 75), Glyph("A", letter, 2, 90)]
    line = Line("A A", (3, 8, 63, 33), glyphs, [("A", triangle), ("A", letter)])
    assert reread_display_symbols(gray, line, lambda tile: "").text == "△ A"


def test_hocr_keeps_word_spacing_and_symbol_offsets():
    markup = b"""<html xmlns="http://www.w3.org/1999/xhtml"><body>
    <span class="ocr_line">
      <span class="ocrx_word" title="bbox 10 10 30 30">
        <span class="ocrx_cinfo" title="x_bboxes 10 18 22 30; x_conf 99.5">a</span>
        <span class="ocrx_cinfo" title="x_bboxes 22 10 30 20; x_conf 84">*</span>
      </span>
      <span class="ocrx_word" title="bbox 35 18 44 31">
        <span class="ocrx_cinfo" title="x_bboxes 35 18 44 31; x_conf 97">5</span>
      </span>
    </span>
    </body></html>"""
    assert hocr_lines(markup) == [
        Line("a* 5", (10, 10, 44, 31), [Glyph("a", (10, 18, 22, 30), 0, 99.5),
                                       Glyph("*", (22, 10, 30, 20), 1, 84),
                                       Glyph("5", (35, 18, 44, 31), 3, 97)],
             [("a*", (10, 10, 30, 30)), ("5", (35, 18, 44, 31))]),
    ]


def test_scan_geometry_recovers_a_stacked_fraction_and_raised_digit():
    gray = np.full((150, 800), 255, np.uint8)

    def glyph(value, left, baseline, scale, at=0, recognized=None):
        patch = np.full((46, 36), 255, np.uint8)
        cv2.putText(patch, value, (3, 33), cv2.FONT_HERSHEY_SIMPLEX, scale, 0, 1 if scale < .8 else 2)
        ys, xs = np.where(patch < 128)
        cropped = patch[min(ys):max(ys) + 1, min(xs):max(xs) + 1]
        top = baseline + min(ys) - 33
        h, w = cropped.shape
        gray[top:top + h, left:left + w] = cropped
        return Glyph(recognized or value, (left, top, left + w, top + h), at, 99)

    sample = "01234567890123456789"
    templates = [glyph(value, 25 + i * 31, 40, .95, i) for i, value in enumerate(sample)]
    body = [glyph(value, 25 + i * 38, 112, .95, i) for i, value in enumerate("a*+3+4=5") if value != "*"]
    body.insert(1, glyph("2", body[0].box[2] + 2, 101, .56, 1, "*"))
    # The main line OCR misses the entire stacked fraction after the 5.
    glyph("1", 326, 101, .57)
    glyph("4", 324, 121, .57)
    cv2.line(gray, (321, 105), (338, 105), 0, 1)
    line = Line("a*+3+4=5", (25, 86, 340, 125), body)
    result = math_repairs(gray, [Line(sample, (25, 15, 650, 45), templates), line])
    assert result[line.box] == ("a²+3+4=5 1/4", 1, 1)
    assert not has_math_layout([{"text": "123 − 4 + 5"}] * 4)


def test_marks_on_an_ordinary_baseline_are_not_a_stacked_fraction():
    bar = (20, 100, 38, 102)
    assert _centered_stack([(22, 84, 35, 98)], [(23, 104, 35, 121)], bar, 112, 20)
    assert not _centered_stack([(22, 84, 35, 98)], [(23, 103, 35, 112)], bar, 112, 20)
    assert not _centered_stack([(15, 84, 29, 98)], [(23, 104, 35, 121)], bar, 112, 20)


def test_detail_replaces_only_matching_lines_with_new_math_evidence():
    baseline = [
        {"bbox": [10, 100, 460, 130], "text": "12. a) x = 5; b) y = ?; c) z = 2."},
        {"bbox": [10, 140, 460, 160], "text": "The answers are on the last page."},
    ]
    detail = [
        {"bbox": [12, 99, 462, 131], "text": "12. a) x = 5; b) y = 1/2; c) z = 2.", "math_repairs": (1, 0)},
        {"bbox": [11, 141, 462, 161], "text": "The answer is on the last page.", "math_repairs": (0, 0)},
    ]
    merged = merge_math_lines(baseline, detail)
    assert merged[0]["text"] == detail[0]["text"] and merged[0]["bbox"] == baseline[0]["bbox"]
    assert merged[1] is baseline[1]


def test_a_repaired_fraction_keeps_its_printed_extent():
    raw = [("а)", (1, 3, 12, 20)), ("34", (20, 0, 42, 25)), ("доли", (48, 3, 98, 20))]
    assert positioned_math_words(raw, "а) 3 1/4 доли") == [
        raw[0], ("3 1/4", raw[1][1]), raw[2],
    ]
    assert positioned_math_words(raw, "а) 34 целых доли") == []


def test_literal_expressions_activate_math_ocr_when_digits_are_missing():
    assert has_math_layout([{"text": "x? + x − y’"}] * 5)
    assert not has_math_layout([{"text": "Через лес — к реке — по дороге."}] * 8)


def test_equation_reread_restores_positioned_content_without_choosing_prose():
    formula = Line("а) (x!+y−(z1", (10, 40, 130, 60), [],
                   [("а)", (10, 45, 20, 60)), ("(x!+y−(z1", (24, 40, 130, 60))])
    instruction = Line("Найдите (x+y−z), если x=10.", (10, 80, 155, 100), [])
    candidate = Line("(x+y)−z=0", (16, 19, 116, 37),
                     [Glyph("x", (21, 22, 34, 36), 1, 98)], [("(x+y)−z=0", (16, 19, 116, 37))])
    scan = np.full((120, 190), 255, np.uint8)

    def read(clip):
        assert clip.ndim == 2
        return candidate

    repaired, kept = reread_equations(scan, [formula, instruction], read)
    assert repaired.text == "а) (x+y)−z=0"
    assert repaired.words[0] == formula.words[0]
    assert repaired.words[-1][1][0] == 25
    assert repaired.glyphs[0].at == 4
    assert kept is instruction

    shorter = Line(candidate.text, (16, 19, 55, 37), [], candidate.words)
    assert reread_equations(scan, [formula], lambda _: shorter) == [formula]


def test_trailing_printed_hyphen_requires_ink_above_the_period_level():
    text = "Длинное сло."
    read = Line(text, (49, 20, 183, 46), [Glyph(".", (177, 34, 182, 41), len(text) - 1, 70)])
    assert _printed_wrap(read, [(176, 33, 182, 35)], 45, 20) == (len(text) - 1, len(text), "-")
    assert _printed_wrap(read, [(177, 42, 182, 45)], 45, 20) is None


def test_numeric_choice_distinguishes_centered_dot_from_minus_by_ink_width():
    row = Line("а) 23-41; б) 6.", (10, 20, 160, 45), [
        Glyph("2", (31, 23, 40, 43), 3, 99), Glyph("3", (42, 23, 52, 43), 4, 99),
        Glyph("4", (61, 23, 71, 43), 6, 99), Glyph("1", (73, 23, 78, 43), 7, 99),
    ])
    assert list(_numeric_marks(row, [(55, 33, 58, 35)], 43, 20)) == [(5, 6, "·")]
    assert list(_numeric_marks(row, [(52, 33, 60, 35)], 43, 20)) == []
