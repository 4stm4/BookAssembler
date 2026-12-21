import cv2
import numpy as np

from src.corpus.math_ocr import Glyph, Line, _centered_stack, has_math_layout, hocr_lines, math_repairs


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
                                       Glyph("5", (35, 18, 44, 31), 3, 97)]),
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
