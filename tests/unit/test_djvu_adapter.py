from pathlib import Path

import cv2
import numpy as np
import pytest

from src.adapters.djvu_adapter import hidden_blocks
from src.adapters.djvu_ink import DjvuInk
from src.analyzers.access import block_text


def test_flat_words_make_lines_in_physical_page_coordinates(monkeypatch):
    layer = r'''
width=1000 height=1200
(page 100 200 900 1000
 (word 100 960 200 990 "First")
 (char 200 960 230 989 " ")
 (word 230 961 358 990 "printed")
 (char 358 961 370 991 " ")
 (word 370 960 462 990 "line.")
 (word 103 913 222 942 "\nSecond")
 (char 223 915 240 938 " ")
 (word 241 911 345 940 "line.\n"))
'''
    monkeypatch.setattr("src.adapters.djvu_adapter.djvu_command", lambda *_: layer.strip())
    first, second = hidden_blocks(Path("scan.djvu"), 4, "urn:test", "root")
    assert [block_text(b) for b in (first, second)] == ["First printed line.", "Second line."]
    box = first.visual_layout.bounding_box
    assert (box.x0, box.y0, box.x1, box.y1) == pytest.approx((.1, .175, .462, .2))
    words = second.inlines[0].metadata["source_words"]
    assert [word["bbox"][0] for word in words] == [.103, .241]
    assert second.visual_layout.page_or_screen_index == 4


def test_space_positions_fix_a_word_box_crossing_a_line_wrap(monkeypatch):
    layer = '''
width=1000 height=1200
(page 100 400 950 950
 (word 665 920 788 945 "go")
 (char 789 920 808 944 " ")
 (word 809 920 900 945 "back")
 (char 901 920 927 944 " ")
 (word 100 877 938 944 "to")
 (char 206 877 228 906 " ")
 (word 229 879 350 904 "school")
 (char 350 879 370 902 " ")
 (word 370 879 405 905 "today"))
'''
    monkeypatch.setattr("src.adapters.djvu_adapter.djvu_command", lambda *_: layer.strip())
    blocks = hidden_blocks(Path("scan.djvu"), 0, "urn:test", "root")
    assert [block_text(block) for block in blocks] == ["go back", "to school today"]
    box = blocks[1].inlines[0].metadata["source_words"][0]["bbox"]
    assert (box[0], box[2]) == (.1, .206)


def test_explicit_line_zones_keep_their_text_and_boxes(monkeypatch):
    layer = '''
width=500 height=800
(page 50 100 490 500
 (line 70 440 440 480 "One line.")
 (line 72 392 435 431 (word 72 392 150 431 "Another") (word 170 392 435 429 "line.")))
'''
    monkeypatch.setattr("src.adapters.djvu_adapter.djvu_command", lambda *_: layer.strip())
    blocks = hidden_blocks(Path("scan.djvu"), 0, "urn:test", "root")
    assert [block_text(block) for block in blocks] == ["One line.", "Another line."]
    assert blocks[1].visual_layout.bounding_box.x0 == .144


def test_flat_layer_preserves_a_column_tab_and_removes_a_subglyph_gap(monkeypatch):
    layer = r'''
width=500 height=300
(page 10 80 450 145
 (word 20 125 58 145 "First")
 (char 59 125 83 145 " ")
 (word 84 125 114 145 "long")
 (char 114 125 116 145 " ")
 (word 116 125 143 145 "word")
 (char 144 125 214 145 "\t")
 (word 215 125 270 145 "Second"))
'''
    monkeypatch.setattr("src.adapters.djvu_adapter.djvu_command", lambda *_: layer.strip())
    line, = hidden_blocks(Path("scan.djvu"), 0, "urn:test", "root")
    assert block_text(line) == "First longword\tSecond"
    words = line.inlines[0].metadata["source_words"]
    assert [w["text"] for w in words] == ["First", "longword", "Second"]
    assert words[-1]["separator"] == "\t"
    assert (words[1]["bbox"][0], words[1]["bbox"][2]) == pytest.approx((84 / 500, 143 / 500))


@pytest.mark.parametrize("has_dash", [True, False])
def test_physical_hyphen_divides_a_wrapped_hidden_word(monkeypatch, has_dash):
    layer = '''
width=900 height=600
(page 100 387 820 451
 (word 650 430 775 450 "are")
 (char 776 431 786 451 " ")
 (word 101 388 812 451 "returning")
 (char 180 388 191 408 " ")
 (word 195 388 240 407 "today"))
'''
    monkeypatch.setattr("src.adapters.djvu_adapter.djvu_command", lambda *_: layer.strip())
    scan = np.full((600, 900), 255, np.uint8)
    for x in (787, 799):
        cv2.rectangle(scan, (x, 151), (x + 7, 166), 0, -1)
    if has_dash:
        cv2.line(scan, (809, 159), (818, 159), 0, 2)
    for index in range(7):
        x = 102 + 11 * index
        cv2.rectangle(scan, (x, 194), (x + 7, 209), 0, -1)
    first, second = hidden_blocks(Path("scan.djvu"), 0, "urn:test", "root", scan)
    assert block_text(first) == ("are re-" if has_dash else "are")
    assert block_text(second) == ("turning today" if has_dash else "returning today")
    if has_dash:
        assert first.inlines[0].metadata["source_words"][-1]["bbox"][0] == pytest.approx(786 / 900)
        assert second.inlines[0].metadata["source_words"][0]["bbox"][0] == pytest.approx(101 / 900)


def test_djvu_repairs_crosses_only_with_printed_vertical_and_horizontal_arms():
    scan = np.full((65, 130), 255, np.uint8)
    for x in (20, 85):
        cv2.line(scan, (x - 9, 30), (x + 9, 30), 0, 2)
    cv2.line(scan, (20, 21), (20, 39), 0, 2)
    read = DjvuInk(scan, 130, 65)
    cross, minus = (9, 23, 31, 46), (74, 23, 96, 46)
    assert read.math_text([("-[—", cross), ("-[—", minus)]) == {cross: "+"}


def test_djvu_mixed_fraction_uses_raised_and_lowered_digit_geometry():
    scan = np.full((80, 245), 255, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for x in (12, 92):
        cv2.putText(scan, "4", (x, 47), font, 1.05, 0, 2)
        cv2.putText(scan, "1", (x + 25, 31), font, .62, 0, 2)
        cv2.line(scan, (x + 47, 16), (x + 35, 54), 0, 2)
        cv2.putText(scan, "2", (x + 47, 54), font, .62, 0, 2)
    cv2.putText(scan, "41/2", (171, 45), font, .75, 0, 2)
    first, second, plain = (10, 24, 75, 66), (90, 24, 155, 66), (169, 29, 236, 59)
    read = DjvuInk(scan, 245, 80)
    assert read.math_text([("41/2", first), ("4*/2", second), ("41/2", plain)]) == {
        first: "4 1/2", second: "4 1/2",
    }
