from pathlib import Path

import pytest

from src.adapters.djvu_adapter import hidden_blocks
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
