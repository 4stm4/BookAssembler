import cv2
import numpy as np

from src.analyzers.access import block_text
from src.corpus.extract import _table_cell
from src.corpus import ruled_scan
from src.corpus.ruled_scan import recover_captioned_tables
from src.krm.models import (ContainerUnit, KnowledgeDocument, NormalizedRect, StyledTextSpan,
                            TableBlock, TextLineInline, UnknownBlock, VisualLayout)


WIDTH, HEIGHT = 500, 700


def _block(tokens, top):
    words = [{"text": text, "bbox": [x / WIDTH, top / HEIGHT, (x + 40) / WIDTH, (top + 12) / HEIGHT]}
             for x, text in tokens]
    box = NormalizedRect(words[0]["bbox"][0], top / HEIGHT, words[-1]["bbox"][2], (top + 12) / HEIGHT)
    layout = VisualLayout(box, page_or_screen_index=0)
    return UnknownBlock(visual_layout=layout, inlines=[TextLineInline(visual_layout=layout,
        spans=[StyledTextSpan(text=" ".join(word["text"] for word in words))], metadata={"source_words": words})])


def test_captioned_scan_preserves_merged_header_and_prose():
    gray = np.full((HEIGHT, WIDTH), 255, np.uint8)
    for y in (172, 225, 275, 326, 378):
        cv2.line(gray, (30, y), (470, y), 0, 2)
    for x in (173, 322):
        cv2.line(gray, (x, 225), (x, 378), 0, 2)
    title = _block([(365, "Таблица 1")], 153)
    header = _block([(150, "Группа"), (235, "готовых"), (313, "изделий")], 191)
    body = [_block([(75, str(i)), (230, str(i+10)), (380, str(i+20))], 242+51*(i-1)) for i in range(1, 4)]
    note = _block([(40, "Примечания:")], 389)
    detail = _block([(40, "1. Указанные значения действительны.")], 404)
    after = _block([(40, "2.3. Следующий абзац")], 421)
    root = ContainerUnit(children=[title, header, *body, note, detail, after])
    doc = KnowledgeDocument(root_containers=[root])

    recover_captioned_tables(doc, gray, (WIDTH, HEIGHT))

    tables = [block for block in root.children if isinstance(block, TableBlock)]
    assert len(tables) == 1
    table = tables[0]
    assert table.row_count == 4 and table.column_count == 3
    assert len(table.grid[0]) == 1 and table.grid[0][0].col_span == 3
    assert [_table_cell(c)["text"] for c in table.grid[1]] == ["1", "11", "21"]
    assert [_table_cell(c)["grid_col"] for c in table.grid[1]] == [0, 1, 2]
    assert all(b.is_tombstoned for b in (header, *body))
    assert not title.is_tombstoned and not after.is_tombstoned
    assert note.metadata["scan_table_note"] and detail.metadata["scan_table_note"]
    assert not after.metadata.get("scan_table_note") and block_text(after) == "2.3. Следующий абзац"


def test_caption_and_underlining_without_vertical_rules_do_not_make_a_table():
    gray = np.full((HEIGHT, WIDTH), 255, np.uint8)
    for y in (172, 225, 275, 326):
        cv2.line(gray, (30, y), (470, y), 0, 2)
    caption = _block([(365, "Таблица 2")], 153)
    paragraph = _block([(40, "Строка без ячеек")], 195)
    root = ContainerUnit(children=[caption, paragraph])
    recover_captioned_tables(KnowledgeDocument(root_containers=[root]), gray, (WIDTH, HEIGHT))
    assert root.children == [caption, paragraph]
    assert not paragraph.is_tombstoned


def test_body_projection_finds_rule_but_ignores_aligned_digits():
    ink = np.zeros((250, 400), np.uint8)
    cv2.line(ink, (121, 104), (121, 237), 1, 2)
    for y in range(145, 237, 14):
        cv2.line(ink, (229, y), (229, y + 6), 1, 2)
    rules = ruled_scan._body_rails(ink, 20, 380, 239)
    assert len(rules) == 1 and abs(next(iter(rules)) - 121) <= 2


def test_isolated_formula_requires_confident_reread(monkeypatch):
    box = ruled_scan.BoxCell(0, 0, 1, 1, (0, 0, 70, 24), None, (True, True, True, True))
    gray = np.zeros((30, 80), np.uint8)
    monkeypatch.setattr(ruled_scan, "_read_crop", lambda *args, **kwargs: ("a=h", 74))
    assert ruled_scan._read_cell("ash", box, gray) == ("ash", None)
    monkeypatch.setattr(ruled_scan, "_read_crop", lambda *args, **kwargs: ("a=h", 89))
    assert ruled_scan._read_cell("ash", box, gray) == ("a=h", "isolated_equation")
