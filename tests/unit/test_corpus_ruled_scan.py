import cv2
import numpy as np

from src.analyzers.access import block_text
from src.corpus.extract import _table_cell
from src.corpus import numeric_grid, ruled_scan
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


def test_isolated_group_labels_split_a_prose_table_and_keep_nested_lines():
    def word(text, x, y):
        return {"text": text, "bbox": [x / 500, (y - 5) / 1000, (x + 20) / 500, (y + 5) / 1000]}, x, y

    header = [word("Группа", 34, 130), word("Материал", 125, 130)]
    rows = [word("II", 35, 228), word("Холодная", 103, 228), word("сталь", 174, 229),
            word("III", 37, 380), word("Горячая", 106, 381), word("сталь", 169, 380),
            word("листовая", 105, 415), word("сталь", 163, 416)]
    rules, markers = ruled_scan._labelled_rules(header + rows, [20, 70, 285, 490], [110, 200, 530], 1000)
    assert rules == {200, 373}
    assert markers == {id(rows[0][0]), id(rows[3][0])}
    assert ruled_scan._positioned_cell_text([rows[i] for i in (7, 5, 4, 6)], 1000) == [
        "Горячая сталь", "листовая сталь",
    ]
    assert ruled_scan._labelled_rules(header + rows[1:], [20, 70, 285, 490], [110, 200, 530], 1000) == (set(), set())


def test_roman_reread_requires_separate_aligned_ink_stems():
    gray = np.full((18, 28), 255, np.uint8)
    gray[4:14, 3:6] = gray[5:15, 11:14] = 0
    assert ruled_scan._roman_strokes(gray) == "II"
    gray[5:14, 19:22] = 0
    assert ruled_scan._roman_strokes(gray) == "III"
    gray[8, 5:20] = 0
    assert ruled_scan._roman_strokes(gray) is None


def test_single_roman_marker_requires_two_serifs_and_rejects_attached_marks():
    gray = np.full((19, 25), 255, np.uint8)
    gray[4:14, 10:12] = 0
    gray[4:6, 9:13] = gray[12:14, 9:13] = 0
    gray[15, 18] = 0
    assert ruled_scan._serif_i(gray)
    gray[4:6, 9] = 255
    assert not ruled_scan._serif_i(gray)

    narrow_i = np.full((19, 15), 255, np.uint8)
    narrow_i[4:15, 6] = 0
    narrow_i[4:6, 5:8] = narrow_i[13:15, 5:8] = 0
    assert ruled_scan._serif_i(narrow_i)

    bracket = np.full((19, 15), 255, np.uint8)
    bracket[4:15, 5] = 0
    bracket[4:6, 5:8] = bracket[13:15, 5:8] = 0
    assert not ruled_scan._serif_i(bracket)

    right_bracket = bracket[:, ::-1]
    assert not ruled_scan._serif_i(right_bracket)


def test_captioned_table_is_recovered_inside_nested_spread_flow():
    gray = np.full((HEIGHT, WIDTH), 255, np.uint8)
    for y in (172, 225, 275, 326, 378):
        cv2.line(gray, (30, y), (470, y), 0, 2)
    for x in (173, 322):
        cv2.line(gray, (x, 225), (x, 378), 0, 2)
    title = _block([(365, "Таблица 1")], 153)
    header = _block([(150, "Группа"), (235, "готовых"), (313, "изделий")], 191)
    body = [_block([(75, str(i)), (230, str(i + 10)), (380, str(i + 20))], 242 + 51 * (i - 1)) for i in range(1, 4)]
    flow = ContainerUnit(metadata={"ocr_spread_flow": True}, children=[title, header, *body])
    recover_captioned_tables(KnowledgeDocument(root_containers=[ContainerUnit(children=[flow])]), gray, (WIDTH, HEIGHT))
    tables = [block for block in flow.children if isinstance(block, TableBlock)]
    assert len(tables) == 1 and tables[0].row_count == 4 and tables[0].column_count == 3


def test_grid_axes_rotates_horizontal_table_edges():
    skewed = np.full((HEIGHT, WIDTH), 255, np.uint8)
    cv2.line(skewed, (40, 100), (460, 113), 0, 2)
    cv2.line(skewed, (40, 100), (34, 300), 0, 2)
    cv2.line(skewed, (180, 104), (174, 304), 0, 2)
    cv2.line(skewed, (320, 108), (314, 308), 0, 2)
    cv2.line(skewed, (460, 113), (454, 313), 0, 2)
    axes = ruled_scan._grid_axes((skewed < 165).astype(np.uint8), NormalizedRect(0.6, 0.1, 0.9, 0.13), 500)
    assert axes is not None
    _, transform, _, xs, _, _, _ = axes
    rot_x0 = float((transform @ [40, 100, 1])[0])
    rot_x1 = float((transform @ [460, 113, 1])[0])
    assert abs(xs[0] - rot_x0) <= 2.0
    assert abs(xs[-1] - rot_x1) <= 2.0


def test_equation_retry_requires_agreement_on_the_isolated_word(monkeypatch):
    gray = np.zeros((100, 200), np.uint8)
    word = {"bbox": [.30, .30, .50, .50], "text": "ash"}
    transform = np.eye(2, 3, dtype=float)
    replies = iter([("a=h", 69), ("a=h", 82)])
    monkeypatch.setattr(ruled_scan, "_read_crop", lambda *a, **kw: next(replies))
    assert ruled_scan._confirm_word_equation(word, gray, transform) == "a=h"
    replies = iter([("a=h", 69), ("a=2h", 82)])
    assert ruled_scan._confirm_word_equation(word, gray, transform) is None


def test_uncaptioned_numeric_grid_keeps_rows_and_isolated_cell_boxes(monkeypatch):
    gray = np.full((HEIGHT, WIDTH), 255, np.uint8)
    for y in (170, 212, 273):
        cv2.line(gray, (25, y), (470, y + 6), 0, 2)
    for x in (25, 100, 160, 222, 284, 346, 408, 470):
        slope = round(6 * (x - 25) / 445)
        cv2.line(gray, (x, 170 + slope), (x, 273 + slope), 0, 2)
    label = _block([(36, "Значения"), (110, "| 3 4 5")], 234)
    after = _block([(32, "Следующий абзац")], 304)
    root = ContainerUnit(children=[label, after])
    answers = iter(["Номер", "4", "5", "", "", "7", "8", "9", "Значение", "-2°", "3°", "-½°", "0°", "4°", "-11°"])
    monkeypatch.setattr(numeric_grid, "read_crop", lambda *a, **kw: (next(answers), 88))

    audit = numeric_grid.recover_numeric_grids(KnowledgeDocument(root_containers=[root]), gray, (WIDTH, HEIGHT))

    table, = [node for node in root.children if isinstance(node, TableBlock)]
    assert audit[0]["inserted"]
    assert (table.row_count, table.column_count) == (2, 7)
    assert [block_text(cell.content[0]) for cell in table.grid[0]] == ["Номер.", "4", "5", "", "7", "8", "9"]
    assert _table_cell(table.grid[0][3])["ocr_unread"] is True
    assert [block_text(cell.content[0]) for cell in table.grid[1]][1:4] == ["−2°", "3°", "−½°"]
    assert table.grid[0][1].visual_layout.bounding_box.y1 <= table.grid[1][1].visual_layout.bounding_box.y0
    assert label.is_tombstoned and not after.is_tombstoned


def test_numeric_grid_traces_the_outer_rule_when_the_header_band_is_truncated():
    rules = np.zeros((800, 500), np.uint8)
    cv2.line(rules, (25, 234), (470, 220), 1, 3)
    cv2.line(rules, (25, 260), (470, 256), 1, 3)
    grid = numeric_grid.NumericGrid([25, 225, 266, 307, 348, 389, 430, 470], [251, 259, 314], rules)

    tops = numeric_grid._short_header_tops(grid)
    assert tops is not None
    header, body = numeric_grid._cell_crops(grid, rules.shape, header_tops=tops)

    for left, y0, right, _ in header[1:]:
        expected = 234 - 14 * ((left + right) / 2 - 25) / 445
        assert abs(y0 - expected) <= 3
    assert all(cell[3] - cell[1] >= 24 for cell in header[1:])
    assert body[-1][1] == header[-1][3]


def test_numeric_headers_select_a_confirmed_alignment_without_filling_unread_cells():
    observed = [{1}, {2, 3}, {3}, {4, 5}, set(), {6}]
    assert numeric_grid._aligned_headers(observed, .6, .7) == ["1", "2", "3", "4", "", "6"]
    ambiguous = [{1, 2}, {2, 3}, {3, 4}, {4, 5}]
    assert numeric_grid._aligned_headers(ambiguous, .6, .7) is None


def test_numeric_cell_reads_the_parenthesis_and_separates_the_raised_marker(monkeypatch):
    tile = np.full((70, 150), 255, np.uint8)
    cv2.putText(tile, "738", (14, 53), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 2)
    cv2.putText(tile, "3)", (91, 39), cv2.FONT_HERSHEY_SIMPLEX, .66, 0, 2)
    answers = iter([("3)", 91), ("738", 89), ("738", 88)])
    monkeypatch.setattr(numeric_grid, "read_crop", lambda *a, **kw: next(answers))
    monkeypatch.setattr(numeric_grid, "_read_fraction_cell_digit", lambda image: "3")

    assert numeric_grid._read_cell_note(tile, "") == "738³)"


def test_joined_note_uses_the_measured_parenthesis_and_two_digit_crops(monkeypatch):
    ink = np.zeros((36, 80), np.uint8)
    boxes = [(3, 3, 16, 28), (22, 2, 35, 28), (39, 3, 52, 28), (54, 0, 76, 34)]
    ink[3:14, 54:61] = 1
    for y in range(34):
        right = round(75 - .037 * (y - 17) ** 2)
        ink[y, right - 2:right + 1] = 1
    answers = iter([("3", 66), ("3", 61)])
    monkeypatch.setattr(numeric_grid, "read_crop", lambda *a, **kw: next(answers))

    assert numeric_grid._touching_note(ink, boxes) == (54, "3")

    ink[:, 61:] = 0
    ink[:34, 73:76] = 1
    assert numeric_grid._touching_note(ink, boxes) is None


def test_temperature_sign_is_recognized_from_the_ink_before_the_digit():
    ink = np.zeros((44, 70), np.uint8)
    ink[24:27, 12:31] = 1
    ink[13:37, 38:45] = 1
    assert numeric_grid._printed_sign(ink, 24) == ("−", 31)
    ink[17:33, 20:23] = 1
    assert numeric_grid._printed_sign(ink, 24) == ("+", 31)
    assert numeric_grid._select_cell_number("42°", "+2°", True) == "+2°"
    assert numeric_grid._select_cell_number("42°", "+2°", False) == "42°"
    assert numeric_grid._select_cell_number("−8°", "8", False) == "−8°"


def test_small_fraction_digit_can_be_read_after_thinning_the_stroke(monkeypatch):
    tile = np.full((23, 16), 255, np.uint8)
    tile[3:20, 4:12] = 20

    def read(thinner, *, mode, **options):
        assert mode == 8
        assert (thinner < 128).sum() < (tile < 128).sum()
        return "2", 94

    monkeypatch.setattr(numeric_grid, "read_crop", read)
    assert numeric_grid._read_fraction_cell_digit(tile) == "2"
