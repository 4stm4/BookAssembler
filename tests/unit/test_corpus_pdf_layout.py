import io

import pymupdf as fitz

from src.adapters.pdf_adapter import PdfSourceAdapter
from src.corpus.extract import _node_text
from src.corpus.pdf_math import _Run, _assemble, _read_run
from src.corpus.pdf_tables import restore_shaded_tables
from src.corpus.review import reprocessed_evidence
from src.krm.models import CodeBlock, TableBlock


def _parse(pdf):
    return PdfSourceAdapter().parse(io.BytesIO(pdf.tobytes()), "fixture://layout.pdf")


def test_native_pdf_code_keeps_printed_and_positioned_indentation():
    with fitz.open() as pdf:
        page = pdf.new_page(width=500, height=500)
        page.draw_rect((65, 60, 464, 155), color=None, fill=(.96, .96, .96))
        page.draw_rect((74, 60, 450, 155), color=None, fill=(.96, .96, .96))
        page.insert_text((91, 84), "items:", fontname="cour", fontsize=10)
        page.insert_text((103, 99), "- name", fontname="cour", fontsize=10)
        page.insert_text((79, 118), "    visible spaces", fontname="cour", fontsize=10)
        page.insert_text((30, 180), "unshaded", fontname="cour", fontsize=10)
        document = _parse(pdf)
    readings = [node.code_text for node in document.root_containers[0].children if isinstance(node, CodeBlock)]
    assert "\n".join(readings) == "  items:\n    - name\n    visible spaces\nunshaded"


def test_pdf_text_expands_typographic_ligatures():
    with fitz.open() as pdf:
        page = pdf.new_page()
        page.insert_font(fontname="Fixture", fontbuffer=fitz.Font("tiro").buffer)
        page.insert_text((60, 80), "eﬃcient ﬁlter", fontname="Fixture")
        document = _parse(pdf)
    assert _node_text(document.root_containers[0].children[0]) == ("prose", "efficient filter")


def test_shaded_grid_with_column_rules_uses_baselines_and_excludes_caption():
    with fitz.open() as pdf:
        page = pdf.new_page(width=500, height=500)
        page.draw_rect((60, 60, 350, 180), color=None, fill=(.8, .85, .95))
        for y in (60, 80, 180):
            page.draw_line((60, y), (350, y), width=.4)
        for x in (110, 245):
            page.draw_line((x, 60), (x, 180), width=.4)
        for index, (first, second, third) in enumerate((
            ("Step", "Item", "Note"), ("0", "Start", ""), ("1", "Advance", "Signal"),
            ("2", "Wait", ""), ("3", "Stop", "Done"),
        )):
            y = 74 if index == 0 else 79 + 19 * index
            page.insert_text((69, y), first)
            page.insert_text((126, y), second)
            if third:
                page.insert_text((255, y + .9), third)
        page.insert_text((60, 195), "Figure 1. An independent caption")
        document = _parse(pdf)
        restore_shaded_tables(document, page, document.source_uri)
    blocks = document.root_containers[0].children
    table, = (node for node in blocks if isinstance(node, TableBlock))
    assert _node_text(table) == ("table", "Step\tItem\tNote\n0\tStart\t\n1\tAdvance\tSignal\n2\tWait\t\n3\tStop\tDone")
    assert any("independent caption" in _node_text(node)[1] for node in blocks if node is not table)


def test_shaded_grid_recovers_spanning_headers_and_cell_continuations():
    with fitz.open() as pdf:
        page = pdf.new_page(width=500, height=500)
        page.draw_rect((60, 60, 350, 194), color=None, fill=(.8, .85, .95))
        for y in (60, 80, 128, 148, 194):
            page.draw_line((60, y), (350, y), width=.4)
        page.insert_text((145, 73), "First group")
        page.insert_text((145, 142), "Second group")
        for y, name, value, note in ((91, "Alpha", "1", "First condi-"), (116, "Beta", "", "Two"),
                                     (161, "Gamma", "3", "Three"), (181, "Delta", "4", "Four")):
            page.insert_text((66, y), name)
            if value:
                page.insert_text((145, y), value)
            page.insert_text((202, y), note)
        page.insert_text((202, 103), "tion")
        document = _parse(pdf)
        restore_shaded_tables(document, page, document.source_uri)
    table, = (node for node in document.root_containers[0].children if isinstance(node, TableBlock))
    assert table.grid[0][0].col_span == table.grid[3][0].col_span == 3
    assert _node_text(table)[1] == "First group\nAlpha\t1\tFirst condition\nBeta\t\tTwo\nSecond group\nGamma\t3\tThree\nDelta\t4\tFour"


def test_pdf_numbered_displays_put_limit_runs_and_subscripts_on_their_operators():
    row = _read_run({"bbox": (90, 72, 200, 87), "spans": [
        {"text": "a", "size": 10, "origin": (90, 80)},
        {"text": "i", "size": 7, "origin": (96, 82)},
        {"text": "=b", "size": 10, "origin": (100, 80)},
        {"text": "i+1", "size": 7, "origin": (112, 82)},
    ]})
    assert row.text == "a_i=b_{i+1}"
    tag = _Run(fitz.Rect(240, 93, 264, 108), 104, 10, "(2.3)", False)
    equals = _Run(fitz.Rect(108, 97, 115, 107), 104, 10, "=", False)
    operator = _Run(fitz.Rect(120, 92, 132, 112), 96, 10, "∏", False)
    operand = _Run(fitz.Rect(133, 96, 146, 112), 104, 10, "c_{j+1}|d", True)
    top = _Run(fitz.Rect(124, 84, 128, 94), 94, 7, "m", False)
    bottom = _Run(fitz.Rect(121, 106, 131, 117), 116, 7, "j=0", False)
    runs = [row, equals, operator, bottom, top, operand]
    reading, _ = _assemble(tag, runs)
    assert reading == "a_i=b_{i+1}\n= ∏_{j=0}^m c_{j+1}|d"
    assert _assemble(tag, [row, equals, operator, bottom, operand]) is None


def test_regional_reading_matches_display_with_ink_tight_height_by_number():
    text = "a_i = b_{i+1}   (2.3)"
    bbox = [300, 100, 800, 200]
    row = {"unit_id": "formula", "role": "formula", "reason": None, "text": text,
           "source_text": text, "transforms": [], "formula_number_bbox": [730, 105, 790, 155],
           "refs": [{"bbox": bbox, "extraction_method": "pdf_numbered_math"}]}
    anchor = {"unit_id": "reference", "refs": [{"bbox": [299, 101, 801, 158]}],
              "gold": {"reviewer": "evaluator", "text": "Independent reading"}, "regional_reference": True}
    evidence, = reprocessed_evidence({"units": [row], "regional_gold": [anchor]})
    assert evidence["text"] == text
    assert evidence["reprocessed_unit_ids"] == ["formula"]
