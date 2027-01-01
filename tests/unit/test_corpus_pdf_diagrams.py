import io

import pymupdf as fitz

from src.adapters.pdf_adapter import PdfSourceAdapter
from src.analyzers.table.analyzer import _bulleted_list, _figure_caption
from src.corpus.extract import _node_text
from src.corpus.pdf_diagrams import _attach_hats, _read_label, restore_native_diagrams
from src.corpus.pdf_layout import join_native_pdf_wraps, native_pdf_spellings
from src.corpus.review import native_diagram_assessment, reprocessed_evidence
from src.krm.models import (DOCUMENT_CONTAINER, ContainerUnit, DiagramBlock, NormalizedRect,
                            ParagraphBlock, StyledTextSpan, TableCell, TextLineInline, VisualLayout)


def _vector_page(pdf, source, *, links):
    panel = source.new_page(width=240, height=220)
    for y in (50, 140):
        for x in (45, 115, 185):
            panel.draw_circle((x, y), 9, fill=(.6, .75, .8))
    for x in (45, 115, 185):
        for target in (45, 115, 185):
            if links and target != x:
                panel.draw_line((x, 130), (target, 62), width=.5)
                arrow = panel.new_shape()
                arrow.draw_polyline([(target, 61), (target - 2, 65), (target + 2, 65), (target, 61)])
                arrow.finish(width=.2, fill=(0, 0, 0))
                arrow.commit()
    for x, reading in ((34, "Input A"), (104, "Input B"), (174, "Input C")):
        panel.insert_text((x, 175), reading, fontsize=9)
    for x, reading in ((34, "Output 1"), (104, "Output 2"), (174, "Output 3")):
        panel.insert_text((x, 35), reading, fontsize=9)
    panel.insert_text((34, 205), "Stage 1", fontsize=9)
    panel.insert_text((158, 205), "Stage 2", fontsize=9)
    page = pdf.new_page(width=500, height=500)
    page.show_pdf_page(fitz.Rect(110, 70, 350, 290), source, 0)
    page.insert_text((110, 306), "Figure 1. Independent caption", fontsize=10)
    return page


def test_connected_vector_group_owns_its_labels_and_leaves_caption_separate():
    with fitz.open() as pdf, fitz.open() as source:
        page = _vector_page(pdf, source, links=True)
        doc = PdfSourceAdapter().parse(io.BytesIO(pdf.tobytes()), "fixture://vector.pdf")
        restore_native_diagrams(doc, page, doc.source_uri)
    blocks = doc.root_containers[0].children
    diagram, = (block for block in blocks if isinstance(block, DiagramBlock))
    assert diagram.metadata["diagram_label_text"].splitlines()[0] == "Output 1   Output 2   Output 3"
    assert len(diagram.labels) == 8
    assert len(blocks) == 2
    assert "Independent caption" in blocks[-1].inlines[0].spans[0].text


def test_aligned_shapes_without_connections_stay_out_of_diagram_detector():
    with fitz.open() as pdf, fitz.open() as source:
        page = _vector_page(pdf, source, links=False)
        doc = PdfSourceAdapter().parse(io.BytesIO(pdf.tobytes()), "fixture://unconnected.pdf")
        restore_native_diagrams(doc, page, doc.source_uri)
    assert not any(isinstance(block, DiagramBlock) for block in doc.root_containers[0].children)


def test_vector_label_uses_individual_glyph_baselines_and_attaches_accents():
    def line(chars):
        return {"bbox": (10, 10, 25, 26), "spans": [{"size": 10, "chars": [
            {"c": char, "origin": (x, y), "bbox": (x, y - 8, x + 5, y + 2)} for char, x, y in chars
        ]}]}
    variable = _read_label(line([("q", 10, 22), ("2", 15, 25), ("8", 20, 25)]))
    hat = _read_label(line([("^", 10, 19)]))
    assert variable.text == "q₂₈"
    decorated, = _attach_hats([variable, hat])
    assert decorated.text == "q\u0302₂₈"


def test_assessment_uses_native_diagram_labels_without_exporting_visual_as_prose():
    bounds = [200, 200, 800, 600]
    unit = {"unit_id": "drawing", "role": "visual", "text": "", "source_text": "",
            "reason": "VISUAL_ONLY", "transforms": [], "refs": [{"bbox": bounds}],
            "diagram_label_text": "Read node\nWrite node"}
    anchor = {"unit_id": "reference", "refs": [{"bbox": bounds}], "regional_reference": True,
              "gold": {"text": "An independent reading", "reviewer": "fixture"}}
    reading, = reprocessed_evidence({"units": [unit], "regional_gold": [anchor]})
    assert reading["text"] == "Read node\nWrite node"
    assert reading["source_methods"] == ["pdf_vector_diagram"]
    assert unit["text"] == "" and unit["reason"] == "VISUAL_ONLY"
    measured = native_diagram_assessment(unit)
    assert measured["reason"] is None and measured["text"] == "Read node\nWrite node"
    assert unit["text"] == "" and unit["reason"] == "VISUAL_ONLY"


def test_native_pdf_wrap_uses_printed_spellings_and_preserves_a_printed_compound():
    spellings = native_pdf_spellings(["Produces a representation and a one-hot vector."])
    source = "pro-\nduces a repre-\nsentation and a one-\nhot vec-\ntor"
    assert join_native_pdf_wraps(source, spellings) == "produces a representation and a one-hot vector"
    assert join_native_pdf_wraps("another edge-\ncase", spellings) == "another edge-\ncase"


def test_chapter_title_with_source_geometry_is_a_heading_but_document_title_is_not():
    bounds = VisualLayout(NormalizedRect(.2, .1, .8, .15))
    assert _node_text(ContainerUnit(title="Chapter", level=1, visual_layout=bounds)) == ("heading", "Chapter")
    root = ContainerUnit(title="Book", semantic_type=DOCUMENT_CONTAINER, level=1, visual_layout=bounds)
    assert _node_text(root) == ("container", "")


def test_table_detection_distinguishes_prose_bullets_and_numbered_figure_captions():
    def cell(text):
        return TableCell(content=[ParagraphBlock(inlines=[TextLineInline(spans=[StyledTextSpan(text=text)])])])

    assert _bulleted_list([[cell("•"), cell("Check the supply voltage")],
                           [cell("•"), cell("Record the measured resistance")]])
    assert not _bulleted_list([[cell("•"), cell("5 V"), cell("30 mA")]])
    assert _figure_caption("Figure 2.3 The common input stage")
    assert not _figure_caption("Figure 2.3 shows the common input stage.")
    assert not _figure_caption("Table 2.3 The common input stage")
