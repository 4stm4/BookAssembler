from src.analyzers.reading_order import ReadingOrderAnalyzer
from src.corpus.extract import CorpusOCR, _reading_nodes
from src.corpus.ocr_layout import spread_regions
from src.graph.knowledge_graph import KnowledgeGraph
from src.graph.reading_graph import ReadingGraph
from src.krm.models import (ContainerUnit, KnowledgeDocument, ListBlock, ListItemBlock, NormalizedRect,
                            ParagraphBlock, UnknownBlock, VisualLayout)


def _line(text, left, top, right, bottom):
    return {"text": text, "bbox": [left, top, right, bottom]}


def test_scanned_spread_keeps_the_index_columns_and_facing_answers_separate():
    title = _line("SUBJECT INDEX", 160, 70, 380, 95)
    index_left = [_line(f"Independent index entry {i}", 90, i, 280, i + 12)
                  for i in range(160, 820, 45)]
    index_right = [_line(f"Another index entry {i}", 305, i, 480, i + 12)
                   for i in range(165, 820, 45)]
    answers = [_line(f"Exercise answers on the facing page {i}", 545, i, 920, i + 12)
               for i in range(150, 860, 41)]
    footer = _line("230", 90, 900, 110, 913)
    rows = sorted([title, *index_left, *index_right, *answers, footer], key=lambda line: line["bbox"][1])

    regions = spread_regions(rows, 2400, 1800)
    assert regions == [[title], index_left, index_right, [footer], answers]
    assert not spread_regions(rows, 1800, 2400)
    assert not spread_regions([*rows, _line("A line across the binding", 400, 270, 610, 285)], 2400, 1800)
    assert spread_regions([*rows, _line("t", 485, 0, 530, 38)], 2400, 1800) == regions
    assert not spread_regions([*rows, _line("x", 485, 250, 530, 262)], 2400, 1800)

    scan = UnknownBlock(visual_layout=VisualLayout(NormalizedRect(0, 0, 1, 1), page_or_screen_index=0),
                        metadata={"needs_ocr": True})
    root = ContainerUnit(children=[scan])
    assert CorpusOCR()._replace_spread(scan, root, regions, "urn:spread")
    assert scan.is_tombstoned
    assert len(root.children[:-1]) == len(regions)
    for flow, region in zip(root.children[:-1], regions, strict=True):
        assert all(block.parent_container_id == flow.id for block in flow.children)
        assert [span.text for block in flow.children for inline in block.inlines for span in inline.spans] == [
            line["text"] for line in region]


def test_corpus_exports_a_list_paragraph_at_its_lists_reading_position():
    before, item, after = ParagraphBlock(), ParagraphBlock(), ParagraphBlock()
    listing = ListBlock(items=[ListItemBlock(marker="2.", content=[item])])
    root = ContainerUnit(children=[before, listing, after])
    doc = KnowledgeDocument(root_containers=[root])
    graph = ReadingGraph()
    ReadingOrderAnalyzer().run(doc, graph, KnowledgeGraph())
    assert [node.id for node in _reading_nodes(doc, graph) if isinstance(node, ParagraphBlock)] == [
        before.id, item.id, after.id,
    ]
