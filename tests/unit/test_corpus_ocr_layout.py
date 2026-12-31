from contextlib import nullcontext

import cv2
import numpy as np

from src.analyzers.reading_order import ReadingOrderAnalyzer
from src.corpus.extract import (CorpusFigureCaptions, CorpusOCR, _accept_spread_page, _keep_uncovered_folios, _math_spread,
                                _reading_nodes, _requires_figure, _spread_angle)
from src.corpus import extract, scan_prose
from src.corpus.ocr_layout import flatten_scan_light, scan_text_angle, shadowed_binding, spread_gutter, spread_regions
from src.graph.knowledge_graph import KnowledgeGraph
from src.graph.reading_graph import ReadingGraph
from src.krm.models import (CaptionBlock, ContainerUnit, FigureBlock, KnowledgeDocument, ListBlock, ListItemBlock, NormalizedRect,
                            ParagraphBlock, UnknownBlock, VisualLayout)


def _line(text, left, top, right, bottom):
    return {"text": text, "bbox": [left, top, right, bottom]}


def test_scan_prose_uses_local_optical_agreement_and_keeps_word_box(monkeypatch):
    gray = np.full((200, 300), 255, np.uint8)
    box = [100, 100, 300, 150]
    words = [{"text": value, "bbox": box} for value in ("Измеряли", "давлепие,", "повторно")]
    row = {"text": "Измеряли давлепие, повторно", "source_words": words}
    known = {"измеряли", "давление", "повторно"}
    monkeypatch.setattr(scan_prose, "russian_dictionary", lambda: nullcontext(known.__contains__))
    monkeypatch.setattr(scan_prose, "_read_word",
                        lambda _image, _box, pad: [("давление", 80)] if pad != 3 else [])
    assert scan_prose.restore_scan_prose([row], lambda: gray) == 1
    assert row["text"] == "Измеряли давление, повторно"
    assert words[1]["bbox"] == box

    words[1]["text"] = "давлепие,"
    monkeypatch.setattr(scan_prose, "_read_word",
                        lambda image, _box, pad: [("давление", 80)] if image.shape == gray.shape and pad == 1 else [])
    assert scan_prose.restore_scan_prose([row], lambda: gray) == 0
    assert words[1]["text"] == "давлепие,"


def test_scanned_standard_masthead_does_not_create_a_table():
    from src.analyzers.table import TableDetectorAnalyzer
    from src.krm.models import TableBlock

    source = UnknownBlock(visual_layout=VisualLayout(NormalizedRect(0, 0, 1, 1), page_or_screen_index=0))
    root = ContainerUnit(children=[source])
    doc = KnowledgeDocument(root_containers=[root])
    lines = [_line("ГОСУДАРСТВЕННЫЙ СТАНДАРТ", 70, 72, 920, 91), _line("ГОСТ", 730, 110, 835, 127),
             _line("Название стандарта", 110, 146, 550, 160), _line("12345–90", 730, 145, 880, 162),
             _line("Редакция первая", 110, 177, 550, 193), _line("Постановлением утверждён", 70, 290, 920, 312)]
    assert CorpusOCR()._replace_positioned(source, root, lines, "urn:standard")
    active = [block for block in root.children if not block.is_tombstoned]
    assert active[0].metadata["scan_masthead"] and not active[-1].metadata.get("scan_masthead")
    TableDetectorAnalyzer().run(doc, ReadingGraph(), KnowledgeGraph())
    assert not any(isinstance(block, TableBlock) for block in root.children)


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
    assert spread_gutter(rows, 2400, 1800) == 512.5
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


def test_math_spread_restores_word_coordinates_and_keeps_uncovered_side(monkeypatch):
    from src.corpus import extract

    left = _line("x? + y", 100, 100, 350, 125)
    right = _line("Other side", 610, 150, 900, 180)
    detail = {**_line("x² + y", 200, 100, 700, 125),
              "source_words": [_line("x²", 200, 100, 305, 125)]}
    clips = []

    def raster(_, __, clip, max_edge, max_scale, *, scale_to_clip):
        assert scale_to_clip
        clips.append(clip)
        return clip

    monkeypatch.setattr(extract, "_ocr_image", raster)
    monkeypatch.setattr(extract, "_try_math_ocr", lambda clip, _, **kwargs: [detail] if clip.x0 == .10 else [])
    actual, pages = _math_spread("scan.pdf", 0, NormalizedRect(.10, .15, .90, .90), [left, right], 500)
    assert pages == 1
    assert clips == [NormalizedRect(.10, .15, .50, .90), NormalizedRect(.50, .15, .90, .90)]
    assert actual == [{**_line("x² + y", 100, 100, 350, 125),
                       "source_words": [_line("x²", 100, 100, 152, 125)]}, right]


def test_spread_retry_cannot_replace_answers_when_numbered_items_disappear():
    baseline = [_line(f"{1020 + i}. The answer", 100, 100 + 35 * i, 600, 125 + 35 * i)
                for i in range(10)]
    unreadable_label = {**baseline[1], "text": "The answer"}
    assert _accept_spread_page(baseline, baseline)
    assert not _accept_spread_page(baseline, [baseline[0], unreadable_label, *baseline[2:]])


def test_shadowed_binding_recovers_fused_lines_without_cutting_printed_words():
    gray = np.full((400, 560), 230, dtype=np.uint8)
    gray[20:375, 274:286] = 115
    gray[20:375, 279:281] = 82
    left, right = [], []
    fused = []
    for y in range(130, 875, 43):
        left_word = _line("Left page paragraph", 65, y, 458, y + 18)
        right_word = _line("Right page paragraph", 536, y - 4, 935, y + 14)
        left.append({**left_word, "source_words": [left_word]})
        right.append({**right_word, "source_words": [right_word]})
        fused.append({**_line("Left page paragraph Right page paragraph", 65, y - 4, 935, y + 18),
                      "source_words": [left_word, right_word]})
    assert spread_gutter(fused, 560, 400) is None
    cut, split = shadowed_binding(fused, gray)
    assert spread_regions(split, 560, 400, binding=cut) == [left, right]

    rule = np.full_like(gray, 230)
    rule[:, 280:282] = 82
    assert shadowed_binding(fused, rule) is None
    crossing = _line("continuous", 432, 180, 553, 198)
    assert shadowed_binding([*fused, {**crossing, "source_words": [crossing]}], gray) is None


def test_ink_projection_recovers_scan_angle_under_uneven_lighting():
    page = np.full((640, 480), 255, np.uint8)
    for y in range(150, 510, 24):
        for x in range(70, 400, 17):
            cv2.rectangle(page, (x, y), (x + 8, y + 8), 45, -1)
    matrix = cv2.getRotationMatrix2D((240, 320), 2, 1)
    paper = cv2.warpAffine(page, matrix, (480, 640), borderValue=255)
    shaded = (paper * np.linspace(.56, .95, 480)).astype(np.uint8)
    normalized = flatten_scan_light(shaded)

    assert normalized[100, 55] > 240
    assert abs(scan_text_angle(normalized) + 2) < .4


def test_spread_skew_is_estimated_from_long_printed_lines():
    def row(y, step):
        words = [_line("слово", x, y + i * step, x + 35, y + i * step + 16)
                 for i, x in enumerate(range(55, 450, 56))]
        return {**_line("слово " * len(words), 55, y, 450, y + 16), "source_words": words}

    slanted = [row(y, -3) for y in range(110, 810, 70)]
    assert -3 < _spread_angle(slanted, 1900, 2500) < -2
    assert _spread_angle([row(y, 0) for y in range(110, 810, 70)], 1900, 2500) == 0
    assert _spread_angle(slanted[:4], 1900, 2500) == 0


def test_figure_aside_does_not_quarantine_a_textual_explanation():
    aside = "Проведите две прямые (обычно они на рисунке не\nпроводятся)."
    assert not _requires_figure(aside)
    assert not _requires_figure("Проведите две прямые (обычно они на рисунке не прово- дятся).")
    assert _requires_figure("По рисунку определите угол.")
    assert _requires_figure(aside + " Отметьте ответ на рисунке.")
    assert _requires_figure("Проведите прямые (на рисунке не показаны оси, отметьте их).")


def test_spread_retry_keeps_the_folio_it_missed_without_duplicating_a_folio():
    folio = _line("— 147 —", 675, 41, 740, 61)
    body = _line("Printed text at the top of the leaf", 530, 115, 922, 133)
    label = _line("123", 720, 70, 756, 88)
    detailed_folio = _line("— 147 —", 676, 41, 744, 61)
    assert _keep_uncovered_folios([folio, label, body], [body]) == [folio, body]
    assert _keep_uncovered_folios([folio, label, body], [detailed_folio, body]) == [detailed_folio, body]


def test_under_figure_ocr_preserves_each_number_and_target(monkeypatch):
    diagram = FigureBlock(visual_layout=VisualLayout(NormalizedRect(.09, .2, .45, .34)))
    known = CaptionBlock(caption_text="Рис. 81.", visual_layout=VisualLayout(NormalizedRect(.12, .35, .17, .36)))
    container = ContainerUnit(children=[diagram, known])
    doc = KnowledgeDocument(root_containers=[container], metadata={"corpus_ocr_attempts": [{"raw_lines": [{}]}]})
    repeated, second = NormalizedRect(.12, .35, .17, .36), NormalizedRect(.3, .35, .35, .36)
    monkeypatch.setattr(extract, "resolve_source_path", lambda d: "source.pdf")
    monkeypatch.setattr(extract, "_caption_lines", lambda path, box: [
        ("Рис. 81.", "81", repeated), ("Рис. 82.", "82", second),
    ])
    CorpusFigureCaptions().run(doc, None, None)
    extra = container.children[1]
    assert extra.caption_text == "Рис. 82."
    assert extra.target_block_id == diagram.id and diagram.caption_id == extra.id
    assert extra.visual_layout.bounding_box == second
    assert container.children[2] is known
