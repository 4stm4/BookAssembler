from contextlib import nullcontext
from types import SimpleNamespace

import cv2
import numpy as np
import pymupdf as fitz

from src.analyzers.reading_order import ReadingOrderAnalyzer
from src.corpus.extract import (CorpusFigureCaptions, CorpusOCR, _accept_spread_page, _keep_uncovered_folios, _math_spread,
                                _reading_nodes, _requires_figure, _spread_angle)
from src.corpus import extract, scan_coordinates, scan_prose
from src.corpus.ocr_layout import flatten_scan_light, scan_text_angle, shadowed_binding, spread_gutter, spread_regions
from src.graph.knowledge_graph import KnowledgeGraph
from src.graph.reading_graph import ReadingGraph
from src.krm.models import (CaptionBlock, ContainerUnit, FigureBlock, KnowledgeDocument, ListBlock, ListItemBlock, NormalizedRect,
                            ParagraphBlock, UnknownBlock, VisualLayout)


def _line(text, left, top, right, bottom):
    return {"text": text, "bbox": [left, top, right, bottom]}


def test_ruled_table_keeps_labels_over_image_masks():
    first = (0, 0, 10, 10)
    second = (10, 0, 20, 10)
    native = [["\ufffd01", "10"]]
    table = SimpleNamespace(bbox=(0, 0, 20, 10), rows=[SimpleNamespace(cells=[first, second])],
                            extract=lambda: native)
    labels = [[((3, 5), "0"), ((5, 5), "1"), ((12, 5), "1"), ((14, 5), "0")]]
    assert extract._ruled_table_text(table, labels, [fitz.Rect(4, 4, 6, 6)]) == [["01", "10"]]
    assert extract._ruled_table_text(table, labels, [fitz.Rect(30, 5, 31, 6)]) == native


def test_spurious_grid_repeatedly_cuts_whole_diagram_labels():
    table = SimpleNamespace(rows=[SimpleNamespace(bbox=(0, top, 40, top + 10),
                                                  cells=[(0, top, 20, top + 10), (20, top, 40, top + 10)])
                                  for top in (0, 12, 24)])
    word_boxes = [(13, 2, 27, 8), (11, 14, 29, 20)]
    assert extract._table_splits_labels(table, word_boxes)
    assert not extract._table_splits_labels(table, [(13, 2, 27, 8)])

    # Independently positioned words provide affirmative column evidence.
    word_boxes.extend([(5, 26, 12, 32), (24, 26, 31, 32)])
    assert not extract._table_splits_labels(table, word_boxes)


def test_unreadable_pdf_region_preserves_the_rest_of_the_page(tmp_path, monkeypatch):
    source = tmp_path / "hybrid.pdf"
    with fitz.open() as pdf:
        page = pdf.new_page()
        page.insert_text((50, 200), "The original paragraph remains available for review.")
        page.insert_text((250, 350), "Unmapped")
        pdf.save(source)
    parse = extract.PdfSourceAdapter.parse

    def damaged_parse(self, *args, **kwargs):
        doc = parse(self, *args, **kwargs)
        damaged = next(child for child in doc.root_containers[0].children
                       if extract.block_text(child) == "Unmapped")
        damaged.inlines[0].spans[0].text = "\x01\ufffd"
        return doc

    monkeypatch.setattr(extract.PdfSourceAdapter, "parse", damaged_parse)
    monkeypatch.setattr(extract, "_tesseract", lambda *_, **__: ("", {"status": "unreadable"}))
    result = extract.extract_page(source, "pdf", "a" * 64, 0, tmp_path / "page.pdf", lambda _: {})
    assert result["status"] == "partial" and result["failures"] == []
    damaged, = [unit for unit in result["units"] if unit["reason"] == "DAMAGED_TEXT"]
    assert damaged["refs"][0]["krm_id"] == result["ocr"][0]["source_krm_id"]
    assert damaged["refs"][0]["bbox"]
    assert any(unit["reason"] is None and "original paragraph" in unit["text"] for unit in result["units"])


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


def test_scan_prose_checks_the_crossbar_of_repeated_letters(monkeypatch):
    known = {"здесь", "линия"}
    monkeypatch.setattr(scan_prose, "russian_dictionary", lambda: nullcontext(known.__contains__))
    gray = np.full((90, 260), 255, np.uint8)
    for x in range(30, 151, 20):
        for dx in (0, 14):
            cv2.line(gray, (x + dx, 30), (x + dx, 55), 0, 2)
        cv2.line(gray, (x, 42), (x + 14, 42), 0, 3)
    box = [110, 320, 639, 633]
    words = [{"text": value, "bbox": box} for value in ("Здесь", "длинпая", "линия")]
    row = {"text": "Здесь длинпая линия", "source_words": words}

    assert scan_prose.restore_scan_prose([row], lambda: gray) == 1
    assert row["text"] == "Здесь длинная линия"
    assert words[1]["bbox"] == box

    words[1]["text"] = "длинпая"
    gray[40:45, 112:123] = 255
    gray[29:32, 112:123] = 0
    assert scan_prose.restore_scan_prose([row], lambda: gray) == 0
    assert words[1]["text"] == "длинпая"


def test_coordinate_ocr_uses_measured_axis_glyphs_only_in_mathematical_context(monkeypatch):
    shape = np.full((24, 24), .25, np.float32)
    glyphs = {"х-ов": (shape, False), "7-ов.": (shape, True), "1-ов": (shape, True),
              "2-08.": (shape, False), "Z-OB": (shape, False),
              "z-ов": (np.zeros_like(shape), False)}
    monkeypatch.setattr(scan_coordinates, "_axis_glyph", lambda _gray, word: glyphs[word["text"]])
    monkeypatch.setattr(scan_coordinates, "_character", lambda *_args: "y")
    monkeypatch.setattr(scan_coordinates, "_cross", lambda *_args: True)
    before = ["на оси х-ов и оси 7-ов.", "на оси же 1-ов и осп 2-08.",
              "координата 1 равна -|- 4°.", "группы 2-08.", "на оси Z-OB и оси z-ов"]
    row = [{"text": text,
            "source_words": [{"text": word, "bbox": [50 * i, 100, 50 * i + 40, 120]}
                             for i, word in enumerate(text.split())]} for text in before]
    scan_coordinates.restore_scan_coordinates(row, lambda: np.zeros((50, 50), np.uint8))
    assert [line["text"] for line in row] == [
        "на оси x-ов и оси y-ов.", "на оси же y-ов и оси x-ов.",
        "координата y равна +4°.", "группы 2-08.", "на оси x-ов и оси z-ов",
    ]
    assert row[2]["source_words"][-1]["bbox"] == [150, 100, 240, 120]


def test_binding_crop_recovers_a_clipped_word_without_crossing_the_fold(monkeypatch):
    old = "Проведите на бумаге линию через не"
    line = {"text": old, "bbox": [118, 335, 468, 354],
            "source_words": [{"text": text, "bbox": [left, 335, right, 354]} for text, left, right in zip(
                old.split(), [118, 190, 213, 290, 363, 452], [184, 208, 285, 354, 425, 468], strict=True)]}
    safe = {"него", "не", "через"}
    monkeypatch.setattr(scan_prose, "russian_dictionary", lambda: nullcontext(safe.__contains__))
    monkeypatch.setattr(scan_prose, "_extended_ink", lambda _tile, box, _last: box[2] - 1)
    monkeypatch.setattr(scan_prose, "_binding_observations", lambda _tile: iter([("него", ""), ("нет", "")]))
    crops = []

    def render(box):
        crops.append(box)
        return np.full((30, 40), 245, np.uint8)

    assert scan_prose.restore_binding_ends([line], 490, render) == 1
    assert line["text"] == "Проведите на бумаге линию через него"
    assert 468 < line["source_words"][-1]["bbox"][2] < 490
    assert max(box[2] for box in crops) < 490


def test_binding_number_punctuation_has_to_descend_below_the_baseline():
    tile = np.full((100, 90), 245, np.uint8)
    cv2.line(tile, (25, 17), (25, 68), 15, 4)
    cv2.line(tile, (16, 28), (25, 17), 15, 4)
    cv2.line(tile, (18, 68), (31, 68), 15, 4)
    cv2.line(tile, (52, 79), (44, 87), 15, 3)
    assert scan_prose._punctuation_below_number(tile, 39)
    tile[74:93, 40:60] = 245
    cv2.circle(tile, (49, 66), 4, 15, -1)
    assert not scan_prose._punctuation_below_number(tile, 39)


def test_binding_reread_accepts_prose_with_inline_notation_and_a_short_conjunction(monkeypatch):
    tokens = ["а", "координата", "y", "равна-|-4.", "Следовательно,", "1-го", "нояб."]
    line = {"text": " ".join(tokens), "bbox": [100, 300, 472, 320],
            "source_words": [{"text": text, "bbox": [100 + 54 * i, 300, 148 + 54 * i, 320]}
                             for i, text in enumerate(tokens)]}
    monkeypatch.setattr(scan_prose, "russian_dictionary", lambda: nullcontext(lambda _word: True))
    monkeypatch.setattr(scan_prose, "_binding_end", lambda *_args: ("ноября", 480))
    assert scan_prose.restore_binding_ends([line], 494, lambda _: None) == 1
    assert line["text"].endswith("1-го ноября")


def test_cropped_prose_corrects_a_contextual_preposition_and_an_unknown_word(monkeypatch):
    line = {"text": "Надо па оси измерить липин", "bbox": [80, 250, 452, 269], "source_words": [
        {"text": text, "bbox": [a, 250, a + 30, 269]} for text, a in zip(
            "Надо па оси измерить липин".split(), (80, 160, 205, 262, 422), strict=True)
    ]}
    known = {"надо", "па", "на", "оси", "измерить", "линии"}
    monkeypatch.setattr(scan_prose, "russian_dictionary", lambda: nullcontext(known.__contains__))
    monkeypatch.setattr(scan_prose, "_word_view", lambda tile: [(str(tile), 90)])

    def render(box):
        return "на" if box[0] == 159 else "линии"

    assert scan_prose.restore_cropped_prose([line], 494, render) == 2
    assert line["text"] == "Надо на оси измерить линии"
    assert line["source_words"][1]["bbox"] == [160, 250, 190, 269]


def test_split_stem_repair_needs_the_rest_of_the_word_and_two_crops(monkeypatch):
    stem = {"text": "(осторов-", "bbox": [434, 250, 480, 267]}
    tail = {"text": "ный", "bbox": [90, 271, 130, 288]}
    known = {"осторожный"}.__contains__
    monkeypatch.setattr(scan_prose, "_word_view", lambda tile: [(str(tile), 88)])

    def render(box):
        return "осторож" if box[0] > 400 else "ный"

    assert scan_prose._confirmed_split_stem(stem, tail, render, known) == "(осторож-"
    assert scan_prose._confirmed_split_stem(stem, {**tail, "text": "день"}, render, known) is None


def test_prose_negation_requires_two_crops_with_the_same_neighbor(monkeypatch):
    tokens = "(ве сравнивайте эти углы).".split()
    line = {"text": " ".join(tokens), "bbox": [80, 250, 470, 269], "source_words": [
        _line(word, x, 250, x + 30, 269) for word, x in zip(tokens, (80, 160, 205, 262), strict=True)]}
    monkeypatch.setattr(scan_prose, "russian_dictionary", lambda: nullcontext(lambda _: True))
    monkeypatch.setattr(scan_prose, "_word_view", lambda tile: [(tile, 90)])
    assert scan_prose.restore_cropped_prose([line], 494, lambda _: "не вычисляйте") == 0
    assert scan_prose.restore_cropped_prose([line], 494, lambda _: "не сравнивайте") == 1
    assert line["text"] == "(не сравнивайте эти углы)."


def test_optically_confirmed_adverb_can_be_missing_from_the_ocr_dictionary(monkeypatch):
    tokens = "решать нужно геометрическая, если возможно".split()
    line = {"text": " ".join(tokens), "bbox": [80, 250, 470, 269], "source_words": [
        _line(word, x, 250, x + 30, 269) for word, x in zip(tokens, (80, 160, 205, 262, 310), strict=True)]}
    monkeypatch.setattr(scan_prose, "russian_dictionary", lambda: nullcontext(set(tokens).__contains__))
    monkeypatch.setattr(scan_prose, "_word_view", lambda tile: [(tile, 90)])
    assert scan_prose.restore_cropped_prose([line], 494, lambda _: "нужно геометрически,") == 1
    assert line["text"] == "решать нужно геометрически, если возможно"


def test_prose_reference_requires_a_physically_raised_digit(monkeypatch):
    words = [_line("Линия", 40, 250, 80, 269), _line("1).", 81, 245, 100, 267)]
    line = {"text": "Линия 1).", "source_words": words}
    ink = np.zeros((50, 50), dtype=np.uint8)
    boxes = [(7, 10, 17, 44), (21, 10, 31, 45), (34, 34, 40, 38)]
    monkeypatch.setattr(scan_prose, "_ink_at", lambda *a, **kw: (ink, boxes))
    assert scan_prose.restore_prose_marks([line], lambda: ink) == 0
    boxes[0] = (7, 11, 17, 28)
    assert scan_prose.restore_prose_marks([line], lambda: ink) == 1
    assert line["text"] == "Линия ¹)."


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
