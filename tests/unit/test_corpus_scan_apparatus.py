from contextlib import nullcontext

import cv2
import numpy as np
import pymupdf as fitz

from src.corpus import extract, scan_figures, scan_footnotes
from src.corpus.extract import _node_text
from src.corpus.figure_labels import diagram_label_mask, nearby_label_definitions, positioned_labels
from src.corpus.math_ocr import Glyph, Line
from src.corpus.review import reprocessed_evidence
from src.krm.models import FootnoteBlock, NormalizedRect


def test_pdf_assessment_keeps_rotated_text_and_positions_embedded_image_ocr(tmp_path, monkeypatch):
    path = tmp_path / "source.pdf"
    ok, png = cv2.imencode(".png", np.full((150, 300), 240, dtype=np.uint8))
    assert ok
    with fitz.open() as document:
        page = document.new_page(width=500, height=700)
        page.insert_text((50, 120), "Axis", rotate=90)
        page.insert_image(fitz.Rect(100, 200, 400, 350), stream=png.tobytes())
        document.save(path)
    monkeypatch.setattr(extract, "_tesseract_hocr", lambda *_: [
        Line("Raster label", (40, 30, 360, 80), [Glyph("R", (40, 30, 60, 80), 0, 96)]),
        Line("Uncertain", (40, 90, 360, 140), [Glyph("U", (40, 90, 60, 140), 0, 35)]),
    ])
    vertical, raster = extract.pdf_assessment_lines(path)
    assert vertical["method"] == "pdf_text_layer" and vertical["text"] == "Axis"
    x0, y0, x1, y1 = vertical["bbox"]
    assert (y1 - y0) * 700 > (x1 - x0) * 500
    assert raster == {"bbox": [220000, 296429, 380000, 314286], "text": "Raster label", "method": "figure_ocr"}


def test_region_uses_preserved_pdf_baseline_without_copying_gold_or_neighboring_text():
    anchor = {"unit_id": "reference", "refs": [{"bbox": [300, 190, 900, 230]}],
              "gold": {"reviewer": "independent", "text": "-1 0 corrected"}, "regional_reference": True}
    page = {"regional_gold": [anchor], "units": [], "pdf_assessment_lines": [
        {"bbox": [700, 185, 800, 225], "text": "1", "method": "pdf_text_layer"},
        {"bbox": [320, 185, 400, 225], "text": "-1", "method": "pdf_text_layer"},
        {"bbox": [500, 185, 550, 225], "text": "0", "method": "pdf_text_layer"},
        {"bbox": [500, 185, 550, 225], "text": "O", "method": "figure_ocr"},
        {"bbox": [500, 238, 800, 260], "text": "neighbor", "method": "pdf_text_layer"},
    ]}
    measured, = reprocessed_evidence(page)
    assert measured["reason"] is None and measured["source_methods"] == ["pdf_text_layer"]
    assert measured["text"] == measured["source_text"] == "-1 0 1"
    page["units"] = [{"unit_id": "excluded", "reason": "REVIEW_EXCLUDED", "text": "1",
                      "refs": [{"bbox": [700, 185, 800, 225]}],
                      "transforms": [{"rule": "exclude", "reviewer": "editor"}]}]
    measured, = reprocessed_evidence(page)
    assert measured["text"] == "-1 0"


def test_reprocessed_native_reference_can_read_a_line_owned_by_a_merged_neighbor():
    bbox = [20000, 85000, 420000, 98000]
    anchor = {"unit_id": "original-line", "refs": [{"bbox": bbox, "extraction_method": "pdf_text_layer"}],
              "gold": {"reviewer": "independent", "text": "Earlier transcription"}}
    neighbor = {"unit_id": "merged", "refs": [{"bbox": [20000, 74000, 420000, 101000]}],
                "gold": {"reviewer": "independent", "text": "A different assessed block"}, "transforms": []}
    page = {"units": [neighbor], "reprocessed_gold": [anchor], "pdf_assessment_lines": [
        {"bbox": [20000, 74000, 420000, 85000], "text": "Outside the frame", "method": "pdf_text_layer"},
        {"bbox": bbox, "text": "Actual printed line", "method": "pdf_text_layer"},
    ]}
    measured, = reprocessed_evidence(page)
    assert measured["reason"] is None
    assert measured["text"] == "Actual printed line"
    assert measured["source_methods"] == ["pdf_text_layer"]


def test_diagram_ocr_removes_connectors_and_keeps_text_on_shaded_nodes():
    gray = np.full((340, 600), 255, dtype=np.uint8)
    cv2.rectangle(gray, (60, 180), (540, 275), 205, cv2.FILLED)
    cv2.rectangle(gray, (60, 180), (540, 275), 0, 2)
    cv2.line(gray, (300, 20), (300, 180), 0, 2)
    cv2.line(gray, (20, 105), (540, 105), 0, 2)
    cv2.putText(gray, "Receive signal from sensor", (84, 236), cv2.FONT_HERSHEY_SIMPLEX, .8, 0, 2)

    cleaned = diagram_label_mask(gray)
    assert cleaned is not None
    assert np.array_equal(cleaned[204:245, 76:500] == 0, gray[204:245, 76:500] == 0)
    assert np.all(cleaned[105] == 255)
    assert np.all(cleaned[175:184] == 255)


def test_diagram_ocr_splits_touching_labels_using_definitions_from_source_page():
    text = "Input (PINO) Output (PIMReset (RST)"
    glyphs = [Glyph(char, (10 * i, 0, 10 * i + 9, 15), i, 96)
              for i, char in enumerate(text) if not char.isspace()]
    line = Line(text, (0, 0, 10 * len(text), 15), glyphs)
    native = [{"text": reading, "bbox": [200000, y, 700000, y + 15000]}
              for y, reading in [(260000, "Input (PIN0): From sensor"),
                                 (290000, "Output (PIN1): To device"),
                                 (320000, "Reset (RST): Active low"),
                                 (900000, "Output (PIN9): Unrelated")]]
    definitions = nearby_label_definitions(native, (180000, 390000, 800000, 650000))
    labels = positioned_labels(line, definitions)
    assert [label for label, _ in labels] == ["Input (PIN0)", "Output (PIN1)", "Reset (RST)"]
    assert all(previous[2] < following[0] for (_, previous), (_, following) in zip(labels, labels[1:]))
    assert positioned_labels(line, {**definitions, "Output": "PWN8"}) == [(text, line.box)]
    assert positioned_labels(line, {}) == [(text, line.box)]

    region = [0, 0, 500, 20]
    page = {"units": [], "regional_gold": [{"unit_id": "reference", "refs": [{"bbox": region}],
                                           "gold": {"reviewer": "independent", "text": "different"},
                                           "regional_reference": True}],
            "pdf_assessment_lines": [{"bbox": list(box), "text": label, "method": "figure_ocr"}
                                     for label, box in reversed(labels)]}
    measured, = reprocessed_evidence(page)
    assert measured["text"] == "Input (PIN0)\nOutput (PIN1)\nReset (RST)"


def test_rule_only_leaves_text_in_the_gap_under_a_table():
    gray = np.full((60, 400), 255, np.uint8)
    cv2.line(gray, (26, 18), (375, 28), 0, 3)
    assert scan_footnotes.is_rule_only(gray)
    cv2.putText(gray, "21", (41, 52), cv2.FONT_HERSHEY_SIMPLEX, .89, 0, 2)
    assert not scan_footnotes.is_rule_only(gray)


def test_paired_scale_uses_measured_ticks_and_two_observations(monkeypatch):
    gray = np.full((800, 158), 255, np.uint8)
    for y in [40, *(110 + 45 * i for i in range(7)), 617]:
        cv2.line(gray, (18, y), (136, y), 0, 2)
    gray[244:248] = 255
    gray[242:244, 18:137] = 0
    gray[247:249, 18:137] = 0
    rows, pitch, caption = scan_figures._ticks(gray)
    assert len(rows) == 7 and pitch == 45 and 617 < caption < 625

    values = ["7", "6", "5", "4", "3", "2", "1"]
    observations = iter([values, ["2", *values[1:]]])
    monkeypatch.setattr(scan_figures, "_read_labels", lambda *_args: next(observations))
    monkeypatch.setattr(scan_figures, "_shuffled_labels", lambda *_args: {i: (value, value) for i, value in enumerate(values)})
    assert scan_figures.read_paired_scale(gray, object())[0] == [(value, value) for value in values]


def test_scale_contours_require_both_loops_of_a_joined_eight():
    tile = np.full((50, 76), 255, np.uint8)
    cv2.rectangle(tile, (17, 10), (35, 46), 0, -1)
    cv2.ellipse(tile, (26, 19), (3, 3), 0, 0, 360, 255, -1)
    cv2.ellipse(tile, (28, 36), (4, 5), 0, 0, 360, 255, -1)
    cv2.rectangle(tile, (42, 15), (62, 46), 0, -1)
    cv2.ellipse(tile, (51, 29), (6, 8), 0, 0, 360, 255, -1)
    cv2.line(tile, (14, 44), (62, 44), 0, 2)

    assert scan_figures._looped_digits(tile) == "80"
    cv2.line(tile, (17, 36), (29, 36), 255, 2)
    assert scan_figures._looped_digits(tile) is None


def test_footnote_rule_and_grouping_keep_distinct_indented_markers():
    tile = np.full((65, 550), 255, np.uint8)
    cv2.line(tile, (28, 18), (125, 24), 0, 2)
    assert scan_footnotes.has_footnote_rule(tile)
    assert not scan_footnotes.has_footnote_rule(np.full_like(tile, 255))

    rows = [{"text": text, "box": NormalizedRect(x, y, .95, y + .015)} for text, x, y in (
        ('1) Количество наблюдений', .13, .80), ('в январе.', .10, .82),
        ('*) Значение измерения', .13, .84), ('в феврале.', .10, .86),
    )]
    assert [len(group) for group in scan_footnotes.footnote_groups(rows)] == [2, 2]


def test_footnote_reread_accepts_consistent_numbers_only(monkeypatch):
    gray = np.full((65, 440), 255, np.uint8)
    note = "2) Измерения проводили в 9 часов."
    replies = iter(["остаток предыдущей строки. " + note, note])
    monkeypatch.setattr(scan_footnotes, "_submit", lambda *_args: next(replies))
    assert scan_footnotes.read_footnote(gray, object(), 2) == note
    replies = iter([note, note.replace("9", "8"), note.replace("9", "7")])
    assert scan_footnotes.read_footnote(gray, object(), 2) is None
    replies = iter([note, note.replace("9", "8"), note])
    assert scan_footnotes.read_footnote(gray, object(), 2) == note


def test_footnote_refines_readings_using_independent_word_crops(monkeypatch):
    text = "2) До опыта раствора остыват до 20 градусов."
    words = [{"text": word} for word in "2) До опыта раствор медленно остывал до 29 градусоз.".split()]
    known = {"раствор", "медленно", "остывал", "градусов"}
    monkeypatch.setattr(scan_footnotes, "russian_dictionary", lambda: nullcontext(known.__contains__))
    optical = {"раствор": 61, "медленно": 58}

    def crop(word, index):
        return word["text"] if index in (3, 4) else np.ones((18, 35), np.uint8)

    def read(word):
        if isinstance(word, str):
            return [(word, optical.get(word, 0))]
        return [("остывал", 76), ("градусоз", 70)]

    monkeypatch.setattr(scan_footnotes, "_word_readings", read)
    assert scan_footnotes.refine_note_words(text, words, crop, "") == (
        "2) До опыта раствор медленно остывал до 20 градусов."
    )
    optical["медленно"] = 20
    assert scan_footnotes.refine_note_words(text, words, crop, "") == text


def test_high_resolution_word_ocr_also_checks_area_sampled_views(monkeypatch):
    gray = np.full((75, 160), 240, np.uint8)
    calls = []

    def read(tile, *, mode, language):
        calls.append((tile.shape, mode, language))
        return ("давил", 78) if tile.shape[0] < gray.shape[0] else ("", 0)

    monkeypatch.setattr(scan_footnotes, "read_crop", read)
    readings = scan_footnotes._word_readings(gray)
    assert readings == [("", 0)] * 4 + [("давил", 78)] * 2
    assert all(shape[0] < 75 and mode == 7 and language == "rus" for shape, mode, language in calls[-2:])


def test_footnote_confirms_repeat_units_with_table_and_optical_evidence(monkeypatch):
    gray = np.full((33, 100), 245, np.uint8)
    stroke = [(4, 26), (10, 9), (17, 23), (23, 9), (30, 26)]
    for dx in (0, 33):
        cv2.polylines(gray, [np.array([(x + dx, y) for x, y in stroke])], False, 15, 2, cv2.LINE_AA)
    cv2.circle(gray, (70, 26), 2, 15, -1, cv2.LINE_AA)
    text = "2) Высота 89 мл."
    words = [{"text": word} for word in "2) Высота 89 иль.".split()]
    monkeypatch.setattr(scan_footnotes, "russian_dictionary", lambda: nullcontext(None))

    def crop(_word, _index):
        return gray

    assert scan_footnotes.refine_note_words(text, words, crop, "(в мм.)") == "2) Высота 89 мм."
    assert scan_footnotes.refine_note_words(text, words, crop, "") == text
    gray[:, 33:64] = 245
    cv2.line(gray, (37, 9), (62, 26), 15, 2, cv2.LINE_AA)
    assert scan_footnotes.refine_note_words(text, words, crop, "(в мм.)") == text


def test_classified_footnote_exports_its_printed_marker_and_body():
    note = FootnoteBlock(marker="2)", footnote_number=2, text="Измерения проводили дважды.")
    assert _node_text(note) == ("prose", "2) Измерения проводили дважды.")


def test_assessment_uses_figure_transcript_and_matches_complete_footnotes_by_geometry():
    def anchor(key, box):
        return {"unit_id": key, "refs": [{"bbox": box}], "gold": {"text": key}}

    def unit(key, box, text, *, method="scan_footnote_ocr", reason=None):
        return {"unit_id": key, "refs": [{"bbox": box, "extraction_method": method}],
                "transforms": [], "text": text, "source_text": text, "reason": reason}

    fig = unit("figure", [0, 0, 80, 90], "", method="scan", reason="VISUAL_ONLY")
    fig["figure_ocr"] = "5 5 0 0\nРис. 1."
    first = unit("first", [105, 105, 295, 144], "1) Сноска один.")
    second = unit("second", [105, 146, 295, 193], "2) Сноска два.")
    marker = scan_footnotes.positioned_marker(second["text"], [{"text": "*)", "bbox": [108, 150, 116, 157]}])
    second["footnote_marker"] = marker
    before = [anchor("scale", [0, 0, 83, 90]), anchor("note 1", [115, 104, 295, 163]),
              anchor("note 2", [105, 164, 295, 195]), anchor("small", [130, 160, 155, 171]),
              anchor("marker", [107, 149, 118, 158])]

    result = list(reprocessed_evidence({"units": [fig, first, second], "reprocessed_gold": before}))
    assert [row["text"] for row in result] == [fig["figure_ocr"], first["text"], second["text"], "", "2)"]
    assert result[3]["reason"] == "OCR_MISSING_REGION"
    assert [row["gold"] for row in result] == [row["gold"] for row in before]
