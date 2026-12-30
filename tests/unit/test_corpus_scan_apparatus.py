import cv2
import numpy as np

from src.corpus import scan_figures, scan_footnotes
from src.corpus.extract import _node_text
from src.corpus.review import reprocessed_evidence
from src.krm.models import FootnoteBlock, NormalizedRect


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
    replies = iter([note, note.replace("9", "8")])
    assert scan_footnotes.read_footnote(gray, object(), 2) is None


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
    before = [anchor("scale", [0, 0, 83, 90]), anchor("note 1", [115, 104, 295, 163]),
              anchor("note 2", [105, 164, 295, 195]), anchor("small", [130, 160, 155, 171])]

    result = list(reprocessed_evidence({"units": [fig, first, second], "reprocessed_gold": before}))
    assert [row["text"] for row in result] == [fig["figure_ocr"], first["text"], second["text"], ""]
    assert [row["gold"] for row in result] == [row["gold"] for row in before]
