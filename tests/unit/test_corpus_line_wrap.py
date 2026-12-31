from copy import deepcopy
from contextlib import nullcontext

import numpy as np

from src.corpus import line_wrap
from src.corpus import text as corpus_text
from src.corpus.text import compose_pages, is_numbered_folio


def _row(text, words, bounds, ref_id, page=0, role="prose"):
    return {
        "unit_id": ref_id,
        "reason": "EPHEMERA" if role == "ephemera" else None,
        "role": role,
        "text": text,
        "source_text": text,
        "krm_text": text,
        "review_state": "pending",
        "refs": [{"source_sha256": "scan", "page_index": page, "krm_id": ref_id,
                  "bbox": [round(x * 1_000_000) for x in bounds],
                  "output_span": [0, len(text)]}],
        "line_geometry": [{"bbox": bounds, "text": text, "source_words": words}],
        "transforms": [],
    }


def test_inline_wrap_joins_prose_problem_but_preserves_exercise_layout(monkeypatch):
    monkeypatch.setattr(line_wrap, "russian_dictionary", lambda: nullcontext(bool))
    monkeypatch.setattr(line_wrap, "_verify", lambda *_: ("расположен", {}))
    first = _row("Найдите, где распо-", [{"text": "распо-", "bbox": [.78, .40, .90, .42]}],
                 [.09, .40, .90, .42], "problem", role="problem")
    second = _row("ложен зал.", [{"text": "ложен", "bbox": [.09, .421, .15, .44]}],
                  [.09, .421, .40, .44], "continuation")
    first["line_geometry"] += second["line_geometry"]
    for key in ("source_text", "krm_text", "text"):
        first[key] += "\n" + second[key]
    gray = np.zeros((40, 80), np.uint8)

    (result,) = line_wrap.join_scan_wraps([first], gray, None)
    assert result["text"] == "Найдите, где расположен зал."
    assert result["role"] == "problem"
    assert result["source_text"] == first["text"]
    assert result["line_geometry"] == first["line_geometry"]
    assert result["transforms"][0]["original_words"] == ["распо-", "ложен"]

    first["line_geometry"][1]["exercise_layout"] = True
    assert line_wrap.join_scan_wraps([first], gray, None) == [first]


def test_crop_confirmation_joins_neighbouring_russian_fragments_with_provenance(monkeypatch):
    monkeypatch.setattr(line_wrap, "russian_dictionary", lambda: nullcontext(None))
    gray = np.zeros((60, 120), np.uint8)
    first = _row("Справа распо-", [{"text": "распо-", "bbox": [.87, .40, .98, .42]}],
                 [.06, .40, .98, .42], "first")
    second = _row("ложен зал.", [{"text": "ложен", "bbox": [.02, .421, .15, .44]}],
                  [.02, .421, .40, .44], "second")
    monkeypatch.setattr(line_wrap, "_ink_at", lambda _, box, **kwargs: (
        gray, [(2, 8, 10, 24), (11, 8, 19, 24), (21, 14, 28, 18)]
    ))
    replies = iter([("расположен", 96), ("распо-ложен", 30)])
    (joined,) = line_wrap.join_scan_wraps([first, second], gray, lambda *a, **kw: next(replies))
    assert joined["text"] == "Справа расположен зал."
    assert joined["refs"][0]["bbox"] == [20000, 400000, 980000, 440000]
    assert joined["transforms"][-1]["next_source"]["krm_id"] == "second"
    assert joined["line_geometry"] == first["line_geometry"] + second["line_geometry"]
    assert first["text"].endswith("-")

    # Keep genuine compounds and preserve separate columns.
    replies = iter([("расположен", 96), ("распо-ложен", 96)])
    assert line_wrap.join_scan_wraps([first, second], gray, lambda *a, **kw: next(replies)) == [first, second]
    indented = deepcopy(second)
    indented["line_geometry"][0]["bbox"] = [.25, .421, .40, .44]
    assert line_wrap.join_scan_wraps([first, indented], gray, lambda *a, **kw: None) == [first, indented]


def test_damaged_wrap_requires_a_narrow_letter_and_independent_fragment_readings(monkeypatch):
    gray = np.zeros((50, 100), np.uint8)
    left = {"bbox": [.80, .40, .95, .42]}
    right = {"bbox": [.08, .42, .18, .44]}
    body = [(3 + 16 * i, 12, 16 + 16 * i, 30) for i in range(3)]
    damaged = (51, 12, 60, 30)
    mark = (63, 19, 70, 23)
    known = {"потолок"}.__contains__

    def raster(_gray, box, **_settings):
        return gray, [*body, damaged, mark] if box[0] == 800 else body

    monkeypatch.setattr(line_wrap, "_ink_at", raster)
    replies = iter([("потг-", 80), ("лок", 90)] * 2)
    result = line_wrap._damaged_wrap(gray, left, right, "потг", "лок", ".", lambda *a, **kw: next(replies), known)
    assert result == ("потолок.", {"resolution": "dictionary_narrowed_glyph", "expected": "потглок"})

    damaged = (51, 12, 64, 30)
    assert line_wrap._damaged_wrap(gray, left, right, "потг", "лок", ".", None, known) is None


def test_printed_dash_attached_to_a_letter_needs_a_horizontal_overhang():
    ink = np.zeros((28, 67), np.uint8)
    ink[2:22, 3:14] = 1
    ink[2:22, 20:31] = 1
    ink[2:22, 37:53] = 1
    ink[10:13, 53:65] = 1
    assert line_wrap._dash_joined_to_letter(ink, [(3, 2, 14, 22), (20, 2, 31, 22), (37, 2, 65, 22)])
    ink[10:13, 53:65] = 0
    ink[2:22, 53:65] = 1
    assert not line_wrap._dash_joined_to_letter(ink, [(3, 2, 14, 22), (20, 2, 31, 22), (37, 2, 65, 22)])


def test_folios_do_not_break_cross_page_wrap_and_refs_keep_both_source_spans(monkeypatch):
    monkeypatch.setattr(corpus_text, "russian_dictionary", lambda: nullcontext({"отклонения"}.__contains__))
    tail = _row("Размер откло-", [], [.03, .95, .98, .98], "tail")
    folio = _row("ГОСТ 12345—80 Стр. 2", [], [.67, .01, .98, .02], "folio", page=1, role="ephemera")
    next_page = _row("нения указан.", [], [.04, .06, .70, .08], "head", page=1)
    wraps = {}
    joined, kept_folio = compose_pages([tail, folio, next_page], verified_wraps=wraps)
    assert wraps == {"tail": "head"}
    assert joined["text"] == "Размер отклонения указан."
    assert [ref["krm_id"] for ref in joined["refs"]] == ["tail", "head"]
    assert joined["refs"][0]["output_span"] == [0, 12]
    assert joined["refs"][1]["output_span"] == [12, len(joined["text"])]
    assert kept_folio == folio
    assert is_numbered_folio(folio["text"], folio["refs"][0]["bbox"])
    assert not is_numbered_folio(folio["text"], [670000, 300000, 980000, 320000])
    heading = {**folio, "role": "heading", "reason": None}
    assert compose_pages([tail, heading, next_page]) == [tail, heading, next_page]


def test_unknown_wrap_stays_open_and_compound_keeps_its_hyphen(monkeypatch):
    a = _row("Приехал премьер-", [], [.03, .95, .98, .98], "a")
    b = _row("министр.", [], [.04, .06, .70, .08], "b", page=1)
    monkeypatch.setattr(corpus_text, "russian_dictionary", lambda: nullcontext(None))
    assert compose_pages([a, b]) == [a, b]
    monkeypatch.setattr(corpus_text, "russian_dictionary", lambda: nullcontext({"премьер-министр"}.__contains__))
    (joined,) = compose_pages([a, b])
    assert joined["text"] == "Приехал премьер-министр."


def test_dictionary_only_resolves_one_disputed_glyph_with_a_unique_reading():
    assert line_wrap._resolve_disputed_letter("переног", "перенох", {"перенос"}.__contains__) == "перенос"
    assert line_wrap._resolve_disputed_letter("жор", "вор", {"вор", "хор"}.__contains__) is None
    assert line_wrap._resolve_disputed_letter("переног", "переход", {"перенос"}.__contains__) is None


def test_independent_missing_regions_are_not_parser_blocks_in_wrap_review(monkeypatch):
    from src.api.corpora import _needs_image_review, _verified_wraps

    a = _row("Размер откло-", [], [.03, .95, .98, .98], "a")
    b = _row("нения указан.", [], [.04, .06, .70, .08], "b", page=1)
    missing = {"reason": "OCR_MISSING_REGION", "text": "", "refs": [{"source_sha256": "scan", "page_index": 0}]}
    monkeypatch.setattr(corpus_text, "russian_dictionary", lambda: nullcontext({"отклонения"}.__contains__))
    links = _verified_wraps([a, missing, b])
    assert links == {"a": "b"}
    assert _needs_image_review(a) and not _needs_image_review(a, links)


def test_join_scan_wraps_fails_closed_preserves_case_and_omits_empty_flags(monkeypatch):
    monkeypatch.setattr(line_wrap, "russian_dictionary", lambda: nullcontext(lambda w: False))
    gray = np.zeros((60, 120), np.uint8)
    first = _row("Новый генерал-", [{"text": "генерал-", "bbox": [.87, .40, .98, .42]}],
                 [.06, .40, .98, .42], "first")
    second = _row("лейтенант.", [{"text": "лейтенант.", "bbox": [.02, .421, .15, .44]}],
                  [.02, .421, .40, .44], "second")
    monkeypatch.setattr(line_wrap, "_ink_at", lambda _, box, **kwargs: (
        gray, [(2, 8, 10, 24), (11, 8, 19, 24), (21, 14, 28, 18)]
    ))
    for solid, dashed in (
        (("генераллейтенант.", 95), ("", 0)),
        (("генераллейтенант.", 95), ("генерал-лейтенант.", 89)),
        (("генераллейтенант.", 95), ("||", 10)),
        (("ГЕНЕРАЛЛЕЙТЕНАНТ.", 95), ("генераллейтенант.", 95)),
    ):
        def reader(image, *, _solid=solid, _dashed=dashed, **kwargs):
            return _dashed if image.shape[1] >= 50 else _solid

        assert line_wrap.join_scan_wraps([first, second], gray, reader) == [first, second]

    monkeypatch.setattr(line_wrap, "russian_dictionary", lambda: nullcontext(None))
    replies = iter([("генераллейтенант.", 95), ("генераллейтенант.", 88)])
    (joined,) = line_wrap.join_scan_wraps([first, second], gray, lambda *a, **kw: next(replies))
    assert joined["text"] == "Новый генераллейтенант."
    assert "review_flags" not in joined


def test_compose_pages_keeps_ambiguous_dictionary_pairs_open_and_guards_spans(monkeypatch):
    both = {"по-этому", "поэтому", "так-же", "также"}
    monkeypatch.setattr(corpus_text, "russian_dictionary", lambda: nullcontext(both.__contains__))
    a = _row("Слово по-", [], [.03, .95, .98, .98], "a")
    b = _row("этому далее.", [], [.04, .06, .70, .08], "b", page=1)
    wraps = {}
    assert compose_pages([a, b], verified_wraps=wraps) == [a, b]
    assert wraps == {}

    lone_soft = _row("\u00ad", [], [.03, .95, .98, .98], "soft")
    nxt = _row("далее.", [], [.04, .06, .70, .08], "nxt", page=1)
    assert compose_pages([lone_soft, nxt], verified_wraps=wraps) == [lone_soft, nxt]

    non_excluded_ephemera = {**_row("ГОСТ 12345—80 Стр. 2", [], [.67, .01, .98, .02], "ep", page=1, role="ephemera"),
                             "reason": None}
    tail = _row("Размер откло-", [], [.03, .95, .98, .98], "tail")
    head = _row("нения указан.", [], [.04, .06, .70, .08], "head", page=1)
    monkeypatch.setattr(corpus_text, "russian_dictionary", lambda: nullcontext({"отклонения"}.__contains__))
    assert compose_pages([tail, non_excluded_ephemera, head]) == [tail, non_excluded_ephemera, head]


def test_russian_dictionary_rejects_calls_after_context_exit_and_reports_identity():
    from src.corpus import local_ocr

    identity = local_ocr.dictionary_identity()
    assert set(identity) == {"tesseract", "rus_traineddata_sha256"}
    with local_ocr.russian_dictionary() as is_word:
        if is_word is None:
            return
        assert is_word("отклонения")
    try:
        is_word("отклонения")
    except RuntimeError as exc:
        assert str(exc) == "DICTIONARY_CLOSED"
    else:
        raise AssertionError("Expected RuntimeError after dictionary context exit")


def test_dictionary_single_glyph_resolution_is_flagged_for_review(monkeypatch):
    from src.api.corpora import _needs_image_review

    monkeypatch.setattr(line_wrap, "russian_dictionary", lambda: nullcontext({"перенос"}.__contains__))
    gray = np.zeros((60, 120), np.uint8)
    first = _row("Нужен пере-", [{"text": "пере-", "bbox": [.87, .40, .98, .42]}],
                 [.06, .40, .98, .42], "first")
    second = _row("ног.", [{"text": "ног.", "bbox": [.02, .421, .15, .44]}],
                  [.02, .421, .40, .44], "second")
    monkeypatch.setattr(line_wrap, "_ink_at", lambda _, box, **kwargs: (
        gray, [(2, 8, 10, 24), (11, 8, 19, 24), (21, 14, 28, 18)]
    ))
    (joined,) = line_wrap.join_scan_wraps([first, second], gray, lambda *a, **kw: ("перенох.", 80))
    assert joined["text"] == "Нужен перенос."
    assert joined["transforms"][-1]["resolution"] == "dictionary_single_glyph"
    assert joined["transforms"][-1]["expected"] == "переног"
    assert joined["transforms"][-1]["observed"] == "перенох"
    assert "dictionary_resolved" in joined["review_flags"]
    assert _needs_image_review(joined)


def test_read_crop_ignores_malformed_confidence_rows(monkeypatch):
    from types import SimpleNamespace
    from src.corpus import local_ocr

    tsv = "level\tconf\ttext\n5\tnot-a-number\tbad\n5\t91.5\tword\n".encode("utf-8")
    monkeypatch.setattr(local_ocr.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=tsv))
    assert local_ocr.read_crop(np.full((20, 40), 255, np.uint8), mode=8, language="rus") == ("word", 91.5)
