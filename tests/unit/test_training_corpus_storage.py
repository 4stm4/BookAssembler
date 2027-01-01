import concurrent.futures

import pytest

from src.corpus.inventory import copy_occurrence, inventory
from src.corpus.review import Worksheet, reprocessed_evidence, worksheet_changes
from src.corpus.storage import Conflict, Store


def test_reprocessed_table_uses_measured_cells_for_nested_reference():
    def reference(key, box):
        return {"unit_id": key, "refs": [{"bbox": box}], "gold": {"text": "reference", "reviewer": "independent"}}

    region = reference("row-fragment", [100, 145, 310, 160])
    full = reference("full-table", [0, 0, 450, 235])
    row = {"unit_id": "table", "role": "table", "reason": None, "transforms": [],
           "text": "Reading\t10\t20\t30", "refs": full["refs"], "table": [[
               {"text": text, "bbox": [left, 125, left + 100, 175]}
               for left, text in zip(range(0, 400, 100), ["Reading", "10", "20", "30"], strict=True)
           ]]}

    whole, fragment = reprocessed_evidence({"units": [row], "reprocessed_gold": [full, region]})
    assert whole["text"] == "Reading 10 20 30"
    assert fragment["text"] == "10 20"
    assert fragment["gold"] == region["gold"]


def test_T02_T03_matching_names_have_no_effect_on_source_identity(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    first = root / "Первый.pdf"
    first.write_bytes(b"%PDF-1.7 path inventory fixture")
    one = inventory({"library": root})
    (root / "Копия.pdf").write_bytes(first.read_bytes())
    two = inventory({"library": root}, one)
    assert two["counts"]["paths"] == 2 and two["counts"]["unique_blobs"] == 1
    assert two["diff"]["added"] == [("library", "Копия.pdf")]
    source = next(row for row in two["paths"] if row["relative_path"] == first.name)
    first.write_bytes(b"%PDF-1.7 changed byte sequence")
    with pytest.raises(ValueError, match="SOURCE_CHANGED"):
        copy_occurrence(root, source, tmp_path / "copy.pdf")
    three = inventory({"library": root}, two)
    assert three["counts"]["unique_blobs"] == 2
    assert three["diff"]["changed"] == [("library", "Первый.pdf")]


def test_T10_T11_T12_durable_checkpoints_and_late_result_fencing(tmp_path):
    store = Store(tmp_path)
    record, _ = store.create("run", {"request_id": "pilot"})
    key = record["id"]
    store.update(key, "run", lambda record: record.update(status="running"))
    failed = {"status": "failed", "failures": [["OCRAnalyzer", "fixture failure"]], "units": []}
    good = {"status": "accepted", "failures": [], "units": []}
    assert store.checkpoint(key, 1, "document", 0, failed, "failed-run")
    assert store.checkpoint(key, 1, "document", 1, good, "good-run")
    assert store.cached_page("failed-run") is None
    store.update(key, "run", lambda record: record.update(status="paused", attempt=2))
    assert not store.checkpoint(key, 1, "document", 0, good)
    reopened = Store(tmp_path)
    assert [page["status"] for _, _, page in reopened.pages(key)] == ["failed", "accepted"]
    reopened.update(key, "run", lambda record: record.update(status="running"))
    assert reopened.checkpoint(key, 2, "document", 0, good, "good-retry")
    assert [row["status"] for row in reopened.attempt_history(key)] == ["failed", "accepted", "accepted"]
    assert [page["status"] for _, _, page in reopened.pages(key)] == ["accepted", "accepted"]
    assert reopened.cached_page("good-run") == good
    reopened.update(key, "run", lambda record: record.update(status="cancelled", attempt=3))
    assert not reopened.checkpoint(key, 2, "document", 2, good)


def test_reprocessed_checkpoint_compares_the_same_gold_against_new_units(tmp_path):
    store = Store(tmp_path)
    key = store.create("run", {"request_id": "pilot"})[0]["id"]
    store.update(key, "run", lambda row: row.update(status="running"))
    gold = {"text": "First column\nSecond column", "reviewer": "independent", "critical_kind": "layout"}
    anchor = {"unit_id": "old-layout", "refs": [{"bbox": [100, 100, 900, 900]}], "gold": gold}
    failed = {"status": "failed", "failures": [], "units": [anchor]}
    assert store.checkpoint(key, 1, "doc", 0, failed)

    def unit(unit_id, text, box):
        return {"unit_id": unit_id, "refs": [{"bbox": box}], "transforms": [], "reason": None,
                "source_text": text, "text": text}

    first = unit("first", "First column", [120, 250, 470, 850])
    second = unit("second", "Second column", [540, 120, 840, 840])
    outside = unit("outside", "Footnote", [140, 950, 240, 970])
    good = {"status": "accepted", "failures": [], "units": [first, second, outside]}
    store.update(key, "run", lambda row: row.update(attempt=2))
    assert store.checkpoint(key, 2, "doc", 0, good, "new-extraction")
    page = next(store.pages(key))[2]

    assert page["units"] == good["units"] and store.cached_page("new-extraction") == good
    assert page["reprocessed_gold"] == [anchor]
    assert list(reprocessed_evidence(page)) == [{
        **anchor, "text": gold["text"], "source_text": gold["text"], "reason": None,
        "reprocessed_unit_ids": ["first", "second"],
    }]
    competing = {**first, "gold": {"text": "First column"}}
    page["units"] = [competing, outside]
    evidence, = reprocessed_evidence(page)
    assert evidence["reason"] == "OCR_MISSING_REGION"
    assert evidence["reprocessed_unit_ids"] == []


def test_independent_region_survives_retry_without_entering_extraction_cache(tmp_path):
    store = Store(tmp_path)
    key = store.create("run", {"request_id": "regional-retry"})[0]["id"]
    store.update(key, "run", lambda run: run.update(status="running"))
    anchor = {"unit_id": "reference", "refs": [{"bbox": [100, 100, 900, 900]}],
              "gold": {"text": "Independent reading", "reviewer": "fixture"}, "regional_reference": True}
    failed = {"status": "failed", "failures": [], "units": []}
    assert store.checkpoint(key, 1, "doc", 0, failed)
    store.update(key, "run", lambda run: run.update(status="reviewing"))
    store.apply_reviews(key, 0, [(('doc', 0), lambda _, page, run: page.update(regional_gold=[anchor]))])
    store.update(key, "run", lambda run: run.update(status="running", attempt=2))

    good = {"status": "accepted", "failures": [], "units": []}
    assert store.checkpoint(key, 2, "doc", 0, good, "retried-page")
    page = next(store.pages(key))[2]
    assert page["regional_gold"] == [anchor]
    assert store.cached_page("retried-page") == good
    assert next(reprocessed_evidence(page))["reason"] == "OCR_MISSING_REGION"


def test_reprocessed_region_compares_only_words_inside_its_original_rectangle():
    def word(text, left, top):
        return {"text": text, "bbox": [left, top, left + .08, top + .04]}

    unit = {
        "unit_id": "paragraph", "refs": [{"bbox": [100_000, 100_000, 840_000, 380_000]}],
        "transforms": [], "reason": None,
        "text": "Header First line outside Second line Footnote",
        "source_text": "Header First line outside Second line Footnote",
        "line_geometry": [
            {"source_words": [word("Header", .1, .1)]},
            {"source_words": [word("First", .1, .18), word("line", .2, .18), word("outside", .75, .18)]},
            {"source_words": [word("Second", .1, .24), word("line", .24, .24)]},
            {"source_words": [word("Footnote", .1, .34)]},
        ],
    }
    anchor = {
        "unit_id": "saved-region", "refs": [{"bbox": [0, 170_000, 600_000, 285_000]}],
        "gold": {"text": "First line\nSecond line", "reviewer": "independent"},
    }
    neighbor = {**anchor, "unit_id": "other-region", "refs": [{"bbox": [710_000, 160_000, 910_000, 230_000]}]}
    evidence, other = reprocessed_evidence({"units": [unit], "reprocessed_gold": [anchor, neighbor]})
    assert evidence == {
        **anchor, "text": "First line\nSecond line", "source_text": "First line\nSecond line",
        "reason": None, "reprocessed_unit_ids": ["paragraph"],
    }
    assert other["text"] == "outside"


def test_reprocessed_region_uses_the_local_position_on_a_sloping_line():
    unit = positioned_unit("slope", "first second third word", .396, .464, left=.1, right=.85)
    unit["line_geometry"][0]["source_words"] = [
        {"text": text, "bbox": [x, top, x + .08, top + .018]}
        for text, x, top in (("first", .1, .446), ("second", .3, .430),
                             ("third", .5, .414), ("word", .75, .396))
    ]
    neighbor = positioned_unit("neighbor", "unrelated", .374, .392, left=.75, right=.83)
    broad = positioned_unit("broad", "stray", .396, .414, left=.61, right=.94)
    anchor = {"unit_id": "saved", "refs": [{"bbox": [730_000, 395_000, 850_000, 410_000]}],
              "gold": {"text": "word", "reviewer": "independent"}}
    evidence, = reprocessed_evidence({"units": [broad, neighbor, unit], "reprocessed_gold": [anchor]})
    assert evidence["text"] == "word"
    assert evidence["reprocessed_unit_ids"] == ["slope"]


def test_reprocessed_figure_exercise_keeps_the_exclusion_reason():
    anchor = {"unit_id": "saved", "refs": [{"bbox": [0, 0, 800_000, 300_000]}],
              "gold": {"text": "Read the graph.", "reviewer": "independent"}}
    replacement = {"unit_id": "new", "refs": [{"bbox": [0, 0, 500_000, 200_000]}],
                   "source_text": "Read the graph", "text": "Read the graph",
                   "reason": "FIGURE_REQUIRED", "transforms": []}
    evidence, = reprocessed_evidence({"units": [replacement], "reprocessed_gold": [anchor]})
    assert evidence["reason"] == "FIGURE_REQUIRED"
    assert evidence["source_text"] == replacement["source_text"]
    assert evidence["reprocessed_unit_ids"] == ["new"]


def test_overlapping_reference_regions_keep_their_shared_physical_line():
    def line(text, top):
        return {"source_words": [{"text": text, "bbox": [.12, top, .5, top + .025]}]}

    unit = {
        "unit_id": "paragraph", "refs": [{"bbox": [120_000, 200_000, 500_000, 325_000]}],
        "text": "First line Shared line Last line", "source_text": "First line Shared line Last line",
        "reason": None, "transforms": [],
        "line_geometry": [line("First line", .2), line("Shared line", .25), line("Last line", .3)],
    }
    first = {"unit_id": "first-region", "refs": [{"bbox": [100_000, 190_000, 600_000, 272_000]}],
             "gold": {"text": "First line\nShared line", "reviewer": "independent"}}
    second = {"unit_id": "second-region", "refs": [{"bbox": [100_000, 240_000, 600_000, 335_000]}],
              "gold": {"text": "Shared line\nLast line", "reviewer": "independent"}}
    evidence = list(reprocessed_evidence({"units": [unit], "reprocessed_gold": [first, second]}))
    assert [row["text"] for row in evidence] == ["First line\nShared line", "Shared line\nLast line"]
    assert all(row["reprocessed_unit_ids"] == ["paragraph"] for row in evidence)


def positioned_unit(unit_id, text, top, bottom, *, left=.12, right=.52):
    return {"unit_id": unit_id, "refs": [{"bbox": [round(v * 1e6) for v in (left, top, right, bottom)]}],
            "text": text, "source_text": text, "reason": None, "transforms": [],
            "line_geometry": [{"source_words": [{"text": text, "bbox": [left, top, right, bottom]}]}]}


@pytest.mark.parametrize(("edge", "expected"), [
    (822_000, "сложить общую сумму"),
    (815_000, "сложить общую"),
    (795_000, "сложить общую"),
])
def test_region_keeps_an_observed_fragment_of_its_last_word(edge, expected):
    row = positioned_unit("prose", "сложить общую сумму", .30, .32, left=.61, right=.85)
    row["role"] = "prose"
    row["line_geometry"][0]["source_words"] = [
        {"text": value, "bbox": [left, .30, right, .32]}
        for value, left, right in (("сложить", .61, .70), ("общую", .71, .80), ("сумму", .81, .85))]
    anchor = {"unit_id": "reference", "refs": [{"bbox": [600_000, 298_000, edge, 322_000]}],
              "gold": {"text": "Separate transcription", "reviewer": "independent"}}
    result, = reprocessed_evidence({"units": [row], "reprocessed_gold": [anchor]})
    assert result["text"] == expected


def test_region_completes_short_tail_only_inside_a_two_line_aside():
    row = positioned_unit("prose", "(сравните фигуры, которые мы видели ранее).", .30, .343, right=.55)
    row["role"] = "prose"
    first = [("(сравните", .12, .25), ("фигуры,", .27, .40), ("которые", .43, .521), ("мы", .527, .55)]
    final = [("видели", .12, .23), ("ранее).", .24, .34)]
    row["line_geometry"] = [
        {"text": " ".join(value for value, _, _ in words), "bbox": [.12, y0, words[-1][2], y1],
         "source_words": [{"text": value, "bbox": [left, y0, right, y1]} for value, left, right in words]}
        for words, y0, y1 in ((first, .30, .316), (final, .325, .343))]
    anchor = {"unit_id": "reference", "refs": [{"bbox": [120_000, 299_000, 508_000, 343_000]}],
              "gold": {"text": "Separate transcription", "reviewer": "independent"}}
    page = {"units": [row], "reprocessed_gold": [anchor]}
    result, = reprocessed_evidence(page)
    assert result["text"] == row["text"]

    anchor["refs"][0]["bbox"][3] = 320_000
    result, = reprocessed_evidence(page)
    assert result["text"] == "(сравните фигуры, которые"


def test_exercise_regions_choose_the_nearest_display_line_in_an_overlap():
    first = positioned_unit("first", "x²+1=5", .400, .422)
    second = positioned_unit("second", "y²+5=9", .425, .447)
    for line in (first, second):
        line["refs"][0]["extraction_method"] = "tesseract"
        line["line_geometry"][0]["exercise_layout"] = True
    first["text"] = "x² + 1 = 5"
    second["text"] = "y² + 5 = 9"
    regions = [
        {"unit_id": "first-region", "refs": [{"bbox": [100_000, 398_000, 540_000, 430_000]}],
         "gold": {"text": "x² + 1 = 5", "reviewer": "independent"}},
        {"unit_id": "second-region", "refs": [{"bbox": [100_000, 405_000, 540_000, 453_000]}],
         "gold": {"text": "y² + 5 = 9", "reviewer": "independent"}},
    ]
    evidence = reprocessed_evidence({"units": [first, second], "reprocessed_gold": regions})
    assert [(row["text"], row["reprocessed_unit_ids"]) for row in evidence] == [
        ("x² + 1 = 5", ["first"]), ("y² + 5 = 9", ["second"]),
    ]


@pytest.mark.parametrize(("first", "left", "bottom", "keeps_last"), [
    ("This clause ends;", .12, 261_000, False),
    ("This sentence ends.", .12, 261_000, False),
    ("This line continues", .12, 255_000, True),
    ("This sentence ends.", .60, 261_000, True),
    ("This sentence ends.", .12, 266_000, True),
])
def test_region_trims_only_a_marginal_line_following_a_complete_clause(first, left, bottom, keeps_last):
    units = [positioned_unit("first-line", first, .21, .229),
             positioned_unit("last-line", "with other words", .246, .267, left=left, right=left + .25)]
    anchor = {"unit_id": "region", "refs": [{"bbox": [80_000, 200_000, 950_000, bottom]}],
              "gold": {"text": "Independent transcription", "reviewer": "independent"}}
    evidence, = reprocessed_evidence({"units": units, "reprocessed_gold": [anchor]})
    assert evidence["text"] == (f"{first}\nwith other words" if keeps_last else first)
    assert evidence["reprocessed_unit_ids"] == (["first-line", "last-line"] if keeps_last else ["first-line"])


def test_region_drops_the_clipped_start_of_a_fully_contained_neighbor():
    units = [positioned_unit("first-line", "Starting with", .21, .229),
             positioned_unit("neighbor-line", "other words here", .246, .267)]
    first = {"unit_id": "first-region", "refs": [{"bbox": [80_000, 200_000, 950_000, 255_000]}],
             "gold": {"text": "Independent first result", "reviewer": "independent"}}
    neighbor = {"unit_id": "next-region", "refs": [{"bbox": [80_000, 241_000, 950_000, 274_000]}],
                "gold": {"text": "Independent next result", "reviewer": "independent"}}
    current, following = reprocessed_evidence({"units": units, "reprocessed_gold": [first, neighbor]})
    assert current["text"] == "Starting with"
    assert following["text"] == "other words here"


def test_region_ends_after_full_ocr_block_before_a_cut_indented_paragraph():
    first = positioned_unit("complete", "Existing sentence.", .210, .230)
    first["refs"][0]["extraction_method"] = "tesseract"
    following = positioned_unit("following", "Start of another paragraph", .239, .254, left=.145)
    continuation = positioned_unit("continuation", "which continues below.", .260, .280)
    following["line_geometry"] += continuation["line_geometry"]
    following["refs"][0]["bbox"][3] = 280_000
    anchor = {"unit_id": "region", "refs": [{"bbox": [110_000, 205_000, 610_000, 254_000]}],
              "gold": {"text": "Independent transcription", "reviewer": "independent"}}
    evidence, = reprocessed_evidence({"units": [first, following], "reprocessed_gold": [anchor]})
    assert evidence["text"] == first["text"]
    assert evidence["reprocessed_unit_ids"] == ["complete"]


def test_region_ignores_clipped_tail_above_a_numbered_section():
    unit = positioned_unit("joined", "The previous section ends.", .202, .221)
    heading = positioned_unit("next", "§ 11. The next section begins.", .224, .242, left=.146)
    unit["line_geometry"] += heading["line_geometry"]
    unit["refs"][0]["bbox"][3] = 242_000
    anchor = {"unit_id": "region", "refs": [{"bbox": [110_000, 206_000, 600_000, 270_000]}],
              "gold": {"text": "Independent transcription", "reviewer": "independent"}}
    evidence, = reprocessed_evidence({"units": [unit], "reprocessed_gold": [anchor]})
    assert evidence["text"] == heading["text"]


def test_region_preserves_printed_wrap_fragments_when_a_separate_region_contains_the_tail():
    unit = positioned_unit("joined", "отметки не", .36, .38, right=.90)
    left = positioned_unit("left", "прово-", .49, .51, right=.90)
    right = positioned_unit("right", "дятся).", .51, .53, right=.153)
    for row in (unit, left, right):
        for line in row["line_geometry"]:
            line["bbox"] = line["source_words"][0]["bbox"]
    unit["line_geometry"] += left["line_geometry"] + right["line_geometry"]
    unit["refs"][0].update(bbox=[120_000, 360_000, 900_000, 530_000], extraction_method="tesseract")
    unit["role"] = "prose"
    unit["text"] = "отметки не проводятся)."
    unit["transforms"] = [{"rule": "ocr_inline_wrap", "line": 1,
                           "original_words": ["прово-", "дятся)."], "text": "проводятся)."}]
    gold = {"text": "Independent transcription", "reviewer": "independent"}
    anchors = [{"unit_id": "top", "refs": [{"bbox": [120_000, 350_000, 900_000, 516_000]}], "gold": gold},
               {"unit_id": "tail", "refs": [{"bbox": [120_000, 510_000, 152_000, 530_000]}], "gold": gold}]
    evidence = reprocessed_evidence({"units": [unit], "reprocessed_gold": anchors})
    assert [item["text"] for item in evidence] == ["отметки не прово-", "дятся)."]


def test_reprocessed_table_region_uses_printed_lines_of_the_multiline_cell():
    from src.corpus.table_labels import positioned_wrapped_label

    first = [{"text": "По", "bbox": [.12, .790, .14, .806]},
             {"text": "термо-", "bbox": [.15, .790, .22, .806]}]
    second = [{"text": "меру", "bbox": [.13, .808, .18, .824]},
              {"text": "(в", "bbox": [.18, .808, .20, .824]},
              {"text": "мм)", "bbox": [.20, .808, .25, .824]},
              {"text": "…", "bbox": [.25, .808, .26, .824]}]
    label = "По термометру (в мм.)"
    printed = positioned_wrapped_label(label, [first, second])
    assert [line["text"] for line in printed] == ["По термо-", "метру (в мм.)"]
    assert printed[1]["bbox"] == [130_000, 808_000, 250_000, 824_000]
    unit = positioned_unit("table", label + " 21", .788, .826)
    unit["role"] = "table"
    unit["table"] = [[{"text": label, "bbox": [105_000, 772_000, 275_000, 828_000],
                       "positioned_label_lines": printed},
                      {"text": "21", "bbox": [275_000, 784_000, 330_000, 822_000]}]]
    gold = {"text": "Independent transcription", "reviewer": "independent"}
    anchors = [{"unit_id": name, "refs": [{"bbox": bounds}], "gold": gold} for name, bounds in (
        ("tail", [120_000, 804_000, 340_000, 827_000]),
        ("complete", [100_000, 770_000, 340_000, 827_000]),
    )]

    tail, complete = reprocessed_evidence({"units": [unit], "reprocessed_gold": anchors})
    assert tail["text"] == "метру (в мм.)"
    assert complete["text"] == label + " 21"


def test_confirmed_table_label_can_break_between_words():
    from src.corpus.table_labels import positioned_wrapped_label

    first = [{"text": "Баромет ра", "bbox": [.12, .790, .22, .806]}]
    second = [{"text": "воздуха...", "bbox": [.12, .810, .21, .824]}]
    assert [item["text"] for item in positioned_wrapped_label(
        "Барометр воздуха", [first, second]
    )] == ["Барометр", "воздуха"]
    second[0]["bbox"] = [.22, .790, .31, .806]
    assert positioned_wrapped_label("Барометр воздуха", [first, second]) == []


def test_T13_idempotency_is_transactional_after_process_reopen(tmp_path):
    store = Store(tmp_path)
    config = {"request_id": "unique", "profile_id": "clm_v1"}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(store.create, "run", config) for _ in range(2)]
        results = [task.result(timeout=10) for task in tasks]
    assert {record["id"] for record, _ in results} == {results[0][0]["id"]}
    assert sum(created for _, created in results) == 1
    with pytest.raises(Conflict, match="REQUEST_ID_REUSED"):
        Store(tmp_path).create("run", {**config, "profile_id": "mlm_v1"})


def test_T14_stale_review_rejected_after_real_revision_change(tmp_path):
    store = Store(tmp_path)
    key = store.create("run", {"request_id": "review"})[0]["id"]
    store.update(key, "run", lambda record: record.update(status="running"))
    assert store.checkpoint(key, 1, "doc", 0, {
        "status": "accepted", "failures": [], "units": [{"unit_id": "original", "text": "не равно"}],
    })
    store.update(key, "run", lambda record: record.update(status="ready", quality={"status": "ready"}))
    revised = store.review(key, 0, "original", lambda row, page, run: row.update(text="не равняется"))
    assert revised["revision"] == 1 and "quality" not in revised
    with pytest.raises(Conflict, match="REVISION_CHANGED"):
        store.review(key, 0, "original", lambda row, page, run: row.update(text="равняется"))
    assert list(store.pages(key))[0][2]["units"][0]["text"] == "не равняется"


def test_structural_review_previews_without_changing_revision_and_persists_provenance(tmp_path):
    store = Store(tmp_path)
    key = store.create("run", {"request_id": "structural-review"})[0]["id"]
    store.update(key, "run", lambda record: record.update(status="running"))
    original_box, new_box = [100, 220, 400, 300], [100, 180, 490, 350]
    unit = {"unit_id": "original", "role": "table", "text": "4/9", "source_text": "4/9", "krm_text": "4/9",
            "refs": [{"bbox": original_box, "source_span": [0, 3], "krm_id": "original-krm"}],
            "line_geometry": [{"bbox": [.0001, .00022, .0004, .0003], "text": "4/9"}],
            "table": [[{"text": "4/9"}]], "transforms": [], "reason": None,
            "gold": {"text": "4/9", "reviewer": "independent"}, "task": {"input": "4/9"}}
    assert store.checkpoint(key, 1, "doc", 0, {"status": "accepted", "failures": [], "units": [unit]})
    store.update(key, "run", lambda record: record.update(status="blocked", quality={"status": "blocked"}))
    decision = {"unit_id": "original", "action": "correct", "reason": "Verified the whole fraction",
                "confirmed_against_image": True, "role": "formula", "bbox": new_box}
    body = Worksheet(run_id=key, source_revision=0, reviewer="operator", reviews=[decision])
    with pytest.raises(PermissionError, match="CORPUS_ROLE_REQUIRED"):
        worksheet_changes(body, {"reviewer": "independent"}, "evaluator")
    with pytest.raises(ValueError, match="Expected a nonempty box"):
        Worksheet(run_id=key, source_revision=0, reviewer="operator",
                  reviews=[{**decision, "bbox": [100, 220, 100, 300]}])
    changes = worksheet_changes(body, {"reviewer": "operator"}, "operator")
    _, preview = store.apply_reviews(key, 0, changes, preview=True)
    assert preview == {"revision": 1, "decisions": 1, "preview": True, "replayed": False}
    assert store.get(key, "run")["revision"] == 0
    assert next(store.pages(key))[2]["units"] == [unit]
    _, applied = store.apply_reviews(key, 0, changes)
    assert applied["revision"] == 1
    revised = next(Store(tmp_path).pages(key))[2]["units"][0]
    assert revised["role"] == "formula" and revised["refs"][0]["bbox"] == new_box
    assert revised["unit_id"] != unit["unit_id"] and revised["review_state"] == "image_verified"
    assert revised["gold"] == unit["gold"] and revised["task"] == unit["task"]
    assert revised["refs"][0]["source_span"] == [0, 3] and revised["refs"][0]["krm_id"] == "original-krm"
    assert revised["line_geometry"] == [] and "table" not in revised
    assert revised["transforms"][-1] == {
        "rule": "correct", "from": "4/9", "to": "4/9", "reviewer": "operator",
        "reason": "Verified the whole fraction", "revision": 1, "role_from": "table",
        "role_to": "formula", "bbox_from": original_box, "bbox_to": new_box,
    }


def test_T17_published_family_cannot_move_or_be_renamed(tmp_path):
    store = Store(tmp_path)
    with store.transaction() as db:
        store.freeze_splits(db, [{"family_id": "edition-family", "split": "test", "member_ids": ["hash"]}], "release-1")
    assert store.split_bindings([{"sha256": "hash", "family_id": "edition-family"}], {}) == {
        "edition-family": "test",
    }
    with pytest.raises(Conflict, match="GROUP_LEAK"):
        store.split_bindings([{"sha256": "hash", "family_id": "edition-family"}], {"edition-family": "train"})
    with pytest.raises(Conflict, match="FROZEN_SOURCE_FAMILY"):
        store.split_bindings([{"sha256": "hash", "family_id": "different"}], {"different": "train"})


def test_manual_page_review_distinguishes_an_illustration_from_analyzer_failure(tmp_path):
    store = Store(tmp_path)
    key = store.create("run", {"request_id": "page-review"})[0]["id"]
    store.update(key, "run", lambda row: row.update(status="running"))
    failure = {"status": "failed", "failures": [["Diagram", "crash"]], "units": [], "ocr": []}
    unreadable = {"status": "failed", "failures": [], "units": [], "ocr": [{"status": "unreadable"}]}
    assert store.checkpoint(key, 1, "document", 0, failure)
    assert store.checkpoint(key, 1, "document", 1, unreadable)
    store.update(key, "run", lambda row: row.update(status="blocked", quality={"status": "blocked"}))
    decision = {"disposition": "visual_only", "reviewer": "fixture-operator", "reason": "Known illustration"}
    with pytest.raises(Conflict, match="PAGE_REQUIRES_REPROCESSING"):
        store.review_page(key, 0, "document", 0, decision)
    updated = store.review_page(key, 0, "document", 1, decision)
    assert updated["status"] == "reviewing" and updated["revision"] == 1 and "quality" not in updated
    assert [body["status"] for _, _, body in store.pages(key)] == ["failed", "visual_only"]


def test_ocr_retry_preserves_independent_regions_without_sharing_them_in_cache(tmp_path):
    from src.corpus.review import recovered_missing_gold

    store = Store(tmp_path)
    key = store.create("run", {"request_id": "region-retry"})[0]["id"]
    store.update(key, "run", lambda row: row.update(status="running"))
    bbox = [100, 200, 300, 400]
    gold = {"text": "Пропущенный абзац.", "reviewer": "reader"}
    missing = {"bbox": bbox, "gold": gold}
    failed = {"status": "failed", "units": [], "failures": []}
    assert store.checkpoint(key, 1, "document", 0, failed)
    store.update(key, "run", lambda row: row.update(status="reviewing"))
    store.apply_reviews(key, 0, [
        (("document", 0), lambda _, page, run: page.update(missing_gold=[missing], review_notes=[{"note": "scan"}])),
    ])
    store.update(key, "run", lambda row: row.update(status="running", attempt=2))
    recovered = {"unit_id": "ocr", "text": gold["text"], "reason": None,
                 "refs": [{"bbox": bbox}], "transforms": []}
    accepted = {"status": "accepted", "units": [recovered], "failures": []}
    assert store.checkpoint(key, 2, "document", 0, accepted, "shared-cache")
    _, _, page = next(store.pages(key))
    assert page["review_notes"] == [{"note": "scan"}]
    assert page["missing_gold"] == [missing]
    assert recovered_missing_gold(page) == ({"ocr": gold}, [])
    assert store.cached_page("shared-cache") == accepted
