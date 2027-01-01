"""Consumer assertions on real package bytes, with independently forged mutations."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from src.corpus.inventory import canonical
from src.corpus.profiles import DictionaryTokenizer, fit_tokenizer
from src.corpus.reader import InvalidPackage, verify
from src.corpus.release import BlockedRelease, export, leakage, prepare, publish
from src.corpus.text import longest_common_run


def unit(family, text, ordinal, task=None):
    return {"unit_id": f"unit-{ordinal}", "text": text, "role": "prose", "family_id": family,
            "review_state": "image_verified", "reason": None, "task": task, "transforms": [],
            "refs": [{"source_sha256": str(ordinal) * 64, "snapshot_krm_id": f"krm-{ordinal}",
                      "krm_id": f"block-{ordinal}", "page_index": 0, "bbox": [1, 2, 100, 200],
                      "source_span": [0, len(text)], "output_span": [0, len(text)],
                      "extraction_method": "pdf_text_layer"}]}


PINNED = {"A": "train", "B": "valid", "C": "test"}


@pytest.fixture()
def data(tmp_path):
    contents = [unit("A", "Река не течёт на запад.\n\n3 − 2 = 1.", 1),
                unit("B", "Сиреневая цапля встретила рассвет у ручья.", 2),
                unit("C", "Медный барсук нашёл янтарный компас.", 3)]
    prepared = prepare(contents, profile="clm_v1", pinned=PINNED, seed=42, window=4)
    receipts = export(tmp_path, "snapshot", prepared, {"status": "test"}, "test")
    return tmp_path, prepared, receipts


def test_T16_repeat_export_preserves_bytes(data):
    directory, prepared, receipts = data
    repeat = directory / "repeat"
    repeat.mkdir()
    assert export(repeat, "snapshot", prepared, {"status": "test"}, "test") == receipts
    assert (repeat / "train-only.zip").read_bytes() == (directory / "train-only.zip").read_bytes()


def test_repeated_pdf_unit_at_same_location_has_one_source_index_entry(tmp_path):
    original = unit("C", "N!", 3)
    overlay = {**original, "refs": [{**original["refs"][0], "krm_id": "ocr-overlay"}]}
    contents = [unit("A", "Река и берег.", 1), unit("B", "Лес и поле.", 2), original, overlay]
    prepared = prepare(contents, profile="clm_v1", pinned=PINNED, seed=42, window=4)
    receipts = export(tmp_path, "snapshot", prepared, {"status": "test"}, "test")
    assert verify(tmp_path / "evaluator.zip", receipt_sha256=receipts["evaluator"]["sha256"])["rows"] == 1
    assert [row["reason"] for row in prepared["exclusions"]] == ["DUPLICATE_SOURCE_UNIT"]
    entry, = [row for row in prepared["sources"] if row["split"] == "test"]
    assert entry["refs"] == original["refs"]

    overlay["refs"][0]["bbox"] = [101, 2, 200, 200]
    with pytest.raises(BlockedRelease, match="UNIT_ID_COLLISION"):
        prepare(contents, profile="clm_v1", pinned=PINNED, seed=42, window=4)


def test_T15_partial_write_never_becomes_a_release(data, monkeypatch):
    directory, prepared, _ = data
    release = directory / "live"
    receipt = publish(release, "snapshot", prepared, {"status": "test"}, "test")
    next_version = directory / "pending"
    with monkeypatch.context() as patch:
        def fail_after_write(path, *_):
            (path / "partial.zip").write_bytes(b"short write")
            raise OSError("fixture disk full")

        patch.setattr("src.corpus.release.export", fail_after_write)
        with pytest.raises(OSError, match="fixture disk full"):
            publish(next_version, "candidate", prepared, {"status": "test"}, "test")
    assert not next_version.exists()
    assert verify(release / "train-only.zip", receipt_sha256=receipt["train-only"]["sha256"])["rows"] == 1
    assert publish(next_version, "candidate", prepared, {"status": "test"}, "test")

@pytest.mark.parametrize(("count", "expected"), [(79, 0), (80, 80), (81, 81)])
def test_T18_exact_boundary(count, expected):
    repeated = " ".join(f"фрагмент{i}" for i in range(count))
    assert longest_common_run("книга " + repeated + " река", "копия " + repeated + " дождь", 80) == expected
    rows = [unit("A", "книга " + repeated + " река", 1), unit("B", "копия " + repeated + " дождь", 2)]
    for row, split in zip(rows, ("train", "test"), strict=True):
        row["split"] = split
    assert any(issue["reason"] == "PASSAGE_LEAK" for issue in leakage(rows)) == (count >= 80)


def test_T19_actual_inputs_to_fit(data):
    _, prepared, _ = data
    assert [row["unit_id"] for row in prepared["fit"]] == ["unit-1"]
    with pytest.raises(ValueError, match="TOKENIZER_SPLIT_LEAK"):
        fit_tokenizer([{"unit_id": "foreign", "text": "закрыто", "split": "valid"}])
    tokenizer = DictionaryTokenizer.from_artifact(prepared["tokenizer"].artifact())
    assert tokenizer.decode(tokenizer.encode("Ё ½ ѣ 🐈‍⬛")) == "Ё ½ ѣ 🐈‍⬛"


def test_T20_consumer_checks_each_pair_and_tail(data):
    directory, prepared, receipts = data
    row = prepared["groups"]["train"][0][0]
    with ZipFile(directory / "train-only.zip") as package:
        tensor = [json.loads(raw) for raw in package.read("train.tokens.jsonl").splitlines()]
    tokenizer = prepared["tokenizer"]
    frame = [1, *tokenizer.encode(row["text"]), 2]
    pairs = [(x, y) for window in tensor
             for x, y, mask in zip(window["input_ids"], window["labels"], window["attention_mask"]) if mask]
    assert pairs == list(zip(frame, frame[1:]))
    assert pairs[-1][1] == 2
    assert verify(directory / "train-only.zip", receipt_sha256=receipts["train-only"]["sha256"])["loss_positions"] == len(frame) - 1


def _rebuild(source: Path, target: Path, change):
    with ZipFile(source) as incoming:
        files = {name: incoming.read(name) for name in incoming.namelist()}
    manifest = json.loads(files.pop("manifest.json"))
    change(files, manifest)
    for name, raw in files.items():
        manifest["files"][name]["sha256"] = hashlib.sha256(raw).hexdigest()
        manifest["files"][name]["bytes"] = len(raw)
        if name.endswith(".jsonl"):
            manifest["files"][name]["lines"] = len(raw.splitlines())
    with ZipFile(target, "w") as outgoing:
        for name, raw in files.items():
            outgoing.writestr(name, raw)
        outgoing.writestr("manifest.json", canonical(manifest))


def _changed_lines(files, name, edit):
    rows = [json.loads(raw) for raw in files[name].splitlines()]
    edit(rows)
    files[name] = b"".join(canonical(row) + b"\n" for row in rows)


@pytest.mark.parametrize(("kind", "reason"), [
    ("number", "CONTENT_MISMATCH"), ("token", "TARGET_PAIR_MISMATCH"), ("last", "MISSING_TARGET_PAIR"),
    ("index", "ROW_INDEX"), ("shift", "DOUBLE_SHIFT"), ("source", "SOURCE_INDEX"),
    ("negation", "CONTENT_MISMATCH"), ("math", "CONTENT_MISMATCH"), ("paragraph_order", "CONTENT_MISMATCH"),
    ("copy", "RECORD_DUPLICATE"), ("foreign_split", "CONTENT_MISMATCH"),
    ("eos", "TARGET_PAIR_MISMATCH"), ("pad", "INVALID_PADDING"),
    ("neighbor", "SOURCE_INDEX"),
])
def test_T21_consumer_rejects_semantic_damage_after_rehash(data, kind, reason):
    directory, prepared, _ = data
    if kind == "pad":
        # A deliberately shorter document than the window isolates the padding check.
        chosen = [unit(family, "Книга хранится на полке. " + family, index)
                  for index, family in enumerate(PINNED, 1)]
        prepared = prepare(chosen, profile="clm_v1", pinned=PINNED, seed=42, window=128)
        export(directory, "padded-snapshot", prepared, {"status": "test"}, "test")
    scope = "evaluator" if kind in {"source", "neighbor"} else "train-only"
    source = directory / f"{scope}.zip"
    bad = directory / "edited.zip"

    def mutate(files, manifest):
        edits = {
            "number": lambda s: s.replace("3", "9"),
            "negation": lambda s: s.replace(" не ", " "),
            "math": lambda s: s.replace("−", "+"),
            "paragraph_order": lambda s: "\n\n".join(s.split("\n\n")[::-1]),
            "foreign_split": lambda s: prepared["groups"]["test"][0][0]["text"],
        }
        if kind in edits:
            _changed_lines(files, "train.jsonl", lambda rows: rows[0].update(text=edits[kind](rows[0]["text"])))
            updated_hash = hashlib.sha256(files["train.jsonl"].rstrip(b"\n")).hexdigest()
            _changed_lines(files, "train.index.jsonl", lambda rows: rows[0].update(line_sha256=updated_hash))
        elif kind == "token":
            _changed_lines(files, "train.tokens.jsonl", lambda rows: rows[0]["labels"].__setitem__(0, 2))
        elif kind == "last":
            _changed_lines(files, "train.tokens.jsonl", lambda rows: rows.pop())
        elif kind == "index":
            _changed_lines(files, "train.index.jsonl", lambda rows: rows[0].update(row=0))
        elif kind == "shift":
            manifest["shift"] = "trainer"
        elif kind == "copy":
            files["train.jsonl"] *= 2
            _changed_lines(files, "train.index.jsonl", lambda rows: rows.append({**rows[0], "row": 2}))
        elif kind == "eos":
            def bad_eos(rows):
                assert 2 in rows[-1]["labels"]
                rows[-1]["labels"][rows[-1]["labels"].index(2)] = 77
            _changed_lines(files, "train.tokens.jsonl", bad_eos)
        elif kind == "pad":
            def bad_pad(rows):
                assert 0 in rows[-1]["attention_mask"]
                rows[-1]["input_ids"][rows[-1]["attention_mask"].index(0)] = 77
            _changed_lines(files, "train.tokens.jsonl", bad_pad)
        elif kind == "neighbor":
            _changed_lines(files, "sources.jsonl", lambda rows: rows[0]["refs"][0].update(bbox=[300, 2, 500, 200]))
        else:
            _changed_lines(files, "sources.jsonl", lambda rows: rows[0]["refs"][0].update(page_index=4))

    _rebuild(source, bad, mutate)
    with pytest.raises(InvalidPackage, match=reason):
        verify(bad, trusted=prepared["trusted"])


def test_T21_missing_page_cannot_be_hidden_by_recounting(tmp_path):
    rows = [unit("A", "Ветки клёна видны издалека.", 1),
            unit("B", "Сиреневая цапля встретила рассвет.", 2),
            unit("C", "Медный барсук нашёл компас.", 3),
            unit("C", "Вишнёвые косточки наполнили кузов.", 4)]
    rows[3]["refs"][0].update(page_index=1, source_sha256=rows[2]["refs"][0]["source_sha256"])
    recipe = dict(profile="clm_v1", pinned=PINNED, seed=42, window=16)
    full = prepare(rows, **recipe)
    truncated = prepare(rows[:3], **recipe)
    export(tmp_path, "truncated", truncated, {"status": "test"}, "test")
    package = tmp_path / "evaluator.zip"
    assert verify(package)["rows"] == 1
    assert len(full["groups"]["test"]) == 2
    with pytest.raises(InvalidPackage, match="RECORD_COVERAGE"):
        verify(package, trusted=full["trusted"])


def test_T21_rehashed_qa_cannot_swap_an_answer_with_its_neighbor(tmp_path):
    facts = [("A", "Лена", "пять", "семь"), ("B", "Галя", "четыре", "две"), ("C", "Катя", "восемь", "десять")]
    rows = []
    for i, (family, person, first, second) in enumerate(facts, 1):
        text = f"{person} собрала {first} яблок и {second} груш."
        start = text.index(first)
        rows.append(unit(family, text, i, {
            "profile": "qa_v1", "question": f"Сколько яблок собрала {person}?",
            "answer": first, "answer_span": [start, start + len(first)],
        }))
    built = prepare(rows, profile="qa_v1", pinned=PINNED, seed=42, window=512)
    export(tmp_path, "qa", built, {"status": "test"}, "test")
    mutant = tmp_path / "qa-swapped.zip"

    def substitute(files, manifest):
        def replace_answer(records):
            record, = records
            start = record["evidence"].index("семь")
            record.update(answer="семь", answer_span=[start, start + len("семь")],
                          target_ids=built["tokenizer"].encode_task("семь", "qa_v1"))
            manifest["counts"]["loss_positions"] = len(record["target_ids"])

        _changed_lines(files, "train.jsonl", replace_answer)
        checksum = hashlib.sha256(files["train.jsonl"].rstrip(b"\n")).hexdigest()
        _changed_lines(files, "train.index.jsonl", lambda records: records[0].update(line_sha256=checksum))

    _rebuild(tmp_path / "train-only.zip", mutant, substitute)
    assert verify(mutant)["rows"] == 1
    with pytest.raises(InvalidPackage, match="CONTENT_MISMATCH"):
        verify(mutant, trusted=built["trusted"])


@pytest.mark.parametrize("profile", ["clm_v1", "mlm_v1", "span_v1"])
@pytest.mark.parametrize("size", [7, 8, 9])
def test_T20_token_window_boundaries(profile, size, tmp_path):
    from src.corpus.release import BlockedRelease

    # In CLM the content and EOS consume one position each. For MLM and Span,
    # the uncorrupted sequence must fit with both boundary tokens.
    suffix_tokens = 1 if profile == "clm_v1" else 2
    rows = [unit(family, character * (size - suffix_tokens), i)
            for i, (family, character) in enumerate(zip(PINNED, "abc", strict=True), 1)]
    recipe = dict(profile=profile, pinned=PINNED, seed=42, window=8,
                  supplied_tokenizer=DictionaryTokenizer([]).artifact())
    if profile != "clm_v1" and size == 9:
        with pytest.raises(BlockedRelease, match="EMPTY_REQUIRED_SPLIT"):
            prepare(rows, **recipe)
        return
    built = prepare(rows, **recipe)
    export(tmp_path, "boundary", built, {"status": "test"}, "test")
    package = tmp_path / "train-only.zip"
    assert verify(package)["rows"] == 1
    if profile == "clm_v1":
        with ZipFile(package) as archive:
            windows = [json.loads(raw) for raw in archive.read("train.tokens.jsonl").splitlines()]
        assert [sum(window["attention_mask"]) for window in windows] == ([size] if size < 9 else [8, 1])


def test_T22_closed_splits_do_not_appear_in_train(data):
    directory, _, _ = data
    with ZipFile(directory / "train-only.zip") as package:
        all_bytes = b"".join(package.read(name) for name in package.namelist())
    assert "Сиреневая цапля".encode() not in all_bytes
    assert "Медный барсук".encode() not in all_bytes
    assert b"sources.jsonl" not in all_bytes


@pytest.mark.parametrize("profile", ["mlm_v1", "span_v1", "ru_norm_v1", "correction_v1", "qa_v1"])
def test_T26_T28_profile_roundtrip(profile, tmp_path):
    source = "В саду растут высокие красивые берёзы."
    task = None
    if profile == "ru_norm_v1":
        source = "У Кати две книги."
        task = {"profile": profile, "input": "У Кати 2 книги.", "surfaces": ["2"]}
    elif profile == "correction_v1":
        task = {"profile": profile, "input": "В саду рстут высокие красивые берёзы.", "operation": "synthetic_typo"}
    elif profile == "qa_v1":
        source = "Лена собрала пять яблок."
        task = {"profile": profile, "question": "Сколько яблок собрала Лена?", "answer": "пять", "answer_span": [13, 17]}
    # The short sources deliberately differ between splits; recipe annotations are fixture input.
    suffixes = (" У берега было тепло.", " Полил сильный дождь.", " Выпал первый снег.")
    rows = [unit(family, source + suffixes[i - 1], i, task) for i, family in enumerate(PINNED, 1)]
    if profile in {"ru_norm_v1", "correction_v1"}:
        for row, suffix in zip(rows, suffixes, strict=True):
            row["task"] = {**task, "input": task["input"] + suffix}
    elif profile == "qa_v1":
        rows = []
        for i, (family, (person, quantity)) in enumerate(zip(PINNED, (
            ("Лена", "пять"), ("Оля", "семь"), ("Катя", "восемь"),
        ), strict=True), 1):
            prefix = f"{person} собрала "
            rows.append(unit(family, prefix + quantity + " яблок.", i, {
                "profile": profile, "question": f"Сколько яблок собрала {person}?", "answer": quantity,
                "answer_span": [len(prefix), len(prefix) + len(quantity)],
            }))
    prepared = prepare(rows, profile=profile, pinned=PINNED, seed=42, window=512)
    result = export(tmp_path, "profile-snapshot", prepared, {"status": "test"}, "test")
    assert all(package["rows"] == 1 for package in result.values())


def test_T29_curriculum_changes_only_order(tmp_path):
    rows = [dict(unit("A", text, i), grade=i) for i, text in enumerate(
        ("Холодный ручей течёт с горы.", "Паруса видны далеко за молом.", "Известняк растворяется в воде."), 1)]
    rows.extend([unit("B", "Сиреневая цапля встретила рассвет.", 4),
                 unit("C", "Медный барсук нашёл компас.", 5)])
    recipe = dict(profile="clm_v1", pinned=PINNED, seed=42, window=16)
    forward = prepare(rows, **recipe, order={"grade": [1, 2, 3]})
    reverse = prepare(rows, **recipe, order={"grade": [3, 2, 1]})
    assert [row["grade"] for _, row in forward["groups"]["train"]] == [1, 2, 3]
    assert forward["groups"]["train"] == reverse["groups"]["train"][::-1]
    assert forward["groups"]["valid"] == reverse["groups"]["valid"]
    assert forward["groups"]["test"] == reverse["groups"]["test"]
    assert forward["split_plan"] == reverse["split_plan"]
    assert forward["fit"] == reverse["fit"]
    budgets = []
    for name, prepared in (("forward", forward), ("reverse", reverse)):
        directory = tmp_path / name
        directory.mkdir()
        export(directory, name, prepared, {"status": "test"}, "test")
        package = verify(directory / "train-only.zip")
        budgets.append(tuple(package[key] for key in ("rows", "tokens", "loss_positions")))
    assert budgets[0] == budgets[1]


def test_T27_school_grades_do_not_become_ordinals(tmp_path):
    rows = [unit(family, f"В школе у меня одни {grade}. " + suffix, i,
                 {"profile": "ru_norm_v1", "input": f"В школе у меня одни {number}. " + suffix,
                  "surfaces": [number]})
            for i, (family, grade, number, suffix) in enumerate(zip(
                PINNED, ("пятёрки", "четвёрки", "тройки"), "543",
                ("Первый урок.", "Полил дождь.", "Выпал снег."), strict=True), 1)]
    bad = unit("A", "В школе у меня одни пятые. Контрольная.", 4,
               {"profile": "ru_norm_v1", "input": "В школе у меня одни 5. Контрольная.", "surfaces": ["5"]})
    built = prepare([*rows, bad], profile="ru_norm_v1", pinned=PINNED, seed=42, window=512)
    assert built["exclusions"][0]["reason"] == "NORMALIZATION_CONTEXT_CHANGED"
    assert [row["restored_text"] for row, _ in built["groups"]["train"]] == [rows[0]["text"]]
    export(tmp_path, "grades", built, {"status": "test"}, "test")
    assert verify(tmp_path / "train-only.zip")["rows"] == 1


def test_clm_training_uses_exported_targets_and_updates_weights(tmp_path):
    import subprocess
    import sys

    import numpy as np

    from src.corpus.train_clm import CausalModel, batches

    texts = ("аб ба аб ба аб ба аб ба аб ба", "аб ба аб ба аб ба аб бы", "медный барсук")
    units = [unit(family, text, i) for i, (family, text) in enumerate(zip(PINNED, texts, strict=True), 1)]
    tokenizer = DictionaryTokenizer([])
    built = prepare(units, profile="clm_v1", pinned=PINNED, seed=42, window=4,
                    supplied_tokenizer=tokenizer.artifact())
    receipt = export(tmp_path, "training-fixture", built, {"status": "test"}, "test")
    train_zip, valid_zip = tmp_path / "train-only.zip", tmp_path / "validation.zip"

    # Compare every input/label used by the trainer to an independently framed document.
    frame = [1, *tokenizer.encode(texts[0]), 2]
    expected = []
    for i, (token, target) in enumerate(zip(frame, frame[1:])):
        history = [0, token] if i % 4 == 0 else frame[i - 1:i + 1]
        expected.append((history, target))
    with ZipFile(train_zip) as package:
        actual = [(context.tolist(), int(label)) for contexts, labels in batches(package, "train", 2, 7)
                  for context, label in zip(contexts, labels, strict=True)]
    assert actual == expected
    assert [label for _, label in actual].count(2) == 1

    checkpoint = tmp_path / "model.npz"
    process = subprocess.run([
        sys.executable, "-m", "src.corpus.train_clm",
        "--train", str(train_zip), "--train-sha256", receipt["train-only"]["sha256"],
        "--validation", str(valid_zip), "--validation-sha256", receipt["validation"]["sha256"],
        "--output", str(checkpoint), "--epochs", "12", "--batch-size", "7", "--context-size", "2",
        "--embedding-size", "10", "--hidden-size", "16", "--learning-rate", "0.15", "--seed", "42",
    ], check=True, capture_output=True, text=True)
    report = json.loads(process.stdout)
    assert report["trained_positions"] == len(expected) * 12
    assert report["content_tokens"] == len(frame) - 2
    assert report["epochs"][-1]["validation"]["loss"] < report["initial_validation"]["loss"]
    initial = CausalModel(report["config"]["vocabulary_size"], 2, 10, 16, 42)
    with np.load(checkpoint, allow_pickle=False) as saved:
        assert json.loads(saved["metadata"].item()) == report
        assert json.loads(saved["tokenizer"].item()) == tokenizer.artifact()
        for name, weights in initial.parameters.items():
            assert saved[name].shape == weights.shape and np.isfinite(saved[name]).all()
            assert not np.array_equal(saved[name], weights)


def test_clm_training_refuses_invalid_packages_and_existing_checkpoint(data):
    from src.corpus.train_clm import train

    directory, prepared, receipts = data
    checkpoint = directory / "model.npz"
    train_zip = directory / "train-only.zip"
    train_sha256 = receipts["train-only"]["sha256"]
    with pytest.raises(InvalidPackage, match="RECEIPT_MISMATCH"):
        train(train_zip, "0" * 64, checkpoint)
    with pytest.raises(InvalidPackage, match="UNEXPECTED_SCOPE"):
        train(directory / "evaluator.zip", receipts["evaluator"]["sha256"], checkpoint)
    with pytest.raises(InvalidPackage, match="UNEXPECTED_SCOPE"):
        train(train_zip, train_sha256, checkpoint, validation_path=train_zip, validation_sha256=train_sha256)

    other = directory / "other"
    other.mkdir()
    other_receipt = export(other, "other-snapshot", prepared, {"status": "test"}, "test")
    with pytest.raises(InvalidPackage, match="VALIDATION_RELEASE_MISMATCH"):
        train(train_zip, train_sha256, checkpoint, validation_path=other / "validation.zip",
              validation_sha256=other_receipt["validation"]["sha256"])
    assert not checkpoint.exists()
    checkpoint.write_bytes(b"previous checkpoint")
    with pytest.raises(FileExistsError):
        train(train_zip, train_sha256, checkpoint)
    assert checkpoint.read_bytes() == b"previous checkpoint"


def test_clm_resume_from_a_periodic_checkpoint_matches_continuous_training(data, monkeypatch):
    import numpy as np

    from src.corpus.clm_checkpoint import load_checkpoint
    from src.corpus.train_clm import CausalModel, train

    directory, _, receipts = data
    train_zip = directory / "train-only.zip"
    sha = receipts["train-only"]["sha256"]
    settings = dict(validation_path=directory / "validation.zip", validation_sha256=receipts["validation"]["sha256"],
                    context_size=2, embedding_size=4, hidden_size=8, batch_size=5, epochs=3, seed=23)
    reference, interrupted, resumed = [directory / f"{name}.npz" for name in ("continuous", "interrupted", "resumed")]
    expected = train(train_zip, sha, reference, **settings)
    per_epoch = expected["epochs"][0]["train"]["batches"]
    original_loss = CausalModel.loss
    steps = 0

    def interrupt_after_update(self, contexts, targets, *, learning_rate=None):
        nonlocal steps
        value = original_loss(self, contexts, targets, learning_rate=learning_rate)
        if learning_rate is not None:
            steps += 1
            if steps == per_epoch + 2:
                raise KeyboardInterrupt
        return value

    with monkeypatch.context() as failure:
        failure.setattr(CausalModel, "loss", interrupt_after_update)
        with pytest.raises(KeyboardInterrupt):
            train(train_zip, sha, interrupted, checkpoint_every_batches=1, **settings)
    state, _, _, _, _, old_hash = load_checkpoint(interrupted)
    assert state["progress"]["batches"] == 1
    assert state["optimizer"]["steps"] == per_epoch + 1
    assert len(state["epochs"]) == 1
    with pytest.raises(ValueError, match="CHECKPOINT_RUN_MISMATCH"):
        train(train_zip, sha, resumed, resume=interrupted, **{**settings, "seed": 24})
    assert not resumed.exists()
    assert train(train_zip, sha, resumed, resume=interrupted, **settings) == expected
    left = load_checkpoint(reference)
    right = load_checkpoint(resumed)
    for expected_weights, resumed_weights in zip(left[2:4], right[2:4], strict=True):
        for name in expected_weights:
            np.testing.assert_array_equal(expected_weights[name], resumed_weights[name])
    assert load_checkpoint(interrupted)[-1] == old_hash


def test_clm_legacy_checkpoint_can_resume_and_closed_evaluation_is_read_only(data):
    import numpy as np

    from src.corpus.clm_checkpoint import LEGACY_SCHEMA, load_checkpoint
    from src.corpus.evaluate_clm import evaluate
    from src.corpus.train_clm import train

    directory, prepared, receipts = data
    train_zip = directory / "train-only.zip"
    sha = receipts["train-only"]["sha256"]
    test = directory / "evaluator.zip"
    test_sha = receipts["evaluator"]["sha256"]
    settings = dict(validation_path=directory / "validation.zip", validation_sha256=receipts["validation"]["sha256"],
                    embedding_size=4, hidden_size=8, batch_size=5)
    output, legacy, resumed = [directory / f"{name}.npz" for name in ("original", "legacy", "resumed")]
    train(train_zip, sha, output, **settings)
    metadata, tokenizer, weights, _, _, checksum = load_checkpoint(output)
    old_metadata = {**metadata, "schema": LEGACY_SCHEMA}
    for key in ("release", "selection", "optimizer", "progress"):
        old_metadata.pop(key)
    np.savez_compressed(legacy, **weights, metadata=json.dumps(old_metadata), tokenizer=json.dumps(tokenizer))
    assert train(train_zip, sha, resumed, resume=legacy, **settings) == metadata
    with pytest.raises(ValueError, match="CHECKPOINT_HASH_MISMATCH"):
        evaluate(output, "0" * 64, test, test_sha)
    with pytest.raises(InvalidPackage, match="UNEXPECTED_SCOPE"):
        evaluate(output, checksum, settings["validation_path"], settings["validation_sha256"])
    other = directory / "other"
    other.mkdir()
    other_receipt = export(other, "different", prepared, {"status": "test"}, "test")
    with pytest.raises(InvalidPackage, match="TEST_RELEASE_MISMATCH"):
        evaluate(output, checksum, other / "evaluator.zip", other_receipt["evaluator"]["sha256"])
    result = evaluate(output, checksum, test, test_sha)
    assert result["checkpoint_sha256"] == load_checkpoint(output)[-1] == checksum
    assert result["selection"] == metadata["selection"]
    assert result["loss_positions"] == receipts["evaluator"]["loss_positions"]
    assert set(result["baseline"]) == {"name", "loss"}
