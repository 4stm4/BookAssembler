"""Offline source bytes through the corpus HTTP API and real PyJobKit."""

import hashlib
import json
import shutil
import subprocess
import sys
import time
import zipfile
from io import BytesIO
from pathlib import Path
from random import Random
from threading import Event

import numpy as np
import pymupdf as fitz
from fastapi.testclient import TestClient

from src.api.app import create_app

OPERATOR = {"X-KAE-Corpus-Token": "test-corpus-operator"}
TRAINER = {"X-KAE-Corpus-Token": "test-corpus-trainer"}
EVALUATOR = {"X-KAE-Corpus-Token": "test-corpus-evaluator"}
VALIDATOR = {"X-KAE-Corpus-Token": "test-corpus-validator"}
PREFIX = "/api/v1/corpora"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def pdf(path, pages, width=500):
    with fitz.open() as document:
        for lines in pages:
            page = document.new_page(width=width, height=700)
            for y, text in lines:
                page.insert_text((55, y), text, fontname="corpusfont", fontfile=FONT, fontsize=15)
        document.save(path)


def djvu_from_pdf(source, target, texts, work):
    pages = []
    with fitz.open(source) as document:
        for i, (page, text) in enumerate(zip(document, texts, strict=True)):
            pixmap = page.get_pixmap()
            raster = work / f"{target.stem}-{i}.ppm"
            pixmap.save(raster)
            rendered = work / f"{target.stem}-{i}.djvu"
            subprocess.run(["c44", str(raster), str(rendered)], check=True, capture_output=True)
            layer = work / f"page-{i}.txt"
            layer.write_text(f'(page 0 0 500 700 (line 55 550 425 580 "{text}"))', encoding="utf-8")
            subprocess.run(["djvused", "-s", "-e", f"select 1; set-txt {layer}", str(rendered)],
                           check=True, capture_output=True)
            pages.append(rendered)
    if len(pages) == 1:
        shutil.copyfile(pages[0], target)
    else:
        subprocess.run(["djvm", "-c", str(target), *map(str, pages)], check=True, capture_output=True)


def configure(monkeypatch, tmp_path, roots):
    monkeypatch.setenv("KAE_DATA_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("KAE_SSD_PATH", str(tmp_path / "state" / "ssd"))
    monkeypatch.setenv("KAE_CORPUS_ROOTS", json.dumps({key: str(path) for key, path in roots.items()}))
    monkeypatch.setenv("KAE_CORPUS_OPERATOR_TOKEN", OPERATOR["X-KAE-Corpus-Token"])
    monkeypatch.setenv("KAE_CORPUS_EVALUATOR_TOKEN", EVALUATOR["X-KAE-Corpus-Token"])
    monkeypatch.setenv("KAE_CORPUS_TRAINER_TOKEN", TRAINER["X-KAE-Corpus-Token"])
    monkeypatch.setenv("KAE_CORPUS_VALIDATOR_TOKEN", VALIDATOR["X-KAE-Corpus-Token"])
    monkeypatch.setenv("KAE_PYJOBKIT_BACKEND", "memory")
    monkeypatch.setenv("KAE_PYJOBKIT_CONCURRENCY", "1")
    monkeypatch.setenv("KAE_PLUGINS_DIR", "")


def wait(client, route, expected, timeout=100):
    limit = time.monotonic() + timeout
    while time.monotonic() < limit:
        response = client.get(PREFIX + route, headers=OPERATOR)
        assert response.status_code == 200
        item = response.json()
        if item["status"] in expected:
            return item
        assert item["status"] not in {"failed", "cancelled"}, item
        time.sleep(0.08)
    raise AssertionError(f"{route} did not reach {expected}: {item}")


def sent_inventory(client, request_id, ids, previous=None):
    response = client.post(PREFIX + "/inventories", headers=OPERATOR,
                           json={"request_id": request_id, "roots": ids, "previous_inventory_id": previous})
    assert response.status_code == 202, response.text
    return wait(client, "/inventories/" + response.json()["inventory_id"], {"ready"})


def single_run(client, inventory, request_id, **recipe):
    sha, = inventory["result"]["blobs"]
    started = client.post(PREFIX + "/runs", headers=OPERATOR, json={
        "request_id": request_id, "inventory_id": inventory["id"],
        "selection": [{"sha256": sha, "family_id": "fixture"}],
        **recipe,
    })
    assert started.status_code == 202, started.text
    return f"/runs/{started.json()['run_id']}"


def raster_fixture(path):
    with fitz.open() as source, fitz.open() as raster:
        page = source.new_page(width=500, height=700)
        page.insert_text((55, 100), "Красная лодка стоит у берега.",
                         fontname="corpusfont", fontfile=FONT, fontsize=18)
        target = raster.new_page(width=500, height=700)
        target.insert_image(target.rect, pixmap=page.get_pixmap(matrix=fitz.Matrix(2, 2)))
        raster.save(path)


def test_T02_T06_T10_unavailable_ocr_audit_retry_and_cache(tmp_path, monkeypatch):
    from src.corpus import extract

    root = tmp_path / "root"
    root.mkdir()
    original = root / "Скан.pdf"
    raster_fixture(original)
    configure(monkeypatch, tmp_path, {"fixture": root})
    find = shutil.which("tesseract")
    assert find
    unavailable = True
    calls = []
    real_run = subprocess.run
    real_analyze = extract.CorpusOCR.run
    rollback = False

    def execute(args, **kwargs):
        if args[0] == "tesseract":
            calls.append(args)
            if unavailable:
                raise FileNotFoundError("fixture provider missing")
        return real_run(args, **kwargs)

    def recognize(self, doc, rg, kg, context=None):
        real_analyze(self, doc, rg, kg, context)
        if rollback:
            raise ValueError("fixture rollback after OCR")

    monkeypatch.setattr(extract.subprocess, "run", execute)
    monkeypatch.setattr(extract.CorpusOCR, "run", recognize)
    with TestClient(create_app()) as client:
        initial = sent_inventory(client, "unavailable", ["fixture"])
        route = single_run(client, initial, "retry")
        wait(client, route, {"reviewing"})
        attempt, = client.get(PREFIX + route + "/attempts", headers=OPERATOR).json()["items"]
        assert attempt["status"] == "failed"
        evidence, = attempt["ocr"]
        assert evidence["status"] == "unavailable" and evidence["error"] == "FileNotFoundError"
        assert len(evidence["image_sha256"]) == 64 and attempt["page_index"] == 0
        assert not client.get(PREFIX + route + "/pages?status=blank", headers=OPERATOR).json()["total"]
        failed = client.get(PREFIX + route + "/pages?status=failed", headers=OPERATOR).json()
        source = failed["items"][0]["source_sha256"]
        decision = {"expected_revision": failed["revision"], "disposition": "visual_only",
                    "reviewer": "fixture", "reason": "Attempt to hide provider error", "confirmed_against_image": True}
        protected = client.post(PREFIX + route + f"/pages/{source}/0/review", headers=OPERATOR, json=decision)
        assert protected.status_code == 409 and protected.json()["detail"] == "PAGE_REQUIRES_REPROCESSING"
        assert client.post(PREFIX + route + "/validate", headers=OPERATOR).status_code == 202
        blocked = wait(client, route, {"blocked"})
        assert blocked["quality"]["checks"]["G02"]["reason"] == "INCOMPLETE_PAGE_COVERAGE"

        unavailable = False
        rollback = True
        assert client.post(PREFIX + route + "/resume", headers=OPERATOR).status_code == 202
        wait(client, route, {"reviewing"})
        assert "Красная лодка" not in client.get(PREFIX + route + "/issues", headers=OPERATOR).text
        rollback = False
        assert client.post(PREFIX + route + "/resume", headers=OPERATOR).status_code == 202
        wait(client, route, {"reviewing"})
        first, second, third = client.get(PREFIX + route + "/attempts", headers=OPERATOR).json()["items"]
        assert first == attempt
        assert second["status"] == "failed"
        error = "ValueError: fixture rollback after OCR"
        assert any((stage == "OCRAnalyzer" and detail == error)
                   or (stage == "page" and f"OCRAnalyzer: {error}" in detail)
                   for stage, detail in second["failures"]), second["failures"]
        assert third["status"] != "failed" and third["ocr"][0]["image_sha256"] == evidence["image_sha256"]

        shutil.copyfile(original, root / "Та же книга.pdf")
        updated = sent_inventory(client, "alias", ["fixture"], initial["id"])
        assert updated["result"]["counts"]["paths"] == 2
        assert updated["result"]["counts"]["unique_blobs"] == 1
        reused = single_run(client, updated, "cached-scan", vocabulary_size=293)
        wait(client, reused, {"reviewing"})
        assert len(calls) == 3
        fresh_units = client.get(PREFIX + route + "/issues", headers=OPERATOR).json()["items"]
        cached_units = client.get(PREFIX + reused + "/issues", headers=OPERATOR).json()["items"]
        assert cached_units == fresh_units
        assert sum("Красная лодка стоит у берега." in row["text"] for row in cached_units) == 1


def test_T11_T12_ocr_pause_restart_and_late_cancellation(tmp_path, monkeypatch):
    from src.api import corpora

    root = tmp_path / "root"
    root.mkdir()
    raster = tmp_path / "raster.pdf"
    raster_fixture(raster)
    with fitz.open() as book, fitz.open(raster) as image:
        for _ in range(3):
            book.insert_pdf(image)
        book.save(root / "Три листа.pdf")
    pdf(root / "valid.pdf", [[(140, "Ласточки кружат над крышей.")]])
    pdf(root / "test.pdf", [[(140, "Дождевые капли блестели на стекле.")]])
    configure(monkeypatch, tmp_path, {"fixture": root})
    monkeypatch.setenv("KAE_CORPUS_BUILD_REVISION", "interrupted")
    real_extract = corpora.extract_page
    started, continue_page = Event(), Event()
    held_page = 1
    calls = []
    raster_hash = ""

    def process(source, fmt, sha, index, view, serialize):
        if sha != raster_hash:
            return real_extract(source, fmt, sha, index, view, serialize)
        calls.append(index)
        extracted = real_extract(source, fmt, sha, index, view, serialize)
        if index == held_page:
            started.set()
            assert continue_page.wait(30)
        return extracted

    monkeypatch.setattr(corpora, "extract_page", process)

    def start_case(client, name):
        response = client.post(PREFIX + "/runs", headers=OPERATOR, json={
            "request_id": name, "inventory_id": initial["id"], "selection": selection,
            "pinned": {entry["family_id"]: entry["family_id"] for entry in selection},
        })
        assert response.status_code == 202, response.text
        return f"/runs/{response.json()['run_id']}"

    def diagnostic(client, route):
        assert client.post(PREFIX + route + "/validate", headers=OPERATOR).status_code == 202
        quality = wait(client, route, {"blocked"})["quality"]
        assert quality["blocked_reasons"] == ["GOLD_INSUFFICIENT"]
        return quality["packages"]

    with TestClient(create_app()) as client:
        initial = sent_inventory(client, "interrupted", ["fixture"])
        hashes = {paths[0]["relative_path"]: sha for sha, paths in initial["result"]["blobs"].items()}
        raster_hash = hashes["Три листа.pdf"]
        selection = [{"sha256": hashes[name], "family_id": split} for name, split in (
            ("Три листа.pdf", "train"), ("valid.pdf", "valid"), ("test.pdf", "test"),
        )]
        route = start_case(client, "paused")
        try:
            assert started.wait(25)
            assert client.post(PREFIX + route + "/pause", headers=OPERATOR).json()["status"] == "pausing"
        finally:
            continue_page.set()
        paused = wait(client, route, {"paused"})
        assert paused["counts"]["processed_pages"] == 2
    assert calls == [0, 1]

    held_page = None
    with TestClient(create_app()) as client:
        assert client.get(PREFIX + route, headers=OPERATOR).json()["status"] == "paused"
        assert client.post(PREFIX + route + "/resume", headers=OPERATOR).status_code == 202
        wait(client, route, {"reviewing"})
        resumed = client.get(PREFIX + route + "/issues", headers=OPERATOR).json()["items"]
        resumed_packages = diagnostic(client, route)
    assert calls == [0, 1, 2]

    with monkeypatch.context() as cold_cache:
        cold_cache.setattr(corpora.Store, "cached_page", lambda *_: None)
        with TestClient(create_app()) as client:
            uninterrupted = start_case(client, "uninterrupted")
            wait(client, uninterrupted, {"reviewing"})
            assert client.get(PREFIX + uninterrupted + "/issues", headers=OPERATOR).json()["items"] == resumed
            assert diagnostic(client, uninterrupted) == resumed_packages
    assert calls == [0, 1, 2, 0, 1, 2]

    monkeypatch.setenv("KAE_CORPUS_BUILD_REVISION", "cancelled")
    started.clear()
    continue_page.clear()
    held_page = 1
    with TestClient(create_app()) as client:
        cancelled = start_case(client, "cancelled")
        try:
            assert started.wait(25)
            assert client.post(PREFIX + cancelled + "/cancel", headers=OPERATOR).json()["status"] == "cancelled"
        finally:
            continue_page.set()
        following = start_case(client, "following")
        wait(client, following, {"reviewing"})
        result = client.get(PREFIX + cancelled, headers=OPERATOR).json()
        assert result["status"] == "cancelled" and result["counts"]["processed_pages"] == 1
        assert [row["page_index"] for row in client.get(
            PREFIX + cancelled + "/attempts", headers=OPERATOR).json()["items"]] == [0]
        assert client.get(PREFIX + following + "/issues", headers=OPERATOR).json()["items"] == resumed
    assert calls == [0, 1, 2, 0, 1, 2, 0, 1, 1, 2]


def test_T01_T16_T22_T23_release_requires_every_control_page(tmp_path, monkeypatch):
    from src.api import corpora
    from src.corpus.reader import verify
    from src.corpus.storage import Store

    root = tmp_path / "root"
    root.mkdir()
    splits = {"work-train": "train", "work-valid": "valid", "work-test": "test"}
    markers = dict(zip(splits, ("A field guide to ferns", "Сиреневая цапля встретила рассвет",
                               "Медный барсук нашёл янтарный компас"), strict=True))
    rng = Random(23)
    known = {}
    missing_text = "Непрочитанный абзац. " * 8
    for family, marker in markers.items():
        texts = [
            [marker + " " + " ".join("".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=7))
                                     for _ in range(10)) + "." for _ in range(4)]
            for _ in range(10)
        ]
        known[family] = texts
        printed = [list(zip((70, 225, 380, 535), page, strict=True)) for page in texts]
        if family == "work-train":
            printed[0].append((620, missing_text.strip()))
        pdf(root / (family + ".pdf"), printed, width=1600)
    extract = corpora.extract_page
    omitted = {}

    def skip_paragraph(path, fmt, sha, index, view, serialize):
        page = extract(path, fmt, sha, index, view, serialize)
        for row in page["units"][:]:
            if row["text"].startswith("Непрочитанный абзац."):
                omitted.update(row["refs"][0])
                assert row["text"] == missing_text.strip()
                page["units"].remove(row)
        return page

    monkeypatch.setattr(corpora, "extract_page", skip_paragraph)
    configure(monkeypatch, tmp_path, {"fixture": root})

    def create_and_validate(client, route):
        assert client.post(PREFIX + route + "/validate", headers=OPERATOR).status_code == 202
        return wait(client, route, {"ready", "blocked"})

    def publish(client, route, state):
        return client.post(PREFIX + route + "/releases", headers=EVALUATOR, json={
            "snapshot_id": state["quality"]["snapshot_id"], "expected_revision": state["revision"],
            "policy_sha256": state["quality"]["policy_sha256"],
        })

    previous_packages = None
    for concurrency in (1, 3):
        configure(monkeypatch, tmp_path / f"workers-{concurrency}", {"fixture": root})
        monkeypatch.setenv("KAE_PYJOBKIT_CONCURRENCY", str(concurrency))
        with TestClient(create_app()) as client:
            scanned = sent_inventory(client, "control-pages", ["fixture"])
            config = {"request_id": f"release-workers-{concurrency}", "inventory_id": scanned["id"],
                      "selection": [{"sha256": sha, "family_id": Path(paths[0]["relative_path"]).stem,
                                     "assessment_pages": list(range(10))}
                                    for sha, paths in scanned["result"]["blobs"].items()],
                      "pinned": splits, "window": 63}
            response = client.post(PREFIX + "/runs", headers=OPERATOR, json=config)
            assert response.status_code == 202
            route = f"/runs/{response.json()['run_id']}"
            wait(client, route, {"reviewing"})
            queue = client.get(PREFIX + route + "/assessment?limit=120", headers=EVALUATOR).json()
            assert queue["total"] == 120
            assert set(queue["items"][0]) == {"unit_id", "family_id", "refs"}
            assert all(marker not in json.dumps(queue, ensure_ascii=False) for marker in markers.values())
            assert client.get(PREFIX + route + "/assessment", headers=TRAINER).status_code == 403
            revision = queue["revision"]
            categories = ("numbers", "formula", "orthography", "negation", "layout")
            ordered = sorted(queue["items"], key=lambda row: (row["family_id"], row["refs"][0]["page_index"],
                                                              row["refs"][0]["bbox"][1]))
            assessment = []
            for ordinal, row in enumerate(ordered):
                assessments_page = row["refs"][0]["page_index"]
                assessment.append({"unit_id": row["unit_id"], "reviewer": "fixture-gold",
                                   "text": known[row["family_id"]][assessments_page][ordinal % 4],
                                   "critical_kind": categories[ordinal % len(categories)], "critical_exact": True})
            for ordinal, body in enumerate(assessment):
                if ordinal == 116:
                    blank = client.post(PREFIX + route + "/gold", headers=EVALUATOR,
                                        json={**body, "expected_revision": revision, "text": "", "critical_kind": None})
                    assert blank.status_code == 200
                    revision = blank.json()["revision"]
                if concurrency == 1 and ordinal == 116:
                    stopped = create_and_validate(client, route)
                    assert stopped["status"] == "blocked"
                    evidence = stopped["quality"]["evidence"]
                    assert evidence["control_pages"] == 29 and evidence["required_pages"] == 30
                    assert evidence["missing_control_pages"] == [
                        {key: ordered[ordinal]["refs"][0][key] for key in ("source_sha256", "page_index")}
                    ]
                    assert evidence["micro"][1] >= 10000 and evidence["micro"][0] == len(body["text"])
                    assert min(evidence["critical"].values()) >= 20
                    assert stopped["quality"]["checks"]["G09"]["reason"] == "GOLD_INSUFFICIENT"
                    assert publish(client, route, stopped).status_code == 409
                edited = client.post(PREFIX + route + "/gold", headers=EVALUATOR,
                                     json={**body, "expected_revision": revision})
                assert edited.status_code == 200, edited.text
                revision = edited.json()["revision"]
            same_reviewer = client.post(PREFIX + route + "/reviews", headers=OPERATOR, json={
                "unit_id": assessment[0]["unit_id"], "expected_revision": revision, "action": "accept",
                "reviewer": " FIXTURE-GOLD ", "reason": "Simulate editor reusing evaluator identity",
                "confirmed_against_image": True,
            })
            assert same_reviewer.status_code == 409
            assert same_reviewer.json()["detail"] == "GOLD_REVIEWER_NOT_INDEPENDENT"
            ready = create_and_validate(client, route)
            assert ready["status"] == "ready", ready["quality"]
            published = publish(client, route, ready)
            assert published.status_code in {200, 201}, published.text
            material = published.json()
            snapshots = {}
            for scope, headers, expected in (("train-only", TRAINER, ["work-train"]),
                                             ("validation", VALIDATOR, ["work-valid"]),
                                             ("evaluator", EVALUATOR, ["work-test"])):
                url = PREFIX + f"/releases/{material['release_id']}/download?scope={scope}"
                response = client.get(url, headers=headers)
                assert response.status_code == 200 and response.content.startswith(b"PK")
                if scope != "train-only":
                    assert client.get(url, headers=TRAINER).status_code == 403
                archive = tmp_path / f"{scope}-{concurrency}.zip"
                archive.write_bytes(response.content)
                assert verify(archive, receipt_sha256=material["files"][scope]["sha256"])["rows"]
                snapshots[scope] = response.content
                with zipfile.ZipFile(BytesIO(response.content)) as package:
                    contents = "\n".join(package.read(name).decode("utf-8") for name in package.namelist())
                for family in splits:
                    if family in expected:
                        assert markers[family] in contents
                    else:
                        assert markers[family] not in contents
            if previous_packages is not None:
                assert snapshots == previous_packages
            previous_packages = snapshots

            if concurrency == 1:
                # Train and evaluate only the bytes delivered by the three role-scoped routes.
                receipt = material["files"]
                partial = tmp_path / "interrupted.npz"
                completed = tmp_path / "completed.npz"
                command = [
                    sys.executable, "-m", "src.corpus.train_clm",
                    "--train", str(tmp_path / "train-only-1.zip"), "--train-sha256", receipt["train-only"]["sha256"],
                    "--validation", str(tmp_path / "validation-1.zip"), "--validation-sha256", receipt["validation"]["sha256"],
                    "--epochs", "2", "--batch-size", "128", "--embedding-size", "4", "--hidden-size", "8",
                ]
                stopped = json.loads(subprocess.check_output(
                    [*command, "--output", str(partial), "--stop-after-batches", "2"], timeout=40,
                ))
                assert stopped["progress"]["batches"] == 2 and stopped["trained_positions"] == 256
                trained = json.loads(subprocess.check_output(
                    [*command, "--output", str(completed), "--resume", str(partial)], timeout=40,
                ))
                assert trained["trained_positions"] == 2 * receipt["train-only"]["loss_positions"]
                with completed.open("rb") as stream:
                    checkpoint_sha = hashlib.file_digest(stream, "sha256").hexdigest()
                evaluation = json.loads(subprocess.check_output([
                    sys.executable, "-m", "src.corpus.evaluate_clm",
                    "--checkpoint", str(completed), "--checkpoint-sha256", checkpoint_sha,
                    "--test", str(tmp_path / "evaluator-1.zip"), "--test-sha256", receipt["evaluator"]["sha256"],
                ], timeout=40))
                assert evaluation["snapshot_id"] == material["release_id"]
                assert evaluation["checkpoint_sha256"] == checkpoint_sha
                assert evaluation["test_sha256"] == receipt["evaluator"]["sha256"]
                assert evaluation["loss_positions"] == receipt["evaluator"]["loss_positions"]
                assert evaluation["selection"] == trained["selection"]
                assert evaluation["selection"]["validation_loss"] == min(
                    row["validation"]["loss"] for row in trained["epochs"]
                )
                assert np.isfinite([evaluation["loss"], evaluation["baseline"]["loss"]]).all()

                # A failed commit must leave the previous release live and the orphan hidden.
                notes = {"run_id": route.rsplit("/", 1)[-1], "source_revision": ready["revision"],
                         "reviewer": "fixture", "page_notes": {
                             f"{omitted['source_sha256']}:{omitted['page_index']}": "Second revision checked",
                         }}
                changed = client.post(PREFIX + route + "/review-batch", headers=OPERATOR, json=notes)
                assert changed.status_code == 200, changed.text
                candidate = create_and_validate(client, route)
                new_id = candidate["quality"]["snapshot_id"]
                assert new_id != material["release_id"]
                new_base = PREFIX + f"/releases/{new_id}"
                known_base = PREFIX + f"/releases/{material['release_id']}/download"
                with monkeypatch.context() as interrupted:
                    def fail_commit(*_):
                        raise OSError("fixture failed between ZIP and commit")

                    interrupted.setattr(Store, "record_publication", staticmethod(fail_commit))
                    failed = publish(client, route, candidate)
                    assert failed.status_code == 409, failed.text
                orphan = tmp_path / "workers-1" / "state" / "corpus" / "releases" / new_id
                assert (orphan / "train-only.zip").is_file()
                # Simulate an older committed release recorded only in SQLite split history.
                with Store(orphan.parent.parent).transaction() as db:
                    db.execute("DELETE FROM publication WHERE id=?", (material["release_id"],))
                with TestClient(create_app()) as restarted:
                    assert restarted.get(new_base + "/download", headers=TRAINER).status_code == 404
                    assert restarted.get(new_base + "/records/any/sources", headers=EVALUATOR).status_code == 404
                    assert restarted.get(known_base, headers=TRAINER).content == snapshots["train-only"]
                    retried = publish(restarted, route, candidate)
                    assert retried.status_code == 201, retried.text
                    assert retried.json()["files"] == candidate["quality"]["packages"]
                    assert publish(restarted, route, candidate).status_code == 200
                    disk = orphan / "train-only.zip"
                    disk.write_bytes(disk.read_bytes() + b"modified")
                    assert restarted.get(new_base + "/download", headers=TRAINER).status_code == 409

                # A paragraph absent from all OCR rows still enters the independent denominator.
                missing = client.post(PREFIX + route + "/gold/regions", headers=EVALUATOR, json={
                    "expected_revision": candidate["revision"], "reviewer": "independent-reader",
                    "source_sha256": omitted["source_sha256"], "page_index": omitted["page_index"],
                    "bbox": omitted["bbox"], "text": missing_text.strip(), "confirmed_against_image": True,
                })
                assert missing.status_code == 200, missing.text
                blocked = create_and_validate(client, route)
                assert blocked["status"] == "blocked"
                evidence = blocked["quality"]["evidence"]
                assert len(evidence["missing_regions"]) == 1 and evidence["control_pages"] == 30
                assert evidence["micro"][0] == len(missing_text.strip())
                assert evidence["retained"]["work-train"] == [40, 41]
                assert blocked["quality"]["checks"]["G09"]["reason"] in {"CER_HIGH", "GROUP_CER_HIGH"}
                assert publish(client, route, blocked).status_code == 409


def test_T28_changed_annotation_is_validated_again(tmp_path, monkeypatch):
    root = tmp_path / "root"
    root.mkdir()
    evidence = {"train": "В главе 3 Лена собрала семь яблок.",
                "valid": "В главе 7 Галя сорвала четыре груши.",
                "test": "В главе 9 Юра нашёл пять грибов."}
    for family, value in evidence.items():
        pdf(root / f"{family}.pdf", [[(140, value)]])
    configure(monkeypatch, tmp_path, {"fixture": root})
    with TestClient(create_app()) as client:
        scanned = sent_inventory(client, "profile-annotation", ["fixture"])
        selection = [{"sha256": sha, "family_id": Path(paths[0]["relative_path"]).stem}
                     for sha, paths in scanned["result"]["blobs"].items()]
        qa = {
            "train": ("Сколько яблок собрала Лена в главе 3?", "семь"),
            "valid": ("Сколько груш сорвала Галя в главе 7?", "четыре"),
            "test": ("Сколько грибов нашёл Юра в главе 9?", "пять"),
        }
        for profile in ("qa_v1", "correction_v1"):
            response = client.post(PREFIX + "/runs", headers=OPERATOR, json={
                "request_id": profile, "inventory_id": scanned["id"], "selection": selection,
                "pinned": {split: split for split in evidence}, "profile_id": profile,
            })
            assert response.status_code == 202, response.text
            route = f"/runs/{response.json()['run_id']}"
            wait(client, route, {"reviewing"})

            def review(family, task, *, expected=200, text=None):
                issues = client.get(PREFIX + route + "/issues", headers=OPERATOR).json()
                item, = [r for r in issues["items"] if r["family_id"] == family and r["reason"] is None]
                result = client.post(PREFIX + route + "/reviews", headers=OPERATOR, json={
                    "unit_id": item["unit_id"], "expected_revision": issues["revision"],
                    "reviewer": "fixture-editor", "reason": "Synthetic profile check",
                    "action": "correct" if text is not None else "accept", "text": text,
                    "confirmed_against_image": True, "task": {"profile": profile, **task},
                })
                assert result.status_code == expected, result.text

            for family, value in evidence.items():
                question, answer = qa[family]
                start = value.index(answer)
                task = ({"question": question, "answer": answer, "answer_span": [start, start + len(answer)]}
                        if profile == "qa_v1" else {"input": value.replace("главе", "глве"), "operation": "synthetic_typo"})
                review(family, task)
            examples = client.get(PREFIX + route + "/examples", headers=OPERATOR)
            assert examples.status_code == 200, examples.text
            original, = examples.json()["items"]
            if profile == "qa_v1":
                assert original["answer"] == "семь"
                for question in ("Сколько яблок собрала Лена в главе 4?", "Сколько яблок собрала Марина в главе 3?"):
                    review("train", {"question": question, "answer": original["answer"],
                                     "answer_span": original["answer_span"]})
                    rejected = client.get(PREFIX + route + "/examples", headers=OPERATOR)
                    assert rejected.status_code == 409 and rejected.json()["detail"] == "EMPTY_REQUIRED_SPLIT"
            else:
                assert original["target"] == evidence["train"]
                review("train", {"input": original["input"], "operation": "synthetic_typo"},
                       text="Вставьте букву. В главе 3 Л_на собрала семь яблок.")
                rejected = client.get(PREFIX + route + "/examples", headers=OPERATOR)
                assert rejected.status_code == 409 and rejected.json()["detail"] == "EMPTY_REQUIRED_SPLIT"


def test_worksheet_preview_atomic_replay_and_named_reviewers(tmp_path, monkeypatch):
    from src.api import corpora

    root = tmp_path / "root"
    root.mkdir()
    text = "Лена заказала в библиотеке новый атлас."
    pdf(root / "Маршрут.pdf", [[(90, text)], [(90, "Иллюстрация")]])
    configure(monkeypatch, tmp_path, {"fixture": root})
    monkeypatch.setenv("KAE_CORPUS_REVIEW_CREDENTIALS", json.dumps({
        "operator": {"worker": "fixture-worker", "reviewer": "fixture-same-operator"},
        "evaluator": {"reviewer": "fixture-reviewer"},
    }))
    operator = {"X-KAE-Corpus-Token": "fixture-worker"}
    evaluator = {"X-KAE-Corpus-Token": "fixture-reviewer"}
    same_operator = {"X-KAE-Corpus-Token": "fixture-same-operator"}
    extract = corpora.extract_page

    def blank_ocr(path, fmt, sha, index, view, serialize):
        page = extract(path, fmt, sha, index, view, serialize)
        if index == 1:
            page.update(status="failed", units=[], ocr=[{"status": "unreadable"}])
        return page

    monkeypatch.setattr(corpora, "extract_page", blank_ocr)
    with TestClient(create_app()) as client:
        scanned = sent_inventory(client, "worksheet-source", ["fixture"])
        sha, = scanned["result"]["blobs"]
        response = client.post(PREFIX + "/runs", headers=operator, json={
            "request_id": "worksheet-run", "inventory_id": scanned["id"],
            "selection": [{"sha256": sha, "family_id": "fixture", "assessment_pages": [0]}],
        })
        assert response.status_code == 202, response.text
        run_id = response.json()["run_id"]
        route = f"/runs/{run_id}"
        wait(client, route, {"reviewing"})
        queue = client.get(PREFIX + route + "/assessment", headers=evaluator).json()
        block, = queue["items"]
        revision = queue["revision"]
        unit = block["unit_id"]
        by_key = f"{sha}:0"
        next_page = f"{sha}:1"
        worksheet = {
            "run_id": run_id, "source_revision": revision, "reviewer": "Имя в форме",
            "request_id": "fixture-worksheet-1",
            "maps": {next_page: {"disposition": "visual_only", "note": "На скане только иллюстрация"}},
            "page_notes": {by_key: "Заметка о сверке"},
            "gold": {unit: {"page_id": by_key, "text": text, "category": "", "confirmed": True}},
        }
        batch = PREFIX + route + "/review-batch"
        assert client.get(PREFIX + route + "/issues", headers=evaluator).status_code == 403
        assert client.get(PREFIX + route + f"/pages/{sha}/0", headers=evaluator).status_code == 200
        assert client.post(batch, headers=operator, json=worksheet).status_code == 403
        assert client.post(batch, headers=EVALUATOR, json=worksheet).status_code == 403

        preview = client.post(batch + "?preview=true", headers=evaluator, json=worksheet)
        assert preview.status_code == 200, preview.text
        assert preview.json() == {"revision": revision + 1, "decisions": 3, "preview": True, "replayed": False}
        bad = {**worksheet, "gold": {unit: {**worksheet["gold"][unit], "page_id": next_page}}}
        wrong_page = client.post(batch, headers=evaluator, json=bad)
        assert wrong_page.status_code == 409 and wrong_page.json()["detail"] == "GOLD_PAGE_MISMATCH"
        assert client.get(PREFIX + route, headers=operator).json()["revision"] == revision
        assert client.get(PREFIX + route + "/pages?status=failed", headers=operator).json()["total"] == 1
        assert client.get(PREFIX + route + "/assessment", headers=evaluator).json()["total"] == 1

        applied = client.post(batch, headers=evaluator, json=worksheet)
        assert applied.status_code == 200, applied.text
        assert applied.json() == {**preview.json(), "preview": False}
        assert client.post(batch, headers=evaluator, json=worksheet).json() == {**applied.json(), "replayed": True}
        reused = client.post(batch, headers=evaluator, json=bad)
        assert reused.status_code == 409 and reused.json()["detail"] == "REVIEW_BATCH_ID_REUSED"
        stale = client.post(batch, headers=evaluator, json={**worksheet, "request_id": "another-id"})
        assert stale.status_code == 409 and stale.json()["detail"] == "REVISION_CHANGED"
        assert client.get(PREFIX + route + "/pages?status=failed", headers=operator).json()["total"] == 0
        pages = client.get(PREFIX + route + "/pages", headers=operator).json()["items"]
        assert pages[0]["review_notes"][0]["reviewer_id"] == "reviewer"
        assert pages[1]["human_page_review"]["reviewer_id"] == "reviewer"
        editorial = {"run_id": run_id, "source_revision": revision + 1, "reviewer": "Подпись изменена",
                     "reviews": [{"unit_id": unit, "action": "accept", "reason": "Проверено",
                                  "confirmed_against_image": True}]}
        self_review = client.post(batch, headers=same_operator, json=editorial)
        assert self_review.status_code == 409 and self_review.json()["detail"] == "GOLD_REVIEWER_NOT_INDEPENDENT"
        independent = client.post(batch, headers=operator, json=editorial)
        assert independent.status_code == 200, independent.text


def test_worksheet_imports_a_gold_region_over_two_extracted_blocks(tmp_path, monkeypatch):
    root = tmp_path / "books"
    root.mkdir()
    first = "Первую строку напечатали на контрольном листе."
    second = "Вторую строку поместили ниже первого абзаца."
    outside = "Соседний абзац находится вне эталонной рамки."
    pdf(root / "Лист.pdf", [[(100, first), (260, second), (420, outside)]])
    configure(monkeypatch, tmp_path, {"fixture": root})
    with TestClient(create_app()) as client:
        inventory = sent_inventory(client, "regional-inventory", ["fixture"])
        sha, = inventory["result"]["blobs"]
        created = client.post(PREFIX + "/runs", headers=OPERATOR, json={
            "request_id": "regional-run", "inventory_id": inventory["id"],
            "selection": [{"sha256": sha, "family_id": "fixture", "assessment_pages": [0]}],
        })
        assert created.status_code == 202, created.text
        run_id = created.json()["run_id"]
        route = f"/runs/{run_id}"
        wait(client, route, {"reviewing"})
        assessment = PREFIX + route + "/assessment"
        queue = client.get(assessment, headers=EVALUATOR).json()
        inside, below, outside_block = sorted(queue["items"], key=lambda row: row["refs"][0]["bbox"][1])
        boxes = [row["refs"][0]["bbox"] for row in (inside, below)]
        region = {
            "source_sha256": sha, "page_index": 0, "confirmed_against_image": True,
            "bbox": [min(b[0] for b in boxes), min(b[1] for b in boxes),
                     max(b[2] for b in boxes), max(b[3] for b in boxes)],
            "text": first + "\n" + second[:-1] + "!", "critical_kind": "layout",
        }
        batch = PREFIX + route + "/review-batch"
        body = {"run_id": run_id, "source_revision": queue["revision"], "reviewer": "fixture-reader",
                "request_id": "regional-fixture", "regions": [region]}

        assert client.post(batch + "?preview=true", headers=OPERATOR, json=body).status_code == 403
        missing = {key: value for key, value in body.items() if key != "regions"} | {"missing": [region]}
        legacy = client.post(batch + "?preview=true", headers=EVALUATOR, json=missing)
        assert legacy.status_code == 409 and legacy.json()["detail"] == "REGION_OVERLAPS_EXTRACTED_TEXT"
        duplicate = client.post(batch, headers=EVALUATOR, json={**body, "regions": [region, region]})
        assert duplicate.status_code == 409 and duplicate.json()["detail"] == "REGION_OVERLAPS_GOLD"
        preview = client.post(batch + "?preview=true", headers=EVALUATOR, json=body)
        assert preview.status_code == 200, preview.text
        assert preview.json() == {"revision": queue["revision"] + 1, "decisions": 1,
                                  "preview": True, "replayed": False}
        assert client.get(assessment, headers=EVALUATOR).json() == queue

        imported = client.post(batch, headers=EVALUATOR, json=body)
        assert imported.status_code == 200, imported.text
        assert client.post(batch, headers=EVALUATOR, json=body).json() == {**imported.json(), "replayed": True}
        assert client.get(assessment, headers=EVALUATOR).json()["items"] == [outside_block]
        same_reader = client.post(PREFIX + route + "/reviews", headers=OPERATOR, json={
            "expected_revision": imported.json()["revision"], "reviewer": body["reviewer"],
            "unit_id": inside["unit_id"], "action": "accept", "reason": "Source checked",
            "confirmed_against_image": True,
        })
        assert same_reader.status_code == 409 and same_reader.json()["detail"] == "GOLD_REVIEWER_NOT_INDEPENDENT"
        overlap = client.post(PREFIX + route + "/gold", headers=EVALUATOR, json={
            "expected_revision": imported.json()["revision"], "reviewer": body["reviewer"],
            "unit_id": inside["unit_id"], "text": first,
        })
        assert overlap.status_code == 409 and overlap.json()["detail"] == "REGION_OVERLAPS_GOLD"

        assert client.post(PREFIX + route + "/validate", headers=OPERATOR).status_code == 202
        report = wait(client, route, {"blocked"})["quality"]
        evidence = report["evidence"]
        measured, = evidence["regional_references"]
        assert measured["bbox"] == region["bbox"] and measured["reason"] is None
        assert measured["extracted_unit_ids"] == [inside["unit_id"], below["unit_id"]]
        assert evidence["micro"] == [1, len(region["text"])] and evidence["missing_regions"] == []
        assert evidence["critical_errors"] == 1 and evidence["control_pages"] == 1


def test_T01_T04_T07_f01_inventory_djvu_and_quality_block(tmp_path, monkeypatch):
    one, two = tmp_path / "one", tmp_path / "two"
    for sub in (one / "А", one / "В", two / "А", two / "Б"):
        sub.mkdir(parents=True)
    lesson = one / "А" / "Урок.pdf"
    pdf(lesson, [[(620, "Общее для всех рас-")],
                 [(60, "тений свойство."), (260, "Вставьте букву. Тр_ва, в_да.")]])
    shutil.copyfile(lesson, two / "А" / "Копия.pdf")
    djvu_from_pdf(lesson, one / "А" / "Урок.djvu",
                  ["Общее для всех рас-", "тений свойство. Вставьте букву. Тр_ва, в_да."], tmp_path)
    pdf(two / "Б" / "Урок.pdf", [[(100, "Площадь равна 2,5 см². x ≤ −3. ½ ≠ ⅓.")]])
    chapter = tmp_path / "chapter.pdf"
    story = tmp_path / "story.pdf"
    story_djvu = tmp_path / "story.djv"
    pdf(chapter, [[(100, "Сиреневая цапля встретила рассвет у ручья.")]])
    pdf(story, [[(100, "Медный барсук нашёл янтарный компас.")]])
    djvu_from_pdf(story, story_djvu, ["Медный барсук нашёл янтарный компас."], tmp_path)
    with zipfile.ZipFile(one / "В" / "Сборник.zip", "w") as archive:
        archive.write(chapter, "Глава.pdf")
        archive.write(story_djvu, "Вложено/Рассказ.djv")

    configure(monkeypatch, tmp_path, {"one": one, "two": two})
    with TestClient(create_app()) as client:
        assert client.get(PREFIX + "/roots", headers=TRAINER).status_code == 403
        inventory = sent_inventory(client, "fixture-01", ["two", "one"])
        counts = inventory["result"]["counts"]
        assert (counts["paths"], counts["archive_members"], counts["document_occurrences"],
                counts["unique_blobs"]) == (5, 2, 6, 5)
        selected = []
        preferred_w = None
        alternate_w = None
        families = {"Копия.pdf": "W", "Урок.djvu": "W", "Глава.pdf": "Y", "Вложено/Рассказ.djv": "Z"}
        for checksum, aliases in inventory["result"]["blobs"].items():
            name = aliases[0].get("member") or Path(aliases[0]["relative_path"]).name
            family = families.get(name, "W" if aliases[0]["root_id"] == "one" else "X")
            item = {"sha256": checksum, "family_id": family}
            if family == "W":
                if name.endswith(".djvu"):
                    alternate_w = item
                else:
                    preferred_w = checksum
            selected.append(item)
        assert preferred_w and alternate_w
        alternate_w["equivalent_to"] = preferred_w
        config = {"request_id": "fixture-F01", "inventory_id": inventory["id"], "selection": selected,
                  "pinned": {"W": "train", "X": "train", "Y": "valid", "Z": "test"}, "window": 12}
        accepted = client.post(PREFIX + "/runs", json=config, headers=OPERATOR)
        assert accepted.status_code == 202, accepted.text
        run = accepted.json()["run_id"]
        assert client.post(PREFIX + "/runs", json=config, headers=OPERATOR).json()["run_id"] == run
        assert client.post(PREFIX + "/runs", json={**config, "window": 13}, headers=OPERATOR).status_code == 409
        state = wait(client, "/runs/" + run, {"reviewing"})
        assert state["counts"]["processed_pages"] == state["counts"]["scheduled_pages"] == 7
        assert not state["counts"]["page_status"].get("failed"), state
        issues = client.get(PREFIX + f"/runs/{run}/issues", headers=OPERATOR).json()["items"]
        token = next(row for row in issues if "барсук" in row["text"].casefold())
        ref = token["refs"][0]
        assert ref["extraction_method"] == "djvu_hidden_text"
        assert ref["page_index"] == 0
        assert client.get(PREFIX + f"/runs/{run}/pages/{ref['source_sha256']}/0",
                          headers=OPERATOR).content.startswith(b"\x89PNG")
        examples = client.get(PREFIX + f"/runs/{run}/examples", headers=OPERATOR)
        assert examples.status_code == 200, examples.text
        assert {row["text"] for row in examples.json()["items"]} == {
            "Общее для всех растений свойство.",
            "Вставьте букву. Тр_ва, в_да.",
            "Площадь равна 2,5 см². x ≤ −3. ½ ≠ ⅓.",
        }
        assert client.post(PREFIX + f"/runs/{run}/validate", headers=OPERATOR).status_code == 202
        final = wait(client, "/runs/" + run, {"blocked"})
        assert final["quality"]["checks"]["G09"]["reason"] == "GOLD_INSUFFICIENT"
        assert {scope: item["rows"] for scope, item in final["quality"]["packages"].items()} == {
            "train-only": 3, "validation": 1, "evaluator": 1,
        }
        assert client.post(PREFIX + f"/runs/{run}/releases", headers=EVALUATOR, json={
            "snapshot_id": final["quality"]["snapshot_id"], "expected_revision": final["revision"],
            "policy_sha256": final["quality"]["policy_sha256"]}).status_code == 409
        assert client.get(PREFIX + f"/releases/{final['quality']['snapshot_id']}/download",
                          headers=TRAINER).status_code == 404

        archive = one / "В" / "Другой.zip"
        with zipfile.ZipFile(archive, "w") as output:
            output.writestr("../нельзя.pdf", b"%PDF-1.5")
            output.writestr("неподдерживаемый.txt", b"text")
            output.write(chapter, "Читаемый.pdf")
        (one / "В" / "Повреждённый.zip").write_bytes(b"PK\x03\x04broken")
        updated = sent_inventory(client, "fixture-next", ["one", "two"], inventory["id"])
        assert len(updated["result"]["diff"]["added"]) == 2
        assert updated["result"]["counts"]["statuses"]["ARCHIVE_READ_FAILED"] == 1
        assert updated["result"]["counts"]["statuses"]["UNSAFE_MEMBER"] == 1
        assert updated["result"]["counts"]["statuses"]["UNSUPPORTED_MEMBER"] == 1


def test_T05_T06_physical_pages_real_local_ocr_and_blank(tmp_path, monkeypatch):
    root = tmp_path / "root"
    root.mkdir()
    scanned = tmp_path / "scan-input.pdf"
    pdf(scanned, [[(100, "Красная лодка стоит у берега.")]])
    output = root / "Смешанный.pdf"
    with fitz.open() as document:
        page = document.new_page()
        page.insert_text((55, 100), "Текстовый слой сохранён.", fontname="corpusfont", fontfile=FONT, fontsize=17)
        with fitz.open(scanned) as sample:
            image = sample[0].get_pixmap(matrix=fitz.Matrix(2, 2))
        page = document.new_page(width=500, height=700)
        page.insert_image(page.rect, pixmap=image)
        document.new_page()
        document.save(output)
    configure(monkeypatch, tmp_path, {"fixture": root})
    with TestClient(create_app()) as client:
        scanned_inventory = sent_inventory(client, "mixed", ["fixture"])
        sha = next(iter(scanned_inventory["result"]["blobs"]))
        meta = client.get(PREFIX + f"/inventories/{scanned_inventory['id']}/blobs/{sha}", headers=OPERATOR)
        assert meta.json()["page_count"] == 3
        for name, selection, expected in (("limited", [0], 1), ("complete", None, 3)):
            job = client.post(PREFIX + "/runs", headers=OPERATOR, json={
                "request_id": name, "inventory_id": scanned_inventory["id"],
                "selection": [{"sha256": sha, "family_id": "mixed", "pages": selection}],
            })
            assert job.status_code == 202
            run_id = job.json()["run_id"]
            run = wait(client, f"/runs/{run_id}", {"reviewing"})
            assert run["documents"][sha]["out_of_scope"] == 3 - expected
            assert run["counts"]["processed_pages"] == expected
            if name == "complete":
                assert run["counts"]["page_status"]["blank"] == 1
                all_units = client.get(PREFIX + f"/runs/{run_id}/issues", headers=OPERATOR).json()["items"]
                recovered = [unit for unit in all_units if "Красная лодка стоит у берега." in unit["text"]]
                assert len(recovered) == 1
                assert recovered[0]["refs"][0]["page_index"] == 1
                assert recovered[0]["refs"][0]["extraction_method"] == "tesseract"


def test_T07_F05_rotation_preserves_visible_source_geometry(tmp_path):
    from src.corpus.extract import page_view

    source, target = tmp_path / "turned.pdf", tmp_path / "view.pdf"
    with fitz.open() as original:
        page = original.new_page(width=200, height=300)
        page.draw_rect(fitz.Rect(20, 30, 60, 90), width=0, color=None, fill=(0, 0, 0))
        page.set_rotation(90)
        original.save(source)
    assert page_view(source, "pdf", 0, target)["rotation"] == 90
    with fitz.open(target) as view:
        assert view[0].rotation == 0
        bitmap = view[0].get_pixmap(colorspace=fitz.csGRAY)
        grayscale = np.frombuffer(bitmap.samples, dtype=np.uint8).reshape(bitmap.height, bitmap.width)
    y, x = np.where(grayscale < 100)
    actual = [x.min() / bitmap.width, y.min() / bitmap.height,
              (x.max() + 1) / bitmap.width, (y.max() + 1) / bitmap.height]
    expected = [0.70, 0.10, 0.90, 0.30]
    overlap = (min(actual[2], expected[2]) - max(actual[0], expected[0])) * (
        min(actual[3], expected[3]) - max(actual[1], expected[1]))
    union = (actual[2] - actual[0]) * (actual[3] - actual[1]) + 0.04 - overlap
    assert overlap / union >= 0.90, actual


def test_T09_F04_editions_share_family_without_merging_changed_number(tmp_path, monkeypatch):
    root = tmp_path / "editions"
    root.mkdir()
    pdf(root / "Издание 1.pdf", [[(100, "Площадь равна 5 квадратным метрам.")]])
    pdf(root / "Издание 2.pdf", [[(100, "Площадь равна 6 квадратным метрам.")]])
    pdf(root / "Проверка.pdf", [[(100, "Сиреневая цапля встретила рассвет у ручья.")]])
    pdf(root / "Оценка.pdf", [[(100, "Медный барсук нашёл янтарный компас.")]])
    configure(monkeypatch, tmp_path, {"fixture": root})
    with TestClient(create_app()) as client:
        scanned = sent_inventory(client, "editions", ["fixture"])
        selected = []
        for sha, entries in scanned["result"]["blobs"].items():
            path = entries[0]["relative_path"]
            family = "same-work" if path.startswith("Издание") else "valid" if path.startswith("Проверка") else "test"
            selected.append({"sha256": sha, "family_id": family, "edition": path})
        started = client.post(PREFIX + "/runs", headers=OPERATOR, json={
            "request_id": "changed-number", "inventory_id": scanned["id"], "selection": selected,
            "pinned": {"same-work": "train", "valid": "valid", "test": "test"}, "window": 32,
        })
        key = started.json()["run_id"]
        wait(client, f"/runs/{key}", {"reviewing"})
        examples = client.get(PREFIX + f"/runs/{key}/examples", headers=OPERATOR)
        assert examples.status_code == 200, examples.text
        assert {item["text"] for item in examples.json()["items"]} == {
            "Площадь равна 5 квадратным метрам.", "Площадь равна 6 квадратным метрам.",
        }


def test_T08_F03_distinguishes_table_and_figure_dependent_exercise(tmp_path, monkeypatch):
    root = tmp_path / "layout"
    root.mkdir()
    source = root / "Две колонки.pdf"
    left_text = "Слева расположен исходный текст."
    right_text = "Справа расположен второй абзац."
    required = "По рисунку определите угол."
    header = ("Величина", "Единица")
    values = ("Объём", "см³")
    with fitz.open() as doc:
        page = doc.new_page(width=700, height=700)
        for x, y, value in ((40, 90, left_text), (380, 90, right_text), (40, 200, required),
                            (45, 310, "Рис. 1. Треугольник"), (400, 380, header[0]), (520, 380, header[1]),
                            (400, 415, values[0]), (520, 415, values[1]), (345, 665, "17")):
            page.insert_text((x, y), value, fontfile=FONT, fontname="corpusfont", fontsize=12)
        for y in (356, 391, 426):
            page.draw_line((390, y), (630, y), width=.7)
        for x in (390, 510, 630):
            page.draw_line((x, 356), (x, 426), width=.7)
        page.draw_polyline([(55, 270), (155, 270), (115, 230), (55, 270)], width=.8)
        doc.save(source)
    configure(monkeypatch, tmp_path, {"fixture": root})
    with TestClient(create_app()) as client:
        scanned = sent_inventory(client, "layout", ["fixture"])
        sha = next(iter(scanned["result"]["blobs"]))
        start = client.post(PREFIX + "/runs", headers=OPERATOR, json={
            "request_id": "layout", "inventory_id": scanned["id"],
            "selection": [{"sha256": sha, "family_id": "layout"}],
        })
        key = start.json()["run_id"]
        wait(client, f"/runs/{key}", {"reviewing"})
        rows = client.get(PREFIX + f"/runs/{key}/issues", headers=OPERATOR).json()["items"]
        text = [row["text"] for row in rows]
        assert left_text in text and right_text in text, [(row["role"], row["text"], row["reason"]) for row in rows]
        assert text.index(left_text) < text.index(right_text)
        assert next(row for row in rows if required in row["text"])["reason"] == "FIGURE_REQUIRED"
        table, = [row for row in rows if row["role"] == "table"]
        assert [[cell["text"] for cell in line] for line in table["table"]] == [list(header), list(values)]
        assert "Рис." not in table["text"] and "17" not in table["text"]
        assert next(row for row in rows if row["text"] == "17")["reason"] == "EPHEMERA"
