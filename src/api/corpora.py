"""RFC 0023 operator and consumer endpoints over the application's PyJobKit."""

from __future__ import annotations

import asyncio
import hmac
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Literal

import pymupdf as fitz
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from src.corpus.extract import extract_page, page_view, physical_count
from src.corpus.inventory import copy_occurrence, digest, inventory
from src.corpus.profiles import PROFILES
from src.corpus.release import POLICY, BlockedRelease, export, prepare, publish
from src.corpus.storage import Conflict, Store
from src.corpus.text import cer, compose_pages, nfc, quality, words

PROFILE = Literal["clm_v1", "mlm_v1", "span_v1", "ru_norm_v1", "correction_v1", "qa_v1"]
SPLIT = Literal["train", "valid", "test"]


class InventoryRequest(BaseModel):
    request_id: str = Field(min_length=1, max_length=120)
    roots: list[str] = Field(min_length=1, max_length=24)
    previous_inventory_id: str | None = None


class Selection(BaseModel):
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    family_id: str = Field(min_length=1, max_length=120)
    pages: list[int] | None = Field(default=None, min_length=1, max_length=10000)
    grade: int | None = Field(default=None, ge=1, le=13)
    subject: str | None = Field(default=None, max_length=120)
    difficulty: int | None = Field(default=None, ge=1, le=5)
    work: str | None = Field(default=None, max_length=200)
    edition: str | None = Field(default=None, max_length=200)
    equivalent_to: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    assessment_pages: list[int] = Field(default_factory=list, max_length=200)

    @field_validator("pages", "assessment_pages")
    @classmethod
    def nonnegative(cls, value):
        if value is not None and (len(set(value)) != len(value) or any(i < 0 for i in value)):
            raise ValueError("Page indexes must be distinct and nonnegative")
        return value


class RunRequest(BaseModel):
    request_id: str = Field(min_length=1, max_length=120)
    inventory_id: str
    selection: list[Selection] = Field(min_length=1, max_length=2048)
    profile_id: PROFILE = "clm_v1"
    pinned: dict[str, SPLIT] = Field(default_factory=dict)
    split_targets: tuple[int, int, int] = (90, 5, 5)
    seed: int = 42
    window: int = Field(default=512, ge=2, le=16384)
    vocabulary_size: int = Field(default=2048, ge=292, le=32000)
    tokenizer: dict[str, Any] | None = None
    order: dict[str, list[int | str]] = Field(default_factory=dict)


class ReviewRequest(BaseModel):
    unit_id: str
    expected_revision: int
    action: Literal["accept", "correct", "exclude"]
    reviewer: str = Field(min_length=1, max_length=120)
    reason: str = Field(min_length=1, max_length=500)
    text: str | None = Field(default=None, max_length=50000)
    confirmed_against_image: bool
    task: dict[str, Any] | None = None


class ReleaseRequest(BaseModel):
    snapshot_id: str
    expected_revision: int
    policy_sha256: str


class GoldRequest(BaseModel):
    unit_id: str
    expected_revision: int
    text: str = Field(max_length=50000)
    reviewer: str = Field(min_length=1, max_length=120)
    critical_kind: Literal["numbers", "formula", "orthography", "negation", "layout"] | None = None
    critical_exact: bool = False


class PageReviewRequest(BaseModel):
    expected_revision: int
    disposition: Literal["blank", "visual_only"]
    reviewer: str = Field(min_length=1, max_length=120)
    reason: str = Field(min_length=1, max_length=500)
    confirmed_against_image: Literal[True]


def _registered_roots() -> dict[str, Path]:
    values = json.loads(os.environ.get("KAE_CORPUS_ROOTS", "{}"))
    if not isinstance(values, dict):
        raise ValueError("KAE_CORPUS_ROOTS must be an ID to directory mapping")
    roots = {}
    for key, path in values.items():
        root = Path(path).resolve()
        if not root.is_absolute():
            raise ValueError("Invalid corpus root")
        roots[key] = root
    return roots


def _role(authorization: str | None, allowed: tuple[str, ...]) -> str:
    value = authorization or ""
    scheme, _, token = value.partition(" ")
    if scheme.casefold() == "bearer" and token:
        for role in allowed:
            expected = os.environ.get(f"KAE_CORPUS_{role.upper()}_TOKEN")
            if expected and hmac.compare_digest(expected.encode(), token.encode()):
                return role
    raise HTTPException(403, detail="CORPUS_ROLE_REQUIRED")


def _operator(authorization: str | None = Header(default=None),
              x_kae_corpus_token: str | None = Header(default=None)) -> str:
    return _role(f"Bearer {x_kae_corpus_token}" if x_kae_corpus_token else authorization,
                 ("operator", "evaluator"))


def _evaluator(authorization: str | None = Header(default=None),
               x_kae_corpus_token: str | None = Header(default=None)) -> str:
    return _role(f"Bearer {x_kae_corpus_token}" if x_kae_corpus_token else authorization, ("evaluator",))


def _parser_results(store: Store, run: dict, *, include_gold: bool = False):
    selection = {item["sha256"]: item for item in run["config"]["selection"]}
    for sha, _, page in store.pages(run["id"]):
        item = selection[sha]
        for row in page["units"]:
            exposed = row if include_gold else {key: value for key, value in row.items() if key != "gold"}
            if item.get("equivalent_to"):
                exposed = {**exposed, "reason": exposed["reason"] or "SCAN_EQUIVALENT"}
            yield {**exposed, **{key: item[key] for key in ("family_id", "grade", "subject", "difficulty")}}


def _needs_image_review(unit: dict) -> bool:
    return (unit["reason"] is None and unit["review_state"] != "image_verified"
            and (unit["role"] in {"formula", "table", "exercise"} or unit["text"].rstrip().endswith("-")))


def _run_summary(store: Store, run: dict) -> dict:
    counts = Counter()
    units = Counter()
    alternates = {item["sha256"] for item in run["config"]["selection"] if item.get("equivalent_to")}
    for sha, _, page in store.pages(run["id"]):
        counts[page["status"]] += 1
        for row in page["units"]:
            excluded = bool(row["reason"]) or sha in alternates
            units["words"] += len(words(row["text"]))
            units["source_characters"] += len(row["source_text"])
            units["characters"] += len(row["text"]) if not excluded else 0
            units["excluded"] += excluded
            units["pending"] += row["review_state"] == "pending"
    known = all(item["pages"] is not None or item["sha256"] in run["documents"]
                for item in run["config"]["selection"])
    total = sum(len(item["pages"] if item["pages"] is not None else
                    run["documents"].get(item["sha256"], {}).get("pages", ()))
                for item in run["config"]["selection"]) if known else None
    return {**run, "counts": {"page_status": dict(counts), "processed_pages": sum(counts.values()),
                              "scheduled_pages": total, "remaining_pages": max(0, total - sum(counts.values()))
                              if total is not None else None,
                              "works": len({item["family_id"] for item in run["config"]["selection"]}),
                              "editions": len({(item["family_id"], item["edition"]) for item in
                                               run["config"]["selection"] if item["edition"] is not None}),
                              **units}}


def corpus_router(bridge, serialize):
    router = APIRouter(prefix="/api/v1/corpora")
    roots = _registered_roots()
    store = Store(Path(os.environ.get("KAE_DATA_DIR", ".kae")) / "corpus")
    worker_lock = asyncio.Lock()
    publication_lock = asyncio.Lock()
    build_revision = os.environ.get("KAE_CORPUS_BUILD_REVISION", "unversioned-working-tree")

    async def enqueue(record: dict) -> None:
        await bridge.submit_kae_job("corpus_" + record["kind"], {
            "job_id": record["id"], "attempt": record["attempt"],
        }, idempotency_key=f"corpus-{record['id']}-{record['attempt']}", max_attempts=1,
            priority=50, timeout_s=24 * 60 * 60)

    def get(key: str, kind: str) -> dict:
        try:
            return store.get(key, kind)
        except KeyError as exc:
            raise HTTPException(404, detail="CORPUS_NOT_FOUND") from exc

    def source_for(sha: str, scan: dict) -> Path:
        item = scan["result"]["blobs"][sha][0]
        cache = store.directory / "sources"
        cache.mkdir(parents=True, exist_ok=True)
        target = cache / f"{sha}.{item['format']}"
        if not target.exists():
            with tempfile.TemporaryDirectory(prefix=".copy-", dir=cache) as temp:
                candidate = Path(temp) / target.name
                copy_occurrence(roots[item["root_id"]], item, candidate)
                os.replace(candidate, target)
        return target

    async def handle_inventory(_, payload, ctx):
        key = payload["job_id"]
        attempt = payload["attempt"]
        def mutate(**values):
            def guarded(row):
                if row["attempt"] == attempt:
                    row.update(values)
            return store.update(key, "inventory", guarded)

        record = mutate(status="running")
        if record["attempt"] != attempt:
            return {"inventory_id": key}
        config = record["config"]
        previous = config["previous_inventory_id"]
        previous_body = store.get(previous, "inventory")["result"] if previous else None
        try:
            async with worker_lock:
                def report(count: int):
                    if count % 20 == 0:
                        mutate(processed_paths=count)

                result = await asyncio.to_thread(inventory, {root: roots[root] for root in config["roots"]},
                                                 previous_body, report)
            mutate(status="ready", result=result)
            await ctx.set_progress(1, message="Опись сохранена")
            return {"inventory_id": key, "counts": result["counts"]}
        except Exception as exc:
            mutate(status="failed", error=str(exc))
            raise

    async def handle_run(_, payload, ctx):
        key, attempt = payload["job_id"], payload["attempt"]

        def boundary() -> bool:
            def change(row):
                if row["attempt"] == attempt and row["status"] in {"queued", "pausing"}:
                    row["status"] = "paused" if row["status"] == "pausing" else "running"
            state = store.update(key, "run", change)
            return state["attempt"] == attempt and state["status"] == "running"

        async with worker_lock:
            if not boundary():
                return {"run_id": key}
            record = store.get(key, "run")
            scan = store.get(record["config"]["inventory_id"], "inventory")
            completed = {(sha, index) for sha, index, value in store.pages(key) if value["status"] != "failed"}
            for item in record["config"]["selection"]:
                sha = item["sha256"]
                if not boundary():
                    return {"run_id": key}
                try:
                    source = await asyncio.to_thread(source_for, sha, scan)
                    fmt = scan["result"]["blobs"][sha][0]["format"]
                    length = await asyncio.to_thread(physical_count, source, fmt)
                    selected = sorted(item["pages"]) if item["pages"] is not None else list(range(length))
                    if not selected or selected[-1] >= length or set(item["assessment_pages"]) - set(selected):
                        raise ValueError("PAGE_OUT_OF_RANGE")
                    document = {"page_count": length, "pages": selected, "format": fmt,
                                "out_of_scope": length - len(selected)}
                except Exception as exc:
                    document = {"page_count": None, "pages": [], "error": str(exc)}
                def update_document(row):
                    if row["attempt"] == attempt and row["status"] in {"running", "pausing"}:
                        row["documents"][sha] = document

                store.update(key, "run", update_document)
                for index in document["pages"]:
                    if not boundary() or await ctx.is_cancelled():
                        return {"run_id": key}
                    if (sha, index) in completed:
                        continue
                    cache_key = digest([sha, index, "extract.v2", build_revision, fitz.VersionBind, "tess-rus-eng"])
                    extracted = store.cached_page(cache_key)
                    if extracted is None:
                        def process():
                            with tempfile.TemporaryDirectory(prefix="kae-page-") as work:
                                return extract_page(source, fmt, sha, index, Path(work) / "page.pdf", serialize)

                        try:
                            extracted = await asyncio.to_thread(process)
                        except Exception as exc:
                            extracted = {"page_index": index, "status": "failed", "units": [], "ocr": [],
                                         "failures": [["page", f"{type(exc).__name__}: {exc}"]]}
                    if not store.checkpoint(key, attempt, sha, index, extracted, cache_key):
                        return {"run_id": key}
                    completed.add((sha, index))
                    total = sum(len(entry["pages"]) if entry["pages"] is not None else
                                (length if entry["sha256"] == sha else 1)
                                for entry in record["config"]["selection"])
                    await ctx.set_progress(min(0.99, len(completed) / max(1, total)),
                                           message=f"Сохранён лист {index + 1}")
            def finish(row):
                if row["attempt"] == attempt and row["status"] == "running":
                    row.update(status="reviewing", revision=row["revision"] + 1)
                elif row["attempt"] == attempt and row["status"] == "pausing":
                    row["status"] = "paused"
            store.update(key, "run", finish)
            await ctx.set_progress(1, message="Страницы готовы к проверке")
        return {"run_id": key}

    bridge.register_handler("corpus_inventory", handle_inventory)
    bridge.register_handler("corpus_run", handle_run)

    @router.get("/roots")
    def list_roots(_: str = Depends(_operator)):
        return [{"id": key, "available": root.is_dir()} for key, root in sorted(roots.items())]

    @router.post("/inventories", status_code=202)
    async def start_inventory(body: InventoryRequest, response: Response, _: str = Depends(_operator)):
        if len(set(body.roots)) != len(body.roots) or any(key not in roots or not roots[key].is_dir() for key in body.roots):
            raise HTTPException(422, detail="UNKNOWN_SOURCE_ROOT")
        if body.previous_inventory_id and get(body.previous_inventory_id, "inventory")["status"] != "ready":
            raise HTTPException(409, detail="INVENTORY_NOT_READY")
        try:
            record, created = store.create("inventory", body.model_dump())
        except Conflict as exc:
            raise HTTPException(409, detail=str(exc)) from exc
        if record["status"] == "queued":
            await enqueue(record)
        if not created:
            response.status_code = 200
        return {"inventory_id": record["id"], "status": record["status"]}

    @router.get("/inventories/{inventory_id}")
    def read_inventory(inventory_id: str, _: str = Depends(_operator)):
        return get(inventory_id, "inventory")

    @router.get("/inventories/{inventory_id}/blobs/{sha}")
    def describe_blob(inventory_id: str, sha: str, _: str = Depends(_operator)):
        scanned = get(inventory_id, "inventory")
        if scanned["status"] != "ready":
            raise HTTPException(409, detail="INVENTORY_NOT_READY")
        occurrences = scanned["result"]["blobs"].get(sha)
        if not occurrences:
            raise HTTPException(404, detail="BLOB_NOT_FOUND")
        fmt = occurrences[0]["format"]
        try:
            pages = physical_count(source_for(sha, scanned), fmt)
        except Exception as exc:
            raise HTTPException(422, detail={"reason": str(exc), "page_count": None}) from exc
        return {"sha256": sha, "format": fmt, "page_count": pages, "occurrences": occurrences}

    @router.post("/runs", status_code=202)
    async def start_run(body: RunRequest, response: Response, _: str = Depends(_operator)):
        scanned = get(body.inventory_id, "inventory")
        if scanned["status"] != "ready":
            raise HTTPException(409, detail="INVENTORY_NOT_READY")
        hashes = [item.sha256 for item in body.selection]
        if len(hashes) != len(set(hashes)) or set(hashes) - scanned["result"]["blobs"].keys():
            raise HTTPException(422, detail="UNKNOWN_OR_DUPLICATE_BLOB")
        selected = {item.sha256: item for item in body.selection}
        for item in body.selection:
            if item.equivalent_to:
                preferred = selected.get(item.equivalent_to)
                if (preferred is None or preferred.equivalent_to or preferred.family_id != item.family_id
                        or preferred.edition != item.edition):
                    raise HTTPException(422, detail="INVALID_EQUIVALENT_SCAN")
        if set(body.pinned) - {item.family_id for item in body.selection} or min(body.split_targets) <= 0:
            raise HTTPException(422, detail="INVALID_SPLIT_PLAN")
        try:
            record, created = store.create("run", body.model_dump(mode="json"))
        except Conflict as exc:
            raise HTTPException(409, detail=str(exc)) from exc
        if record["status"] == "queued":
            await enqueue(record)
        if not created:
            response.status_code = 200
        return {"run_id": record["id"], "status": record["status"]}

    @router.get("/runs")
    def list_runs(_: str = Depends(_operator)):
        return [{"id": run["id"], "status": run["status"], "revision": run["revision"],
                 "counts": {"processed_pages": store.page_count(run["id"])}}
                for run in store.work_list("run")]

    @router.get("/runs/{key}")
    def read_run(key: str, _: str = Depends(_operator)):
        return _run_summary(store, get(key, "run"))

    async def control(key: str, action: Literal["pause", "resume", "cancel"]):
        get(key, "run")

        def transition(record):
            status = record["status"]
            if action == "pause" and status == "running":
                record["status"] = "pausing"
            elif action == "pause" and status == "queued":
                record["status"] = "paused"
            elif action == "resume" and status in {"paused", "failed", "reviewing", "blocked"}:
                if status in {"reviewing", "blocked"} and not any(
                    item.get("error") for item in record["documents"].values()
                ) and not failed_pages:
                    raise Conflict("NO_FAILED_PAGES")
                record.update(status="queued", attempt=record["attempt"] + 1)
                record.pop("quality", None)
            elif action == "cancel" and status in {"queued", "running", "pausing", "paused", "reviewing", "validating"}:
                record.update(status="cancelled", attempt=record["attempt"] + 1)
            else:
                raise Conflict("INVALID_RUN_TRANSITION")

        failed_pages = any(page["status"] == "failed" for _, _, page in store.pages(key)) if action == "resume" else False
        try:
            updated = store.update(key, "run", transition)
        except Conflict as exc:
            raise HTTPException(409, detail=str(exc)) from exc
        if action == "resume":
            await enqueue(updated)
        return {"run_id": key, "status": updated["status"]}

    @router.post("/runs/{key}/pause", status_code=202)
    async def pause(key: str, _: str = Depends(_operator)):
        return await control(key, "pause")

    @router.post("/runs/{key}/resume", status_code=202)
    async def resume(key: str, _: str = Depends(_operator)):
        return await control(key, "resume")

    @router.post("/runs/{key}/cancel", status_code=202)
    async def cancel(key: str, _: str = Depends(_operator)):
        return await control(key, "cancel")

    @router.get("/runs/{key}/issues")
    def issues(key: str, reason: str | None = None, subject: str | None = None, status: str | None = None,
               critical_only: bool = False,
               offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=200), _: str = Depends(_operator)):
        run = get(key, "run")
        rows = [row for row in _parser_results(store, run)
                if (reason is None or row["reason"] == reason) and (subject is None or row["subject"] == subject)
                and (status is None or row["review_state"] == status)
                and (not critical_only or _needs_image_review(row))]
        return {"revision": run["revision"], "total": len(rows), "items": rows[offset:offset + limit]}

    @router.get("/runs/{key}/attempts")
    def attempts(key: str, _: str = Depends(_operator)):
        get(key, "run")
        return {"items": store.attempt_history(key)}

    @router.get("/runs/{key}/units/{unit_id}")
    def read_unit(key: str, unit_id: str, _: str = Depends(_operator)):
        run = get(key, "run")
        row = next((row for row in _parser_results(store, run) if row["unit_id"] == unit_id), None)
        if row is None:
            raise HTTPException(404, detail="UNIT_NOT_FOUND")
        return {"revision": run["revision"], **row}

    @router.get("/runs/{key}/pages/{sha}/{index}")
    def preview(key: str, sha: str, index: int, _: str = Depends(_operator)):
        run = get(key, "run")
        if not 0 <= index or index not in run["documents"].get(sha, {}).get("pages", []):
            raise HTTPException(404, detail="PAGE_NOT_FOUND")
        scan = get(run["config"]["inventory_id"], "inventory")
        source = source_for(sha, scan)
        with tempfile.TemporaryDirectory(prefix="kae-preview-") as work:
            path = Path(work) / "preview.pdf"
            page_view(source, run["documents"][sha]["format"], index, path)
            with fitz.open(str(path)) as pdf:
                image = pdf[0].get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False).tobytes("png")
        return Response(image, media_type="image/png", headers={"Cache-Control": "no-store"})

    @router.get("/runs/{key}/pages")
    def pages(key: str, status: str | None = None, offset: int = Query(0, ge=0),
              limit: int = Query(50, ge=1, le=200), _: str = Depends(_operator)):
        run = get(key, "run")
        rows = [{"source_sha256": sha, "page_index": number, "status": row["status"],
                 "failures": row["failures"], "ocr_statuses": [entry["status"] for entry in row["ocr"]],
                 "human_page_review": row.get("human_page_review")}
                for sha, number, row in store.pages(key) if status is None or row["status"] == status]
        return {"revision": run["revision"], "total": len(rows), "items": rows[offset:offset + limit]}

    @router.post("/runs/{key}/pages/{sha}/{index}/review")
    def review_page(key: str, sha: str, index: int, body: PageReviewRequest, _: str = Depends(_operator)):
        get(key, "run")
        try:
            return store.review_page(key, body.expected_revision, sha, index, body.model_dump())
        except Conflict as exc:
            raise HTTPException(409, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(404, detail="PAGE_NOT_FOUND") from exc

    @router.post("/runs/{key}/reviews")
    def review(key: str, body: ReviewRequest, _: str = Depends(_operator)):
        get(key, "run")
        if not body.confirmed_against_image and body.action != "exclude":
            raise HTTPException(422, detail="IMAGE_CONFIRMATION_REQUIRED")
        if body.action == "correct" and not (body.text or "").strip():
            raise HTTPException(422, detail="CORRECTION_TEXT_REQUIRED")
        if body.task:
            profile = body.task.get("profile")
            required = {"ru_norm_v1": {"input", "surfaces"}, "qa_v1": {"question", "answer", "answer_span"},
                        "correction_v1": {"input", "operation"}}
            if profile not in required or not required[profile] <= body.task.keys():
                raise HTTPException(422, detail="INVALID_PROFILE_ANNOTATION")

        def change(unit, page, run):
            if body.action != "exclude" and (unit["refs"][0]["bbox"] is None
                                            or page["status"] == "failed"
                                            or unit["reason"] == "FIGURE_REQUIRED"):
                raise Conflict("SOURCE_REQUIRES_REPROCESSING")
            gold = unit.get("gold")
            if gold and gold["reviewer"].strip().casefold() == body.reviewer.strip().casefold():
                raise Conflict("GOLD_REVIEWER_NOT_INDEPENDENT")
            updated = nfc(body.text) if body.action == "correct" else unit["text"]
            if body.action != "exclude" and (not updated.strip() or "\ufffd" in updated or "\x00" in updated):
                raise Conflict("DAMAGED_TEXT")
            unit["transforms"].append({"rule": body.action, "from": unit["text"], "to": updated,
                                       "reviewer": body.reviewer, "reason": body.reason,
                                       "revision": run["revision"] + 1})
            unit["text"] = updated
            unit["refs"][0]["output_span"] = [0, len(updated)]
            unit["reason"] = "REVIEW_EXCLUDED" if body.action == "exclude" else None
            unit["review_state"] = "excluded" if body.action == "exclude" else "image_verified"
            unit["review_revision"] = run["revision"] + 1
            unit["task"] = body.task
            unit["unit_id"] = digest(["kae.corpus.unit.v1", unit["refs"], unit["krm_text"], updated,
                                      unit["role"], unit["review_revision"]])

        try:
            return store.review(key, body.expected_revision, body.unit_id, change)
        except Conflict as exc:
            raise HTTPException(409, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(404, detail="UNIT_NOT_FOUND") from exc

    @router.post("/runs/{key}/gold")
    def add_gold(key: str, body: GoldRequest, _: str = Depends(_evaluator)):
        get(key, "run")
        if body.critical_kind and not body.text.strip():
            raise HTTPException(422, detail="CRITICAL_GOLD_TEXT_REQUIRED")

        def change(unit, page, run):
            sha = unit["refs"][0]["source_sha256"]
            selection = next(item for item in run["config"]["selection"] if item["sha256"] == sha)
            if page["page_index"] not in selection["assessment_pages"]:
                raise Conflict("OUTSIDE_FROZEN_ASSESSMENT")
            reviewer = body.reviewer.strip().casefold()
            if any(transform.get("reviewer", "").strip().casefold() == reviewer for transform in unit["transforms"]):
                raise Conflict("GOLD_REVIEWER_NOT_INDEPENDENT")
            unit["gold"] = {"text": nfc(body.text), "reviewer": body.reviewer,
                            "critical_kind": body.critical_kind, "critical_exact": body.critical_exact}

        try:
            return store.review(key, body.expected_revision, body.unit_id, change)
        except Conflict as exc:
            raise HTTPException(409, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(404, detail="UNIT_NOT_FOUND") from exc

    @router.get("/runs/{key}/assessment")
    def assessment_queue(key: str, offset: int = Query(0, ge=0), limit: int = Query(30, ge=1, le=120),
                         _: str = Depends(_evaluator)):
        run = get(key, "run")
        chosen = {(item["sha256"], index) for item in run["config"]["selection"]
                  for index in item["assessment_pages"]}
        rows = []
        for unit in _parser_results(store, run, include_gold=True):
            ref = unit["refs"][0]
            if not unit.get("gold") and ref.get("bbox") and (ref["source_sha256"], ref["page_index"]) in chosen:
                rows.append({"unit_id": unit["unit_id"], "refs": unit["refs"], "family_id": unit["family_id"]})
        return {"revision": run["revision"], "total": len(rows), "items": rows[offset:offset + limit]}

    def assessment(run: dict, units: list[dict]) -> tuple[dict, dict]:
        expected = {(item["sha256"], index) for item in run["config"]["selection"]
                    for index in item["assessment_pages"]}
        groups: dict[str, list[dict]] = {}
        seen = set()
        critical = Counter()
        critical_errors = 0
        for unit in units:
            if gold := unit.get("gold"):
                ref = unit["refs"][0]
                if gold["text"].strip():
                    seen.add((ref["source_sha256"], ref["page_index"]))
                groups.setdefault(unit["family_id"], []).append(unit)
                if category := gold["critical_kind"]:
                    critical[category] += 1
                    critical_errors += int(unit["reason"] is None and (
                        not gold["critical_exact"] or nfc(unit["text"]) != gold["text"]
                    ))
        metrics = {}
        raw = {}
        retained = {}
        for key, rows in groups.items():
            expected_text = [unit["gold"]["text"] for unit in rows]
            metrics[key] = cer(expected_text, [unit["text"] if not unit["reason"] else "" for unit in rows])
            raw[key] = cer(expected_text, [unit["source_text"] for unit in rows])
            eligible = [row for row in rows if row["gold"]["text"].strip()]
            retained[key] = [sum(unit["reason"] is None for unit in eligible), len(eligible)]
        micro = [sum(row.get(field, 0) for row in metrics.values())
                 for field in ("edits", "reference_codepoints")]
        worst = max(((row.get("edits", 0), row.get("reference_codepoints", 0)) for row in metrics.values()),
                    key=lambda pair: pair[0] / max(1, pair[1]), default=(0, 0))
        families = {item["family_id"] for item in run["config"]["selection"]}
        enough = (expected == seen and len(seen) >= POLICY["min_control_pages"] and families == groups.keys()
                  and micro[1] >= POLICY["min_control_chars"]
                  and all(row.get("reference_codepoints", 0) >= POLICY["min_group_chars"]
                          for row in metrics.values())
                  and len(critical) == 5 and min(critical.values()) >= POLICY["min_critical_per_category"])
        gate = quality(micro=micro, worst_group=worst, critical_errors=critical_errors, sample_complete=enough)
        if gate["status"] == "pass" and any(count * 100 < total * 95 for count, total in retained.values()):
            gate = {"status": "blocked", "reason": "RETENTION_TOO_LOW"}
        return gate, {"control_pages": len(seen), "required_pages": len(expected), "by_family": metrics,
                      "missing_control_pages": [{"source_sha256": sha, "page_index": index}
                                                for sha, index in sorted(expected - seen)],
                      "raw_by_family": raw, "critical": dict(critical), "critical_errors": critical_errors,
                      "retained": retained, "micro": micro}

    def prepared_run(run: dict):
        config = run["config"]
        units = list(_parser_results(store, run))
        pinned = store.split_bindings(config["selection"], config["pinned"])
        return units, prepare(compose_pages(units), profile=config["profile_id"], seed=config["seed"], window=config["window"],
                              pinned=pinned, targets=config["split_targets"],
                              vocabulary_size=config["vocabulary_size"], supplied_tokenizer=config["tokenizer"],
                              order=config["order"])

    def validate_record(run: dict) -> dict:
        units = list(_parser_results(store, run, include_gold=True))
        pages = [(sha, index, page["status"]) for sha, index, page in store.pages(run["id"])]
        expected = {(sha, index) for sha, item in run["documents"].items() for index in item["pages"]}
        scope = get(run["config"]["inventory_id"], "inventory")["result"]
        inventory_ok = all(row["status"] in {"OK", "DIRECTORY"} for row in (*scope["paths"], *scope["members"]))
        coverage = bool(expected) and expected == {(sha, index) for sha, index, _ in pages}
        coverage = coverage and all(status != "failed" for _, _, status in pages) and all(
            not item.get("error") for item in run["documents"].values())
        selected = [unit for unit in units if not unit["reason"]]
        in_scope = bool(selected) and {u["family_id"] for u in selected} == {
            item["family_id"] for item in run["config"]["selection"]
        }
        quality_gate, evidence = assessment(run, units)
        checks = {
            "G01": ("PASS" if inventory_ok else "FAIL", "INVENTORY_ISSUES"),
            "G02": ("PASS" if coverage else "FAIL", "INCOMPLETE_PAGE_COVERAGE"),
            "G03": ("PASS" if all(u["refs"][0]["bbox"] and u["refs"][0]["krm_id"] for u in selected)
                    and selected else "FAIL", "SOURCE_INDEX"),
            "G04": ("PASS" if selected and not any(_needs_image_review(unit) for unit in selected)
                    else "FAIL", "UNRESOLVED_CRITICAL_REVIEW"),
            "G09": ("PASS" if quality_gate["status"] == "pass" else "FAIL",
                    quality_gate.get("reason", "GOLD_INSUFFICIENT")),
            "G11": ("PASS" if in_scope else "FAIL", "MISSING_REQUIRED_FAMILY"),
        }
        recipe_config = {key: value for key, value in run["config"].items()
                         if key not in {"request_id", "inventory_id"}}
        snapshot = digest([recipe_config, [(unit["unit_id"], unit["reason"], unit.get("gold")) for unit in units],
                           POLICY, build_revision])
        report = {"snapshot_id": snapshot, "policy_sha256": digest(POLICY), "revision": run["revision"],
                  "coverage": {"scheduled": len(expected), "completed": len(pages)}, "evidence": evidence,
                  "by_subject": {}, "by_grade": {}, "by_format": {},
                  "losses": dict(Counter(unit["reason"] for unit in units if unit["reason"])), "checks": {},
                  "evidence_refs": sorted(unit["unit_id"] for unit in units if unit.get("gold"))}
        for key in ("G05", "G06", "G07", "G08", "G10"):
            checks[key] = ("NOT_RUN", "NO_VERIFIED_PACKAGE")
        report["checks"] = {key: {"result": outcome, "reason": reason if outcome != "PASS" else None}
                            for key, (outcome, reason) in sorted(checks.items())}
        try:
            _, prepared = prepared_run(run)
        except (BlockedRelease, ValueError, KeyError, TypeError) as exc:
            checks["G05"] = ("FAIL", str(exc))
        else:
            checks["G05"] = ("PASS", None)
            checks["G06"] = ("PASS", None)
            report["tokenizer_origin"] = prepared["recipe"]["tokenizer_origin"]
            tokenizer = prepared["tokenizer"]
            report["token_counts"] = {
                "source": sum(len(tokenizer.encode(unit["source_text"])) for unit in units),
                "accepted": sum(len(tokenizer.encode(unit["text"])) for unit in units if not unit["reason"]),
            }
            with tempfile.TemporaryDirectory(prefix=".verify-", dir=store.directory) as temp:
                first, second = Path(temp) / "a", Path(temp) / "b"
                first.mkdir()
                second.mkdir()
                try:
                    metrics = export(first, snapshot, prepared, report, build_revision)
                    checks["G07"] = checks["G08"] = ("PASS", None)
                    same = metrics == export(second, snapshot, prepared, report, build_revision)
                    checks["G10"] = ("PASS" if same else "FAIL", "NON_REPRODUCIBLE_BUILD")
                    report["packages"] = metrics
                except (ValueError, OSError, KeyError, TypeError) as exc:
                    checks["G07"] = checks["G08"] = ("FAIL", str(exc))
        report["checks"] = {key: {"result": outcome, "reason": reason if outcome != "PASS" else None}
                            for key, (outcome, reason) in sorted(checks.items())}
        report["blocked_reasons"] = [check["reason"] for check in report["checks"].values() if check["reason"]]
        report["status"] = "blocked" if report["blocked_reasons"] else "ready"
        return report

    async def handle_validate(_, payload, ctx):
        key = payload["job_id"]
        async with worker_lock:
            current = get(key, "run")
            if current["status"] != "validating" or current["attempt"] != payload["attempt"]:
                return {"run_id": key}
            report = await asyncio.to_thread(validate_record, current)

            def persist(row):
                if row["status"] == "validating" and row["attempt"] == payload["attempt"]:
                    row.update(status=report["status"], quality=report)

            store.update(key, "run", persist)
            await ctx.set_progress(1, message="Проверка завершена")
            return {"run_id": key, "status": report["status"]}

    bridge.register_handler("corpus_validate", handle_validate)

    async def recover():
        if not (store.directory / "catalog.sqlite3").is_file():
            return
        for kind in ("inventory", "run"):
            for job in store.work_list(kind):
                state = job["status"]
                if state not in {"queued", "running", "pausing", "validating"}:
                    continue

                def fence(row):
                    row["attempt"] += 1
                    row["status"] = "paused" if state == "pausing" else (
                        "reviewing" if state == "validating" else "queued"
                    )

                restored = store.update(job["id"], kind, fence)
                if restored["status"] == "queued":
                    await enqueue(restored)

    @router.post("/runs/{key}/validate", status_code=202)
    async def validate(key: str, _: str = Depends(_operator)):
        get(key, "run")

        def mark(row):
            if row["status"] not in {"reviewing", "blocked", "ready"}:
                raise Conflict("RUN_NOT_SETTLED")
            row.update(status="validating", attempt=row["attempt"] + 1)

        try:
            run = store.update(key, "run", mark)
        except Conflict as exc:
            raise HTTPException(409, detail=str(exc)) from exc
        await bridge.submit_kae_job("corpus_validate", {"job_id": key, "attempt": run["attempt"]},
                                    idempotency_key=f"corpus-validation-{key}-{run['attempt']}",
                                    max_attempts=1, timeout_s=3600)
        return {"run_id": key, "status": "validating"}

    @router.get("/runs/{key}/quality")
    def quality_report(key: str, _: str = Depends(_operator)):
        return get(key, "run").get("quality") or {"status": "not_run"}

    @router.get("/runs/{key}/examples")
    def examples(key: str, limit: int = Query(4, ge=1, le=12), _: str = Depends(_operator)):
        run = get(key, "run")
        if run["status"] not in {"reviewing", "ready", "blocked", "published"}:
            raise HTTPException(409, detail="RUN_NOT_SETTLED")
        try:
            _, data = prepared_run(run)
        except (BlockedRelease, ValueError, KeyError, TypeError) as exc:
            raise HTTPException(409, detail=str(exc)) from exc
        rows = []
        from src.corpus.profiles import clm_windows
        for record, unit in data["groups"]["train"][:limit]:
            sample = {**record, "unit_id": unit["unit_id"], "refs": unit["refs"]}
            if run["config"]["profile_id"] == "clm_v1":
                sample["windows"] = list(clm_windows(data["tokenizer"].encode(record["text"]), run["config"]["window"]))
            rows.append(sample)
        return {"items": rows}

    @router.post("/runs/{key}/releases", status_code=201)
    async def release(key: str, body: ReleaseRequest, response: Response, _: str = Depends(_evaluator)):
        async with publication_lock, worker_lock:
            run = get(key, "run")
            report = run.get("quality") or {}
            if (run["status"] not in {"ready", "published"} or run["revision"] != body.expected_revision
                    or report.get("snapshot_id") != body.snapshot_id
                    or report.get("policy_sha256") != body.policy_sha256):
                raise HTTPException(409, detail="RELEASE_BLOCKED_OR_STALE")
            root = store.directory / "releases" / body.snapshot_id
            if root.exists():
                response.status_code = 200
                return {"release_id": body.snapshot_id, "files": json.loads((root / "receipt.json").read_bytes())}
            _, prepared = await asyncio.to_thread(prepared_run, run)
            def commit_release():
                # Fence the visible publication against a concurrent review.
                with store.transaction() as db:
                    latest = store.read(db, key, "run")
                    if latest["revision"] != body.expected_revision or latest["status"] != "ready":
                        raise HTTPException(409, detail="RELEASE_BLOCKED_OR_STALE")
                    store.freeze_splits(db, prepared["split_plan"], body.snapshot_id)
                    receipt = publish(root, body.snapshot_id, prepared, report, build_revision)
                    latest["status"] = "published"
                    store.write(db, latest)
                    return receipt

            try:
                receipt = await asyncio.to_thread(commit_release)
            except (ValueError, OSError) as exc:
                raise HTTPException(409, detail=str(exc)) from exc
            return {"release_id": body.snapshot_id, "files": receipt}

    @router.get("/releases/{release_id}/download")
    def download(release_id: str, scope: Literal["train-only", "validation", "evaluator"] = "train-only",
                 authorization: str | None = Header(default=None), x_kae_corpus_token: str | None = Header(default=None)):
        _role(f"Bearer {x_kae_corpus_token}" if x_kae_corpus_token else authorization,
              ("evaluator",) if scope == "evaluator" else ("operator", "evaluator", "trainer")
              if scope == "train-only" else ("operator", "evaluator", "validator"))
        if len(release_id) != 64 or any(ch not in "0123456789abcdef" for ch in release_id):
            raise HTTPException(404, detail="RELEASE_NOT_FOUND")
        base = store.directory / "releases" / release_id
        package = base / f"{scope}.zip"
        if not package.is_file():
            raise HTTPException(404, detail="RELEASE_NOT_FOUND")
        receipt = json.loads((base / "receipt.json").read_bytes())
        return FileResponse(package, filename=f"{release_id}-{scope}.zip",
                            headers={"X-Content-SHA256": receipt[scope]["sha256"]})

    @router.get("/releases/{release_id}/records/{record_id}/sources")
    def published_sources(release_id: str, record_id: str, _: str = Depends(_evaluator)):
        from zipfile import ZipFile

        if len(release_id) != 64 or any(ch not in "0123456789abcdef" for ch in release_id):
            raise HTTPException(404, detail="RELEASE_NOT_FOUND")
        package = store.directory / "releases" / release_id / "evaluator.zip"
        if not package.is_file():
            raise HTTPException(404, detail="RELEASE_NOT_FOUND")
        with ZipFile(package) as archive, archive.open("sources.jsonl") as stream:
            for line in stream:
                row = json.loads(line)
                if row["record_id"] == record_id:
                    return row
        raise HTTPException(404, detail="RECORD_NOT_FOUND")

    return router, recover
