"""RFC 0023 operator and consumer endpoints over the application's PyJobKit."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Literal

log = logging.getLogger(__name__)

import pymupdf as fitz
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from src.corpus.extract import extract_page, page_view, pdf_assessment_lines, physical_count
from src.corpus.inventory import copy_occurrence, digest, inventory
from src.corpus.local_ocr import dictionary_identity
from src.corpus.profiles import PROFILES
from src.corpus.release import (POLICY, BlockedRelease, check_release_file, export, prepare,
                                publish, read_release_receipt)
from src.corpus.review import (GoldRequest, MissingRequest, PageReviewRequest, ReviewRequest,
                               Worksheet, apply_gold, apply_missing_gold, apply_unit_review,
                               build_gold, has_regional_gold, native_diagram_assessment,
                               recovered_missing_gold, reprocessed_evidence,
                               validate_review, worksheet_changes)
from src.corpus.storage import Conflict, Store
from src.corpus.text import cer, compose_pages, nfc, quality, words
from src.corpus.vision_ocr import local_vision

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


class ReleaseRequest(BaseModel):
    snapshot_id: str
    expected_revision: int
    policy_sha256: str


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


def _review_credentials() -> dict:
    raw = os.environ.get("KAE_CORPUS_REVIEW_CREDENTIALS")
    if raw is None:
        return {}
    try:
        roles = json.loads(raw)
        if set(roles) != {"operator", "evaluator"} or not all(
            isinstance(rows, dict) and rows and all(
                name.strip() == name and name and isinstance(token, str) and token
                for name, token in rows.items()
            ) for rows in roles.values()
        ):
            raise ValueError
        tokens = [token for rows in roles.values() for token in rows.values()]
        if len(set(tokens)) != len(tokens):
            raise ValueError
        return roles
    except (TypeError, ValueError, AttributeError) as exc:
        raise ValueError("INVALID_CORPUS_REVIEW_CREDENTIALS") from exc


def _identity(authorization: str | None, allowed: tuple[str, ...], *, review=False):
    value = authorization or ""
    scheme, _, token = value.partition(" ")
    if scheme.casefold() == "bearer" and token:
        credentials = _review_credentials()
        for role, rows in credentials.items():
            for reviewer_id, expected in rows.items():
                if hmac.compare_digest(expected.encode(), token.encode()):
                    if role in allowed:
                        return role, reviewer_id
                    raise HTTPException(403, detail="CORPUS_ROLE_REQUIRED")
        for role in allowed:
            if review and role in credentials:
                continue
            expected = os.environ.get(f"KAE_CORPUS_{role.upper()}_TOKEN")
            if expected and hmac.compare_digest(expected.encode(), token.encode()):
                return role, None
    raise HTTPException(403, detail="CORPUS_ROLE_REQUIRED")


def _role(authorization: str | None, allowed: tuple[str, ...]) -> str:
    return _identity(authorization, allowed)[0]


def _review_actor(authorization: str | None = Header(default=None),
                  x_kae_corpus_token: str | None = Header(default=None)):
    return _identity(f"Bearer {x_kae_corpus_token}" if x_kae_corpus_token else authorization,
                     ("operator", "evaluator"), review=True)


def _candidate_reader(actor=Depends(_review_actor)):
    role, identity = actor
    if identity is not None and role != "operator":
        raise HTTPException(403, detail="CORPUS_ROLE_REQUIRED")
    return actor


def _reviewer(name, actor):
    return {"reviewer": name, **({"reviewer_id": actor[1]} if actor[1] is not None else {})}


def _operator(authorization: str | None = Header(default=None),
              x_kae_corpus_token: str | None = Header(default=None)) -> str:
    return _role(f"Bearer {x_kae_corpus_token}" if x_kae_corpus_token else authorization,
                 ("operator", "evaluator"))


def _evaluator(authorization: str | None = Header(default=None),
               x_kae_corpus_token: str | None = Header(default=None)) -> str:
    return _role(f"Bearer {x_kae_corpus_token}" if x_kae_corpus_token else authorization, ("evaluator",))


def _parser_results(store: Store, run: dict, *, include_gold: bool = False, unassessed_only: bool = False):
    selection = {item["sha256"]: item for item in run["config"]["selection"]}
    for sha, _, page in store.pages(run["id"]):
        item = selection[sha]
        resolved, missing = recovered_missing_gold(page) if include_gold else ({}, [])
        for row in page["units"]:
            if unassessed_only and (row.get("gold") or row["unit_id"] in resolved
                                    or has_regional_gold(page, row["refs"][0].get("bbox"))):
                continue
            exposed = row if include_gold else {key: value for key, value in row.items() if key != "gold"}
            if row["unit_id"] in resolved and not row.get("gold"):
                exposed = {**exposed, "gold": resolved[row["unit_id"]]}
            if item.get("equivalent_to"):
                exposed = {**exposed, "reason": exposed["reason"] or "SCAN_EQUIVALENT"}
            yield {**exposed, **{key: item[key] for key in ("family_id", "grade", "subject", "difficulty")}}
        for entry in missing:
            ref = {"source_sha256": sha, "page_index": page["page_index"], "bbox": entry["bbox"]}
            yield {"unit_id": digest(["missing-gold", ref]), "refs": [ref], "family_id": item["family_id"],
                   "text": "", "source_text": "", "reason": "OCR_MISSING_REGION", "gold": entry["gold"]}


def _needs_image_review(unit: dict, verified_wraps=()) -> bool:
    flags = unit.get("review_flags", ())
    return (unit["reason"] is None and unit["review_state"] != "image_verified"
            and (unit["role"] in {"formula", "table", "exercise"}
                 or "inline_math" in flags or "dictionary_resolved" in flags
                 or unit["text"].rstrip().endswith("-") and unit["unit_id"] not in verified_wraps))


def _verified_wraps(units):
    page_units = [unit for unit in units if unit["reason"] != "OCR_MISSING_REGION"]
    wraps = {}
    if any(unit["role"] == "prose" and unit["text"].endswith(("-", "\u00ad")) for unit in page_units):
        compose_pages(page_units, verified_wraps=wraps)
    return wraps


def _valid_release_id(value: str) -> bool:
    return len(value) == 64 and all(ch in "0123456789abcdef" for ch in value)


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
    _review_credentials()
    store = Store(Path(os.environ.get("KAE_DATA_DIR", ".kae")) / "corpus")
    worker_lock = asyncio.Lock()
    publication_lock = asyncio.Lock()
    build_revision = os.environ.get("KAE_CORPUS_BUILD_REVISION", "unversioned-working-tree")
    vision = local_vision()
    numeric_vision = local_vision("KAE_CORPUS_NUMERIC_VISION")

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
        try:
            previous_body = store.get(previous, "inventory")["result"] if previous else None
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
                    pdf_control = fmt == "pdf" and index in item["assessment_pages"]
                    identity = [sha, index, "extract.v13", build_revision, fitz.VersionBind, "tess-rus-eng"]
                    if pdf_control:
                        identity.append("pdf-assessment-lines.v2")
                    if vision:
                        identity.append(vision.cache_identity)
                    if numeric_vision:
                        identity.append(("numeric_vision", numeric_vision.url, numeric_vision.model))
                    cache_key = digest(identity)
                    extracted = store.cached_page(cache_key)
                    if extracted is None:
                        def process():
                            with tempfile.TemporaryDirectory(prefix="kae-page-") as work:
                                view = Path(work) / "page.pdf"
                                options = {}
                                if vision or numeric_vision:
                                    options["vision"] = vision
                                if numeric_vision:
                                    options["numeric_vision"] = numeric_vision
                                result = extract_page(source, fmt, sha, index, view, serialize, **options)
                                if pdf_control and result["status"] != "failed" and view.is_file():
                                    result["pdf_assessment_lines"] = pdf_assessment_lines(view)
                                return result

                        try:
                            extracted = await asyncio.to_thread(process)
                        except Exception as exc:
                            extracted = {"page_index": index, "status": "failed", "units": [], "ocr": [],
                                         "failures": [["page", f"{type(exc).__name__}: {exc}"]]}
                    cacheable = not any(batch["status"] == "unavailable" for entry in extracted["ocr"]
                                        for batch in entry.get("vision", {}).get("attempts", []))
                    cacheable &= not any(grid.get("vision", {}).get("status") == "unavailable"
                                         for entry in extracted["ocr"] for grid in entry.get("numeric_grids", ()))
                    if not store.checkpoint(key, attempt, sha, index, extracted, cache_key if cacheable else None):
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
        previous_state: dict[str, Any] = {}

        def tracked_transition(record):
            previous_state["status"] = record["status"]
            previous_state["quality"] = record.get("quality")
            transition(record)

        try:
            updated = store.update(key, "run", tracked_transition)
        except Conflict as exc:
            raise HTTPException(409, detail=str(exc)) from exc
        if action == "cancel" and hasattr(bridge, "pending_jobs") and hasattr(bridge, "cancel_job"):
            try:
                for task in await bridge.pending_jobs("corpus_run"):
                    task_payload = task.get("payload") or {}
                    if isinstance(task_payload, dict) and task_payload.get("job_id") == key:
                        await bridge.cancel_job(str(task["id"]))
            except Exception:
                log.warning("Failed to cancel PyJobKit task for corpus run %s", key)
        if action == "resume":
            try:
                await enqueue(updated)
            except Exception:
                def rollback(record):
                    if record["status"] == "queued" and record["attempt"] == updated["attempt"]:
                        record["status"] = previous_state["status"]
                        if previous_state["quality"] is not None:
                            record["quality"] = previous_state["quality"]
                store.update(key, "run", rollback)
                raise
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
               offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=200), _=Depends(_candidate_reader)):
        run = get(key, "run")
        units = list(_parser_results(store, run))
        wraps = _verified_wraps(units)
        rows = [{**row, **({"continuation_unit_id": wraps[row["unit_id"]]} if row["unit_id"] in wraps else {})}
                for row in units
                if (reason is None or row["reason"] == reason) and (subject is None or row["subject"] == subject)
                and (status is None or row["review_state"] == status)
                and (not critical_only or _needs_image_review(row, wraps))]
        return {"revision": run["revision"], "total": len(rows), "items": rows[offset:offset + limit]}

    @router.get("/runs/{key}/attempts")
    def attempts(key: str, _=Depends(_candidate_reader)):
        get(key, "run")
        return {"items": store.attempt_history(key)}

    @router.get("/runs/{key}/units/{unit_id}")
    def read_unit(key: str, unit_id: str, _=Depends(_candidate_reader)):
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
                 "human_page_review": row.get("human_page_review"), "review_notes": row.get("review_notes", [])}
                for sha, number, row in store.pages(key) if status is None or row["status"] == status]
        return {"revision": run["revision"], "total": len(rows), "items": rows[offset:offset + limit]}

    def reviewed(key, revision, changes, **options):
        get(key, "run")
        try:
            return store.apply_reviews(key, revision, changes, **options)
        except Conflict as exc:
            raise HTTPException(409, detail=str(exc)) from exc
        except KeyError as exc:
            detail = "PAGE_NOT_FOUND" if isinstance(exc.args[0], tuple) else "UNIT_NOT_FOUND"
            raise HTTPException(404, detail=detail) from exc

    @router.post("/runs/{key}/pages/{sha}/{index}/review")
    def review_page(key: str, sha: str, index: int, body: PageReviewRequest, actor=Depends(_review_actor)):
        decision = {**body.model_dump(), **_reviewer(body.reviewer, actor)}
        run, _ = reviewed(key, body.expected_revision, [
            ((sha, index), lambda _, page, run: store.apply_page_decision(page, decision)),
        ])
        return run

    @router.post("/runs/{key}/reviews")
    def review(key: str, body: ReviewRequest, actor=Depends(_candidate_reader)):
        if body.edits_structure and actor[0] != "operator":
            raise HTTPException(403, detail="CORPUS_ROLE_REQUIRED")
        try:
            validate_review(body)
        except ValueError as exc:
            raise HTTPException(422, detail=str(exc)) from exc
        reviewer = _reviewer(body.reviewer, actor)
        run, _ = reviewed(key, body.expected_revision, [
            (body.unit_id, lambda unit, page, run: apply_unit_review(unit, page, run, body, reviewer)),
        ])
        return run

    @router.post("/runs/{key}/gold")
    def add_gold(key: str, body: GoldRequest, actor=Depends(_review_actor)):
        if actor[0] != "evaluator":
            raise HTTPException(403, detail="CORPUS_ROLE_REQUIRED")
        try:
            gold = build_gold(body.text, body.critical_kind, body.critical_exact, _reviewer(body.reviewer, actor))
        except ValueError as exc:
            raise HTTPException(422, detail=str(exc)) from exc
        run, _ = reviewed(key, body.expected_revision, [
            (body.unit_id, lambda unit, page, run: apply_gold(unit, page, run, gold)),
        ])
        return run

    @router.post("/runs/{key}/gold/regions")
    def add_missing_gold(key: str, body: MissingRequest, actor=Depends(_review_actor)):
        if actor[0] != "evaluator":
            raise HTTPException(403, detail="CORPUS_ROLE_REQUIRED")
        try:
            if not body.text.strip():
                raise ValueError("MISSING_GOLD_TEXT_REQUIRED")
            gold = build_gold(body.text, body.critical_kind, True, _reviewer(body.reviewer, actor))
        except ValueError as exc:
            raise HTTPException(422, detail=str(exc)) from exc
        _, result = reviewed(key, body.expected_revision, [
            ((body.source_sha256, body.page_index),
             lambda unit, page, run: apply_missing_gold(unit, page, run, body, gold)),
        ])
        return result

    @router.post("/runs/{key}/review-batch")
    def review_batch(key: str, body: Worksheet, preview: bool = False, actor=Depends(_review_actor)):
        if key != body.run_id:
            raise HTTPException(409, detail="REVIEW_RUN_MISMATCH")
        try:
            reviewer = _reviewer(body.reviewer, actor)
            changes = worksheet_changes(body, reviewer, actor[0])
        except PermissionError as exc:
            raise HTTPException(403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, detail=str(exc)) from exc
        payload = body.model_dump(mode="json", exclude={"request_id"})
        if not payload["regions"]:
            del payload["regions"]
        # Keep receipts for batches submitted before structural corrections replayable.
        for decision in payload["reviews"]:
            for field in ("role", "bbox"):
                if decision[field] is None:
                    del decision[field]
        signature = digest([actor, payload])
        _, result = reviewed(key, body.source_revision, changes,
                             batch=(body.request_id or signature, signature), preview=preview)
        return result

    @router.get("/runs/{key}/assessment")
    def assessment_queue(key: str, offset: int = Query(0, ge=0), limit: int = Query(30, ge=1, le=120),
                         _: str = Depends(_evaluator)):
        run = get(key, "run")
        chosen = {(item["sha256"], index): item["family_id"] for item in run["config"]["selection"]
                  for index in item["assessment_pages"]
                  if index in run["documents"].get(item["sha256"], {}).get("pages", [])}
        rows = []
        for unit in _parser_results(store, run, include_gold=True, unassessed_only=True):
            ref = unit["refs"][0]
            if not unit.get("gold") and ref.get("bbox") and (ref["source_sha256"], ref["page_index"]) in chosen:
                rows.append({"unit_id": unit["unit_id"], "refs": unit["refs"], "family_id": unit["family_id"]})
        return {"revision": run["revision"], "total": len(rows), "items": rows[offset:offset + limit],
                "pages": [{"source_sha256": sha, "page_index": index, "family_id": family}
                          for (sha, index), family in sorted(chosen.items())]}

    def assessment(run: dict, units: list[dict]) -> tuple[dict, dict]:
        expected = {(item["sha256"], index) for item in run["config"]["selection"]
                    for index in item["assessment_pages"]}
        groups: dict[str, list[dict]] = {}
        seen = set()
        critical = Counter()
        critical_errors = 0
        missing_regions = []
        reprocessed_regions = []
        regional_references = []
        for unit in units:
            if gold := unit.get("gold"):
                unit = native_diagram_assessment(unit)
                ref = unit["refs"][0]
                if gold["text"].strip():
                    seen.add((ref["source_sha256"], ref["page_index"]))
                groups.setdefault(unit["family_id"], []).append(unit)
                missing = unit["reason"] == "OCR_MISSING_REGION"
                if missing:
                    missing_regions.append({**ref, "reference_codepoints": len(gold["text"])})
                replacements = unit.get("reprocessed_unit_ids", [])
                if unit.get("regional_reference") or replacements:
                    metric = cer([gold["text"]], [unit["text"] if not unit["reason"] else ""])
                    if unit.get("regional_reference"):
                        regional_references.append({"unit_id": unit["unit_id"], **ref,
                                                    "extracted_unit_ids": replacements,
                                                    "reason": unit["reason"], **metric,
                                                    **({"source_methods": unit["source_methods"]}
                                                       if unit.get("source_methods") else {})})
                    else:
                        reprocessed_regions.append({"unit_id": unit["unit_id"], "refs": unit["refs"],
                                                    "replacement_unit_ids": replacements, **metric})
                if category := gold["critical_kind"]:
                    critical[category] += 1
                    critical_errors += int(missing or unit["reason"] is None and (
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
                      "missing_regions": missing_regions, "reprocessed_regions": reprocessed_regions,
                      **({"regional_references": regional_references} if regional_references else {}),
                      "raw_by_family": raw, "critical": dict(critical), "critical_errors": critical_errors,
                      "retained": retained, "micro": micro}

    def prepared_run(run: dict, *, composed: list[dict] | None = None):
        config = run["config"]
        pinned = store.split_bindings(config["selection"], config["pinned"])
        if composed is None:
            units = list(_parser_results(store, run))
            rows = compose_pages(units)
        else:
            units = None
            rows = composed
        return units, prepare(rows, profile=config["profile_id"], seed=config["seed"], window=config["window"],
                              pinned=pinned, targets=config["split_targets"],
                              vocabulary_size=config["vocabulary_size"], supplied_tokenizer=config["tokenizer"],
                              order=config["order"])

    def validate_record(run: dict) -> dict:
        units = list(_parser_results(store, run, include_gold=True))
        selection = {item["sha256"]: item for item in run["config"]["selection"]}
        pages, reprocessed = [], []
        for sha, index, page in store.pages(run["id"]):
            pages.append((sha, index, page["status"]))
            item = selection[sha]
            for evidence in reprocessed_evidence(page):
                reason = evidence["reason"] or ("SCAN_EQUIVALENT" if item.get("equivalent_to") else None)
                reprocessed.append({**evidence, "reason": reason, "family_id": item["family_id"]})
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
        assessment_units = units + reprocessed
        quality_gate, evidence = assessment(run, assessment_units)
        public_units = [{key: value for key, value in unit.items() if key != "gold"}
                        for unit in units if unit["reason"] != "OCR_MISSING_REGION"]
        wraps = {}
        composed = compose_pages(public_units, verified_wraps=wraps)
        checks = {
            "G01": ("PASS" if inventory_ok else "FAIL", "INVENTORY_ISSUES"),
            "G02": ("PASS" if coverage else "FAIL", "INCOMPLETE_PAGE_COVERAGE"),
            "G03": ("PASS" if all(u["refs"][0]["bbox"] and u["refs"][0]["krm_id"] for u in selected)
                    and selected else "FAIL", "SOURCE_INDEX"),
            "G04": ("PASS" if selected and not any(_needs_image_review(unit, wraps) for unit in selected)
                    else "FAIL", "UNRESOLVED_CRITICAL_REVIEW"),
            "G09": ("PASS" if quality_gate["status"] == "pass" else "FAIL",
                    quality_gate.get("reason", "GOLD_INSUFFICIENT")),
            "G11": ("PASS" if in_scope else "FAIL", "MISSING_REQUIRED_FAMILY"),
        }
        recipe_config = {key: value for key, value in run["config"].items()
                         if key not in {"request_id", "inventory_id"}}
        dict_id = dictionary_identity()
        snapshot = digest(["publication.v1", recipe_config, run["revision"], pages,
                           [(unit["unit_id"], unit["reason"], unit.get("gold")) for unit in assessment_units],
                           POLICY, build_revision, dict_id])
        report = {"snapshot_id": snapshot, "policy_sha256": digest(POLICY), "revision": run["revision"],
                  "build_revision": build_revision, "dictionary_identity": dict_id, "publication_contract": 1,
                  "coverage": {"scheduled": len(expected), "completed": len(pages)}, "evidence": evidence,
                  "by_subject": {}, "by_grade": {}, "by_format": {},
                  "losses": dict(Counter(unit["reason"] for unit in units if unit["reason"])), "checks": {},
                  "evidence_refs": sorted(unit["unit_id"] for unit in assessment_units if unit.get("gold"))}
        for key in ("G05", "G06", "G07", "G08", "G10"):
            checks[key] = ("NOT_RUN", "NO_VERIFIED_PACKAGE")
        def describe_checks():
            report["checks"] = {key: {"result": outcome, "reason": reason if outcome != "PASS" else None}
                                for key, (outcome, reason) in sorted(checks.items())}
            report["blocked_reasons"] = [check["reason"] for check in report["checks"].values() if check["reason"]]
            report["status"] = "blocked" if report["blocked_reasons"] else "ready"

        try:
            _, prepared = prepared_run(run, composed=composed)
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
                    # This report is released only if both generated copies pass.
                    checks["G07"] = checks["G08"] = checks["G10"] = ("PASS", None)
                    describe_checks()
                    metrics = export(first, snapshot, prepared, report, build_revision)
                    same = metrics == export(second, snapshot, prepared, report, build_revision)
                    checks["G10"] = ("PASS" if same else "FAIL", "NON_REPRODUCIBLE_BUILD")
                    report["packages"] = metrics
                except (ValueError, OSError, KeyError, TypeError) as exc:
                    checks["G07"] = checks["G08"] = ("FAIL", str(exc))
                    checks["G10"] = ("NOT_RUN", "NO_VERIFIED_PACKAGE")
        describe_checks()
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
        for release_id in store.legacy_publications():
            if not _valid_release_id(release_id):
                continue
            try:
                receipt = await asyncio.to_thread(
                    read_release_receipt, store.directory / "releases" / release_id, release_id
                )
            except (OSError, ValueError, KeyError, TypeError):
                continue
            with store.transaction() as db:
                store.record_publication(db, release_id, receipt)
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

        previous: dict[str, str] = {}

        def mark(row):
            if row["status"] not in {"reviewing", "blocked", "ready"}:
                raise Conflict("RUN_NOT_SETTLED")
            previous["status"] = row["status"]
            row.update(status="validating", attempt=row["attempt"] + 1)

        try:
            run = store.update(key, "run", mark)
        except Conflict as exc:
            raise HTTPException(409, detail=str(exc)) from exc
        try:
            await bridge.submit_kae_job("corpus_validate", {"job_id": key, "attempt": run["attempt"]},
                                        idempotency_key=f"corpus-validation-{key}-{run['attempt']}",
                                        max_attempts=1, timeout_s=3600)
        except Exception:
            def rollback(row):
                if row["status"] == "validating" and row["attempt"] == run["attempt"]:
                    row["status"] = previous["status"]
            store.update(key, "run", rollback)
            raise
        return {"run_id": key, "status": "validating"}

    @router.get("/runs/{key}/quality")
    def quality_report(key: str, _: str = Depends(_operator)):
        return get(key, "run").get("quality") or {"status": "not_run"}

    @router.get("/runs/{key}/examples")
    def examples(key: str, limit: int = Query(4, ge=1, le=12), _=Depends(_candidate_reader)):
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
            previous = store.published_receipt(body.snapshot_id)
            try:
                if previous is not None:
                    receipt = await asyncio.to_thread(read_release_receipt, root, body.snapshot_id, expected=previous)
                    response.status_code = 200
                else:
                    if (report.get("publication_contract") != 1 or report.get("build_revision") != build_revision
                            or report.get("dictionary_identity") != dictionary_identity()
                            or not report.get("packages") or run["status"] != "ready"):
                        raise Conflict("REVALIDATE_BEFORE_PUBLICATION")
                    _, prepared = await asyncio.to_thread(prepared_run, run)
                    archive_report = {name: value for name, value in report.items() if name != "packages"}
                    receipt = await asyncio.to_thread(publish, root, body.snapshot_id, prepared, archive_report,
                                                      build_revision, expected=report["packages"])
                # Files may already exist after a crash. Only this transaction makes them downloadable.
                with store.transaction() as db:
                    latest = store.read(db, key, "run")
                    if (latest["revision"] != body.expected_revision or latest["status"] not in {"ready", "published"}
                            or latest.get("quality") != report):
                        raise Conflict("RELEASE_BLOCKED_OR_STALE")
                    if previous is None:
                        store.freeze_splits(db, prepared["split_plan"], body.snapshot_id)
                        store.record_publication(db, body.snapshot_id, receipt)
                    latest["status"] = "published"
                    store.write(db, latest)
            except (ValueError, OSError, KeyError, TypeError) as exc:
                raise HTTPException(409, detail=str(exc)) from exc
            return {"release_id": body.snapshot_id, "files": receipt}

    def committed_package(release_id, scope):
        receipt = store.published_receipt(release_id) if _valid_release_id(release_id) else None
        if receipt is None:
            raise HTTPException(404, detail="RELEASE_NOT_FOUND")
        package = store.directory / "releases" / release_id / f"{scope}.zip"
        try:
            claim = receipt[scope]
            check_release_file(package, claim)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise HTTPException(409, detail="RELEASE_ARTIFACT_INVALID") from exc
        return package, claim

    @router.get("/releases/{release_id}/download")
    def download(release_id: str, scope: Literal["train-only", "validation", "evaluator"] = "train-only",
                 authorization: str | None = Header(default=None), x_kae_corpus_token: str | None = Header(default=None)):
        _role(f"Bearer {x_kae_corpus_token}" if x_kae_corpus_token else authorization,
              ("evaluator",) if scope == "evaluator" else ("operator", "evaluator", "trainer")
              if scope == "train-only" else ("operator", "evaluator", "validator"))
        package, claim = committed_package(release_id, scope)
        return FileResponse(package, filename=f"{release_id}-{scope}.zip",
                            headers={"X-Content-SHA256": claim["sha256"]})

    @router.get("/releases/{release_id}/records/{record_id}/sources")
    def published_sources(release_id: str, record_id: str, _: str = Depends(_evaluator)):
        from zipfile import ZipFile

        package, _ = committed_package(release_id, "evaluator")
        with ZipFile(package) as archive, archive.open("sources.jsonl") as stream:
            for line in stream:
                row = json.loads(line)
                if row["record_id"] == record_id:
                    return row
        raise HTTPException(404, detail="RECORD_NOT_FOUND")

    return router, recover
