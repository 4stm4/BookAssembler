"""SFT endpoints inside the BookAssembler API and PyJobKit lifecycle."""

import asyncio
import os
import re
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from src.agents.router import configured_ollama_models
from src.eval.learning_contract import describe_contract, extraction_flags
from src.eval.retrieval import DatasetGenerator
from src.eval.sft_export import publish, publish_semantic
from src.eval.sft_material import digest, list_corpus, section_options
from src.eval.sft_models import DatasetConfig, ReviewRequest, Split
from src.eval.sft_runs import JOB_KIND, RunConflict, RunStore, build_run, review_example, run_dataset, summarize


def sft_router(bridge, get_document, get_chunks, open_pdf, list_imported, *, enable_mcp=False):
    router = APIRouter(prefix="/api/v1/sft", tags=["SFT"])
    store = RunStore(Path(os.environ.get("KAE_DATA_DIR", ".kae")) / "sft")
    queue_lock = asyncio.Lock()

    async def execute(_task_id, payload, ctx):
        return await run_dataset(store, payload["dataset_id"], payload["attempt"], ctx)

    bridge.register_handler(JOB_KIND, execute)

    def require_run(run_id):
        try:
            return store.load(run_id)
        except FileNotFoundError as exc:
            raise HTTPException(404, "Unknown dataset") from exc

    async def enqueue(run_id, *, resume=False):
        async with queue_lock:
            state = require_run(run_id)
            if state["status"] == "pausing":
                task = await bridge.get_job_info(state["task_id"]) if state["task_id"] else None
                if task and str(task.get("status", "")).lower() not in {"cancelled", "failed", "succeeded", "completed", "dead"}:
                    raise HTTPException(409, "Waiting for the current model request to reach its checkpoint")
            if state["status"] == "completed" or (not resume and state["status"] != "prepared"):
                return summarize(state)
            if state["status"] in {"queued", "running"} and state["task_id"]:
                job = await bridge.get_job_info(state["task_id"])
                if job and str(job.get("status", "")).lower() not in {"cancelled", "failed", "succeeded", "completed", "dead"}:
                    return summarize(state)
            with store.edit(run_id) as saved:
                saved["attempt"] += 1
                attempt = saved["attempt"]
                saved["status"], saved["task_id"], saved["error"] = "queued", None, None
                saved["stage"] = "В очереди"
                saved.pop("inflight", None)
            try:
                task_id = await bridge.submit_kae_job(
                    JOB_KIND, {"dataset_id": run_id, "attempt": attempt}, priority=120,
                    idempotency_key=f"{run_id}:{attempt}", max_attempts=1, timeout_s=7200,
                    tags=[f"sft:{run_id}"],
                )
            except Exception:
                with store.edit(run_id) as saved:
                    if saved["attempt"] == attempt:
                        saved["status"], saved["error"] = "failed", "Unable to enqueue dataset preparation"
                        saved["stage"] = "Ошибка постановки в очередь"
                raise
            with store.edit(run_id) as saved:
                if saved["attempt"] == attempt:
                    saved["task_id"] = task_id
                return summarize(saved)

    @router.get("/models")
    async def models():
        return {"models": configured_ollama_models()}

    @router.get("/corpus")
    async def corpus():
        configured = os.environ.get("KAE_SFT_CORPUS_DIR")
        return {"sources": await asyncio.to_thread(list_corpus, Path(configured) if configured else None)}

    @router.get("/sources/{document_id}/sections")
    async def source_sections(document_id: str):
        doc = get_document(document_id)
        chunks = await asyncio.to_thread(get_chunks, document_id, doc)
        return {"title": doc.title, "sections": section_options(chunks)}

    @router.get("/datasets")
    async def datasets():
        return {"datasets": await asyncio.to_thread(store.list)}

    async def prepare(config: DatasetConfig, request_id: str | None = None, *, semantic=False):
        fingerprint = digest(config.model_dump(mode="json"))
        if request_id is not None:
            try:
                existing = await asyncio.to_thread(store.find_request, request_id, fingerprint)
            except RunConflict as exc:
                raise HTTPException(409, str(exc)) from exc
            if existing and store.path(existing).is_file():
                return (await enqueue(existing)) | {"reused": True}
        if config.model not in configured_ollama_models():
            raise HTTPException(422, "Choose a configured Ollama model")
        sources, materials = [], {}
        for selection in config.sources:
            doc = get_document(selection.document_id)
            if doc.source_type != "pdf":
                raise HTTPException(422, "Select an imported PDF")
            chunks = await asyncio.to_thread(get_chunks, selection.document_id, doc)
            pdf = await open_pdf(selection.document_id, doc)
            try:
                description, selected = await asyncio.to_thread(DatasetGenerator.prepare_sft_material, doc, chunks, selection, pdf)
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc
            finally:
                pdf.close()
            if not selected:
                raise HTTPException(422, f"No complete chunks in selection for {doc.title}")
            sources.append(description)
            for material in selected:
                materials.setdefault(material.material_id, material)
        try:
            state = await asyncio.to_thread(build_run, config, sources, list(materials.values()),
                                            os.environ.get("KAE_BUILD_REVISION", "unlabelled"))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if semantic and not state["formal_evidence"]:
            raise HTTPException(422, "Selected material lacks verified facts about truth conditions and negation")
        try:
            _, created = await asyncio.to_thread(store.create, state)
            if request_id is not None:
                try:
                    bound = await asyncio.to_thread(store.bind_request, request_id, fingerprint, state["id"])
                except RunConflict:
                    if created:
                        await asyncio.to_thread(store.path(state["id"]).unlink, missing_ok=True)
                    raise
                if bound != state["id"]:
                    if created:
                        await asyncio.to_thread(store.path(state["id"]).unlink, missing_ok=True)
                    return (await enqueue(bound)) | {"reused": True}
        except RunConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        return (await enqueue(state["id"])) | {"reused": not created}

    @router.post("/datasets", status_code=202)
    async def create_dataset(config: DatasetConfig):
        return await prepare(config)

    @router.get("/datasets/{run_id}")
    async def dataset(run_id: str):
        return summarize(require_run(run_id))

    @router.get("/datasets/{run_id}/examples")
    async def examples(run_id: str, split: Split | None = None):
        state = require_run(run_id)
        items = []
        for example in state["examples"]:
            if split and example["split"] != split:
                continue
            if example["split"] == "test":
                keys = ("example_id", "group_id", "split", "task_type", "review_status")
                items.append({key: example[key] for key in keys})
            else:
                items.append(example)
        return {"examples": items, "unit_errors": state["unit_errors"]}

    @router.post("/datasets/{run_id}/cancel")
    async def cancel(run_id: str):
        async with queue_lock:
            require_run(run_id)
            with store.edit(run_id) as state:
                task_id = None
                if state["status"] == "running" and state.get("inflight"):
                    state["status"] = "pausing"
                    state["stage"] = "Остановка после сохранения текущего ответа модели"
                elif state["status"] in {"running", "queued"}:
                    state["status"] = "cancelled"
                    state["stage"] = "Остановлено с сохранением результата"
                    task_id = state["task_id"]
                result = summarize(state)
            if task_id:
                await bridge.cancel_job(task_id)
            return result

    @router.post("/datasets/{run_id}/resume", status_code=202)
    async def resume(run_id: str):
        return await enqueue(run_id, resume=True)

    @router.post("/datasets/{run_id}/examples/{example_id}/review")
    async def review(run_id: str, example_id: str, request: ReviewRequest):
        try:
            with store.edit(run_id) as state:
                return review_example(state, example_id, request)
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        except RunConflict as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.post("/datasets/{run_id}/exports", status_code=201)
    async def export(run_id: str):
        require_run(run_id)
        try:
            return await asyncio.to_thread(publish, store, run_id)
        except RunConflict as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.get("/datasets/{run_id}/exports/{version}")
    async def download(run_id: str, version: str, scope: str = "evaluator"):
        state = require_run(run_id)
        if scope not in {"evaluator", "train-only"}:
            raise HTTPException(422, "Choose evaluator or train-only")
        if not re.fullmatch(r"v-[0-9a-f]{20}", version) or not any(x["id"] == version for x in state["exports"]):
            raise HTTPException(404, "Unknown export")
        artifact = store.path(run_id).parent / version / (scope+".zip")
        if not artifact.is_file():
            raise HTTPException(404, "Export file is unavailable")
        return FileResponse(artifact, media_type="application/zip", filename=f"{run_id}-{version}-{scope}.zip")

    @router.get("/contract")
    async def contract():
        return describe_contract()

    @router.get("/datasets/{run_id}/extraction")
    async def extraction(run_id: str):
        return await asyncio.to_thread(extraction_flags, require_run(run_id))

    @router.post("/datasets/{run_id}/semantic-exports", status_code=201)
    async def semantic_publish(run_id: str):
        require_run(run_id)
        try:
            return await asyncio.to_thread(publish_semantic, store, run_id)
        except RunConflict as exc:
            raise HTTPException(409, str(exc)) from exc

    def semantic_artifact(run_id: str, version: str, *, messages=False):
        state = require_run(run_id)
        if not re.fullmatch(r"learn-[0-9a-f]{24}", version):
            raise HTTPException(404, "Unknown semantic version")
        info = next((item for item in state.get("semantic_exports", []) if item["dataset_version"] == version), None)
        name = "messages-train.zip" if messages else "semantic-train.zip"
        artifact = store.path(run_id).parent / version / name
        if not info or not artifact.is_file():
            raise HTTPException(404, "Semantic export is unavailable")
        return info, artifact

    @router.get("/datasets/{run_id}/semantic-exports/{version}")
    async def semantic_download(run_id: str, version: str):
        _, artifact = semantic_artifact(run_id, version)
        return FileResponse(artifact, media_type="application/zip", filename=f"{run_id}-{version}-train.zip")

    server = None
    if enable_mcp:
        from src.api.learning_mcp import build_learning_mcp

        server = build_learning_mcp(store=store, corpus=corpus, imported=list_imported, sections=source_sections,
                                    prepare=prepare, status=dataset, cancel=cancel, resume=resume,
                                    extraction=extraction, publish=semantic_publish, artifact=semantic_artifact)
    return router, server
