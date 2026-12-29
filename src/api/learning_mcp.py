"""Streamable HTTP access to the BookAssembler learning workflow."""

import asyncio
import os
from hmac import compare_digest
from importlib.metadata import version as package_version
from typing import Annotated, Any, Literal

from fastapi import HTTPException
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp.shared.version import SUPPORTED_PROTOCOL_VERSIONS
from mcp.types import ToolAnnotations
from pydantic import Field
from starlette.datastructures import Headers
from starlette.responses import JSONResponse

from src.eval.learning_contract import CONTRACT_ID, CONTRACT_VERSION, describe_contract
from src.eval.sft_models import PROFILE, DatasetConfig, Record, Selection

READ = ToolAnnotations(readOnlyHint=True)
WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True)
RequestId = Annotated[str, Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_.:-]+$")]
DatasetId = Annotated[str, Field(pattern=r"^sft-[a-f0-9]{24}$")]
VersionId = Annotated[str, Field(pattern=r"^learn-[a-f0-9]{24}$")]


class BookSelection(Record):
    book_id: str = Field(min_length=1, max_length=80)
    section_ids: list[str] = Field(default_factory=list, max_length=40)
    first_page: int | None = Field(default=None, ge=1)
    last_page: int | None = Field(default=None, ge=1)


class PreparationResource(Record):
    train_size: int = Field(default=6, ge=3, le=90)
    material_limit: int = Field(default=2, ge=1, le=32)
    candidates_per_unit: int = Field(default=1, ge=1, le=4)
    max_tokens_per_request: int = Field(default=1600, ge=256, le=4096)


class PrivateLearningTransport:
    """Apply the scoped credential even when a client can reach the backend."""

    def __init__(self, app, token: str):
        self.app = app
        self.authorization = b"Bearer " + token.encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            supplied = Headers(scope=scope).get("Authorization", "").encode()
            if not compare_digest(supplied, self.authorization):
                response = JSONResponse({"detail": "Learning credential required"}, 401,
                                        headers={"WWW-Authenticate": "Bearer"})
                return await response(scope, receive, send)
        await self.app(scope, receive, send)


def _status(run: dict) -> dict[str, Any]:
    return {
        "dataset_id": run["id"], "job_id": run["task_id"], "status": run["status"], "stage": run["stage"],
        "done": run["done"], "total": run["total"], "counts": run["counts"],
        "accepted_train": run["accepted_by_split"]["train"], "failed_units": run["failed_units"],
        "warnings": run["warnings"], "error": run["error"], "usage": run["generation_usage"],
        "published": run["semantic_exports"],
    }


def _uri(dataset_id: str, version: str, file: str = "train.zip") -> str:
    return f"bookassembler://learning/{dataset_id}/{version}/{file}"


def build_learning_mcp(*, store, corpus, imported, sections, prepare, status, cancel, resume, extraction,
                       publish, artifact) -> FastMCP:
    from src.agents.router import configured_ollama_models

    security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=["127.0.0.1", "localhost", "[::1]", "127.0.0.1:*", "localhost:*", "[::1]:*"],
        allowed_origins=["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"],
    )
    server = FastMCP("BookAssembler Learning", stateless_http=True, json_response=True,
                     streamable_http_path="/learning", instructions="Prepare and retrieve accepted semantic train data.",
                     transport_security=security)

    @server.tool(annotations=READ)
    async def learning_capabilities() -> dict[str, Any]:
        """Discover the installed contract, transport, configured models and storage readiness."""
        directory = store.root
        while not directory.exists() and directory != directory.parent:
            directory = directory.parent
        models = await asyncio.to_thread(configured_ollama_models)
        return {
            "service": "BookAssembler", "revision": os.getenv("KAE_BUILD_REVISION", "unlabelled"),
            "transport": "streamable-http", "sdk": package_version("mcp"),
            "protocol_versions": SUPPORTED_PROTOCOL_VERSIONS, "contract": describe_contract(),
            "storage_writable": directory.is_dir() and os.access(directory, os.W_OK),
            "profile_supported": True, "configured_models": models,
            "prepared_sources": sum(book["state"] == "ready" for book in imported()),
            "train_formats": ["semantic", "messages"],
            "generator_online": "checked when a job calls the configured model",
            "operations": ["learning_capabilities", "books_search", "learning_prepare", "learning_status",
                           "learning_control", "learning_extraction", "learning_publish", "learning_manifest",
                           "learning_export_train"],
        }

    @server.tool(annotations=READ)
    async def books_search(query: Annotated[str, Field(max_length=200)] = "") -> dict[str, Any]:
        """Search authorized PDF sources. KRM and sections exist only for completed imports."""
        registered = (await corpus())["sources"]
        entries = {r["sha256"]: {"book_id": f'sha256:{r["sha256"]}', "state": "available_for_import",
                                  **{k: r[k] for k in ("title", "author", "edition", "sha256", "pdf_pages", "file")}}
                   for r in registered}
        for book in imported():
            key = book["sha256"] or book["book_id"]
            previous = entries.get(key, {})
            if previous.get("state") == "ready":
                if book["state"] != "ready" or (previous["prepared_pdf_pages"], previous["book_id"]) >= (
                    book["prepared_pdf_pages"], book["book_id"]
                ):
                    continue
            entries[key] = previous | book | {"title": previous.get("title") or book["title"]}
        terms = query.casefold().split()
        results = []
        for book in entries.values():
            words = " ".join(str(book.get(k) or "") for k in ("book_id", "sha256", "title", "author", "edition", "file"))
            if not all(term in words.casefold() for term in terms):
                continue
            options = []
            if book["state"] == "ready":
                try:
                    options = (await sections(book["book_id"]))["sections"]
                except HTTPException:
                    book = {**book, "state": "unavailable"}
                if book["state"] == "ready" and not options:
                    book = {**book, "state": "no_krm_material"}
            results.append({**book, "sections": options})
        return {"books": results}

    @server.tool(annotations=WRITE)
    async def learning_prepare(
        request_id: RequestId, objective: Annotated[str, Field(min_length=5, max_length=500)],
        sources: Annotated[list[BookSelection], Field(min_length=1, max_length=12)],
        model: Annotated[str, Field(min_length=1, max_length=120)],
        contract_id: str = CONTRACT_ID, contract_version: int = CONTRACT_VERSION,
        language: Literal["ru", "en"] = "ru", resource: PreparationResource | None = None,
        seed: Annotated[int, Field(ge=0, le=2**31-1)] = 42,
    ) -> dict[str, Any]:
        """Queue one preparation. Reuse the request ID for an exact retry."""
        if (contract_id, contract_version) != (CONTRACT_ID, CONTRACT_VERSION):
            raise ToolError("unsupported_contract: expected fact-claim version 1")
        if any(source.book_id.startswith("sha256:") for source in sources):
            raise ToolError("source_not_ready: import the PDF before preparing material")
        limits = resource or PreparationResource()
        try:
            config = DatasetConfig(
                sources=[Selection(document_id=s.book_id, **s.model_dump(exclude={"book_id"})) for s in sources],
                objective=objective, task_types=["apply_rule", "insufficient_information"], language=language,
                profile=PROFILE, model=model, seed=seed, split_sizes={"train": limits.train_size, "valid": 0, "test": 0},
                material_limit=limits.material_limit, candidates_per_unit=limits.candidates_per_unit,
                max_tokens=limits.max_tokens_per_request,
            )
            result = await prepare(config, request_id, semantic=True)
        except HTTPException as exc:
            raise ToolError(f"prepare_{exc.status_code}: {exc.detail}") from exc
        return {**_status(result), "reused": result["reused"]}

    @server.tool(annotations=READ)
    async def learning_status(dataset_id: DatasetId) -> dict[str, Any]:
        """Read the shared queue checkpoint, review state and measured provider use."""
        return _status(await status(dataset_id))

    @server.tool(annotations=WRITE)
    async def learning_control(dataset_id: DatasetId, action: Literal["stop", "resume"]) -> dict[str, Any]:
        """Stop at a saved checkpoint or continue unfinished units of this preparation."""
        return _status(await (cancel if action == "stop" else resume)(dataset_id))

    @server.tool(annotations=READ)
    async def learning_extraction(dataset_id: DatasetId) -> dict[str, Any]:
        """List extraction flags, KRM blocks and their accepted train dependencies."""
        return await extraction(dataset_id)

    @server.tool(annotations=WRITE)
    async def learning_publish(dataset_id: DatasetId) -> dict[str, Any]:
        """Publish an immutable snapshot of accepted semantically supported train rows."""
        info = await publish(dataset_id)
        return {"dataset_version": info["dataset_version"], "dataset_id": dataset_id,
                "sha256": info["sha256"], "resource": _uri(dataset_id, info["dataset_version"])}

    @server.tool(annotations=READ)
    async def learning_manifest(dataset_id: DatasetId, dataset_version: VersionId) -> dict[str, Any]:
        """Read the manifest and checksum of an already-published semantic snapshot."""
        info, _ = artifact(dataset_id, dataset_version)
        return info

    @server.tool(annotations=READ)
    async def learning_export_train(dataset_id: DatasetId, dataset_version: VersionId,
                                    format: Literal["semantic", "messages"] = "semantic") -> dict[str, Any]:
        """Get the resource URI, size and SHA-256 for the accepted train-only ZIP."""
        messages = format == "messages"
        info, _ = artifact(dataset_id, dataset_version, messages=messages)
        content = info["messages"] if messages else info
        return {"dataset_version": dataset_version, "sha256": content["sha256"], "bytes": content["bytes"],
                "resource": _uri(dataset_id, dataset_version, "messages.zip" if messages else "train.zip")}

    @server.resource("bookassembler://learning/contract/fact-claim/1", mime_type="application/json")
    def fact_claim_contract() -> dict[str, Any]:
        return describe_contract()

    def _read_zip_bounded(path: Any) -> bytes:
        max_bytes = int(os.environ.get("KAE_MAX_MCP_ZIP_BYTES", str(128 * 1024 * 1024)))
        if path.stat().st_size > max_bytes:
            raise HTTPException(413, "Archive exceeds MCP resource size limit")
        with path.open("rb") as stream:
            data = stream.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise HTTPException(413, "Archive exceeds MCP resource size limit")
        return data

    @server.resource("bookassembler://learning/{dataset_id}/{dataset_version}/train.zip", mime_type="application/zip")
    async def train_zip(dataset_id: str, dataset_version: str) -> bytes:
        _, path = artifact(dataset_id, dataset_version)
        return await asyncio.to_thread(_read_zip_bounded, path)

    @server.resource("bookassembler://learning/{dataset_id}/{dataset_version}/messages.zip", mime_type="application/zip")
    async def messages_zip(dataset_id: str, dataset_version: str) -> bytes:
        _, path = artifact(dataset_id, dataset_version, messages=True)
        return await asyncio.to_thread(_read_zip_bounded, path)

    return server
