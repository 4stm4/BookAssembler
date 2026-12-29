"""Durable work plans, checkpoints and review decisions for dataset jobs."""

import asyncio
import fcntl
import json
import os
import re
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

from pydantic import ValidationError

from src.agents.router import generate_configured_text
from src.eval.sft_generation import candidate_prompt, duplicates, finalize_candidate, formal_evidence, formal_example, read_candidates, validate
from src.eval.sft_material import canonical_bytes, digest, words
from src.eval.sft_models import Approval, Check, DatasetConfig, Example, Material, PROMPT_VERSION, ReviewRequest, SCHEMA_VERSION, SourceRef
from src.eval.sft_profile import CasePlan, Fact, plan_without_shortcuts
from src.version import KAE_CORE_VERSION

JOB_KIND = "prepare_sft_dataset"
SPLITS = ("train", "valid", "test")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class RunConflict(ValueError):
    pass


class RunStore:
    def __init__(self, root: Path):
        self.root = root

    def path(self, run_id: str) -> Path:
        if not re.fullmatch(r"sft-[0-9a-f]{24}", run_id):
            raise FileNotFoundError("Unknown dataset")
        return self.root / run_id / "state.json"

    def find_request(self, request_id: str, fingerprint: str) -> str | None:
        key = "sft-" + digest(["learning-request", request_id])[:24]
        binding = self.path(key).parent / "binding.json"
        if not binding.is_file():
            return None
        saved = json.loads(binding.read_bytes())
        if saved["fingerprint"] != fingerprint:
            raise RunConflict("The request ID already belongs to another preparation")
        return saved["run_id"]

    def bind_request(self, request_id: str, fingerprint: str, run_id: str) -> str:
        key = "sft-" + digest(["learning-request", request_id])[:24]
        with self._locked(key) as directory:
            existing = self.find_request(request_id, fingerprint)
            if existing and self.path(existing).is_file():
                return existing
            with NamedTemporaryFile(dir=directory, delete=False) as temp:
                temp.write(canonical_bytes({"fingerprint": fingerprint, "run_id": run_id}))
            Path(temp.name).replace(directory / "binding.json")
            return run_id

    def load(self, run_id: str) -> dict:
        return json.loads(self.path(run_id).read_bytes())

    @contextmanager
    def _locked(self, run_id: str):
        directory = self.path(run_id).parent
        directory.mkdir(parents=True, exist_ok=True, mode=0o750)
        with (directory / ".lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield directory

    def _write(self, run_id: str, state: dict) -> None:
        path = self.path(run_id)
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temp = Path(file.name)
            try:
                file.write(canonical_bytes(state))
                file.flush()
                os.fsync(file.fileno())
                os.replace(temp, path)
            finally:
                temp.unlink(missing_ok=True)

    def create(self, state: dict) -> tuple[dict, bool]:
        run_id = state["id"]
        with self._locked(run_id):
            if self.path(run_id).exists():
                return self.load(run_id), False
            self._write(run_id, state)
            return state, True

    @contextmanager
    def edit(self, run_id: str):
        if not self.path(run_id).is_file():
            raise FileNotFoundError("Unknown dataset")
        with self._locked(run_id):
            state = self.load(run_id)
            yield state
            self._write(run_id, state)

    def list(self) -> list[dict]:
        return sorted((summarize(json.loads(path.read_bytes())) for path in self.root.glob("sft-*/state.json")),
                      key=lambda run: run["created_at"], reverse=True)


def _short_materials(materials: list[Material], limit: int) -> list[Material]:
    candidates = []
    seen = set()
    for material in materials:
        sig = digest(words(material.text))
        if sig in seen or len(material.text) < 150 or material.kind == "ephemera" or material.extraction_issues:
            continue
        seen.add(sig)
        candidates.append(material)
    # An explicit definition or worked example is useful; preserve reading order on ties.
    candidates.sort(key=lambda material: material.kind not in {"definition", "theorem", "example"})
    return candidates[:limit]


def build_run(config: DatasetConfig, sources: list[dict], materials: list[Material], revision: str) -> dict:
    code = {"core": KAE_CORE_VERSION, "revision": revision, "prompt": PROMPT_VERSION}
    version = "sft-" + digest([SCHEMA_VERSION, code, config.model_dump(), sources,
                              [material.material_id for material in materials]])[:24]
    eligible = _short_materials(materials, config.material_limit)
    evidence = formal_evidence(materials) if config.profile else []
    formal = []
    plan_seed = config.seed
    if evidence:
        plan_seed, plan = plan_without_shortcuts(config.split_sizes.model_dump(), config.seed, config.task_types,
                                                 config.language)
        for case, facts, query in plan:
            formal.append(asdict(case) | {"facts": [asdict(fact) for fact in facts], "query": asdict(query)})
    # Related units sharing an original KRM block use the same training-only group.
    candidate_groups: list[dict] = []
    seen_refs: dict[tuple, str] = {}
    for unit in eligible:
        keys = {(ref.pdf_sha256, ref.krm_id) for ref in unit.source_refs}
        overlapping = {seen_refs[key] for key in keys if key in seen_refs}
        group = min(overlapping) if overlapping else f"book:{unit.material_id[:24]}"
        if overlapping:
            for item in candidate_groups:
                if item["group_id"] in overlapping:
                    item["group_id"] = group
            seen_refs = {key: group if value in overlapping else value for key, value in seen_refs.items()}
        seen_refs.update({key: group for key in keys})
        candidate_groups.append({"material_id": unit.material_id, "group_id": group, "split": "train"})
    warnings = []
    if config.profile and not evidence:
        warnings.append("Selected pages do not support both formal evidence anchors; no formal examples were accepted")
    if not eligible:
        warnings.append("No complete, verified source units eligible for candidate generation")
    flagged = sum(bool(material.extraction_issues) for material in materials)
    if flagged:
        warnings.append(f"{flagged} material units flagged for extraction review")
    return {
        "id": version, "schema": SCHEMA_VERSION, "code": code, "created_at": utc_now(),
        "config": config.model_dump(mode="json"), "sources": sources, "status": "prepared", "attempt": 0,
        "task_id": None, "error": None, "stage": "План зафиксирован", "warnings": warnings,
        "material": [material.model_dump(mode="json") for material in materials],
        "formal_evidence": [ref.model_dump(mode="json") for ref in evidence],
        "split_plan": {"formal": formal, "free": candidate_groups,
                       "grouping": "Structural roles and distractor counts; disjoint formal families; overlapping free sources together",
                       "seed": config.seed, "plan_seed": plan_seed},
        "completed": [], "examples": [], "unit_errors": {}, "generation_batches": {}, "exports": [], "review_history": [],
    }


def summarize(state: dict) -> dict:
    examples = state["examples"]
    statuses = Counter(example["review_status"] for example in examples)
    accepted = [example for example in examples if example["review_status"] == "accepted"]
    plan = state["split_plan"]
    batches = state.get("generation_batches", {})
    usage = [batch["usage"] for batch in batches.values() if batch.get("usage")]
    totals = Counter()
    for measurement in usage:
        totals.update(measurement)
    return {key: state[key] for key in ("id", "created_at", "status", "task_id", "config", "sources", "warnings", "error", "exports")} | {
        "done": len(state["completed"]), "total": len(plan["formal"])+len(plan["free"]),
        "stage": state.get("stage", ""),
        "accepted_by_split": {s: sum(e["split"] == s for e in accepted) for s in SPLITS},
        "counts": dict(statuses), "failed_units": len(state["unit_errors"]),
        "semantic_exports": [{"dataset_version": item["dataset_version"], "sha256": item["sha256"]}
                             for item in state.get("semantic_exports", [])],
        "generation_usage": {"known_requests": len(usage), "unknown_requests": len(batches)-len(usage),
                             "totals": dict(totals) if usage else None},
        "duplicate_count": sum(any(c["name"] == "duplicates" and c["status"] == "failed"
                                   for c in e["validation_results"]) for e in examples),
    }


def _current(state: dict, attempt: int) -> bool:
    return state["attempt"] == attempt and state["status"] in {"queued", "running"}


def save_unit(store: RunStore, run_id: str, attempt: int, unit_key: str,
              examples: list[Example], issue: str = "", batch: dict | None = None) -> bool:
    with store.edit(run_id) as state:
        if not _current(state, attempt) and not (
            state["attempt"] == attempt and state["status"] == "pausing" and state.get("inflight") == unit_key
        ):
            return False
        if unit_key in state["completed"]:
            return True
        existing = [Example.model_validate(item) for item in state["examples"] if item["review_status"] != "rejected"]
        for example in examples:
            match = next(((e, why) for e in existing if (why := duplicates(example, e))), None)
            if match:
                other, why = match
                detail = f"{why}: {other.example_id} ({other.split})"
                example.validation_results.append(Check(name="duplicates", status="failed", detail=detail))
                example.review_status = "rejected"
                example.review = None
                example.rejection_reasons.append(detail)
            else:
                example.validation_results.append(Check(name="duplicates", status="passed", detail="No close duplicate detected"))
            if example.review_status != "rejected":
                existing.append(example)
            state["examples"].append(example.model_dump(mode="json"))
        if issue:
            state["unit_errors"][unit_key] = issue
        if batch:
            state.setdefault("generation_batches", {})[unit_key] = batch
        state["completed"].append(unit_key)
        if state.get("inflight") == unit_key:
            state.pop("inflight")
    return True


async def run_dataset(store: RunStore, run_id: str, attempt: int, ctx) -> dict:
    with store.edit(run_id) as state:
        if not _current(state, attempt):
            return {"status": "cancelled"}
        state["status"] = "running"
        state["stage"] = "Проверка сохранённого плана"
        snapshot = state
    config = DatasetConfig.model_validate(snapshot["config"])
    sources = [SourceRef.model_validate(item) for item in snapshot["formal_evidence"]]
    materials = {item["material_id"]: Material.model_validate(item) for item in snapshot["material"]}
    formal = [(f"case:{p['group_id']}", p) for p in snapshot["split_plan"]["formal"]]
    free = [(f"book:{p['material_id']}", p) for p in snapshot["split_plan"]["free"]]
    try:
        for index, (key, item) in enumerate(formal+free):
            current = store.load(run_id)
            if await ctx.is_cancelled() or not _current(current, attempt):
                with store.edit(run_id) as saved:
                    if _current(saved, attempt) or (saved["attempt"] == attempt and saved["status"] == "pausing"):
                        saved["status"] = "cancelled"
                        saved["stage"] = "Остановлено с сохранением результата"
                return {"status": "cancelled"}
            if key in current["completed"]:
                continue
            phase = "Программная проверка" if key.startswith("case:") else "Кандидаты локальной модели"
            if phase != current.get("stage"):
                with store.edit(run_id) as saved:
                    if not _current(saved, attempt):
                        return {"status": "cancelled"}
                    saved["stage"] = phase
            await ctx.set_progress(index/max(1, len(formal)+len(free)), message=phase)
            batch = None
            if key.startswith("case:"):
                params = {name: value for name, value in item.items() if name not in {"facts", "query"}}
                frozen = ([Fact(**fact) for fact in item["facts"]], Fact(**item["query"])) if "query" in item else None
                drafts = [formal_example(run_id, config, CasePlan(**params), sources, frozen)]
                issue = ""
            else:
                material = materials[item["material_id"]]
                prompt = candidate_prompt(config, material)
                with store.edit(run_id) as saved:
                    if not _current(saved, attempt):
                        return {"status": "cancelled"}
                    saved["inflight"] = key
                reply = await asyncio.to_thread(generate_configured_text, config.model, prompt, config.seed,
                                                config.temperature, config.max_tokens)
                batch = {"model": config.model, "provider": "ollama", "prompt_version": PROMPT_VERSION,
                         "prompt_hash": digest(prompt), "response_hash": digest(reply["text"]), "usage": reply.get("usage"),
                         "seed": config.seed, "temperature": config.temperature, "max_tokens": config.max_tokens}
                try:
                    drafts = read_candidates(run_id, config, material, item["group_id"], reply, prompt)
                    issue = ""
                except (ValidationError, ValueError) as exc:
                    drafts = []
                    locations = [".".join(map(str, error["loc"])) or "JSON" for error in exc.errors(include_input=False)][:6] if isinstance(exc, ValidationError) else []
                    issue = f"Invalid candidate batch ({type(exc).__name__}): " + (", ".join(locations) or "response format")
                    # The evaluator can inspect the rejected output; do not echo it to the task console.
                    batch["rejected_response"] = reply["text"]
                batch["candidate_count"] = len(drafts)
            if await ctx.is_cancelled():
                with store.edit(run_id) as saved:
                    if _current(saved, attempt) or (saved["attempt"] == attempt and saved["status"] == "pausing"):
                        saved["status"] = "cancelled"
                        saved["stage"] = "Остановлено с сохранением результата"
                return {"status": "cancelled"}
            if not save_unit(store, run_id, attempt, key, drafts, issue, batch):
                return {"status": "cancelled"}
            if store.load(run_id)["status"] == "pausing":
                with store.edit(run_id) as saved:
                    if saved["attempt"] == attempt and saved["status"] == "pausing":
                        saved["status"] = "cancelled"
                        saved["stage"] = "Остановлено с сохранением результата"
                        return {"status": "cancelled"}
        with store.edit(run_id) as saved:
            if _current(saved, attempt):
                saved["status"] = "completed"
                saved["stage"] = "Рецензия и экспорт"
            status = saved["status"]
        await ctx.set_progress(1.0, message="Проверка и рецензия")
        return {"status": status, "dataset_id": run_id}
    except asyncio.CancelledError:
        # A shutdown keeps this attempt resumable; an explicit cancellation was recorded by the route.
        raise
    except Exception as exc:
        with store.edit(run_id) as saved:
            if _current(saved, attempt) or (saved["attempt"] == attempt and saved["status"] == "pausing"):
                saved.pop("inflight", None)
                saved["status"] = "failed"
                saved["stage"] = "Подготовка прервана ошибкой"
                saved["error"] = str(exc)
        raise


def review_example(state: dict, example_id: str, request: ReviewRequest) -> dict:
    for index, raw in enumerate(state["examples"]):
        if raw["example_id"] != example_id:
            continue
        example = Example.model_validate(raw)
        if example.split == "test" or example.verification:
            raise RunConflict("Controlled examples are fixed by their verified plan")
        if state["status"] in {"queued", "running", "pausing"}:
            raise RunConflict("Complete or pause generation before reviewing an example")
        if request.input is not None or request.target is not None:
            preserved = [
                check for check in example.validation_results
                if check.name in {"candidate_evidence", "task_type"}
            ]
            example.input = request.input if request.input is not None else example.input
            example.target = request.target if request.target is not None else example.target
            material = next(m for m in state["material"] if m["material_id"] == example.skill_id)
            example.validation_results = validate(example, material["text"], material["extraction_issues"],
                                                  state["config"]["language"])
            existing_names = {check.name for check in example.validation_results}
            for check in preserved:
                if check.name not in existing_names:
                    example.validation_results.append(check)
                    existing_names.add(check.name)
            if example.task_type not in state["config"]["task_types"] and "task_type" not in existing_names:
                example.validation_results.append(
                    Check(name="task_type", status="failed", detail="Task type is outside configured selection")
                )
            for other in state["examples"]:
                if other["example_id"] != example_id and other["review_status"] != "rejected":
                    why = duplicates(example, Example.model_validate(other))
                    if why:
                        example.validation_results.append(Check(name="duplicates", status="failed", detail=why))
                        break
        # A new decision cannot inherit approval from an older wording.
        for check in example.validation_results:
            if check.name in {"source_support", "answer_correctness"}:
                check.status = "pending"
                check.detail = "Substantive review required for this decision"
        finalize_candidate(example)
        if request.decision == "accepted":
            if example.rejection_reasons or not (request.verified_extraction and request.verified_source and request.verified_answer):
                raise RunConflict("Acceptance requires passing automatic checks and all three manual assessments")
            for check in example.validation_results:
                if check.name in {"source_support", "answer_correctness"}:
                    check.status = "passed"
                    check.detail = request.basis
        example.review_status = request.decision
        example.review = Approval(kind="human", reviewer=request.reviewer, basis=request.basis, time_utc=utc_now())
        if request.decision == "rejected":
            example.rejection_reasons.append(request.basis)
        state["review_history"].append({"example_id": example_id, "previous": raw, "decision": request.model_dump(mode="json"),
                                        "time_utc": example.review.time_utc})
        result = example.model_dump(mode="json")
        state["examples"][index] = result
        return result
    raise FileNotFoundError("Unknown example")
