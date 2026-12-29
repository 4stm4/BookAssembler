"""Immutable training and evaluator bundles with verifiable row provenance."""

import hashlib
from collections import Counter
from itertools import combinations
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from src.eval.sft_generation import duplicates, validate
from src.eval.sft_material import canonical_bytes, digest
from src.eval.sft_models import Example
from src.eval.sft_profile import shortcut_markers
from src.eval.sft_runs import SPLITS, RunConflict, RunStore


def _jsonl(records) -> bytes:
    return b"".join(canonical_bytes(record)+b"\n" for record in records)


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _messages(example: Example) -> dict:
    return {"messages": [{"role": "user", "content": example.input}, {"role": "assistant", "content": example.target}]}


def _quality(state: dict, examples: list[Example]) -> tuple[dict, dict[str, list[Example]]]:
    accepted = [e for e in examples if e.review_status == "accepted"]
    for e in accepted:
        if not e.review or not e.validation_results or any(c.status != "passed" for c in e.validation_results):
            raise RunConflict("An accepted example has incomplete validation")
        if e.review.kind == "program" and not e.verification:
            raise RunConflict("A free candidate cannot be accepted by the generator")
        if e.review.kind == "program" and any(check.status != "passed" for check in validate(
            e, "", [], state["config"]["language"]
        )):
            raise RunConflict("A controlled example no longer matches its independent verifier")
    by_split = {split: [e for e in accepted if e.split == split] for split in SPLITS}
    groups = {split: {e.group_id for e in part} for split, part in by_split.items()}
    cross = sorted(set().union(*(groups[a] & groups[b] for a, b in combinations(SPLITS, 2))))
    intersections = [(a.example_id, b.example_id) for a, b in combinations(accepted, 2)
                     if a.split != b.split and duplicates(a, b)]
    markers = shortcut_markers([(e.split, e.input, e.target) for e in accepted if e.verification])
    if cross or intersections or markers:
        raise RunConflict(f"Split leakage: {len(cross)} groups, {len(intersections)} close pairs, {len(markers)} label markers")
    split_stats = {}
    for split, part in by_split.items():
        expected = state["config"]["split_sizes"][split] if state["config"]["profile"] else 0
        split_stats[split] = {
            "count": len(part), "groups": len(groups[split]),
            "labels": dict(Counter(e.target for e in part if e.verification)),
            "goal": expected, "shortfall": max(0, expected-len(part)),
            "example_ids": [e.example_id for e in part],
        }
    batches = state.get("generation_batches", {})
    known_usage = [batch["usage"] for batch in batches.values() if batch.get("usage")]
    usage_totals = Counter()
    for usage in known_usage:
        usage_totals.update(usage)
    return {
        "splits": split_stats,
        "review_statuses": dict(Counter(e.review_status for e in examples)),
        "program_verified": sum(e.review.kind == "program" for e in accepted),
        "human_accepted": sum(e.review.kind == "human" for e in accepted),
        "free_llm_examples": sum(e.generation_metadata.method == "local_llm" for e in examples),
        "cross_split_groups": cross, "cross_split_near_duplicates": intersections,
        "shortcut_markers": markers,
        "duplicate_rejections": sum(any(c.name == "duplicates" and c.status == "failed"
                                        for c in e.validation_results) for e in examples),
        "rejections": dict(Counter(reason for e in examples for reason in e.rejection_reasons)),
        "unit_errors": state["unit_errors"], "warnings": state["warnings"],
        "generation_usage": {"known_requests": len(known_usage), "unknown_requests": len(batches)-len(known_usage),
                             "totals": dict(usage_totals) if known_usage else None},
        "checks": ["exact input, near-text similarity, and structural group identity",
                   "single-token perfect label markers on controlled examples"],
    }, by_split


def _zip(path: Path, files: dict[str, bytes]) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as tempfile:
        temp_path = Path(tempfile.name)
    try:
        with ZipFile(temp_path, "w", compression=ZIP_DEFLATED) as bundle:
            for name, data in sorted(files.items()):
                entry = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                entry.compress_type = ZIP_DEFLATED
                entry.external_attr = 0o640 << 16
                bundle.writestr(entry, data)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def publish(store: RunStore, run_id: str) -> dict:
    with store.edit(run_id) as state:
        if state["status"] in {"queued", "running", "pausing"}:
            raise RunConflict("Wait for or pause generation before publishing a snapshot")
        examples = [Example.model_validate(item) for item in state["examples"]]
        quality, splits = _quality(state, examples)
        if not any(splits.values()):
            raise RunConflict("No examples have been accepted")
        export_id = "v-" + digest([state["id"], state["examples"], quality])[:20]
        previous = next((e for e in state["exports"] if e["id"] == export_id), None)
        if previous:
            return previous
        directory = store.path(run_id).parent / export_id
        directory.mkdir(exist_ok=True)
        sidecar = []
        files = {}
        for split, items in splits.items():
            filename = f"{split}.jsonl"
            messages = [_messages(item) for item in items]
            files[filename] = _jsonl(messages)
            for row, (item, message) in enumerate(zip(items, messages), 1):
                sidecar.append({"file": filename, "line": row, "sha256": _hash(canonical_bytes(message)),
                                "example_id": item.example_id})
        shuffle_plan = state["split_plan"]
        split_plan = [{key: item[key] for key in ("group_id", "split", "family")} for item in shuffle_plan["formal"]]
        split_plan.extend({**item, "family": "book-candidate"} for item in shuffle_plan["free"])
        manifest = {
            "schema_version": state["schema"], "dataset_version": state["id"], "export_version": export_id,
            "code": state["code"], "sources": state["sources"], "configuration": state["config"],
            "generation_model": {"provider": "ollama", "model": state["config"]["model"]},
            "acceptance": "Independent formal verifier or human confirmation of extraction, source support and correctness; "
                          "passing structural, copy, leakage and duplicate checks",
            "split_plan": {"seed": shuffle_plan["seed"], "rules": shuffle_plan["grouping"], "groups": split_plan},
            "sizes": {split: len(items) for split, items in splits.items()},
            "reproduction": {"dataset": run_id, "saved_export": export_id, "stored_model_outputs": True},
        }
        readme = (
            f"# BookAssembler SFT {export_id}\n\n"
            "`train.jsonl` is the only training input. `valid.jsonl` is for validation and `test.jsonl` is for the evaluator. "
            "Both evaluation files contain gold assistant replies. Give the evaluated model only the user message. "
            "The evaluator bundle and `examples.jsonl` contain answers, sources and private review data.\n\n"
            "Each line contains `messages` with `user` and `assistant` roles. Apply the receiving model's chat template "
            "when loading the data. Sidecar line numbers start at 1 and SHA-256 covers canonical UTF-8 JSON without LF. "
            "Source `pdf_page` is the physical one-based page number. Bboxes are normalized to the source page.\n\n"
            "The formal profile distinguishes confirmation, refutation and missing evidence. Facts are consistent and "
            "do not overwrite one another over time. Free model outputs require independent substantive review.\n\n"
            f"Retrieve this immutable snapshot with GET `/api/v1/sft/datasets/{run_id}/exports/{export_id}`. "
            "Repeating a model request with the same seed does not guarantee identical generation.\n"
        )
        train_files = {"train.jsonl": files["train.jsonl"], "sidecar.jsonl": _jsonl(row for row in sidecar if row["file"] == "train.jsonl"),
                       "README.md": ("# Training split\n\nLoad `train.jsonl` as SFT `messages`. "
                                     "Use the separately held evaluator bundle for validation and test.\n").encode()}
        train_manifest = {key: manifest[key] for key in ("schema_version", "dataset_version", "export_version", "code")}
        train_manifest["sizes"] = {"train": len(splits["train"])}
        train_manifest["files"] = {key: _hash(data) for key, data in train_files.items()}
        train_files["manifest.json"] = canonical_bytes(train_manifest)+b"\n"
        files["sidecar.jsonl"] = _jsonl(sidecar)
        files["examples.jsonl"] = _jsonl(e.model_dump(mode="json") for e in examples)
        files["generation_batches.jsonl"] = _jsonl(
            {"unit": key, **batch} for key, batch in sorted(state.get("generation_batches", {}).items())
        )
        files["quality_report.json"] = canonical_bytes(quality)+b"\n"
        split_rows = "\n".join(f"| {split} | {stats['count']} | {stats['groups']} | {stats['shortfall']} |"
                               for split, stats in quality["splits"].items())
        files["quality_report.md"] = (
            "# SFT quality report\n\n| Split | Accepted | Independent groups | Shortfall |\n|---|---:|---:|---:|\n"
            + split_rows + f"\n\nProgram-verified examples: {quality['program_verified']}. "
            f"Free model outputs: {quality['free_llm_examples']}. Human accepted: {quality['human_accepted']}. "
            f"Duplicate rejections: {quality['duplicate_rejections']}.\n"
        ).encode()
        files["README.md"] = readme.encode()
        manifest["files"] = {key: _hash(data) for key, data in files.items()}
        files["manifest.json"] = canonical_bytes(manifest)+b"\n"
        _zip(directory / "evaluator.zip", files)
        _zip(directory / "train-only.zip", train_files)
        info = {"id": export_id, "quality": quality}
        state["exports"].append(info)
        return info


def publish_semantic(store: RunStore, run_id: str) -> dict:
    """Publish a separate immutable semantic snapshot of accepted train rows."""
    from src.eval.learning_contract import TrainingRecord, adapt_formal, describe_contract, source_key
    from src.eval.sft_models import PROFILE

    with store.edit(run_id) as state:
        if state["status"] in {"queued", "running", "pausing"}:
            raise RunConflict("Pause generation at a checkpoint before publishing")
        if state["config"]["profile"] != PROFILE:
            raise RunConflict("The dataset has no supported semantic profile")
        examples = [Example.model_validate(raw) for raw in state["examples"]]
        _, splits = _quality(state, examples)
        pairs = []
        for example in splits["train"]:
            if example.family != "device" or not example.verification or example.review.kind != "program":
                continue
            if not example.source_refs or not all(ref.anchor_verified and ref.pdf_page for ref in example.source_refs):
                raise RunConflict("A formal training row has no verified source")
            try:
                data = adapt_formal(example, state["config"]["language"])
            except ValueError as exc:
                raise RunConflict("A formal training row failed the semantic verifier") from exc
            pairs.append((example, data))
        if not pairs:
            raise RunConflict("No accepted rows match the semantic contract")
        contract = describe_contract()
        evidence = {}
        audit = []
        for example, _ in pairs:
            refs = [ref.model_dump(mode="json") for ref in example.source_refs]
            evidence.update((source_key(ref), ref) for ref in refs)
            audit.append({
                "example_id": example.example_id, "sources": refs, "origin_type": example.origin_type,
                "source_task_id": example.source_task_id,
                "acceptance": example.review.model_dump(mode="json"),
                "validation": [check.model_dump(mode="json") for check in example.validation_results],
                "generation": example.generation_metadata.model_dump(mode="json"),
            })
        config = state["config"]
        settings = {key: config[key] for key in ("seed", "model", "language", "temperature", "max_tokens",
                                                "material_limit", "candidates_per_unit")}
        settings["plan_seed"] = state["split_plan"].get("plan_seed", config["seed"])
        version = "learn-" + digest([run_id, state["code"], settings, contract, audit,
                                     [(data.model_dump(mode="json"), e.target, _messages(e)) for e, data in pairs]])[:24]
        previous = next((item for item in state.get("semantic_exports", []) if item["dataset_version"] == version), None)
        if previous:
            return previous
        rows = [TrainingRecord(example_id=example.example_id, group_id=example.group_id, dataset_id=run_id,
                               dataset_version=version, input=data, target={"label": example.target}).model_dump(mode="json")
                for example, data in pairs]
        files = {
            "contract.json": canonical_bytes(contract)+b"\n", "train.jsonl": _jsonl(rows),
            "messages.jsonl": _jsonl(_messages(example) for example, _ in pairs),
            "audit.jsonl": _jsonl(audit),
            "sidecar.jsonl": _jsonl({"file": "train.jsonl", "line": i, "sha256": _hash(canonical_bytes(row)),
                                    "example_id": row["example_id"]} for i, row in enumerate(rows, 1)),
        }
        manifest = {
            "dataset_id": run_id, "dataset_version": version, "code": state["code"],
            "contract_id": contract["contract_id"], "contract_version": contract["contract_version"],
            "profile": PROFILE, "sizes": {"train": len(rows)},
            "labels": dict(Counter(example.target for example, _ in pairs)),
            "independent_groups": len({example.group_id for example, _ in pairs}),
            "sources": list(evidence.values()), "settings": settings,
            "files": {path: _hash(body) for path, body in files.items()},
            "checks": ["independent fact lookup", "verified PDF evidence", "split groups and duplicate audit"],
        }
        files["manifest.json"] = canonical_bytes(manifest)+b"\n"
        directory = store.path(run_id).parent / version
        directory.mkdir(exist_ok=True)
        artifact = directory / "semantic-train.zip"
        _zip(artifact, files)
        messages = [_messages(example) for example, _ in pairs]
        legacy_files = {
            "train.jsonl": files["messages.jsonl"],
            "sidecar.jsonl": _jsonl({"file": "train.jsonl", "line": i, "sha256": _hash(canonical_bytes(message)),
                                    "example_id": row["example_id"]}
                                   for i, (message, row) in enumerate(zip(messages, rows, strict=True), 1)),
            "README.md": b"# Compatible messages export\n\nUse the user and assistant roles as SFT training data.\n",
        }
        legacy_manifest = {"schema_version": state["schema"], "dataset_version": run_id, "export_version": version,
                           "sizes": manifest["sizes"], "code": state["code"],
                           "files": {name: _hash(body) for name, body in legacy_files.items()}}
        legacy_files["manifest.json"] = canonical_bytes(legacy_manifest)+b"\n"
        legacy_artifact = directory / "messages-train.zip"
        _zip(legacy_artifact, legacy_files)
        info = {"dataset_id": run_id, "dataset_version": version, "sha256": _hash(artifact.read_bytes()),
                "bytes": artifact.stat().st_size, "manifest": manifest,
                "messages": {"sha256": _hash(legacy_artifact.read_bytes()), "bytes": legacy_artifact.stat().st_size}}
        state.setdefault("semantic_exports", []).append(info)
        return info
