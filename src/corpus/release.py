"""Freeze recipes, build deterministic role-separated packages and check them."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from src.corpus import profiles
from src.corpus.inventory import canonical, digest
from src.corpus.reader import SCOPES, verify
from src.corpus.text import SPLITS, auto_collapse, plan_splits, words

POLICY = {"id": "school-pilot-v1", "micro_cer_lte": [1, 100], "group_cer_lte": [2, 100],
          "min_control_chars": 10000, "min_group_chars": 500, "min_control_pages": 30,
          "min_critical_per_category": 20, "min_retention": [95, 100],
          "passage_words": 80, "frozen_before_results": True}


class BlockedRelease(ValueError):
    pass


def _write_jsonl(package, name: str, rows) -> dict:
    sha = hashlib.sha256()
    count = size = 0
    with package.open(_zip_info(name), "w") as stream:
        for row in rows:
            line = canonical(row) + b"\n"
            stream.write(line)
            sha.update(line)
            size += len(line)
            count += 1
    return {"sha256": sha.hexdigest(), "bytes": size, "lines": count}


def _zip_info(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    return info


def _write_document(package, name: str, value: dict) -> dict:
    raw = canonical(value) + b"\n"
    package.writestr(_zip_info(name), raw)
    return {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


def _example(unit: dict, tokenizer: profiles.DictionaryTokenizer, profile: str, seed: int, window: int) -> dict:
    source = unit["text"]
    identifier = digest(["kae.corpus.example.v1", [unit["unit_id"]], profile,
                         profiles.RECIPE_VERSION, seed, window, 0, unit.get("task")])
    if profile == "clm_v1":
        return {"id": identifier, "text": source}
    if profile in {"mlm_v1", "span_v1"}:
        encoded = tokenizer.encode(source)
        if not encoded or len(encoded) + 2 > window:
            return {"reason": "PROFILE_WINDOW_EXCEEDED"}
        rng = profiles.recipe_random(seed, profile, unit["unit_id"])
        positions = sorted(rng.sample(range(len(encoded)), max(1, round(len(encoded) * 0.15))))
        if profile == "mlm_v1":
            actions = rng.choices(["mask", "random", "keep"], weights=[80, 10, 10], k=len(positions))
            random_ids = [rng.randrange(TOKEN_START, profiles.WORD_OFFSET + len(tokenizer.entries))
                          for _ in range(actions.count("random"))]
            before = [1, *encoded, 2]
            result = profiles.mlm(before, [i + 1 for i in positions], actions, random_ids)
            return {"id": identifier, "source": source, "before": before, **result}
        spans = []
        for i in positions:
            if spans and spans[-1][1] == i:
                spans[-1][1] = i + 1
            else:
                spans.append([i, i + 1])
        result = profiles.span(encoded, spans)
        if len(result.get("target_ids", [])) > window:
            return {"reason": "PROFILE_WINDOW_EXCEEDED"}
        return {"id": identifier, "source": source, **result}
    task = unit.get("task") or {}
    if task.get("profile") != profile or unit.get("review_state") != "image_verified":
        return {"reason": "PROFILE_ANNOTATION_REQUIRED"}
    if profile == "ru_norm_v1":
        if "input" not in task or "surfaces" not in task:
            return {"reason": "PROFILE_ANNOTATION_REQUIRED"}
        result = profiles.normalization(task["input"], source, surfaces=task["surfaces"])
    elif profile == "qa_v1":
        if any(k not in task for k in ("question", "answer", "answer_span")):
            return {"reason": "PROFILE_ANNOTATION_REQUIRED"}
        result = profiles.qa(source, task["question"], task["answer"], True, task["answer_span"])
        if result["status"] == "keep":
            result = {"evidence": source, "question": task["question"], "answer": result["answer"],
                      "answer_span": task["answer_span"]}
    else:
        if "input" not in task or "operation" not in task:
            return {"reason": "PROFILE_ANNOTATION_REQUIRED"}
        result = profiles.correction(source, task["input"], task["operation"], True)
    if not result.get("reason"):
        input_text = ((result["question"] + "\n\n" + result["evidence"]) if profile == "qa_v1" else result["input"])
        target_text = (result["answer"] if profile == "qa_v1" else result["target"])
        input_ids = tokenizer.encode_task(input_text, profile)
        target_ids = tokenizer.encode_task(target_text, profile)
        if max(len(input_ids), len(target_ids)) > window:
            return {"reason": "PROFILE_WINDOW_EXCEEDED"}
        result.update(input_ids=input_ids, target_ids=target_ids)
    return {"id": identifier, **result}


TOKEN_START = profiles.BYTE_OFFSET


def leakage(units: list[dict], minimum: int = 80) -> list[dict]:
    """Check exact lexical runs and unresolved high-similarity passage candidates."""
    identities: dict[str, dict] = {}
    passages: dict[bytes, dict] = {}
    failures = []
    near_index: dict[bytes, list[int]] = defaultdict(list)
    near_windows = []
    for unit in units:
        tokens = words(unit["text"])
        if len(tokens) >= 5:
            identity = digest(tokens)
            previous = identities.setdefault(identity, unit)
            if previous["split"] != unit["split"]:
                failures.append({"reason": "RECORD_LEAK", "units": [previous["unit_id"], unit["unit_id"]]})
        for offset in range(len(tokens) - minimum + 1):
            if len(passages) >= 750_000:
                raise BlockedRelease("LEAKAGE_INDEX_LIMIT")
            window = " ".join(tokens[offset:offset + minimum]).encode()
            key = hashlib.sha256(window).digest()
            previous = passages.setdefault(key, unit)
            if previous["split"] != unit["split"]:
                failures.append({"reason": "PASSAGE_LEAK", "units": [previous["unit_id"], unit["unit_id"]]})
                break
        if len(tokens) >= 100:
            starts = sorted({*range(0, len(tokens) - 99, 25), len(tokens) - 100})
            for offset in starts:
                shingles = {hashlib.blake2b(" ".join(tokens[i:i + 5]).encode(), digest_size=12).digest()
                            for i in range(offset, offset + 96)}
                hits = Counter(index for shingle in shingles for index in near_index[shingle]
                               if near_windows[index][1]["split"] != unit["split"])
                for index, shared in hits.items():
                    other, previous = near_windows[index]
                    if 100 * shared >= 85 * (len(shingles) + len(other) - shared):
                        failures.append({"reason": "PASSAGE_NEAR_MATCH",
                                         "units": [previous["unit_id"], unit["unit_id"]]})
                        break
                if len(near_windows) >= 250_000:
                    raise BlockedRelease("LEAKAGE_INDEX_LIMIT")
                index = len(near_windows)
                near_windows.append((shingles, unit))
                for shingle in shingles:
                    near_index[shingle].append(index)
    return failures


def _same_source_unit(left: dict, right: dict) -> bool:
    """Recognize overlapping PDF extractions of the same physical unit."""
    if any(left.get(field) != right.get(field) for field in ("family_id", "role", "text", "task")):
        return False
    fields = ("source_sha256", "snapshot_krm_id", "page_index", "bbox", "source_span", "output_span")
    return [[ref.get(field) for field in fields] for ref in left["refs"]] == [
        [ref.get(field) for field in fields] for ref in right["refs"]
    ]


def prepare(units: list[dict], *, profile: str, seed: int, window: int, pinned: dict,
            targets=(90, 5, 5), vocabulary_size=2048, supplied_tokenizer=None, order=None) -> dict:
    if profile not in profiles.PROFILES or not 2 <= window <= 16384:
        raise BlockedRelease("INVALID_RECIPE")
    group_sizes = Counter()
    candidates = []
    exclusions = []
    dedup: dict[tuple, dict] = {}
    by_id: dict[str, dict] = {}
    for unit in sorted(units, key=lambda row: (row["family_id"], row["refs"][0]["page_index"], row["unit_id"])):
        why = unit.get("reason")
        if not why and not unit["text"].strip():
            why = "EMPTY_CONTENT"
        if not why and (previous := by_id.get(unit["unit_id"])) is not None:
            if not _same_source_unit(previous, unit):
                raise BlockedRelease("UNIT_ID_COLLISION")
            why = "DUPLICATE_SOURCE_UNIT"
        key = (unit["family_id"], unit["text"])
        if not why and key in dedup and len(words(unit["text"])) >= 16 and auto_collapse(
            [unit["text"], dedup[key]["text"]], roles=[unit["role"], dedup[key]["role"]],
            different_lesson_ids=unit["refs"][0]["page_index"] != dedup[key]["refs"][0]["page_index"],
        ):
            why = "DUPLICATE_PASSAGE"
        if why:
            exclusions.append({"object_kind": "unit", "object_id": unit["unit_id"], "stage": "base",
                               "reason": why, "affected_scope": "all", "review_state": unit["review_state"],
                               "decision_revision": unit.get("review_revision", 0)})
            continue
        dedup.setdefault(key, unit)
        by_id[unit["unit_id"]] = unit
        candidates.append(unit)
        group_sizes[unit["family_id"]] += len(unit["text"])
    assignments = plan_splits(list(group_sizes), pinned=pinned, volumes=dict(group_sizes), seed=seed, targets=targets)
    if assignments.get("status") == "blocked":
        raise BlockedRelease(assignments["reason"])
    chosen = [{**unit, "split": assignments[unit["family_id"]]} for unit in candidates]
    if failures := leakage(chosen):
        raise BlockedRelease(failures[0]["reason"])
    if supplied_tokenizer is not None:
        tokenizer = profiles.DictionaryTokenizer.from_artifact(supplied_tokenizer)
        fit = []
    else:
        tokenizer, fit = profiles.fit_tokenizer((u for u in chosen if u["split"] == "train"), vocabulary_size)
    if order:
        progression = profiles.curriculum([u for u in chosen if u["split"] == "train"], order, seed)
        rank = {unit_id: index for index, unit_id in enumerate(progression)}
        chosen.sort(key=lambda row: rank.get(row["unit_id"], len(rank)))
    groups = {split: [] for split in SPLITS}
    sources = []
    trusted = {}
    qa_splits = {}
    for unit in chosen:
        record = _example(unit, tokenizer, profile, seed, window)
        if reason := record.get("reason"):
            exclusions.append({"object_kind": "unit", "object_id": unit["unit_id"], "stage": "profile",
                               "reason": reason, "affected_scope": unit["split"], "review_state": unit["review_state"],
                               "decision_revision": unit.get("review_revision", 0)})
            continue
        if profile == "qa_v1":
            evidence_key = digest([words(record["question"]), words(record["answer"])])
            if qa_splits.setdefault(evidence_key, unit["split"]) != unit["split"]:
                raise BlockedRelease("QA_CROSS_SPLIT_LEAK")
        entry = {"record_id": record["id"], "split": unit["split"], "unit_ids": [unit["unit_id"]],
                 "family_ids": [unit["family_id"]], "refs": unit["refs"], "transforms": unit["transforms"],
                 "evidence_status": unit["review_state"]}
        sources.append(entry)
        trusted[record["id"]] = {**entry, "record": record}
        groups[unit["split"]].append((record, unit))
    if any(not records for records in groups.values()):
        raise BlockedRelease("EMPTY_REQUIRED_SPLIT")
    plan = [{"family_id": family, "split": split, "member_ids": sorted({
        unit["refs"][0]["source_sha256"] for unit in chosen if unit["family_id"] == family
    }), "units": {unit["unit_id"]: digest(unit["text"])
                  for unit in chosen if unit["family_id"] == family},
             "reason": "pinned" if family in pinned else "balanced", "policy_version": 1}
            for family, split in sorted(assignments.items())]
    # The lexical fit can include training units not selected by supervised recipes.
    fit = [{**row, "split": "train"} for row in fit]
    return {"groups": groups, "sources": sources, "split_plan": plan, "fit": fit, "exclusions": exclusions,
            "tokenizer": tokenizer, "trusted": trusted, "recipe": {
                "profile": profile, "seed": seed, "window": window, "order": order or {},
                "targets": list(targets), "recipe_version": profiles.RECIPE_VERSION,
                "tokenizer_origin": "external" if supplied_tokenizer is not None else "train-only",
            }}


def export(directory: Path, snapshot: str, prepared: dict, quality_report: dict, build_revision: str) -> dict:
    artifact = prepared["tokenizer"].artifact()
    recipe = prepared["recipe"]
    tokenizer = prepared["tokenizer"]
    output = {}
    for scope, split in SCOPES.items():
        records = prepared["groups"][split]
        target = directory / f"{scope}.zip"
        with zipfile.ZipFile(target, "w", compresslevel=6) as package:
            files = {f"{split}.jsonl": _write_jsonl(package, f"{split}.jsonl", (row for row, _ in records))}
            files[f"{split}.index.jsonl"] = _write_jsonl(package, f"{split}.index.jsonl", (
                {"row": i, "record_id": record["id"], "unit_ids": [unit["unit_id"]],
                 "line_sha256": hashlib.sha256(canonical(record)).hexdigest()}
                for i, (record, unit) in enumerate(records, 1)
            ))
            counts = {"rows": len(records), "tokens": 0, "loss_positions": 0}
            if recipe["profile"] != "clm_v1":
                for record, unit in records:
                    counts["tokens"] += len(tokenizer.encode(unit["text"]))
                    counts["loss_positions"] += (sum(token != -100 for token in record["labels"])
                                                 if recipe["profile"] == "mlm_v1" else len(record["target_ids"]))

            def token_rows():
                for record, _ in records:
                    encoded = tokenizer.encode(record["text"])
                    counts["tokens"] += len(encoded)
                    counts["loss_positions"] += len(encoded) + 1
                    for i, row in enumerate(profiles.clm_windows(encoded, recipe["window"])):
                        yield {"record_id": record["id"], "window_index": i, **row}

            if recipe["profile"] == "clm_v1":
                key = f"{split}.tokens.jsonl"
                files[key] = _write_jsonl(package, key, token_rows())
            files["tokenizer.json"] = _write_document(package, "tokenizer.json", artifact)
            if scope == "evaluator":
                for key in ("sources", "split_plan", "exclusions", "fit"):
                    files[f"{key}.jsonl"] = _write_jsonl(package, f"{key}.jsonl", prepared[key])
                files["quality_report.json"] = _write_document(package, "quality_report.json", quality_report)
            _write_document(package, "manifest.json", {
                "schema_version": "kae.corpus.release.v1", "snapshot_id": snapshot,
                "profile_id": recipe["profile"], "recipe_sha256": digest(recipe),
                "split_plan_sha256": digest(prepared["split_plan"]), "scope": scope,
                "build_revision": build_revision, "tokenizer_sha256": files["tokenizer.json"]["sha256"],
                "shift": "pre_shifted" if recipe["profile"] == "clm_v1" else None,
                "window": recipe["window"], "seed": recipe["seed"], "files": files, "counts": counts,
            })
        with target.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        check = verify(target, receipt_sha256=checksum, trusted=prepared["trusted"])
        output[scope] = {"sha256": checksum, "bytes": target.stat().st_size, **check}
    return output


def check_release_file(path: Path, claim: dict) -> None:
    with path.open("rb") as stream:
        if os.fstat(stream.fileno()).st_size != claim["bytes"] or (
            hashlib.file_digest(stream, "sha256").hexdigest() != claim["sha256"]
        ):
            raise BlockedRelease("RELEASE_ARTIFACT_MISMATCH")


def read_release_receipt(directory: Path, snapshot: str, *, expected: dict | None = None) -> dict:
    receipt_path = directory / "receipt.json"
    try:
        if receipt_path.stat().st_size > 1024 * 1024:
            raise BlockedRelease("RELEASE_RECEIPT_MISMATCH")
        receipt = json.loads(receipt_path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BlockedRelease("RELEASE_RECEIPT_MISMATCH") from exc
    if not isinstance(receipt, dict) or set(receipt) != set(SCOPES) or (expected is not None and receipt != expected):
        raise BlockedRelease("RELEASE_RECEIPT_MISMATCH")
    for scope, claim in receipt.items():
        if not isinstance(claim, dict) or claim.get("scope") != scope or claim.get("snapshot_id") != snapshot:
            raise BlockedRelease("RELEASE_RECEIPT_MISMATCH")
        try:
            check_release_file(directory / f"{scope}.zip", claim)
        except (KeyError, OSError, TypeError) as exc:
            raise BlockedRelease("RELEASE_ARTIFACT_MISMATCH") from exc
    return receipt


def sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def publish(destination: Path, snapshot: str, prepared: dict, report: dict, build_revision: str, *,
            expected: dict | None = None) -> dict:
    """Verify two whole builds before moving a release into the visible namespace."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        receipt = read_release_receipt(destination, snapshot, expected=expected)
        sync_directory(destination.parent)
        return receipt
    with tempfile.TemporaryDirectory(prefix=".candidate-", dir=destination.parent) as work:
        directory = Path(work)
        first, second = directory / "first", directory / "second"
        first.mkdir()
        second.mkdir()
        receipt = export(first, snapshot, prepared, report, build_revision)
        if export(second, snapshot, prepared, report, build_revision) != receipt:
            raise BlockedRelease("NON_REPRODUCIBLE_BUILD")
        if expected is not None and receipt != expected:
            raise BlockedRelease("RELEASE_ARTIFACT_MISMATCH")
        (first / "receipt.json").write_bytes(canonical(receipt) + b"\n")
        for artifact in first.iterdir():
            with artifact.open("rb") as stream:
                os.fsync(stream.fileno())
        sync_directory(first)
        try:
            os.rename(first, destination)
        except OSError as exc:
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            receipt = read_release_receipt(destination, snapshot, expected=receipt)
        sync_directory(destination.parent)
        sync_directory(destination.parent.parent)
        return receipt
