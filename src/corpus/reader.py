"""Independent RFC 0023 consumer. Run as python -m src.corpus.reader PACKAGE."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path

SCOPES = {"train-only": "train", "validation": "valid", "evaluator": "test"}
TOKEN_OFFSET = 36
DICTIONARY_OFFSET = 292
PRIVATE_FILES = {"sources.jsonl", "split_plan.jsonl", "exclusions.jsonl", "quality_report.json", "fit.jsonl"}


class InvalidPackage(ValueError):
    pass


def _require(condition, reason: str) -> None:
    if not condition:
        raise InvalidPackage(reason)


def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json(raw: bytes):
    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result, "DUPLICATE_JSON_KEY")
            result[key] = value
        return result

    def invalid_value(value):
        raise InvalidPackage("NONFINITE_JSON")

    return json.loads(raw.decode("utf-8"), object_pairs_hook=pairs, parse_constant=invalid_value)


def _encode(text: str, dictionary: dict) -> list[int]:
    tokens = []
    for part in re.findall(r"\w+|\s+|[^\w\s]", text):
        if part in dictionary:
            tokens.append(dictionary[part])
        else:
            tokens.extend(TOKEN_OFFSET + byte for byte in part.encode("utf-8"))
    return tokens


def _verify_labels(record: dict, rows: list[dict], tokens: list[int], period: int) -> int:
    _require(1 <= period <= 16384, "INVALID_WINDOW")
    sequence = [1] + tokens + [2]
    offset = 0
    for i, row in enumerate(rows):
        _require(row.get("window_index") == i, "WINDOW_INDEX")
        _require(set(row) == {"record_id", "window_index", "input_ids", "labels", "attention_mask"},
                 "TOKEN_SCHEMA")
        x, y, mask = row["input_ids"], row["labels"], row["attention_mask"]
        _require(all(isinstance(arr, list) and len(arr) == period and
                     all(type(token) is int for token in arr) for arr in (x, y, mask)), "TOKEN_SCHEMA")
        active = min(len(sequence) - 1 - offset, period)
        _require(active > 0, "EXTRA_WINDOW")
        for j in range(period):
            if j < active:
                _require((x[j], y[j], mask[j]) == (sequence[offset], sequence[offset + 1], 1),
                         "TARGET_PAIR_MISMATCH")
                offset += 1
            else:
                _require((x[j], y[j], mask[j]) == (0, -100, 0), "INVALID_PADDING")
    _require(offset == len(sequence) - 1, "MISSING_TARGET_PAIR")
    return offset


@contextmanager
def open_verified_package(path: Path, *, receipt_sha256: str | None = None,
                          trusted: dict[str, dict] | None = None, expected_scope: str | None = None):
    """Keep the checked archive open for a consumer to read."""
    with ExitStack() as stack:
        try:
            stream = stack.enter_context(path.open("rb"))
            if receipt_sha256:
                checksum = hashlib.file_digest(stream, "sha256").hexdigest()
                _require(checksum == receipt_sha256, "RECEIPT_MISMATCH")
                stream.seek(0)
            package = stack.enter_context(zipfile.ZipFile(stream))
            report = _verify_zip(package, trusted, expected_scope=expected_scope)
        except InvalidPackage:
            raise
        except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
            raise InvalidPackage("INVALID_PACKAGE") from exc
        yield package, report


def verify(path: Path, *, receipt_sha256: str | None = None,
           trusted: dict[str, dict] | None = None) -> dict:
    """Read archive and independently recompute contents, index and CLM targets."""
    with open_verified_package(path, receipt_sha256=receipt_sha256, trusted=trusted) as (_, report):
        return report


_MAX_META_BYTES = 16 * 1024 * 1024
_MAX_PACKAGE_BYTES = 8 * 1024**3


def _read_member_bounded(package: zipfile.ZipFile, name: str, limit: int) -> bytes:
    with package.open(name) as stream:
        raw = stream.read(limit + 1)
    _require(len(raw) <= limit, "PACKAGE_SIZE_LIMIT")
    return raw


def _verify_zip(package: zipfile.ZipFile, trusted: dict[str, dict] | None, *, expected_scope: str | None = None) -> dict:
    filenames = package.namelist()
    _require(len(filenames) == len(set(filenames)), "DUPLICATE_FILE")
    _require("manifest.json" in filenames and all("/" not in name and "\\" not in name for name in filenames),
             "FILE_SCOPE")
    _require(sum(info.file_size for info in package.infolist()) <= _MAX_PACKAGE_BYTES, "PACKAGE_SIZE_LIMIT")
    manifest = _json(_read_member_bounded(package, "manifest.json", _MAX_META_BYTES))
    _require(manifest.get("schema_version") == "kae.corpus.release.v1", "RELEASE_SCHEMA")
    scope = manifest["scope"]
    _require(scope in SCOPES, "FILE_SCOPE")
    _require(expected_scope is None or scope == expected_scope, "UNEXPECTED_SCOPE")
    split = SCOPES[scope]
    profile = manifest["profile_id"]
    _require(profile in {"clm_v1", "mlm_v1", "span_v1", "ru_norm_v1", "correction_v1", "qa_v1"}, "PROFILE")
    allowed = {"manifest.json", "tokenizer.json", f"{split}.jsonl", f"{split}.index.jsonl"}
    if profile == "clm_v1":
        _require(manifest.get("shift") == "pre_shifted", "DOUBLE_SHIFT")
        allowed.add(f"{split}.tokens.jsonl")
    if scope == "evaluator":
        allowed.update(PRIVATE_FILES)
    _require(allowed == set(filenames) and set(manifest["files"]) == allowed - {"manifest.json"}, "FILE_SCOPE")

    def rows(name: str):
        with package.open(name) as stream:
            while True:
                raw = stream.readline(_MAX_META_BYTES + 1)
                if not raw:
                    break
                _require(len(raw) <= _MAX_META_BYTES, "PACKAGE_SIZE_LIMIT")
                _require(raw.endswith(b"\n") and not raw.endswith(b"\r\n") and raw != b"\n", "JSONL_LINE")
                yield _json(raw[:-1]), raw[:-1]

    total_actual = 0
    for name, claim in manifest["files"].items():
        checksum = hashlib.sha256()
        count = size = 0
        with package.open(name) as stream:
            if name.endswith(".jsonl"):
                while True:
                    chunk = stream.readline(_MAX_META_BYTES + 1)
                    if not chunk:
                        break
                    _require(len(chunk) <= _MAX_META_BYTES, "PACKAGE_SIZE_LIMIT")
                    count += 1
                    checksum.update(chunk)
                    size += len(chunk)
                    total_actual += len(chunk)
                    _require(total_actual <= _MAX_PACKAGE_BYTES, "PACKAGE_SIZE_LIMIT")
            else:
                while chunk := stream.read(65536):
                    checksum.update(chunk)
                    size += len(chunk)
                    total_actual += len(chunk)
                    _require(total_actual <= _MAX_PACKAGE_BYTES, "PACKAGE_SIZE_LIMIT")
        _require(checksum.hexdigest() == claim["sha256"] and size == claim["bytes"], "FILE_CHECKSUM")
        if name.endswith(".jsonl"):
            _require(claim["lines"] == count, "FILE_COUNT")
    tokenizer = _read_member_bounded(package, "tokenizer.json", _MAX_META_BYTES)
    _require(hash_bytes(tokenizer) == manifest["tokenizer_sha256"], "TOKENIZER_CHECKSUM")
    vocabulary = _json(tokenizer)
    _require(vocabulary["schema"] == "kae.utf8_dictionary.v1", "TOKENIZER_SCHEMA")
    entries = vocabulary["entries"]
    _require(isinstance(entries, list) and len(entries) == len(set(entries)) <= 32000 and all(
        isinstance(part, str) and 0 < len(part) <= 64 and re.fullmatch(r"\w+|\s+|[^\w\s]", part)
        for part in entries
    ), "TOKENIZER_SCHEMA")
    dictionary = {part: DICTIONARY_OFFSET + i for i, part in enumerate(entries)}
    seen, unit_splits, families, unit_hashes = set(), {}, {}, {}
    if scope == "evaluator":
        for plan, _ in rows("split_plan.jsonl"):
            family = plan["family_id"]
            _require(family not in families and plan["split"] in SCOPES.values(), "GROUP_LEAK")
            families[family] = plan["split"]
            for key, checksum in plan.get("units", {}).items():
                _require(key not in unit_splits, "GROUP_LEAK")
                unit_splits[key] = plan["split"]
                unit_hashes[key] = checksum
        sources = {}
        for source, _ in rows("sources.jsonl"):
            record_id = source["record_id"]
            _require(record_id not in sources and bool(source["refs"]), "SOURCE_INDEX")
            for family in source["family_ids"]:
                _require(families.get(family) == source["split"], "GROUP_LEAK")
            for unit in source["unit_ids"]:
                _require(unit_splits.get(unit) == source["split"], "DERIVED_LEAK")
            for ref in source["refs"]:
                bbox = ref["bbox"]
                _require(len(bbox) == 4 and all(type(n) is int for n in bbox)
                         and 0 <= bbox[0] < bbox[2] <= 1_000_000 and 0 <= bbox[1] < bbox[3] <= 1_000_000
                         and type(ref["page_index"]) is int and ref["page_index"] >= 0, "SOURCE_GEOMETRY")
                _require(all(len(ref[key]) == 2 and 0 <= ref[key][0] < ref[key][1]
                             for key in ("source_span", "output_span")), "SOURCE_SPAN")
            if trusted is not None:
                _require(trusted.get(record_id, {}).get("refs") == source["refs"], "SOURCE_INDEX")
            sources[record_id] = source
        for fit, _ in rows("fit.jsonl"):
            _require(unit_splits.get(fit["unit_id"]) == "train" and
                     unit_hashes.get(fit["unit_id"]) == fit["text_sha256"], "TOKENIZER_SPLIT_LEAK")
    else:
        sources = None
    rows_seen = 0
    tokens_seen = 0
    pairs_seen = 0
    token_rows = iter(rows(f"{split}.tokens.jsonl")) if profile == "clm_v1" else iter(())
    next_window = next(token_rows, None)
    for (record, raw), (index, _) in zip(rows(f"{split}.jsonl"), rows(f"{split}.index.jsonl"), strict=True):
        rows_seen += 1
        key = record["id"]
        _require(isinstance(key, str) and key not in seen, "RECORD_DUPLICATE")
        seen.add(key)
        _require(index["row"] == rows_seen and index["record_id"] == key
                 and index["line_sha256"] == hash_bytes(raw) and bool(index["unit_ids"]), "ROW_INDEX")
        if sources is not None:
            _require(sources.get(key, {}).get("unit_ids") == index["unit_ids"]
                     and sources[key]["split"] == split, "SOURCE_INDEX")
        if trusted is not None:
            _require(trusted.get(key, {}).get("split") == split and trusted[key]["record"] == record and
                     trusted[key]["unit_ids"] == index["unit_ids"], "CONTENT_MISMATCH")
        if profile == "clm_v1":
            _require(set(record) == {"id", "text"} and isinstance(record["text"], str)
                     and bool(record["text"].strip()), "CLM_SCHEMA")
            tokens = _encode(record["text"], dictionary)
            matching = []
            while next_window is not None and next_window[0].get("record_id") == key:
                matching.append(next_window[0])
                next_window = next(token_rows, None)
            pairs_seen += _verify_labels(record, matching, tokens, manifest["window"])
            tokens_seen += len(tokens)
        else:
            _verify_profile(record, profile, dictionary)
            content = record.get("source", record.get("restored_text", record.get("evidence", record.get("target"))))
            content_count = len(_encode(content, dictionary))
            target_count = len(record["target_ids"]) if "target_ids" in record else len(record["labels"])
            longest = max(len(record["input_ids"]), target_count)
            if profile in {"mlm_v1", "span_v1"}:
                longest = max(longest, content_count + 2)
            _require(longest <= manifest["window"], "PROFILE_WINDOW_EXCEEDED")
            tokens_seen += content_count
            pairs_seen += (sum(token != -100 for token in record["labels"]) if profile == "mlm_v1"
                           else len(record["target_ids"]))
    _require(next_window is None, "EXTRA_WINDOW")
    expected = trusted if trusted is not None else sources
    if expected is not None:
        _require(seen == {key for key, entry in expected.items() if entry["split"] == split}, "RECORD_COVERAGE")
    _require(rows_seen > 0 and manifest["counts"] == {"rows": rows_seen, "tokens": tokens_seen,
                                                     "loss_positions": pairs_seen}, "COUNT_MISMATCH")
    return {"snapshot_id": manifest["snapshot_id"], "scope": scope,
            "rows": rows_seen, "tokens": tokens_seen, "loss_positions": pairs_seen}


def _verify_profile(record: dict, profile: str, dictionary: dict) -> None:
    if profile == "mlm_v1":
        before, inputs, labels, mask = (record[key] for key in ("before", "input_ids", "labels", "attention_mask"))
        _require(len(before) == len(inputs) == len(labels) == len(mask) and before[0] == 1 and before[-1] == 2,
                 "MLM_SCHEMA")
        _require(before[1:-1] == _encode(record["source"], dictionary), "MLM_SOURCE")
        _require(any(label != -100 for label in labels), "EMPTY_TARGET")
        for original, value, label, attention in zip(before, inputs, labels, mask, strict=True):
            _require(attention == int(original != 0) and
                     ((label == -100 and value == original) or (label == original and original >= TOKEN_OFFSET
                                                                 and (value == 3 or value >= TOKEN_OFFSET))),
                     "MLM_TARGET")
    elif profile == "span_v1":
        inputs, targets = record["input_ids"], record["target_ids"]
        _require(inputs[-1] == targets[-1] == 2, "SPAN_EOS")
        replacements = defaultdict(list)
        marker = None
        for token in targets[:-1]:
            if 4 <= token < TOKEN_OFFSET:
                _require(token == 4 + len(replacements), "SPAN_MARKER")
                marker = token
                replacements[marker] = []
            else:
                _require(marker is not None and token >= TOKEN_OFFSET, "SPAN_TARGET")
                replacements[marker].append(token)
        expected_markers = [token for token in inputs[:-1] if 4 <= token < TOKEN_OFFSET]
        _require(expected_markers == list(replacements)[:-1] and not replacements[marker]
                 and all(replacements[item] for item in expected_markers), "SPAN_MARKER")
        restored = [item for value in inputs[:-1] for item in replacements.get(value, [value])]
        _require(restored == _encode(record["source"], dictionary), "SPAN_RESTORE")
    elif profile == "ru_norm_v1":
        replacements = re.findall(r"<extra_id_(\d+)>\s+([^<]+)", record["target"])
        template = record["input"]
        _require(template.startswith("<SC1>"), "NORMALIZATION_SCHEMA")
        for order, (index, value) in enumerate(replacements):
            _require(int(index) == order, "NORMALIZATION_MARKER")
            template, count = re.subn(r"\[[^\]]+\]<extra_id_" + index + ">", lambda _: value.rstrip(), template)
            _require(count == 1, "NORMALIZATION_MARKER")
        _require(bool(replacements) and template[5:] == record["restored_text"], "NORMALIZATION_RESTORE")
    elif profile == "qa_v1":
        start, end = record["answer_span"]
        _require(bool(record["question"].strip()) and record["evidence"][start:end] == record["answer"]
                 and 0 <= start < end <= len(record["evidence"]), "QA_EVIDENCE")
    else:
        _require(bool(record["input"].strip()) and bool(record["target"].strip())
                 and record["input"] != record["target"], "CORRECTION_TARGET")
    if profile in {"ru_norm_v1", "qa_v1", "correction_v1"}:
        source = (record["question"] + "\n\n" + record["evidence"]) if profile == "qa_v1" else record["input"]
        target = record["answer"] if profile == "qa_v1" else record["target"]

        def encode_task(text):
            if profile != "ru_norm_v1":
                return _encode(text, dictionary) + [2]
            ids = []
            for i, part in enumerate(re.split(r"(<SC1>|<extra_id_\d+>)", text)):
                if not i % 2:
                    ids.extend(_encode(part, dictionary))
                elif part == "<SC1>":
                    ids.append(3)
                else:
                    marker = int(part[len("<extra_id_"):-1])
                    _require(0 <= marker < 32, "NORMALIZATION_MARKER")
                    ids.append(4 + marker)
            return ids + [2]

        _require(record["input_ids"] == encode_task(source) and record["target_ids"] == encode_task(target),
                 "PROFILE_TOKENIZATION")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--windows", type=int, choices=range(1, 17))
    args = parser.parse_args()
    try:
        with open_verified_package(args.package, receipt_sha256=args.sha256) as (package, result):
            if args.windows:
                from itertools import islice

                name = f"{SCOPES[result['scope']]}.tokens.jsonl"
                _require(name in package.namelist(), "CLM_WINDOWS_UNAVAILABLE")
                with package.open(name) as stream:
                    result["batch"] = [_json(raw) for raw in islice(stream, args.windows)]
        print(json.dumps(result, ensure_ascii=False))
    except InvalidPackage as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
