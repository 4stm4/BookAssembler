"""Evaluate selected CLM weights on the closed RFC 0023 test split."""

import argparse
import json
from pathlib import Path

import numpy as np

from src.corpus.clm_checkpoint import RELEASE_FIELDS, SCHEMA, load_checkpoint
from src.corpus.reader import InvalidPackage, open_verified_package
from src.corpus.train_clm import CausalModel, batches, receipt_hash


def evaluate(checkpoint: Path, checkpoint_sha256: str, test: Path, test_sha256: str) -> dict:
    report, tokenizer, _, best, unigram, checksum = load_checkpoint(checkpoint, receipt_hash(checkpoint_sha256))
    if report["schema"] != SCHEMA or best is None:
        raise ValueError("VALIDATION_SELECTED_CHECKPOINT_REQUIRED")

    config = report["config"]
    model = CausalModel(config["vocabulary_size"], config["context_size"], config["embedding_size"],
                        config["hidden_size"], config["seed"])
    model.parameters = best
    # Add-one smoothing covers tokens unseen as training targets.
    baseline = np.log(float(unigram.sum()) + len(unigram)) - np.log(unigram.astype(np.float64) + 1)
    test_sha256 = receipt_hash(test_sha256)
    positions = steps = 0
    loss = baseline_loss = 0.0
    with open_verified_package(test, receipt_sha256=test_sha256, expected_scope="evaluator") as (corpus, receipt):
        manifest = json.loads(corpus.read("manifest.json"))
        if (any(manifest[key] != report["release"][key] for key in RELEASE_FIELDS)
                or tokenizer != json.loads(corpus.read("tokenizer.json"))):
            raise InvalidPackage("TEST_RELEASE_MISMATCH")
        for inputs, targets in batches(corpus, "test", config["context_size"], config["batch_size"]):
            loss += model.loss(inputs, targets) * len(targets)
            baseline_loss += float(baseline[targets].sum())
            positions += len(targets)
            steps += 1
        if not positions or positions != receipt["loss_positions"]:
            raise InvalidPackage("EVALUATION_POSITION_COUNT")

    return {"schema": "kae.clm.evaluation.v1", "snapshot_id": report["snapshot_id"],
            "checkpoint_sha256": checksum, "train_sha256": report["train_sha256"],
            "validation_sha256": report["validation_sha256"], "test_sha256": test_sha256,
            "selection": report["selection"], "loss_positions": positions, "batches": steps,
            "loss": loss / positions, "baseline": {"name": "train_unigram_add_one", "loss": baseline_loss / positions}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--test-sha256", required=True)
    try:
        report = evaluate(**vars(parser.parse_args()))
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
