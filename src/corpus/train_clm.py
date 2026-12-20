"""Train a small causal language model on a verified RFC 0023 release."""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import ExitStack
import json
import math
from pathlib import Path
import re

import numpy as np

from src.corpus.clm_checkpoint import (LEGACY_SCHEMA, RELEASE_FIELDS, SCHEMA, load_checkpoint,
                                       save_checkpoint, weights_hash)
from src.corpus.reader import DICTIONARY_OFFSET, InvalidPackage, open_verified_package


class CausalModel:
    """Learn embeddings and a hidden layer over a fixed history of tokens."""

    def __init__(self, vocabulary_size, context_size, embedding_size, hidden_size, seed):
        rng = np.random.default_rng(seed)

        def weights(inputs, outputs):
            return rng.standard_normal((inputs, outputs), dtype=np.float32) / np.float32(math.sqrt(inputs))

        self.parameters = {
            "embedding": weights(vocabulary_size, embedding_size),
            "hidden_weight": weights(context_size * embedding_size, hidden_size),
            "hidden_bias": np.zeros(hidden_size, dtype=np.float32),
            "output_weight": weights(hidden_size, vocabulary_size),
            "output_bias": np.zeros(vocabulary_size, dtype=np.float32),
        }
        self.parameters["embedding"][0] = 0

    def loss(self, contexts, targets, *, learning_rate=None):
        p = self.parameters
        embedded = p["embedding"][contexts].reshape(len(contexts), -1)
        hidden = np.tanh(embedded @ p["hidden_weight"] + p["hidden_bias"])
        scores = hidden @ p["output_weight"] + p["output_bias"]
        scores -= scores.max(axis=1, keepdims=True)
        indices = np.arange(len(targets))
        expected_scores = scores[indices, targets].copy()
        np.exp(scores, out=scores)
        normalizers = scores.sum(axis=1, keepdims=True)
        mean_loss = float((np.log(normalizers[:, 0]) - expected_scores).mean(dtype=np.float64))
        if not math.isfinite(mean_loss):
            raise ValueError("NONFINITE_TRAINING_LOSS")
        if learning_rate is not None:
            scores /= normalizers
            scores[indices, targets] -= 1
            scores /= len(targets)
            hidden_error = (scores @ p["output_weight"].T) * (1 - hidden**2)
            embedding_error = (hidden_error @ p["hidden_weight"].T).reshape(
                len(contexts), contexts.shape[1], p["embedding"].shape[1]
            )
            p["output_weight"] -= learning_rate * (hidden.T @ scores)
            p["output_bias"] -= learning_rate * scores.sum(axis=0)
            p["hidden_weight"] -= learning_rate * (embedded.T @ hidden_error)
            p["hidden_bias"] -= learning_rate * hidden_error.sum(axis=0)
            np.add.at(p["embedding"], contexts, -learning_rate * embedding_error)
            p["embedding"][0] = 0
        return mean_loss


def batches(package, split, context_size, batch_size):
    """Keep the supplied targets and reset context at each exported window."""
    inputs, targets = [], []
    with package.open(f"{split}.tokens.jsonl") as stream:
        for line in stream:
            window = json.loads(line)
            context = deque([0] * (context_size - 1), maxlen=context_size)
            for token, label, active in zip(window["input_ids"], window["labels"], window["attention_mask"], strict=True):
                if not active:
                    break
                context.append(token)
                inputs.append(tuple(context))
                targets.append(label)
                if len(targets) == batch_size:
                    yield np.array(inputs, dtype=np.intp), np.array(targets, dtype=np.intp)
                    inputs, targets = [], []
    if targets:
        yield np.array(inputs, dtype=np.intp), np.array(targets, dtype=np.intp)


def run_epoch(model, package, split, config, expected_positions, *, learning_rate=None):
    positions = steps = 0
    total_loss = 0.0
    for inputs, targets in batches(package, split, config["context_size"], config["batch_size"]):
        total_loss += model.loss(inputs, targets, learning_rate=learning_rate) * len(targets)
        positions += len(targets)
        steps += 1
    if positions == 0 or positions != expected_positions:
        raise InvalidPackage("TRAINING_POSITION_COUNT")
    return {"loss": total_loss / positions, "loss_positions": positions, "batches": steps}


def train_unigram(package, config, expected_positions):
    counts = np.zeros(config["vocabulary_size"], dtype=np.int64)
    for _, targets in batches(package, "train", config["context_size"], config["batch_size"]):
        np.add.at(counts, targets, 1)
    if int(counts.sum()) != expected_positions:
        raise InvalidPackage("TRAINING_POSITION_COUNT")
    return counts


def receipt_hash(checksum):
    if not isinstance(checksum, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", checksum):
        raise ValueError("Expected a SHA-256 checksum from the release receipt")
    return checksum.lower()


def progress():
    return {"batches": 0, "loss_positions": 0, "loss_sum": 0.0}


def selection_entry(weights, epoch, validation_loss):
    return {"epoch": epoch, "validation_loss": validation_loss, "weights_sha256": weights_hash(weights)}


def restore(path, model, report, tokenizer, full_batches):
    saved, saved_tokenizer, weights, best, unigram, _ = load_checkpoint(path)
    if saved["schema"] == LEGACY_SCHEMA and isinstance(saved.get("validation_sha256"), str):
        saved["validation_sha256"] = saved["validation_sha256"].lower()
    binding = ("snapshot_id", "config", "train_sha256", "validation_sha256", "content_tokens",
               "loss_positions_per_epoch")
    if any(saved.get(key) != report[key] for key in binding) or saved_tokenizer != tokenizer:
        raise ValueError("CHECKPOINT_RUN_MISMATCH")
    completed = saved["epochs"]
    positions = report["loss_positions_per_epoch"]
    if any(row["epoch"] != index or row["train"]["batches"] != full_batches
           or row["train"]["loss_positions"] != positions
           for index, row in enumerate(completed, 1)):
        raise ValueError("INVALID_CHECKPOINT_PROGRESS")
    report.update(epochs=completed, initial_validation=saved["initial_validation"])
    if saved["schema"] == LEGACY_SCHEMA:
        # Version 1 saved only the final weights of the completed run.
        if completed and report["validation_sha256"] is not None:
            best = {key: value.copy() for key, value in weights.items()}
            report["selection"] = selection_entry(best, len(completed), completed[-1]["validation"]["loss"])
        report["optimizer"]["steps"] = len(completed) * full_batches
    else:
        if saved.get("release") != report["release"]:
            raise ValueError("CHECKPOINT_RUN_MISMATCH")
        state = saved["progress"]
        cursor = state["batches"]
        if (type(cursor) is not int or not 0 <= cursor < full_batches
                or state["loss_positions"] != cursor * report["config"]["batch_size"]
                or not math.isfinite(state["loss_sum"]) or state["loss_sum"] < 0
                or (cursor == 0 and state["loss_sum"] != 0)
                or saved["optimizer"] != {"name": "sgd", "steps": len(completed) * full_batches + cursor}):
            raise ValueError("INVALID_CHECKPOINT_PROGRESS")
        report.update(progress=state, optimizer=saved["optimizer"], selection=saved["selection"])
    if saved["trained_positions"] != len(completed) * positions + report["progress"]["loss_positions"]:
        raise ValueError("INVALID_CHECKPOINT_PROGRESS")
    model.parameters = weights
    return best, unigram


def train(train_path: Path, train_sha256: str, output: Path, *, validation_path: Path | None = None,
          validation_sha256: str | None = None, epochs: int = 1, batch_size: int = 64,
          context_size: int | None = None, embedding_size: int = 32, hidden_size: int = 64,
          learning_rate: float = 0.1, seed: int = 42, resume: Path | None = None,
          checkpoint_every_batches: int | None = None, stop_after_batches: int | None = None) -> dict:
    for name, value in (("epochs", epochs), ("batch_size", batch_size),
                        ("embedding_size", embedding_size), ("hidden_size", hidden_size)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(seed) is not int or seed < 0 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Use a nonnegative seed and a finite positive learning rate")
    if (validation_path is None) != (validation_sha256 is None):
        raise ValueError("Provide both the validation archive and its receipt checksum")
    for name, value in (("checkpoint_every_batches", checkpoint_every_batches),
                        ("stop_after_batches", stop_after_batches)):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f"{name} must be a positive integer")
    train_sha256 = receipt_hash(train_sha256)
    if validation_sha256 is not None:
        validation_sha256 = receipt_hash(validation_sha256)
    if output.exists():
        raise FileExistsError(output)

    with ExitStack() as stack:
        corpus, receipt = stack.enter_context(open_verified_package(
            train_path, receipt_sha256=train_sha256, expected_scope="train-only"
        ))
        manifest = json.loads(corpus.read("manifest.json"))
        if manifest["profile_id"] != "clm_v1" or manifest["shift"] != "pre_shifted":
            raise InvalidPackage("CLM_PRE_SHIFTED_REQUIRED")
        if context_size is None:
            context_size = min(8, manifest["window"])
        if type(context_size) is not int or not 1 <= context_size <= manifest["window"]:
            raise ValueError("Context size must be between 1 and the release window")
        tokenizer = json.loads(corpus.read("tokenizer.json"))
        config = {"vocabulary_size": DICTIONARY_OFFSET + len(tokenizer["entries"]),
                  "context_size": context_size, "embedding_size": embedding_size,
                  "hidden_size": hidden_size, "batch_size": batch_size,
                  "learning_rate": learning_rate, "seed": seed}

        valid = None
        if validation_path is not None:
            valid, validation_receipt = stack.enter_context(open_verified_package(
                validation_path, receipt_sha256=validation_sha256, expected_scope="validation"
            ))
            valid_manifest = json.loads(valid.read("manifest.json"))
            for key in RELEASE_FIELDS:
                if valid_manifest[key] != manifest[key]:
                    raise InvalidPackage("VALIDATION_RELEASE_MISMATCH")

        model = CausalModel(config["vocabulary_size"], context_size, embedding_size, hidden_size, seed)
        positions = receipt["loss_positions"]
        full_batches = (positions + batch_size - 1) // batch_size
        report = {
            "schema": SCHEMA, "snapshot_id": receipt["snapshot_id"], "config": config,
            "release": {key: manifest[key] for key in RELEASE_FIELDS},
            "train_sha256": train_sha256, "validation_sha256": validation_sha256,
            "content_tokens": receipt["tokens"], "loss_positions_per_epoch": positions,
            "trained_positions": 0, "optimizer": {"name": "sgd", "steps": 0},
            "progress": progress(), "initial_validation": None, "epochs": [], "selection": None,
        }
        best = unigram = None
        if resume is not None:
            try:
                best, unigram = restore(resume, model, report, tokenizer, full_batches)
            except (KeyError, TypeError, IndexError, AttributeError) as exc:
                raise ValueError("INVALID_CHECKPOINT") from exc
        elif valid is not None:
            report["initial_validation"] = run_epoch(model, valid, "valid", config, validation_receipt["loss_positions"])
        history = report["epochs"]
        if len(history) > epochs or (len(history) == epochs and report["progress"]["batches"]):
            raise ValueError("CHECKPOINT_BEYOND_TARGET_EPOCH")
        if unigram is None:
            unigram = train_unigram(corpus, config, positions)

        saved_step = None

        def save():
            nonlocal saved_step
            step = report["optimizer"]["steps"]
            if saved_step == step:
                return
            report["trained_positions"] = len(history) * positions + report["progress"]["loss_positions"]
            save_checkpoint(output, report, tokenizer, model.parameters, best, unigram, replace=saved_step is not None)
            saved_step = step

        steps = 0
        while len(history) < epochs:
            epoch = len(history) + 1
            partial = report["progress"]
            start_batch = partial["batches"]
            for number, (inputs, targets) in enumerate(batches(corpus, "train", context_size, batch_size), 1):
                if number <= start_batch:
                    continue
                partial["loss_sum"] += model.loss(inputs, targets, learning_rate=learning_rate) * len(targets)
                partial["loss_positions"] += len(targets)
                partial["batches"] = number
                steps += 1
                report["optimizer"]["steps"] += 1
                if number == full_batches:
                    if partial["loss_positions"] != positions:
                        raise InvalidPackage("TRAINING_POSITION_COUNT")
                    entry = {"epoch": epoch, "train": {
                        "loss": partial["loss_sum"] / positions, "loss_positions": positions, "batches": number,
                    }}
                    if valid is not None:
                        validation = run_epoch(model, valid, "valid", config, validation_receipt["loss_positions"])
                        entry["validation"] = validation
                        if report["selection"] is None or validation["loss"] < report["selection"]["validation_loss"]:
                            best = {key: value.copy() for key, value in model.parameters.items()}
                            report["selection"] = selection_entry(best, epoch, validation["loss"])
                    history.append(entry)
                    report["progress"] = progress()
                if steps == stop_after_batches:
                    save()
                    return report
                if checkpoint_every_batches and steps % checkpoint_every_batches == 0:
                    save()
            if len(history) != epoch:
                raise InvalidPackage("TRAINING_POSITION_COUNT")
        save()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--train-sha256", required=True)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--validation-sha256")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--context-size", type=int)
    parser.add_argument("--embedding-size", type=int, default=32)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path, help="Continue from this checkpoint into a new output file")
    parser.add_argument("--checkpoint-every-batches", type=int)
    parser.add_argument("--stop-after-batches", type=int, help="Stop at a batch boundary after saving progress")
    args = parser.parse_args()
    options = vars(args)
    train_path = options.pop("train")
    options["validation_path"] = options.pop("validation")
    try:
        report = train(train_path, **options)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
