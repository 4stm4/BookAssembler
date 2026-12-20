"""Train a small causal language model on a verified RFC 0023 release."""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import re
import tempfile

import numpy as np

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


def train(train_path: Path, train_sha256: str, output: Path, *, validation_path: Path | None = None,
          validation_sha256: str | None = None, epochs: int = 1, batch_size: int = 64,
          context_size: int | None = None, embedding_size: int = 32, hidden_size: int = 64,
          learning_rate: float = 0.1, seed: int = 42) -> dict:
    for name, value in (("epochs", epochs), ("batch_size", batch_size),
                        ("embedding_size", embedding_size), ("hidden_size", hidden_size)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(seed) is not int or seed < 0 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Use a nonnegative seed and a finite positive learning rate")
    if (validation_path is None) != (validation_sha256 is None):
        raise ValueError("Provide both the validation archive and its receipt checksum")
    for checksum in (train_sha256, validation_sha256) if validation_path is not None else (train_sha256,):
        if not isinstance(checksum, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", checksum):
            raise ValueError("Expected a SHA-256 checksum from the release receipt")
    if output.exists():
        raise FileExistsError(output)

    with ExitStack() as stack:
        corpus, receipt = stack.enter_context(open_verified_package(
            train_path, receipt_sha256=train_sha256.lower(), expected_scope="train-only"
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
                validation_path, receipt_sha256=validation_sha256.lower(), expected_scope="validation"
            ))
            valid_manifest = json.loads(valid.read("manifest.json"))
            for key in ("snapshot_id", "profile_id", "recipe_sha256", "split_plan_sha256",
                        "tokenizer_sha256", "shift", "window"):
                if valid_manifest[key] != manifest[key]:
                    raise InvalidPackage("VALIDATION_RELEASE_MISMATCH")

        model = CausalModel(config["vocabulary_size"], context_size, embedding_size, hidden_size, seed)
        initial = None
        if valid is not None:
            initial = run_epoch(model, valid, "valid", config, validation_receipt["loss_positions"])
        history = []
        for epoch in range(1, epochs + 1):
            result = run_epoch(model, corpus, "train", config, receipt["loss_positions"], learning_rate=learning_rate)
            entry = {"epoch": epoch, "train": result}
            if valid is not None:
                entry["validation"] = run_epoch(model, valid, "valid", config, validation_receipt["loss_positions"])
            history.append(entry)

    if not all(np.isfinite(weight).all() for weight in model.parameters.values()):
        raise ValueError("NONFINITE_MODEL_WEIGHTS")
    report = {
        "schema": "kae.clm.numpy_mlp.v1", "snapshot_id": receipt["snapshot_id"], "config": config,
        "train_sha256": train_sha256.lower(), "validation_sha256": validation_sha256,
        "content_tokens": receipt["tokens"], "loss_positions_per_epoch": receipt["loss_positions"],
        "trained_positions": sum(row["train"]["loss_positions"] for row in history),
        "initial_validation": initial, "epochs": history,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".clm-", dir=output.parent) as work:
        temporary = Path(work) / "weights.npz"
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **model.parameters,
                                metadata=json.dumps(report, allow_nan=False), tokenizer=json.dumps(tokenizer))
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, output)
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
