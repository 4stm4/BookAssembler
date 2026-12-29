"""Versioned, pickle-free checkpoints for the RFC 0023 CPU trainer."""

import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np

from src.corpus.profiles import DictionaryTokenizer
from src.corpus.reader import DICTIONARY_OFFSET

SCHEMA = "kae.clm.numpy_mlp.v2"
LEGACY_SCHEMA = "kae.clm.numpy_mlp.v1"
RELEASE_FIELDS = ("snapshot_id", "profile_id", "recipe_sha256", "split_plan_sha256",
                  "tokenizer_sha256", "shift", "window")


def shapes(config):
    vocabulary, context, embedding, hidden = (
        config[key] for key in ("vocabulary_size", "context_size", "embedding_size", "hidden_size")
    )
    return {
        "embedding": (vocabulary, embedding),
        "hidden_weight": (context * embedding, hidden),
        "hidden_bias": (hidden,),
        "output_weight": (hidden, vocabulary),
        "output_bias": (vocabulary,),
    }


def weights_hash(weights):
    checksum = hashlib.sha256()
    for name, value in sorted(weights.items()):
        checksum.update(json.dumps([name, value.shape], separators=(",", ":")).encode() + b"\n")
        checksum.update(value.astype("<f4", copy=False).tobytes())
    return checksum.hexdigest()


def load_checkpoint(path: Path, expected_sha256: str | None = None):
    """Load one checked file descriptor and validate the training state."""
    try:
        with path.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
            if expected_sha256 is not None and checksum != expected_sha256:
                raise ValueError("CHECKPOINT_HASH_MISMATCH")
            stream.seek(0)
            max_unpacked = int(os.environ.get("KAE_MAX_CHECKPOINT_BYTES", str(512 * 1024 * 1024)))
            with zipfile.ZipFile(stream) as zf:
                entries = zf.infolist()
                if len(entries) > 64 or sum(e.file_size for e in entries) > max_unpacked:
                    raise ValueError("CHECKPOINT_TOO_LARGE")
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as archive:
                report = json.loads(archive["metadata"].item())
                tokenizer = json.loads(archive["tokenizer"].item())
                vocabulary = DictionaryTokenizer.from_artifact(tokenizer)
                schema = report["schema"]
                config = report["config"]
                if (schema not in (SCHEMA, LEGACY_SCHEMA)
                        or any(type(config[key]) is not int or config[key] <= 0
                               for key in ("vocabulary_size", "context_size", "embedding_size", "hidden_size",
                                           "batch_size"))
                        or config["vocabulary_size"] != len(vocabulary.entries) + DICTIONARY_OFFSET):
                    raise ValueError("INVALID_CHECKPOINT")

                names = shapes(config)
                selection = report["selection"] if schema == SCHEMA else None
                expected = {"metadata", "tokenizer", *names}
                if schema == SCHEMA:
                    expected.add("unigram")
                if selection is not None:
                    expected.update("selected_" + name for name in names)
                if len(archive.files) != len(expected) or set(archive.files) != expected:
                    raise ValueError("INVALID_CHECKPOINT")

                def read_weights(prefix):
                    weights = {}
                    for name, shape in names.items():
                        value = archive[prefix + name]
                        if value.dtype != np.float32 or value.shape != shape or not np.isfinite(value).all():
                            raise ValueError("INVALID_CHECKPOINT_WEIGHTS")
                        weights[name] = value
                    return weights

                weights = read_weights("")
                if schema == LEGACY_SCHEMA:
                    return report, tokenizer, weights, None, None, checksum
                best = read_weights("selected_") if selection is not None else None
                if schema == SCHEMA and selection is None and report.get("epochs") and report.get("validation_sha256") is not None:
                    raise ValueError("INVALID_CHECKPOINT")
                if best is not None:
                    epoch = selection["epoch"]
                    if (type(epoch) is not int or not 1 <= epoch <= len(report["epochs"])
                            or report["validation_sha256"] is None
                            or selection["validation_loss"] != report["epochs"][epoch - 1]["validation"]["loss"]
                            or selection["weights_sha256"] != weights_hash(best)):
                        raise ValueError("CHECKPOINT_SELECTION_MISMATCH")
                unigram = archive["unigram"]
                if (unigram.dtype != np.int64 or unigram.shape != (config["vocabulary_size"],)
                        or (unigram < 0).any() or sum(map(int, unigram)) != report["loss_positions_per_epoch"]):
                    raise ValueError("INVALID_CHECKPOINT_BASELINE")
                return report, tokenizer, weights, best, unigram, checksum
    except (KeyError, IndexError, TypeError, AttributeError, OverflowError, EOFError, zipfile.BadZipFile) as exc:
        raise ValueError("INVALID_CHECKPOINT") from exc


def save_checkpoint(output, report, tokenizer, weights, best, unigram, *, replace=False):
    if not all(np.isfinite(value).all() for value in weights.values()):
        raise ValueError("NONFINITE_MODEL_WEIGHTS")
    if best is not None and not all(np.isfinite(value).all() for value in best.values()):
        raise ValueError("NONFINITE_MODEL_WEIGHTS")
    selected = {"selected_" + key: value for key, value in best.items()} if best is not None else {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".clm-", dir=output.parent) as work:
        temporary = Path(work) / "weights.npz"
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **weights, **selected, unigram=unigram,
                                metadata=json.dumps(report, allow_nan=False),
                                tokenizer=json.dumps(tokenizer, allow_nan=False))
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(temporary, output)
        else:
            os.link(temporary, output)
