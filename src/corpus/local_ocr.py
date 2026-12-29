"""Local OCR helpers shared by the corpus extractors."""

from contextlib import contextmanager
import csv
from ctypes import CDLL, c_char_p, c_int, c_void_p
from ctypes.util import find_library
import hashlib
import io
import math
import os
from pathlib import Path
from statistics import median
import subprocess

import cv2

_DATAPATH_CACHE: dict[tuple[str | None, str | None], tuple[str | None, str | None]] = {}
_FILE_HASH_CACHE: dict[tuple[str, int, int], str] = {}


def _load_tesseract():
    try:
        path = find_library("tesseract")
        lib = CDLL(path) if path else None
        if lib:
            lib.TessVersion.restype = c_char_p
            lib.TessBaseAPICreate.restype = c_void_p
            lib.TessBaseAPIInit3.argtypes = [c_void_p, c_char_p, c_char_p]
            lib.TessBaseAPIInit3.restype = c_int
            lib.TessBaseAPIGetDatapath.argtypes = [c_void_p]
            lib.TessBaseAPIGetDatapath.restype = c_char_p
            lib.TessBaseAPIIsValidWord.argtypes = [c_void_p, c_char_p]
            lib.TessBaseAPIIsValidWord.restype = c_int
            lib.TessBaseAPIDelete.argtypes = [c_void_p]
            lib.TessBaseAPIDelete.restype = None
        return path, lib
    except (OSError, AttributeError):
        return None, None


@contextmanager
def russian_dictionary():
    """Use the same Russian word list as OCR where libtesseract is available."""
    _, lib = _load_tesseract()
    if lib is None:
        yield None
        return
    handle = lib.TessBaseAPICreate()
    if not handle:
        yield None
        return
    active = True

    def check_word(word: str) -> bool:
        if not active:
            raise RuntimeError("DICTIONARY_CLOSED")
        if "\x00" in word:
            return False
        return bool(lib.TessBaseAPIIsValidWord(handle, word.encode("utf-8")))

    try:
        prefix = os.environ.get("TESSDATA_PREFIX")
        available = lib.TessBaseAPIInit3(handle, os.fsencode(prefix) if prefix else None, b"rus") == 0
        yield check_word if available else None
    finally:
        active = False
        lib.TessBaseAPIDelete(handle)


def dictionary_identity() -> dict[str, str | None]:
    """Identify the installed Tesseract version and Russian dictionary file."""
    lib_path, lib = _load_tesseract()
    prefix = os.environ.get("TESSDATA_PREFIX")
    key = (lib_path, prefix)
    if key in _DATAPATH_CACHE:
        version, datapath = _DATAPATH_CACHE[key]
    else:
        version = datapath = None
        if lib is not None:
            handle = lib.TessBaseAPICreate()
            if handle:
                try:
                    if lib.TessBaseAPIInit3(handle, os.fsencode(prefix) if prefix else None, b"rus") == 0:
                        raw_version = lib.TessVersion()
                        raw_path = lib.TessBaseAPIGetDatapath(handle)
                        version = raw_version.decode("utf-8", errors="replace") if raw_version else None
                        datapath = os.fsdecode(raw_path) if raw_path else None
                finally:
                    lib.TessBaseAPIDelete(handle)
        _DATAPATH_CACHE[key] = (version, datapath)
    checksum = None
    if datapath:
        traineddata = Path(datapath) / "rus.traineddata"
        try:
            stat = traineddata.stat()
            file_key = (str(traineddata), stat.st_mtime_ns, stat.st_size)
            checksum = _FILE_HASH_CACHE.get(file_key)
            if checksum is None:
                with traineddata.open("rb") as stream:
                    checksum = hashlib.file_digest(stream, "sha256").hexdigest()
                _FILE_HASH_CACHE[file_key] = checksum
        except OSError:
            checksum = None
    return {"tesseract": version, "rus_traineddata_sha256": checksum}


def read_crop(gray, *, mode, language, whitelist=None):
    """Run Tesseract TSV OCR on an isolated grayscale crop."""
    if not gray.size or min(gray.shape) < 5:
        return "", 0
    scale = min(4, max(1, 73 / min(gray.shape)))
    scaled = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    padded = cv2.copyMakeBorder(scaled, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)
    ok, png = cv2.imencode(".png", padded)
    if not ok:
        return "", 0
    args = ["tesseract", "stdin", "stdout", "-l", language, "--psm", str(mode)]
    if whitelist:
        args.extend(["-c", f"tessedit_char_whitelist={whitelist}"])
    try:
        result = subprocess.run([*args, "tsv"], input=png.tobytes(), capture_output=True, timeout=8,
                                check=True, env={**os.environ, "OMP_THREAD_LIMIT": "1"})
        decoded = result.stdout.decode("utf-8")
    except (OSError, subprocess.SubprocessError, UnicodeDecodeError):
        return "", 0
    rows = []
    scores = []
    for row in csv.DictReader(io.StringIO(decoded), delimiter="\t", quoting=csv.QUOTE_NONE):
        if row.get("level") != "5":
            continue
        token = (row.get("text") or "").strip()
        if not token:
            continue
        try:
            score = float(row["conf"])
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(score):
            continue
        rows.append(token)
        scores.append(score)
    if not rows:
        return "", 0
    return " ".join(rows), median(scores)
