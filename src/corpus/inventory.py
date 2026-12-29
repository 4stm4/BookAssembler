"""Read-only source inventory shared by the API worker and the operator CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Callable

CHUNK = 1024 * 1024
MAX_ZIP_ENTRIES = 4096
MAX_ZIP_BYTES = 4 * 1024**3
MAX_MEMBER_BYTES = 1024**3
SUFFIXES = {".pdf": "pdf", ".djvu": "djvu", ".djv": "djvu", ".zip": "zip"}


def canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def digest(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def stream_blob(stream: BinaryIO, limit: int | None = None) -> dict:
    checksum = hashlib.sha256()
    size = 0
    header = b""
    while chunk := stream.read(CHUNK):
        if not size:
            header = chunk[:1024]
        size += len(chunk)
        if limit is not None and size > limit:
            raise ValueError("UNPACKED_LIMIT")
        checksum.update(chunk)
    fmt = None
    if header.startswith(b"AT&TFORM") and header[12:16] in (b"DJVU", b"DJVM"):
        fmt = "djvu"
    elif header.startswith((b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")):
        fmt = "zip"
    elif b"%PDF-" in header:
        fmt = "pdf"
    return {"sha256": checksum.hexdigest(), "size": size, "format": fmt}


def safe_member(name: str) -> bool:
    path = PurePosixPath(name)
    return bool(path.parts and not path.is_absolute() and ".." not in path.parts
                and "\\" not in name and ":" not in name and "\x00" not in name
                and len(path.parts) <= 24)


def _members(source: Any, parent: dict) -> list[dict]:
    result = []
    with zipfile.ZipFile(source) as archive:
        entries = archive.infolist()
        too_many = len(entries) > MAX_ZIP_ENTRIES
        expanded = 0
        for ordinal, member in enumerate(entries):
            row = {"root_id": parent["root_id"], "relative_path": parent["relative_path"],
                   "archive_sha256": parent["sha256"], "member": member.filename,
                   "ordinal": ordinal}
            try:
                remaining = MAX_ZIP_BYTES - expanded
                if not safe_member(member.filename) or stat.S_ISLNK(member.external_attr >> 16):
                    row["status"] = "UNSAFE_MEMBER"
                elif member.is_dir():
                    row["status"] = "DIRECTORY"
                elif too_many or remaining <= 0 or member.file_size > MAX_MEMBER_BYTES:
                    row["status"] = "UNPACKED_LIMIT"
                elif SUFFIXES.get(PurePosixPath(member.filename).suffix.lower()) not in {"djvu", "pdf"}:
                    row["status"] = "UNSUPPORTED_MEMBER"
                else:
                    with archive.open(member) as stream:
                        row.update(stream_blob(stream, min(MAX_MEMBER_BYTES, remaining)))
                    expanded += row["size"]
                    row["status"] = _file_status(member.filename, row["format"])
            except ValueError:
                expanded = MAX_ZIP_BYTES
                row["status"] = "UNPACKED_LIMIT"
            except (OSError, RuntimeError, zipfile.BadZipFile, NotImplementedError):
                row["status"] = "MEMBER_READ_FAILED"
            result.append(row)
    return result


def _file_status(name: str, detected: str | None) -> str:
    expected = SUFFIXES.get(Path(name).suffix.lower())
    if expected is None:
        return "UNSUPPORTED_FORMAT"
    return "OK" if expected == detected else "FORMAT_MISMATCH"


def group_by_blob(occurrences: list[dict], key: str = "sha256") -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for occurrence in occurrences:
        grouped[occurrence[key]].append(occurrence)
    return dict(grouped)


def inventory(roots: dict[str, Path], previous: dict | None = None,
              on_path: Callable[[int], None] | None = None) -> dict:
    paths: list[dict] = []
    members: list[dict] = []
    for root_id, root in sorted(roots.items()):
        def walk_error(exc: OSError) -> None:
            path = Path(exc.filename) if exc.filename else root
            paths.append({"root_id": root_id, "relative_path": path.relative_to(root).as_posix(),
                          "status": "READ_FAILED"})

        for directory, dirs, files in os.walk(root, onerror=walk_error, followlinks=False):
            base = Path(directory)
            for name in sorted([*files, *(name for name in dirs if (base / name).is_symlink())]):
                path = base / name
                row = {"root_id": root_id, "relative_path": path.relative_to(root).as_posix()}
                paths.append(row)
                try:
                    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
                    try:
                        if not stat.S_ISREG(os.fstat(fd).st_mode):
                            row["status"] = "NOT_REGULAR_FILE"
                            continue
                        with os.fdopen(fd, "rb") as stream:
                            fd = -1
                            row.update(stream_blob(stream))
                            row["status"] = _file_status(name, row["format"])
                            if row["status"] == "OK" and row["format"] == "zip":
                                stream.seek(0)
                                try:
                                    members.extend(_members(stream, row))
                                except (OSError, zipfile.BadZipFile):
                                    row["status"] = "ARCHIVE_READ_FAILED"
                    finally:
                        if fd >= 0:
                            os.close(fd)
                except OSError:
                    row["status"] = "READ_FAILED"
                finally:
                    if on_path:
                        on_path(len(paths))
            dirs[:] = sorted(name for name in dirs if not (base / name).is_symlink())
    occurrences = group_by_blob([item for item in (*paths, *members)
                                 if item["status"] == "OK" and item["format"] in {"pdf", "djvu"}])
    prefixes = set()
    for root_id in roots:
        components = [PurePosixPath(row["relative_path"]).parts for row in paths if row["root_id"] == root_id]
        if len({parts[0] for parts in components}) == 1 and all(len(parts) >= 3 for parts in components):
            components = [parts[1:] for parts in components]
        prefixes.update(parts[0].removeprefix("! ") for parts in components if len(parts) > 1)
    by_root = {
        key: dict(Counter(PurePosixPath(row["relative_path"]).suffix.lower() for row in paths
                          if row["root_id"] == key)) for key in roots
    }
    names = [{PurePosixPath(row["relative_path"]).name for row in paths if row["root_id"] == key}
             for key in roots]
    old = {(p["root_id"], p["relative_path"]): p.get("sha256") for p in (previous or {}).get("paths", [])}
    current = {(p["root_id"], p["relative_path"]): p.get("sha256") for p in paths}
    diff = None if previous is None else {
        "added": sorted(current.keys() - old.keys()),
        "missing": sorted(old.keys() - current.keys()),
        "changed": sorted(key for key in current.keys() & old.keys() if current[key] != old[key]),
    }
    return {
        "schema": "kae.corpus.inventory.v1", "paths": paths, "members": members,
        "blobs": dict(occurrences), "diff": diff,
        "counts": {"paths": len(paths), "archive_members": len(members),
                   "document_occurrences": sum(map(len, occurrences.values())),
                   "unique_blobs": len(occurrences), "by_root": by_root,
                   "subjects": len(prefixes), "shared_names": len(set.intersection(*names)) if names else 0,
                   "statuses": dict(Counter(row["status"] for row in (*paths, *members)))},
    }


def source_path(root: Path, occurrence: dict) -> Path:
    """Resolve a pinned inventory location without following source symlinks."""
    path = root / occurrence["relative_path"]
    if not path.is_relative_to(root) or path.resolve(strict=True) != path or not path.is_file():
        raise ValueError("SOURCE_PATH_CHANGED")
    return path


def copy_occurrence(root: Path, occurrence: dict, target: Path) -> None:
    """Copy just one selected document, verifying the previously inventoried bytes."""
    import os
    from tempfile import NamedTemporaryFile

    path = source_path(root, occurrence)
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("SOURCE_PATH_CHANGED")
        origin = os.fdopen(fd, "rb")
        fd = -1
    finally:
        if fd >= 0:
            os.close(fd)
    tmp_path: Path | None = None
    with origin:
        checksum = hashlib.sha256()

        def copy_to(stream: BinaryIO, destination: BinaryIO) -> None:
            copied = 0
            while data := stream.read(CHUNK):
                copied += len(data)
                if copied > occurrence["size"]:
                    raise ValueError("SOURCE_CHANGED")
                checksum.update(data)
                destination.write(data)
            if copied != occurrence["size"]:
                raise ValueError("SOURCE_CHANGED")

        try:
            with NamedTemporaryFile(dir=target.parent, prefix=".corpus-copy-", delete=False) as tf:
                tmp_path = Path(tf.name)
                if "member" in occurrence:
                    if stream_blob(origin)["sha256"] != occurrence["archive_sha256"]:
                        raise ValueError("ARCHIVE_CHANGED")
                    origin.seek(0)
                    with zipfile.ZipFile(origin) as archive:
                        entries = archive.infolist()
                        ordinal = occurrence["ordinal"]
                        if not isinstance(ordinal, int) or not (0 <= ordinal < len(entries)):
                            raise ValueError("MEMBER_CHANGED")
                        member = entries[ordinal]
                        if (
                            not safe_member(member.filename)
                            or member.filename != occurrence["member"]
                            or member.is_dir()
                            or stat.S_ISLNK(member.external_attr >> 16)
                        ):
                            raise ValueError("MEMBER_CHANGED")
                        with archive.open(member) as stream:
                            copy_to(stream, tf)
                else:
                    copy_to(origin, tf)
            if checksum.hexdigest() != occurrence["sha256"]:
                raise ValueError("SOURCE_CHANGED")
            os.replace(tmp_path, target)
            tmp_path = None
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", metavar="NAME=PATH")
    args = parser.parse_args()
    roots = {key: Path(path).resolve(strict=True) for key, path in (item.split("=", 1) for item in args.roots)}
    sys.stdout.buffer.write(canonical(inventory(roots)) + b"\n")


if __name__ == "__main__":
    main()
