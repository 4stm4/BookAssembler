"""Persistent operator state and attempt-fenced corpus page checkpoints."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from src.corpus.inventory import canonical, digest


class Conflict(ValueError):
    pass


class Store:
    def __init__(self, directory: Path) -> None:
        self.directory = directory

    @contextmanager
    def transaction(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.directory / "catalog.sqlite3", timeout=10, isolation_level=None)
        try:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS work (
                    id TEXT PRIMARY KEY, kind TEXT NOT NULL, request_id TEXT NOT NULL,
                    signature TEXT NOT NULL, body BLOB NOT NULL, UNIQUE(kind, request_id)
                );
                CREATE TABLE IF NOT EXISTS page (
                    run_id TEXT NOT NULL, sha TEXT NOT NULL, number INTEGER NOT NULL, body BLOB NOT NULL,
                    PRIMARY KEY(run_id, sha, number)
                );
                CREATE TABLE IF NOT EXISTS page_attempt (
                    run_id TEXT NOT NULL, sha TEXT NOT NULL, number INTEGER NOT NULL,
                    attempt INTEGER NOT NULL, result BLOB NOT NULL,
                    PRIMARY KEY(run_id, sha, number, attempt)
                );
                CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, body BLOB NOT NULL);
                CREATE TABLE IF NOT EXISTS split_history (
                    family TEXT PRIMARY KEY, split TEXT NOT NULL, release TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS source_family (sha TEXT PRIMARY KEY, family TEXT NOT NULL);
            """)
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def read(db, key: str, kind: str) -> dict:
        row = db.execute("SELECT body FROM work WHERE id=? AND kind=?", (key, kind)).fetchone()
        if row is None:
            raise KeyError(key)
        return json.loads(row[0])

    @staticmethod
    def write(db, record: dict) -> None:
        db.execute("UPDATE work SET body=? WHERE id=?", (canonical(record), record["id"]))

    def get(self, key: str, kind: str) -> dict:
        with self.transaction() as db:
            return self.read(db, key, kind)

    def work_list(self, kind: str) -> list[dict]:
        with self.transaction() as db:
            return [json.loads(body) for (body,) in db.execute(
                "SELECT body FROM work WHERE kind=? ORDER BY rowid DESC", (kind,),
            )]

    def create(self, kind: str, config: dict) -> tuple[dict, bool]:
        signature = digest(config)
        with self.transaction() as db:
            row = db.execute("SELECT signature,body FROM work WHERE kind=? AND request_id=?",
                             (kind, config["request_id"])).fetchone()
            if row:
                if row[0] != signature:
                    raise Conflict("REQUEST_ID_REUSED")
                return json.loads(row[1]), False
            record = {"id": uuid4().hex, "kind": kind, "config": config, "status": "queued",
                      "attempt": 1, "revision": 0, "documents": {}}
            db.execute("INSERT INTO work VALUES (?,?,?,?,?)",
                       (record["id"], kind, config["request_id"], signature, canonical(record)))
            return record, True

    def update(self, key, kind, operation):
        with self.transaction() as db:
            record = self.read(db, key, kind)
            operation(record)
            self.write(db, record)
            return record

    def checkpoint(self, run_id: str, attempt: int, sha: str, index: int,
                   body: dict, cache_key: str | None = None) -> bool:
        with self.transaction() as db:
            run = self.read(db, run_id, "run")
            if run["attempt"] != attempt or run["status"] not in {"running", "pausing"}:
                return False
            old = db.execute("SELECT body FROM page WHERE run_id=? AND sha=? AND number=?",
                             (run_id, sha, index)).fetchone()
            if old is not None and json.loads(old[0])["status"] != "failed":
                return True
            raw = canonical(body)
            db.execute("INSERT OR IGNORE INTO page_attempt VALUES (?,?,?,?,?)", (
                run_id, sha, index, attempt, canonical({
                    "status": body["status"], "failures": body["failures"], "cache_key": cache_key,
                    "ocr": [{key: value for key, value in entry.items() if key != "raw_lines"}
                            for entry in body.get("ocr", [])],
                }),
            ))
            db.execute("INSERT OR REPLACE INTO page VALUES (?,?,?,?)", (run_id, sha, index, raw))
            if cache_key is not None and body["status"] != "failed":
                db.execute("INSERT OR IGNORE INTO cache VALUES (?,?)", (cache_key, raw))
            return True

    def cached_page(self, key: str) -> dict | None:
        with self.transaction() as db:
            row = db.execute("SELECT body FROM cache WHERE key=?", (key,)).fetchone()
            return json.loads(row[0]) if row else None

    def pages(self, run_id: str):
        with self.transaction() as db:
            rows = db.execute("SELECT sha,number,body FROM page WHERE run_id=? ORDER BY sha,number", (run_id,))
            for sha, number, body in rows:
                yield sha, number, json.loads(body)

    def page_count(self, run_id: str) -> int:
        with self.transaction() as db:
            return db.execute("SELECT count(*) FROM page WHERE run_id=?", (run_id,)).fetchone()[0]

    def attempt_history(self, run_id: str) -> list[dict]:
        with self.transaction() as db:
            return [{"source_sha256": sha, "page_index": index, "attempt": attempt, **json.loads(result)}
                    for sha, index, attempt, result in db.execute(
                "SELECT sha,number,attempt,result FROM page_attempt WHERE run_id=? ORDER BY attempt,sha,number",
                (run_id,),
            )]

    def split_bindings(self, selection: list[dict], requested: dict[str, str]) -> dict[str, str]:
        families = {item["family_id"] for item in selection}
        result = dict(requested)
        with self.transaction() as db:
            for item in selection:
                row = db.execute("SELECT family FROM source_family WHERE sha=?", (item["sha256"],)).fetchone()
                if row and row[0] != item["family_id"]:
                    raise Conflict("FROZEN_SOURCE_FAMILY")
            for family, split in db.execute("SELECT family,split FROM split_history"):
                if family in families:
                    if result.setdefault(family, split) != split:
                        raise Conflict("GROUP_LEAK")
        return result

    @staticmethod
    def freeze_splits(db, plan: list[dict], release: str) -> None:
        for row in plan:
            family, split = row["family_id"], row["split"]
            old = db.execute("SELECT split FROM split_history WHERE family=?", (family,)).fetchone()
            if old and old[0] != split:
                raise Conflict("GROUP_LEAK")
            db.execute("INSERT OR IGNORE INTO split_history VALUES (?,?,?)", (family, split, release))
            for sha in row["member_ids"]:
                old_family = db.execute("SELECT family FROM source_family WHERE sha=?", (sha,)).fetchone()
                if old_family and old_family[0] != family:
                    raise Conflict("FROZEN_SOURCE_FAMILY")
                db.execute("INSERT OR IGNORE INTO source_family VALUES (?,?)", (sha, family))

    def review(self, run_id: str, revision: int, unit_id: str, change) -> dict:
        with self.transaction() as db:
            run = self.read(db, run_id, "run")
            if run["status"] not in {"reviewing", "blocked", "ready", "published"}:
                raise Conflict("NOT_REVIEWABLE")
            if run["revision"] != revision:
                raise Conflict("REVISION_CHANGED")
            for sha, number, raw in db.execute("SELECT sha,number,body FROM page WHERE run_id=?", (run_id,)):
                page = json.loads(raw)
                unit = next((unit for unit in page["units"] if unit["unit_id"] == unit_id), None)
                if unit is None:
                    continue
                change(unit, page, run)
                db.execute("UPDATE page SET body=? WHERE run_id=? AND sha=? AND number=?",
                           (canonical(page), run_id, sha, number))
                run.update(revision=revision + 1, status="reviewing")
                run.pop("quality", None)
                self.write(db, run)
                return run
        raise KeyError(unit_id)

    def review_page(self, run_id: str, revision: int, sha: str, number: int, decision: dict) -> dict:
        with self.transaction() as db:
            run = self.read(db, run_id, "run")
            if run["status"] not in {"reviewing", "blocked", "ready", "published"}:
                raise Conflict("NOT_REVIEWABLE")
            if run["revision"] != revision:
                raise Conflict("REVISION_CHANGED")
            row = db.execute("SELECT body FROM page WHERE run_id=? AND sha=? AND number=?",
                             (run_id, sha, number)).fetchone()
            if row is None:
                raise KeyError(number)
            page = json.loads(row[0])
            ocr_statuses = {attempt["status"] for attempt in page["ocr"]}
            if (page["status"] != "failed" or page["failures"]
                    or "unreadable" not in ocr_statuses or not ocr_statuses <= {"blank", "unreadable"}):
                raise Conflict("PAGE_REQUIRES_REPROCESSING")
            page.update(status=decision["disposition"], human_page_review=decision)
            db.execute("UPDATE page SET body=? WHERE run_id=? AND sha=? AND number=?",
                       (canonical(page), run_id, sha, number))
            run.update(revision=revision + 1, status="reviewing")
            run.pop("quality", None)
            self.write(db, run)
            return run
