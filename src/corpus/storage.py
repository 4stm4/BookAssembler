"""Persistent operator state and attempt-fenced corpus page checkpoints."""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from src.corpus.inventory import canonical, digest


class Conflict(ValueError):
    pass


class Store:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._schema_ready = False
        self._init_lock = threading.Lock()

    def _connect(self) -> sqlite3.Connection:
        self.directory.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.directory / "catalog.sqlite3", timeout=10, isolation_level=None)
        try:
            if not self._schema_ready:
                with self._init_lock:
                    if not self._schema_ready:
                        connection.execute("PRAGMA journal_mode=WAL")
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
                            CREATE TABLE IF NOT EXISTS review_batch (
                                run_id TEXT NOT NULL, id TEXT NOT NULL, signature TEXT NOT NULL, result BLOB NOT NULL,
                                PRIMARY KEY(run_id, id)
                            );
                            CREATE TABLE IF NOT EXISTS publication (id TEXT PRIMARY KEY, receipt BLOB NOT NULL);
                        """)
                        self._schema_ready = True
        except BaseException:
            connection.close()
            raise
        return connection

    @contextmanager
    def read_transaction(self):
        connection = self._connect()
        try:
            yield connection
        finally:
            connection.close()

    @contextmanager
    def transaction(self):
        connection = self._connect()
        try:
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
        with self.read_transaction() as db:
            return self.read(db, key, kind)

    def work_list(self, kind: str) -> list[dict]:
        with self.read_transaction() as db:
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
            previous = json.loads(old[0]) if old is not None else {}
            if previous and previous["status"] != "failed":
                return True
            raw = canonical(body)
            db.execute("INSERT OR IGNORE INTO page_attempt VALUES (?,?,?,?,?)", (
                run_id, sha, index, attempt, canonical({
                    "status": body["status"], "failures": body["failures"], "cache_key": cache_key,
                    "ocr": [{key: value for key, value in entry.items() if key != "raw_lines"}
                            for entry in body.get("ocr", [])],
                }),
            ))
            manual = {key: previous[key] for key in ("missing_gold", "regional_gold", "review_notes")
                      if key in previous}
            anchors = {row["unit_id"]: row for row in previous.get("reprocessed_gold", [])}
            for row in previous.get("units", []):
                if row.get("gold"):
                    anchors[row["unit_id"]] = {key: row[key] for key in ("unit_id", "refs", "gold")}
            if anchors:
                units = []
                for row in body["units"]:
                    anchor = anchors.pop(row["unit_id"], None)
                    units.append({**row, "gold": anchor["gold"]} if anchor else row)
                manual["units"] = units
                if anchors:
                    manual["reprocessed_gold"] = list(anchors.values())
            db.execute("INSERT OR REPLACE INTO page VALUES (?,?,?,?)",
                       (run_id, sha, index, canonical({**body, **manual}) if manual else raw))
            if cache_key is not None and body["status"] != "failed":
                db.execute("INSERT OR IGNORE INTO cache VALUES (?,?)", (cache_key, raw))
            return True

    def cached_page(self, key: str) -> dict | None:
        with self.read_transaction() as db:
            row = db.execute("SELECT body FROM cache WHERE key=?", (key,)).fetchone()
            return json.loads(row[0]) if row else None

    def pages(self, run_id: str):
        with self.read_transaction() as db:
            rows = db.execute(
                "SELECT sha,number,body FROM page WHERE run_id=? ORDER BY sha,number", (run_id,),
            ).fetchall()
        for sha, number, body in rows:
            yield sha, number, json.loads(body)

    def page_count(self, run_id: str) -> int:
        with self.read_transaction() as db:
            return db.execute("SELECT count(*) FROM page WHERE run_id=?", (run_id,)).fetchone()[0]

    def attempt_history(self, run_id: str) -> list[dict]:
        with self.read_transaction() as db:
            return [{"source_sha256": sha, "page_index": index, "attempt": attempt, **json.loads(result)}
                    for sha, index, attempt, result in db.execute(
                "SELECT sha,number,attempt,result FROM page_attempt WHERE run_id=? ORDER BY attempt,sha,number",
                (run_id,),
            )]

    def split_bindings(self, selection: list[dict], requested: dict[str, str]) -> dict[str, str]:
        families = {item["family_id"] for item in selection}
        result = dict(requested)
        with self.read_transaction() as db:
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
        return self.apply_reviews(run_id, revision, [(unit_id, change)])[0]

    def review_page(self, run_id: str, revision: int, sha: str, number: int, decision: dict) -> dict:
        return self.apply_reviews(run_id, revision, [
            ((sha, number), lambda _, page, run: self.apply_page_decision(page, decision)),
        ])[0]

    @staticmethod
    def apply_page_decision(page: dict, decision: dict) -> None:
        if page.get("missing_gold") or page.get("regional_gold"):
            raise Conflict("PAGE_REVIEW_CONTRADICTS_GOLD")
        ocr_statuses = {attempt["status"] for attempt in page["ocr"]}
        if (page["status"] != "failed" or page["failures"]
                or "unreadable" not in ocr_statuses or not ocr_statuses <= {"blank", "unreadable"}):
            raise Conflict("PAGE_REQUIRES_REPROCESSING")
        page.update(status=decision["disposition"], human_page_review=decision)

    def apply_reviews(self, run_id: str, revision: int, changes, *, batch=None, preview=False):
        """Apply all decisions in a single revision or run the same checks in memory."""
        with self.transaction() as db:
            run = self.read(db, run_id, "run")
            if batch:
                batch_id, signature = batch
                old = db.execute("SELECT signature,result FROM review_batch WHERE run_id=? AND id=?",
                                 (run_id, batch_id)).fetchone()
                if old:
                    if old[0] != signature:
                        raise Conflict("REVIEW_BATCH_ID_REUSED")
                    return run, {**json.loads(old[1]), "replayed": True, "preview": preview}
            if run["status"] not in {"reviewing", "blocked", "ready", "published"}:
                raise Conflict("NOT_REVIEWABLE")
            if run["revision"] != revision:
                raise Conflict("REVISION_CHANGED")
            units = {target for target, _ in changes if isinstance(target, str)}
            locations = {}
            pages = {}
            if units:
                for sha, number, raw in db.execute("SELECT sha,number,body FROM page WHERE run_id=?", (run_id,)):
                    page = json.loads(raw)
                    matched = {row["unit_id"]: row for row in page["units"] if row["unit_id"] in units}
                    if matched:
                        pages[sha, number] = page
                        locations.update({key: ((sha, number), unit) for key, unit in matched.items()})
                    if len(locations) == len(units):
                        break
            for target, change in changes:
                address, unit = locations[target] if isinstance(target, str) else (target, None)
                if address not in pages:
                    row = db.execute("SELECT body FROM page WHERE run_id=? AND sha=? AND number=?",
                                     (run_id, *address)).fetchone()
                    if row is None:
                        raise KeyError(address)
                    pages[address] = json.loads(row[0])
                change(unit, pages[address], run)
            result = {"revision": revision + 1, "decisions": len(changes),
                      "preview": preview, "replayed": False}
            if preview:
                return run, result
            for (sha, number), page in pages.items():
                db.execute("UPDATE page SET body=? WHERE run_id=? AND sha=? AND number=?",
                           (canonical(page), run_id, sha, number))
            run.update(revision=revision + 1, status="reviewing")
            run.pop("quality", None)
            self.write(db, run)
            if batch:
                db.execute("INSERT INTO review_batch VALUES (?,?,?,?)",
                           (run_id, batch_id, signature, canonical(result)))
            return run, result

    def published_receipt(self, release_id: str) -> dict | None:
        with self.read_transaction() as db:
            row = db.execute("SELECT receipt FROM publication WHERE id=?", (release_id,)).fetchone()
            return json.loads(row[0]) if row else None

    def legacy_publications(self) -> set[str]:
        """Only SQLite can attest that a release predating the registry committed."""
        with self.read_transaction() as db:
            known = {row[0] for row in db.execute("SELECT DISTINCT release FROM split_history")}
            for (raw,) in db.execute("SELECT body FROM work WHERE kind='run'"):
                run = json.loads(raw)
                if run["status"] == "published":
                    snapshot = (run.get("quality") or {}).get("snapshot_id")
                    if snapshot:
                        known.add(snapshot)
            return known - {row[0] for row in db.execute("SELECT id FROM publication")}

    @staticmethod
    def record_publication(db, release_id: str, receipt: dict) -> None:
        db.execute("INSERT OR IGNORE INTO publication VALUES (?,?)", (release_id, canonical(receipt)))
