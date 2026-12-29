"""Bounded in-memory stores for the REST layer.

RFC 0013 §2 makes L0 an in-memory LRU — a working set, not "every document the
server has ever processed". The API held documents, per-job graphs, and progress
entries in plain dicts that only ever grew.

Kept out of app.py so it imports without FastAPI (and its optional deps).
"""

import json
import logging
import os
import threading
from collections import OrderedDict
from typing import Any, Dict, Iterator, List, Tuple

log = logging.getLogger(__name__)


class BoundedLRU(OrderedDict):
    """OrderedDict that evicts the least-recently-used entry past `max_size`."""

    def __init__(self, max_size: int) -> None:
        super().__init__()
        self._max = max_size
        self._lock = threading.RLock()

    def __setitem__(self, key: Any, value: Any) -> None:
        with self._lock:
            super().__setitem__(key, value)
            self.move_to_end(key)
            while len(self) > self._max:
                self.popitem(last=False)

    def __getitem__(self, key: Any) -> Any:
        with self._lock:
            val = super().__getitem__(key)
            self.move_to_end(key)
            return val

    def __contains__(self, key: object) -> bool:
        with self._lock:
            return super().__contains__(key)

    def __len__(self) -> int:
        with self._lock:
            return super().__len__()

    def __iter__(self) -> Iterator[Any]:
        with self._lock:
            return iter(list(super().__iter__()))

    def keys(self) -> Any:
        with self._lock:
            return list(super().keys())

    def values(self) -> Any:
        with self._lock:
            return list(super().values())

    def items(self) -> Any:
        with self._lock:
            return list(super().items())

    def clear(self) -> None:
        with self._lock:
            super().clear()

    def copy(self) -> Dict[Any, Any]:
        with self._lock:
            return dict(super().items())

    def __delitem__(self, key: Any) -> None:
        with self._lock:
            super().__delitem__(key)

    def pop(self, key: Any, *args: Any) -> Any:
        with self._lock:
            return super().pop(key, *args)

    def setdefault(self, key: Any, default: Any = None) -> Any:
        with self._lock:
            if key in self:
                self.move_to_end(key)
                return super().__getitem__(key)
            super().__setitem__(key, default)
            self.move_to_end(key)
            while len(self) > self._max:
                self.popitem(last=False)
            return default

    def update(self, *args: Any, **kwargs: Any) -> None:
        with self._lock:
            for k, v in dict(*args, **kwargs).items():
                self.__setitem__(k, v)

    def get(self, key: Any, default: Any = None) -> Any:
        with self._lock:
            if key in self:
                self.move_to_end(key)
            return super().get(key, default)


class DocStore:
    """LRU of resident document trees backed by the on-disk JSON in `docs_dir`.

    A miss rebuilds from disk via `rebuild_fn` (RFC 0013 §L0); eviction only
    drops the in-memory copy — the persisted JSON is the source of truth. The
    caller keeps writing that JSON (``_persist_doc``) and deleting it on job
    removal, so this class never touches disk except to read.
    """

    def __init__(self, docs_dir: str, rebuild_fn: Any, max_resident: int) -> None:
        self._dir = docs_dir
        self._rebuild = rebuild_fn
        self._max = max_resident
        self._resident: "OrderedDict[str, Any]" = OrderedDict()
        self._lock = threading.RLock()
        self._versions: dict[str, int] = {}
        self._inflight: dict[str, int] = {}

    def _path(self, job_id: str) -> str:
        safe = os.path.basename(job_id)
        if not safe or safe in (".", "..") or safe != job_id or "\x00" in job_id:
            raise ValueError(f"Invalid job_id: {job_id!r}")
        return os.path.join(self._dir, f"{safe}.json")

    def _keep(self, job_id: str, doc: Any) -> None:
        with self._lock:
            self._resident[job_id] = doc
            self._resident.move_to_end(job_id)
            while len(self._resident) > self._max:
                evicted, _ = self._resident.popitem(last=False)
                if not self._inflight.get(evicted):
                    self._versions.pop(evicted, None)

    def get(self, job_id: str, default: Any = None) -> Any:
        try:
            path = self._path(job_id)
        except ValueError:
            return default
        with self._lock:
            if job_id in self._resident:
                self._resident.move_to_end(job_id)
                return self._resident[job_id]
            ver = self._versions.get(job_id, 0)
            self._inflight[job_id] = self._inflight.get(job_id, 0) + 1
        try:
            if not os.path.isfile(path):
                return default
            try:
                with open(path, encoding="utf-8") as fh:
                    doc = self._rebuild(json.load(fh))
            except Exception:
                log.exception("Failed to load persisted document '%s'", job_id)
                return default
            with self._lock:
                if self._versions.get(job_id, 0) != ver:
                    return self._resident.get(job_id, default)
                self._keep(job_id, doc)
                return self._resident[job_id]
        finally:
            with self._lock:
                left = self._inflight.get(job_id, 1) - 1
                if left <= 0:
                    self._inflight.pop(job_id, None)
                    if job_id not in self._resident:
                        self._versions.pop(job_id, None)
                else:
                    self._inflight[job_id] = left

    def __setitem__(self, job_id: str, doc: Any) -> None:
        self._path(job_id)
        with self._lock:
            self._versions[job_id] = self._versions.get(job_id, 0) + 1
            self._keep(job_id, doc)

    def __contains__(self, job_id: str) -> bool:
        try:
            path = self._path(job_id)
        except ValueError:
            return False
        with self._lock:
            if job_id in self._resident:
                return True
        return os.path.isfile(path)

    def __delitem__(self, job_id: str) -> None:
        with self._lock:
            self._resident.pop(job_id, None)
            if self._inflight.get(job_id):
                self._versions[job_id] = self._versions.get(job_id, 0) + 1
            else:
                self._versions.pop(job_id, None)

    def pop(self, job_id: str, default: Any = None) -> Any:
        with self._lock:
            val = self._resident.pop(job_id, default)
            if self._inflight.get(job_id):
                self._versions[job_id] = self._versions.get(job_id, 0) + 1
            else:
                self._versions.pop(job_id, None)
            return val

    def all_ids(self) -> List[str]:
        with self._lock:
            resident_keys = set(self._resident.keys())
            ids = list(self._resident.keys())
        try:
            for fn in sorted(os.listdir(self._dir)):
                if fn.endswith(".json") and fn[:-5] not in resident_keys:
                    ids.append(fn[:-5])
        except OSError:
            pass
        return ids

    def items(self) -> Iterator[Tuple[str, Any]]:
        for jid in self.all_ids():
            doc = self.get(jid)
            if doc is not None:
                yield jid, doc

    def values(self) -> Iterator[Any]:
        for _jid, doc in self.items():
            yield doc
