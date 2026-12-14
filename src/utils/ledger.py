"""Append-only JSON-lines ledger that makes multi-file collection resumable.

Each collector records one line per task (``done`` or ``failed``). On restart,
tasks whose latest record is ``done`` *and* whose output file still exists are
skipped. Appending (rather than rewriting) keeps the ledger intact if a run is
killed mid-write.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class Ledger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._latest: dict[str, dict[str, Any]] = {}
        if self.path.exists():
            with open(self.path) as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # truncated final line from an interrupted run
                    self._latest[rec["key"]] = rec

    def _append(self, rec: dict[str, Any]) -> None:
        rec["time"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        with open(self.path, "a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
        self._latest[rec["key"]] = rec

    def is_done(self, key: str) -> bool:
        rec = self._latest.get(key)
        if not rec or rec.get("status") != "done":
            return False
        out = rec.get("path")
        return out is None or Path(out).exists()

    def mark_done(self, key: str, path: str | Path | None = None, **meta: Any) -> None:
        self._append({"key": key, "status": "done", "path": str(path) if path else None, **meta})

    def mark_failed(self, key: str, error: str, **meta: Any) -> None:
        self._append({"key": key, "status": "failed", "error": error[:2000], **meta})

    def mark_skipped(self, key: str, reason: str, **meta: Any) -> None:
        self._append({"key": key, "status": "skipped", "reason": reason, **meta})

    def get(self, key: str) -> dict[str, Any] | None:
        return self._latest.get(key)

    def records(self) -> list[dict[str, Any]]:
        return list(self._latest.values())

    def summary(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for rec in self._latest.values():
            out[rec["status"]] = out.get(rec["status"], 0) + 1
        return out


def write_json(path: str | Path, obj: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2, default=str)
    tmp.replace(path)
    return path
