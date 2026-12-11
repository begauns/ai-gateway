from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any


class SessionStore:
    """Persistent map: conversation key -> OpenCode session id.

    Small JSON file, atomic replace, mode 600. Bounded by TTL and max entries.
    """

    def __init__(self, path: Path, ttl_seconds: int = 7 * 24 * 3600, max_entries: int = 1000) -> None:
        self.path = Path(path)
        self.ttl = int(ttl_seconds)
        self.max_entries = int(max_entries)
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.path.parent, 0o700)
        except OSError:
            pass
        self._data = self._load()

    def _load(self) -> dict[str, Any]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("entries"), dict):
                return raw
        except (FileNotFoundError, ValueError, OSError):
            pass
        return {"version": 1, "entries": {}}

    def _save_locked(self) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(self._data, handle, ensure_ascii=False)
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        os.replace(tmp, self.path)
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    def _prune_locked(self, now: float) -> None:
        entries = self._data["entries"]
        for key in [k for k, e in entries.items() if now - e.get("updated", 0) > self.ttl]:
            entries.pop(key, None)
        if len(entries) > self.max_entries:
            overflow = len(entries) - self.max_entries
            for key, _ in sorted(entries.items(), key=lambda kv: kv[1].get("updated", 0))[:overflow]:
                entries.pop(key, None)

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            entry = self._data["entries"].get(key)
            if not entry:
                return None
            if time.time() - entry.get("updated", 0) > self.ttl:
                self._data["entries"].pop(key, None)
                self._save_locked()
                return None
            return dict(entry)

    def set(self, key: str, session_id: str, directory: str, agent: str | None,
            server: str | None = None) -> None:
        with self._lock:
            now = time.time()
            created = self._data["entries"].get(key, {}).get("created", now)
            self._data["entries"][key] = {
                "session_id": session_id,
                "directory": directory,
                "agent": agent,
                "server": server,
                "created": created,
                "updated": now,
            }
            self._prune_locked(now)
            self._save_locked()

    def delete(self, key: str) -> None:
        with self._lock:
            if key in self._data["entries"]:
                self._data["entries"].pop(key, None)
                self._save_locked()

    def count(self) -> int:
        with self._lock:
            return len(self._data["entries"])
