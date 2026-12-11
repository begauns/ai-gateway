from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class TokenError(Exception):
    def __init__(self, code: str, status_code: int = 401) -> None:
        super().__init__(code)
        self.code = code
        self.status_code = status_code


@dataclass(frozen=True)
class Principal:
    name: str
    scopes: frozenset[str]
    models: tuple[str, ...]
    projects: tuple[str, ...]
    sessions: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def has_scope(self, scope: str) -> bool:
        return scope in self.scopes

    def model_allowed(self, *names: str) -> bool:
        if "*" in self.models:
            return True
        return any(name in self.models for name in names if name)

    def project_allowed(self, project: str) -> bool:
        if "*" in self.projects:
            return True
        return project in self.projects

    def sessions_for(self, project: str) -> tuple[str, ...]:
        return tuple((self.sessions or {}).get(project, ()))


def hash_token(token: str) -> str:
    return "sha256:" + hashlib.sha256(token.encode("utf-8")).hexdigest()


def _normalize_sessions(raw: Any) -> dict[str, tuple[str, ...]]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, tuple[str, ...]] = {}
    for project, ids in raw.items():
        if not isinstance(project, str) or not isinstance(ids, list):
            continue
        cleaned = tuple(x for x in ids if isinstance(x, str) and x)
        if cleaned:
            out[project] = cleaned
    return out


def _normalize(entry: dict[str, Any], fallback_name: str, hashed: str) -> dict[str, Any]:
    return {
        "name": str(entry.get("name") or fallback_name),
        "hash": hashed,
        "scopes": list(entry.get("scopes") or []),
        "models": list(entry.get("models") or []),
        "projects": list(entry.get("projects") or []),
        "sessions": _normalize_sessions(entry.get("sessions")),
        "disabled": bool(entry.get("disabled", False)),
        "expires_at": entry.get("expires_at"),
    }


class TokenStore:
    """Token source: hashed tokens.json + optional declarative clients.yaml.

    Both files are re-read automatically when their mtime changes (hot reload),
    so clients can be added/disabled by editing a file — no CLI or restart.
    Plaintext tokens in clients.yaml are hashed in memory only.
    """

    def __init__(self, path: Path, clients_path: Path | None = None) -> None:
        self.path = Path(path)
        self.clients_path = Path(clients_path) if clients_path else None
        self._lock = threading.RLock()
        self._by_hash: dict[str, dict[str, Any]] = {}
        self._mtimes: tuple = ()
        self._reload()

    def _mtimes_now(self) -> tuple:
        out = []
        for path in (self.path, self.clients_path):
            if path is None:
                out.append(("None", None))
                continue
            try:
                out.append((str(path), path.stat().st_mtime_ns))
            except OSError:
                out.append((str(path), None))
        return tuple(out)

    def _load_tokens_json(self, by_hash: dict[str, dict[str, Any]]) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError, OSError):
            return
        entries = data.get("tokens") if isinstance(data, dict) else None
        if not isinstance(entries, list):
            return
        for entry in entries:
            if isinstance(entry, dict) and isinstance(entry.get("hash"), str):
                by_hash[entry["hash"]] = _normalize(entry, "unknown", entry["hash"])

    def _load_clients_yaml(self, by_hash: dict[str, dict[str, Any]]) -> None:
        if not self.clients_path or not self.clients_path.exists():
            return
        try:
            data = yaml.safe_load(self.clients_path.read_text(encoding="utf-8")) or {}
        except (ValueError, OSError, yaml.YAMLError):
            return
        clients = data.get("clients") if isinstance(data, dict) else None
        if not isinstance(clients, list):
            return
        for index, entry in enumerate(clients):
            if not isinstance(entry, dict):
                continue
            hashed = entry.get("token_hash")
            if not (isinstance(hashed, str) and hashed):
                token = entry.get("token")
                hashed = hash_token(token) if isinstance(token, str) and token else None
            if not hashed:
                continue
            by_hash[hashed] = _normalize(entry, f"client{index}", hashed)

    def _reload(self) -> None:
        by_hash: dict[str, dict[str, Any]] = {}
        self._load_tokens_json(by_hash)
        self._load_clients_yaml(by_hash)
        self._by_hash = by_hash
        self._mtimes = self._mtimes_now()

    def _maybe_reload(self) -> None:
        current = self._mtimes_now()
        if current == self._mtimes:
            return
        with self._lock:
            if self._mtimes_now() != self._mtimes:
                self._reload()

    def authenticate(self, authorization_header: str | None) -> Principal:
        self._maybe_reload()
        if not authorization_header or not authorization_header.startswith("Bearer "):
            raise TokenError("unauthorized", 401)
        token = authorization_header[len("Bearer "):].strip()
        if not token:
            raise TokenError("unauthorized", 401)
        entry = self._by_hash.get(hash_token(token))
        if entry is None:
            raise TokenError("unauthorized", 401)
        if entry.get("disabled"):
            raise TokenError("token_disabled", 401)
        expires = entry.get("expires_at")
        if isinstance(expires, (int, float)) and expires < time.time():
            raise TokenError("token_expired", 401)
        return Principal(
            name=str(entry.get("name", "unknown")),
            scopes=frozenset(entry.get("scopes") or []),
            models=tuple(entry.get("models") or []),
            projects=tuple(entry.get("projects") or []),
            sessions=dict(entry.get("sessions") or {}),
        )

    def count(self) -> int:
        self._maybe_reload()
        return len(self._by_hash)
