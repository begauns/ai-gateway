from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".secrets" / "gateway.env", override=False)
load_dotenv(BASE_DIR / ".env", override=False)

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _bool(name: str, default: bool = False) -> bool:
    value = _env(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    host: str = "127.0.0.1"
    port: int = 8040

    gateway_path: Path = BASE_DIR / "config" / "gateway.yaml"
    clients_path: Path = BASE_DIR / ".secrets" / "clients.yaml"
    tokens_path: Path = BASE_DIR / ".secrets" / "tokens.json"

    data_path: Path = BASE_DIR / "data" / "conversations.json"
    audit_path: Path = BASE_DIR / "logs" / "audit.jsonl"
    litellm_env_path: Path = BASE_DIR / ".secrets" / "litellm.env"
    gateway_env_path: Path = BASE_DIR / ".secrets" / "gateway.env"
    provider_settings_path: Path = BASE_DIR / "config" / "providers.settings.yaml"

    connect_timeout: float = 10.0
    request_timeout: float = 900.0
    max_request_bytes: int = 25_000_000
    list_embeddings: bool = False
    conversation_ttl_seconds: int = 7 * 24 * 3600
    max_conversations: int = 1000

    admin_password: str | None = None
    admin_password_hash: str | None = None
    admin_session_secret: str | None = None
    admin_session_ttl_seconds: int = 12 * 3600

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            host=_env("AI_GATEWAY_HOST", "127.0.0.1") or "127.0.0.1",
            port=int(_env("AI_GATEWAY_PORT", "8040") or "8040"),
            gateway_path=Path(_env("AI_GATEWAY_CONFIG", str(BASE_DIR / "config" / "gateway.yaml")) or ""),
            clients_path=Path(_env("AI_GATEWAY_CLIENTS", str(BASE_DIR / ".secrets" / "clients.yaml")) or ""),
            tokens_path=Path(_env("AI_GATEWAY_TOKENS", str(BASE_DIR / ".secrets" / "tokens.json")) or ""),
            data_path=Path(_env("AI_GATEWAY_DATA", str(BASE_DIR / "data" / "conversations.json")) or ""),
            audit_path=Path(_env("AI_GATEWAY_AUDIT", str(BASE_DIR / "logs" / "audit.jsonl")) or ""),
            litellm_env_path=Path(_env("AI_GATEWAY_LITELLM_ENV", str(BASE_DIR / ".secrets" / "litellm.env")) or ""),
            gateway_env_path=Path(_env("AI_GATEWAY_ENV", str(BASE_DIR / ".secrets" / "gateway.env")) or ""),
            provider_settings_path=Path(_env("AI_GATEWAY_PROVIDER_SETTINGS", str(BASE_DIR / "config" / "providers.settings.yaml")) or ""),
            connect_timeout=float(_env("AI_GATEWAY_CONNECT_TIMEOUT", "10") or "10"),
            request_timeout=float(_env("AI_GATEWAY_REQUEST_TIMEOUT", "900") or "900"),
            max_request_bytes=int(_env("MAX_REQUEST_BYTES", "25000000") or "25000000"),
            list_embeddings=_bool("LIST_EMBEDDINGS", False),
            conversation_ttl_seconds=int(_env("CONVERSATION_TTL_SECONDS", str(7 * 24 * 3600)) or str(7 * 24 * 3600)),
            max_conversations=int(_env("MAX_CONVERSATIONS", "1000") or "1000"),
            admin_password=_env("ADMIN_PASSWORD"),
            admin_password_hash=_env("ADMIN_PASSWORD_HASH"),
            admin_session_secret=_env("ADMIN_SESSION_SECRET"),
            admin_session_ttl_seconds=int(_env("ADMIN_SESSION_TTL", str(12 * 3600)) or str(12 * 3600)),
        )

    def is_network_exposed(self) -> bool:
        return (self.host or "").strip().lower() not in LOOPBACK_HOSTS

    def validate(self) -> None:
        if not self.gateway_path.exists():
            raise RuntimeError(f"gateway config not found: {self.gateway_path}")
        if self.is_network_exposed():
            if not self.tokens_path.exists() and not self.clients_path.exists():
                raise RuntimeError("Refusing to expose ai-gateway without a token source.")
