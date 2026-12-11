from __future__ import annotations

import asyncio
import hashlib
import json
import time
import uuid
from typing import Any, AsyncIterator, Callable

from .audit import AuditLogger
from .config import Settings
from .opencode import OpenCodeClient, OpenCodeError
from .registry import Registry, RegistryError
from .store import SessionStore


class AgentBlocked(Exception):
    def __init__(self, code: str, status_code: int = 400) -> None:
        super().__init__(code)
        self.code = code
        self.status_code = status_code


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, dict) and part.get("type") in {"text", "input_text"} and isinstance(part.get("text"), str):
                out.append(part["text"])
        return "\n".join(out)
    return ""


class AgentRunner:
    def __init__(self, settings: Settings, registry: Registry,
                 client_factory: Callable[[str], OpenCodeClient] | None = None,
                 store: SessionStore | None = None, audit: AuditLogger | None = None) -> None:
        self.settings = settings
        self.registry = registry
        self._clients: dict[str, OpenCodeClient] = {}
        self._client_factory = client_factory
        self.store = store or SessionStore(
            settings.data_path,
            ttl_seconds=settings.conversation_ttl_seconds,
            max_entries=settings.max_conversations,
        )
        self.audit = audit or AuditLogger(settings.audit_path)

    def _client_for(self, url: str) -> OpenCodeClient:
        if self._client_factory is not None:
            return self._client_factory(url)
        if url not in self._clients:
            self._clients[url] = OpenCodeClient(
                url,
                connect_timeout=self.settings.connect_timeout,
                request_timeout=self.settings.request_timeout,
            )
        return self._clients[url]

    def _parse(self, body: Any) -> tuple[str, str, str, str | None, str | None, str]:
        if not isinstance(body, dict):
            raise AgentBlocked("invalid_request", 400)
        model = body.get("model")
        base_model, _session = self.registry.split_agent_session(model)
        try:
            _project, server_url, directory, agent = self.registry.resolve_agent(base_model)
        except RegistryError as exc:
            raise AgentBlocked("unsupported_model", 400) from exc

        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise AgentBlocked("invalid_messages", 400)
        system_parts: list[str] = []
        last_user: str | None = None
        for message in messages:
            if not isinstance(message, dict):
                raise AgentBlocked("invalid_message", 400)
            role = message.get("role")
            text = _content_to_text(message.get("content"))
            if role == "system" and text:
                system_parts.append(text)
            elif role == "user":
                last_user = text
        if not last_user or not last_user.strip():
            raise AgentBlocked("missing_user_message", 400)
        system = "\n\n".join(system_parts) if system_parts else None
        return model, server_url, directory, agent, system, last_user

    def validate(self, body: Any) -> None:
        self._parse(body)

    async def resolve_pinned(self, server_url: str, directory: str,
                             allowed: tuple[str, ...], requested: str | None) -> str | None:
        """Resolve an optional client session allowlist to one pinned session."""
        if not allowed:
            if requested:
                raise AgentBlocked("session_not_allowed", 403)
            return None
        if requested:
            if requested not in allowed:
                raise AgentBlocked("session_not_allowed", 403)
            pinned = requested
        elif len(allowed) == 1:
            pinned = allowed[0]
        else:
            raise AgentBlocked("session_required", 400)
        client = self._client_for(server_url)
        try:
            sessions = await client.list_sessions(directory)
        except OpenCodeError as exc:
            raise AgentBlocked("session_lookup_failed", 502) from exc
        ids = {entry.get("id") for entry in sessions if isinstance(entry, dict)}
        if pinned not in ids:
            raise AgentBlocked("unknown_session", 404)
        return pinned

    @staticmethod
    def _conversation_key(body: Any, server_url: str, directory: str, agent: str | None,
                          explicit: str | None) -> str:
        if explicit:
            base = "id:" + explicit
        else:
            first_user = ""
            messages = body.get("messages") if isinstance(body, dict) else None
            if isinstance(messages, list):
                for message in messages:
                    if isinstance(message, dict) and message.get("role") == "user":
                        text = _content_to_text(message.get("content"))
                        if text:
                            first_user = text
                            break
            base = "auto:" + first_user
        return hashlib.sha256(f"{server_url}\x00{directory}\x00{agent or ''}\x00{base}".encode("utf-8")).hexdigest()

    async def _open_or_create(self, client: OpenCodeClient, key: str, server_url: str,
                              directory: str, agent: str | None) -> tuple[str, bool]:
        entry = self.store.get(key)
        if (entry and entry.get("directory") == directory and entry.get("agent") == agent
                and entry.get("server") in (None, server_url)):
            return str(entry["session_id"]), True
        session_id = await client.create_session(directory)
        self.store.set(key, session_id, directory, agent, server=server_url)
        return session_id, False

    async def _core(self, body: Any, request_id: str,
                    conversation_id: str | None = None,
                    pinned_session: str | None = None) -> AsyncIterator[str]:
        model, server_url, directory, agent, system, user_text = self._parse(body)
        key = self._conversation_key(body, server_url, directory, agent, conversation_id)
        client = self._client_for(server_url)
        started = time.monotonic()
        session_id: str | None = None
        reused = False
        try:
            async with asyncio.timeout(self.settings.request_timeout):
                if pinned_session:
                    session_id, reused = pinned_session, True
                else:
                    session_id, reused = await self._open_or_create(client, key, server_url, directory, agent)
                async with client.events(directory) as events:
                    try:
                        await client.prompt_async(session_id, directory, user_text,
                                                  system=None if reused else system, agent=agent)
                    except OpenCodeError as exc:
                        if pinned_session:
                            if exc.status_code == 404:
                                raise AgentBlocked("unknown_session", 404) from exc
                            raise
                        if reused and exc.status_code == 404:
                            session_id = await client.create_session(directory)
                            self.store.set(key, session_id, directory, agent, server=server_url)
                            reused = False
                            await client.prompt_async(session_id, directory, user_text, system=system, agent=agent)
                        else:
                            raise

                    user_ids: set[str] = set()
                    assistant_seen = False
                    deltas_seen: set[str] = set()
                    last_text: dict[str, str] = {}
                    async for event in events:
                        props = event.get("properties") or {}
                        if props.get("sessionID") != session_id:
                            continue
                        etype = event.get("type")
                        if etype == "message.updated":
                            info = props.get("info") or {}
                            mid, role = info.get("id"), info.get("role")
                            if mid and role == "assistant":
                                assistant_seen = True
                            if mid and role == "user":
                                user_ids.add(mid)
                        elif etype == "message.part.updated":
                            part = props.get("part") or {}
                            ptype, mid, pid = part.get("type"), part.get("messageID"), part.get("id")
                            if ptype == "step-start":
                                assistant_seen = True
                            elif ptype == "text" and assistant_seen and mid not in user_ids and not part.get("synthetic"):
                                text = part.get("text") or ""
                                if pid in deltas_seen:
                                    continue
                                prev = last_text.get(pid, "")
                                if text.startswith(prev) and len(text) > len(prev):
                                    delta = text[len(prev):]
                                    last_text[pid] = text
                                    if delta:
                                        yield delta
                                elif text != prev:
                                    last_text[pid] = text
                        elif etype == "message.part.delta":
                            if props.get("field") == "text" and assistant_seen and props.get("messageID") not in user_ids:
                                delta = props.get("delta") or ""
                                pid = props.get("partID")
                                if delta:
                                    if isinstance(pid, str):
                                        deltas_seen.add(pid)
                                    yield delta
                        elif etype == "session.next.text.delta":
                            delta = props.get("delta") or ""
                            if delta:
                                yield delta
                        elif etype in ("permission.asked", "permission.v2.asked"):
                            request = props.get("id")
                            if isinstance(request, str) and request:
                                await client.reply_permission(request, directory, "always")
                        elif etype == "session.error":
                            raise AgentBlocked("session_error", 502)
                        elif etype == "session.idle":
                            break
                if not pinned_session:
                    self.store.set(key, session_id, directory, agent, server=server_url)
            self.audit.write("agent_completed", request_id=request_id, model=model, project=directory,
                             server=server_url, reused=reused, status=200,
                             duration_ms=round((time.monotonic() - started) * 1000, 1))
        except (TimeoutError, asyncio.TimeoutError):
            if session_id:
                await client.abort(session_id, directory)
            if not pinned_session:
                self.store.delete(key)
            self.audit.write("agent_timeout", request_id=request_id, model=model, project=directory, status=504)
            raise AgentBlocked("agent_timeout", 504) from None
        except AgentBlocked:
            raise
        except OpenCodeError as exc:
            if session_id:
                await client.abort(session_id, directory)
            if not pinned_session:
                self.store.delete(key)
            self.audit.write("agent_error", request_id=request_id, model=model, project=directory,
                             status=502, error_type=exc.code)
            raise AgentBlocked("opencode_error", 502) from exc

    async def run(self, body: Any, request_id: str | None = None,
                  conversation_id: str | None = None,
                  pinned_session: str | None = None) -> dict[str, Any]:
        request_id = request_id or uuid.uuid4().hex
        model = body.get("model") if isinstance(body, dict) else None
        chunks: list[str] = []
        async for delta in self._core(body, request_id, conversation_id, pinned_session):
            chunks.append(delta)
        return {"id": "chatcmpl-" + uuid.uuid4().hex, "object": "chat.completion",
                "created": int(time.time()), "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(chunks)},
                             "finish_reason": "stop"}]}

    @staticmethod
    def _sse(payload: dict[str, Any]) -> str:
        return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"

    def stream(self, body: Any, request_id: str | None = None,
               conversation_id: str | None = None,
               pinned_session: str | None = None) -> AsyncIterator[str]:
        request_id = request_id or uuid.uuid4().hex
        model = body.get("model") if isinstance(body, dict) else None

        async def generator() -> AsyncIterator[str]:
            base = {"id": "chatcmpl-" + uuid.uuid4().hex, "created": int(time.time()), "model": model}
            yield self._sse({**base, "object": "chat.completion.chunk",
                             "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]})
            try:
                async for delta in self._core(body, request_id, conversation_id, pinned_session):
                    yield self._sse({**base, "object": "chat.completion.chunk",
                                     "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}]})
            except AgentBlocked as exc:
                yield self._sse({"error": {"message": f"Agent request failed ({exc.code}).", "type": "ai_gateway", "code": exc.code}})
                return
            yield self._sse({**base, "object": "chat.completion.chunk",
                             "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
            yield "data: [DONE]\n\n"

        return generator()
