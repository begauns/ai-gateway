from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from app.opencode import OpenCodeError


def _events(session_id: str) -> list[dict[str, Any]]:
    return [
        {"type": "message.updated", "properties": {"sessionID": session_id, "info": {"id": "msg_u", "role": "user"}}},
        {"type": "message.part.updated", "properties": {"sessionID": session_id,
         "part": {"id": "pu", "messageID": "msg_u", "type": "text", "text": "Frage"}}},
        {"type": "message.updated", "properties": {"sessionID": session_id, "info": {"id": "msg_a", "role": "assistant"}}},
        {"type": "message.part.updated", "properties": {"sessionID": session_id,
         "part": {"id": "pa", "messageID": "msg_a", "type": "step-start"}}},
        {"type": "message.part.delta", "properties": {"sessionID": session_id, "messageID": "msg_a",
         "partID": "pa", "field": "text", "delta": "Hallo"}},
        {"type": "session.idle", "properties": {"sessionID": session_id}},
    ]


class FakeClient:
    def __init__(self, create_ids: list[str], event_session_id: str,
                 fail_stale_for: str | None = None,
                 sessions: list[dict[str, Any]] | None = None):
        self.create_ids = list(create_ids)
        self.event_session_id = event_session_id
        self.fail_stale_for = fail_stale_for
        self.sessions = list(sessions) if sessions is not None else [
            {"id": event_session_id, "title": "fake"}]
        self.created: list[str] = []
        self.prompts: list[tuple[str, str]] = []
        self.aborted: list[str] = []

    async def create_session(self, directory: str, title: str = "agent-api") -> str:
        sid = self.create_ids.pop(0) if self.create_ids else f"ses_{len(self.created) + 1}"
        self.created.append(sid)
        return sid

    async def list_sessions(self, directory) -> list[dict[str, Any]]:
        return [dict(item) for item in self.sessions]

    async def prompt_async(self, session_id, directory, text, system=None, agent=None) -> None:
        if self.fail_stale_for and session_id == self.fail_stale_for:
            self.fail_stale_for = None
            raise OpenCodeError("prompt_404", 404)
        self.prompts.append((session_id, text))

    async def reply_permission(self, request_id, directory, reply="always") -> bool:
        return True

    async def abort(self, session_id, directory) -> None:
        self.aborted.append(session_id)

    @asynccontextmanager
    async def events(self, directory):
        async def gen():
            for event in _events(self.event_session_id):
                yield event

        yield gen()
