from __future__ import annotations

import json
import urllib.parse
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import httpx


class OpenCodeError(RuntimeError):
    def __init__(self, code: str, status_code: int = 0) -> None:
        super().__init__(code)
        self.code = code
        self.status_code = status_code


def _dir_header(directory: str) -> dict[str, str]:
    return {"x-opencode-directory": urllib.parse.quote(directory, safe="")}


class OpenCodeClient:
    """Minimal HTTP client for the local OpenCode server (pinned to 1.18.30 API)."""

    def __init__(self, base_url: str, transport: httpx.AsyncBaseTransport | None = None,
                 connect_timeout: float = 10.0, request_timeout: float = 900.0) -> None:
        self.base_url = base_url.rstrip("/")
        self._transport = transport
        self._connect_timeout = connect_timeout
        self._request_timeout = request_timeout

    def _client(self, read_timeout: float | None) -> httpx.AsyncClient:
        timeout = httpx.Timeout(
            connect=self._connect_timeout,
            read=read_timeout,
            write=60.0,
            pool=10.0,
        )
        return httpx.AsyncClient(timeout=timeout, transport=self._transport)

    async def create_session(self, directory: str, title: str = "agent-api") -> str:
        async with self._client(self._request_timeout) as client:
            response = await client.post(
                f"{self.base_url}/session",
                headers=_dir_header(directory),
                params={"directory": directory},
                json={"title": title},
            )
        if response.status_code not in (200, 201):
            raise OpenCodeError(f"session_create_{response.status_code}", response.status_code)
        try:
            data = response.json()
        except ValueError as exc:
            raise OpenCodeError("session_create_invalid_json") from exc
        session_id = data.get("id") if isinstance(data, dict) else None
        if not isinstance(session_id, str) or not session_id:
            raise OpenCodeError("session_create_no_id")
        return session_id

    async def list_sessions(self, directory: str) -> list[dict[str, Any]]:
        async with self._client(min(self._request_timeout, 30.0)) as client:
            response = await client.get(
                f"{self.base_url}/session",
                headers=_dir_header(directory),
                params={"directory": directory},
            )
        if response.status_code != 200:
            raise OpenCodeError(f"session_list_{response.status_code}", response.status_code)
        try:
            data = response.json()
        except ValueError as exc:
            raise OpenCodeError("session_list_invalid_json") from exc
        return [item for item in data if isinstance(item, dict)] if isinstance(data, list) else []

    async def prompt_async(self, session_id: str, directory: str, text: str,
                           system: str | None = None, agent: str | None = None) -> None:
        body: dict[str, Any] = {"parts": [{"type": "text", "text": text}]}
        if system:
            body["system"] = system
        if agent:
            body["agent"] = agent
        async with self._client(self._request_timeout) as client:
            response = await client.post(
                f"{self.base_url}/session/{session_id}/prompt_async",
                headers=_dir_header(directory),
                params={"directory": directory},
                json=body,
            )
        if response.status_code not in (200, 201, 202, 204):
            raise OpenCodeError(f"prompt_{response.status_code}", response.status_code)

    async def reply_permission(self, request_id: str, directory: str, reply: str = "always") -> bool:
        async with self._client(self._request_timeout) as client:
            response = await client.post(
                f"{self.base_url}/permission/{request_id}/reply",
                headers=_dir_header(directory),
                params={"directory": directory},
                json={"reply": reply},
            )
        return response.status_code == 200

    async def abort(self, session_id: str, directory: str) -> None:
        try:
            async with self._client(self._request_timeout) as client:
                await client.post(
                    f"{self.base_url}/session/{session_id}/abort",
                    headers=_dir_header(directory),
                    params={"directory": directory},
                )
        except httpx.HTTPError:
            pass

    @asynccontextmanager
    async def events(self, directory: str) -> AsyncIterator[AsyncIterator[dict[str, Any]]]:
        client = self._client(read_timeout=None)
        request = client.build_request(
            "GET",
            f"{self.base_url}/event",
            headers=_dir_header(directory),
            params={"directory": directory},
        )
        response = await client.send(request, stream=True)
        try:
            if response.status_code != 200:
                await response.aread()
                raise OpenCodeError(f"events_{response.status_code}", response.status_code)
            yield self._iter_sse(response)
        finally:
            await response.aclose()
            await client.aclose()

    @staticmethod
    async def _iter_sse(response: httpx.Response) -> AsyncIterator[dict[str, Any]]:
        async for line in response.aiter_lines():
            if not line or not line.startswith("data:"):
                continue
            payload = line[len("data:"):].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                event = json.loads(payload)
            except ValueError:
                continue
            if isinstance(event, dict):
                yield event
