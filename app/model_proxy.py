from __future__ import annotations

import json
import os
import uuid
from typing import Any, AsyncIterator

import httpx

from .config import Settings
from .registry import Registry, RegistryError
from .tokens import Principal


class Forbidden(Exception):
    def __init__(self, code: str, status_code: int = 403) -> None:
        super().__init__(code)
        self.code = code
        self.status_code = status_code


class UpstreamError(Exception):
    def __init__(self, code: str, status_code: int = 502, detail: str | None = None) -> None:
        super().__init__(code)
        self.code = code
        self.status_code = status_code
        self.detail = detail


class ModelForwarder:
    def __init__(self, settings: Settings, registry: Registry,
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.settings = settings
        self.registry = registry
        self._transport = transport

    def _client(self) -> httpx.AsyncClient:
        timeout = httpx.Timeout(connect=self.settings.connect_timeout, read=self.settings.request_timeout,
                                write=60.0, pool=10.0)
        return httpx.AsyncClient(timeout=timeout, transport=self._transport)

    def _headers(self, backend, incoming: dict[str, str]) -> dict[str, str]:
        token = os.environ.get(backend.token_env) if backend.token_env else None
        if not token:
            raise UpstreamError("missing_backend_token", 502)
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        for name in ("x-request-id", "x-session-id"):
            if incoming.get(name):
                headers[name] = incoming[name]
        # LiteLLM's opencode_go provider requires a session id upstream.
        sid = (incoming.get("x-session-id") or "").strip()[:200] or uuid.uuid4().hex
        headers["x-session-id"] = sid
        headers["x-litellm-session-id"] = sid
        return headers

    async def forward_chat(self, body: dict[str, Any], principal: Principal,
                           incoming: dict[str, str]) -> tuple[str, Any]:
        if not principal.has_scope("model"):
            raise Forbidden("scope_required:model")
        model = body.get("model")
        if not isinstance(model, str) or not model:
            raise RegistryError("invalid_model")
        backend, actual = self.registry.resolve_model(model)
        if not principal.model_allowed(model, actual):
            raise Forbidden("model_not_allowed")
        payload = dict(body)
        payload["model"] = actual
        return await self._send(backend.url + "/chat/completions", payload,
                                self._headers(backend, incoming), stream=body.get("stream") is True)

    async def forward_embeddings(self, body: dict[str, Any], principal: Principal,
                                 incoming: dict[str, str]) -> tuple[str, Any]:
        if not principal.has_scope("model"):
            raise Forbidden("scope_required:model")
        model = body.get("model")
        if not isinstance(model, str) or not model:
            raise RegistryError("invalid_model")
        backend, actual = self.registry.resolve_model(model)
        if not principal.model_allowed(model, actual):
            raise Forbidden("model_not_allowed")
        payload = dict(body)
        payload["model"] = actual
        return await self._send(backend.url + "/embeddings", payload,
                                self._headers(backend, incoming), stream=False)

    @staticmethod
    def _error_detail(response: httpx.Response) -> str:
        try:
            data = response.json()
        except ValueError:
            try:
                return (response.text or "").strip()[:500]
            except Exception:
                return ""
        if isinstance(data, dict):
            error = data.get("error")
            if isinstance(error, dict):
                message = error.get("message")
                code = error.get("code")
                if message:
                    return (f"{code}: {message}" if code is not None else str(message))[:500]
                return json.dumps(error, ensure_ascii=False)[:500]
            if isinstance(error, str):
                return error[:500]
        return json.dumps(data, ensure_ascii=False)[:500]

    async def _send(self, url: str, payload: dict[str, Any], headers: dict[str, str],
                    stream: bool) -> tuple[str, Any]:
        client = self._client()
        if stream:
            request = client.build_request("POST", url, json=payload, headers=headers)
            try:
                response = await client.send(request, stream=True)
            except httpx.HTTPError as exc:
                await client.aclose()
                raise UpstreamError("backend_unavailable", 502) from exc
            if response.status_code != 200:
                await response.aread()
                detail = self._error_detail(response)
                await response.aclose()
                await client.aclose()
                raise UpstreamError("backend_unavailable", 502, detail)
            return "stream", self._iter(response, client)
        try:
            async with client:
                response = await client.post(url, json=payload, headers=headers)
        except httpx.HTTPError as exc:
            raise UpstreamError("backend_unavailable", 502) from exc
        if response.status_code != 200:
            status = 400 if 400 <= response.status_code < 500 else 502
            raise UpstreamError("upstream_rejected" if status == 400 else "backend_unavailable",
                                status, self._error_detail(response))
        try:
            return "json", response.json()
        except ValueError as exc:
            raise UpstreamError("backend_invalid_response", 502) from exc

    @staticmethod
    async def _iter(response: httpx.Response, client: httpx.AsyncClient) -> AsyncIterator[bytes]:
        try:
            async for chunk in response.aiter_bytes():
                yield chunk
        finally:
            await response.aclose()
            await client.aclose()
