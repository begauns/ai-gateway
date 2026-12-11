from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .admin import build_admin_router
from .agent import AgentBlocked, AgentRunner
from .rerank import RerankForwarder
from .config import Settings
from .model_proxy import Forbidden, ModelForwarder, UpstreamError
from .registry import Registry, RegistryError
from .tokens import TokenError, TokenStore


def _catalog(settings: Settings, registry: Registry, principal) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    if principal.has_scope("model"):
        for entry in registry.catalog_models():
            if principal.model_allowed(entry["id"], entry["id"].split("/")[-1]):
                out.append(entry)
        if settings.list_embeddings:
            for entry in registry.catalog_embeddings():
                if principal.model_allowed(entry["id"], entry["id"].split("/")[-1]):
                    out.append(entry)
        for entry in registry.catalog_rerank():
            if principal.model_allowed(entry["id"], entry["id"].split("/")[-1]):
                out.append(entry)
    if principal.has_scope("agent"):
        for entry in registry.catalog_agents():
            project = entry["project"]
            if not principal.project_allowed(project):
                continue
            sessions = principal.sessions_for(project)
            if sessions:
                for session_id in sessions:
                    out.append({"id": f"oc:{project}#{session_id}", "object": "model",
                                "type": "agent", "session": session_id,
                                "owned_by": entry.get("owned_by", "")})
            else:
                out.append({k: v for k, v in entry.items() if k != "project"})
    return out


def create_app(settings: Settings | None = None, registry: Registry | None = None,
               tokens: TokenStore | None = None, model_forwarder: ModelForwarder | None = None,
               agent_runner: AgentRunner | None = None,
               rerank_forwarder: RerankForwarder | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    settings.validate()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.registry is None:
            app.state.registry = Registry.load(settings.gateway_path)
        if app.state.model_forwarder is None:
            app.state.model_forwarder = ModelForwarder(settings, app.state.registry)
        if app.state.agent_runner is None:
            app.state.agent_runner = AgentRunner(settings, app.state.registry)
        if app.state.rerank_forwarder is None:
            app.state.rerank_forwarder = RerankForwarder(settings, app.state.registry)
        yield

    app = FastAPI(title="AI Gateway", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.settings = settings
    app.state.registry = registry
    app.state.tokens = tokens or TokenStore(settings.tokens_path, settings.clients_path)
    app.state.model_forwarder = model_forwarder
    app.state.agent_runner = agent_runner
    app.state.rerank_forwarder = rerank_forwarder

    def _error(code: str, status: int) -> JSONResponse:
        return JSONResponse(status_code=status,
                            content={"error": {"message": f"Request rejected by ai-gateway ({code}).",
                                               "type": "ai_gateway", "code": code}})

    def _auth(request: Request):
        return request.app.state.tokens.authenticate(request.headers.get("authorization"))

    async def _read_json(request: Request):
        length = request.headers.get("content-length")
        if length:
            try:
                if int(length) > settings.max_request_bytes:
                    return None, _error("request_too_large", 413)
            except ValueError:
                return None, _error("invalid_content_length", 400)
        raw = await request.body()
        if len(raw) > settings.max_request_bytes:
            return None, _error("request_too_large", 413)
        try:
            body = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            return None, _error("invalid_json", 400)
        if not isinstance(body, dict):
            return None, _error("invalid_request", 400)
        return body, None

    @app.get("/health")
    async def health():
        registry_obj: Registry | None = app.state.registry
        return {
            "status": "ok",
            "service": "ai-gateway",
            "model_backends": [b.name for b in registry_obj.model_backends] if registry_obj else None,
            "agent_servers": list(registry_obj.agent_servers) if registry_obj else None,
            "agent_projects": list(registry_obj.agent_projects) if registry_obj else None,
            "list_embeddings": settings.list_embeddings,
            "tokens": app.state.tokens.count(),
        }

    @app.get("/v1/models")
    async def models(request: Request):
        try:
            principal = _auth(request)
        except TokenError as exc:
            return _error(exc.code, exc.status_code)
        return {"object": "list", "data": _catalog(settings, request.app.state.registry, principal)}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        try:
            principal = _auth(request)
        except TokenError as exc:
            return _error(exc.code, exc.status_code)
        body, error = await _read_json(request)
        if error is not None:
            return error

        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        incoming = {k.lower(): v for k, v in request.headers.items()}
        incoming.setdefault("x-request-id", request_id)
        conversation_id = request.headers.get("x-conversation-id")
        if not conversation_id and isinstance(body.get("conversation_id"), str):
            conversation_id = body["conversation_id"]
        model = body.get("model")
        registry_obj: Registry = request.app.state.registry
        headers = {"x-request-id": request_id, "cache-control": "no-cache", "x-accel-buffering": "no"}

        if isinstance(model, str) and model.startswith("oc:"):
            if not principal.has_scope("agent"):
                return _error("scope_required:agent", 403)
            agent_model, model_session = registry_obj.split_agent_session(model)
            try:
                project, _server_url, _directory, _agent = registry_obj.resolve_agent(agent_model)
            except RegistryError as exc:
                return _error(exc.code, exc.status_code)
            if not principal.project_allowed(project):
                return _error("project_not_allowed", 403)
            runner: AgentRunner = request.app.state.agent_runner
            requested_session = model_session or request.headers.get("x-opencode-session")
            if requested_session is None and "opencode_session" in body:
                requested_session = body.get("opencode_session")
            if requested_session is not None and (
                    not isinstance(requested_session, str) or not requested_session.strip()):
                return _error("invalid_session", 400)
            try:
                pinned_session = await runner.resolve_pinned(
                    _server_url, _directory, principal.sessions_for(project),
                    requested_session.strip() if isinstance(requested_session, str) else None)
            except AgentBlocked as exc:
                return _error(exc.code, exc.status_code)
            try:
                runner.validate(body)
            except AgentBlocked as exc:
                return _error(exc.code, exc.status_code)
            if body.get("stream") is True:
                return StreamingResponse(runner.stream(body, request_id, conversation_id, pinned_session),
                                         media_type="text/event-stream", headers=headers)
            try:
                data = await runner.run(body, request_id, conversation_id, pinned_session)
            except AgentBlocked as exc:
                return _error(exc.code, exc.status_code)
            response = JSONResponse(content=data)
            response.headers["x-request-id"] = request_id
            return response

        try:
            kind, data = await request.app.state.model_forwarder.forward_chat(body, principal, incoming)
        except Forbidden as exc:
            return _error(exc.code, exc.status_code)
        except RegistryError as exc:
            return _error(exc.code, exc.status_code)
        except UpstreamError as exc:
            return _error(exc.code, exc.status_code)
        if kind == "stream":
            return StreamingResponse(data, media_type="text/event-stream", headers=headers)
        response = JSONResponse(content=data)
        response.headers["x-request-id"] = request_id
        return response

    @app.post("/v1/embeddings")
    async def embeddings(request: Request):
        try:
            principal = _auth(request)
        except TokenError as exc:
            return _error(exc.code, exc.status_code)
        body, error = await _read_json(request)
        if error is not None:
            return error
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        incoming = {k.lower(): v for k, v in request.headers.items()}
        incoming.setdefault("x-request-id", request_id)
        try:
            kind, data = await request.app.state.model_forwarder.forward_embeddings(body, principal, incoming)
        except Forbidden as exc:
            return _error(exc.code, exc.status_code)
        except RegistryError as exc:
            return _error(exc.code, exc.status_code)
        except UpstreamError as exc:
            return _error(exc.code, exc.status_code)
        response = JSONResponse(content=data)
        response.headers["x-request-id"] = request_id
        return response

    @app.post("/v1/rerank")
    async def rerank(request: Request):
        try:
            principal = _auth(request)
        except TokenError as exc:
            return _error(exc.code, exc.status_code)
        body, error = await _read_json(request)
        if error is not None:
            return error
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        incoming = {k.lower(): v for k, v in request.headers.items()}
        try:
            data = await request.app.state.rerank_forwarder.forward(body, principal, incoming)
        except Forbidden as exc:
            return _error(exc.code, exc.status_code)
        except RegistryError as exc:
            return _error(exc.code, exc.status_code)
        except UpstreamError as exc:
            return _error(exc.code, exc.status_code)
        response = JSONResponse(content=data)
        response.headers["x-request-id"] = request_id
        return response

    @app.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    async def unsupported(path: str):
        return _error("endpoint_not_supported", 404)

    app.include_router(build_admin_router(settings))
    return app
