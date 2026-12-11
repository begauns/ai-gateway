from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
import re
import secrets
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import yaml
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

from .audit import AuditLogger
from .config import BASE_DIR, Settings
from .registry import Registry, RegistryError
from .tokens import TokenError, hash_token

ADMIN_COOKIE = "ai_gateway_admin"
STATIC = Path(__file__).resolve().parent / "static"

PROVIDER_PRESETS = [
    {"label": "OpenAI", "name": "openai", "prefix": "openai", "discovery": "openai", "base": "https://api.openai.com/v1", "apply_base": False},
    {"label": "Anthropic", "name": "anthropic", "prefix": "anthropic", "discovery": "anthropic", "base": "https://api.anthropic.com", "apply_base": False},
    {"label": "Google Gemini", "name": "gemini", "prefix": "gemini", "discovery": "gemini", "base": "https://generativelanguage.googleapis.com", "apply_base": False},
    {"label": "OpenRouter", "name": "openrouter", "prefix": "openrouter", "discovery": "openai", "base": "https://openrouter.ai/api/v1", "apply_base": False},
    {"label": "opencode_go", "name": "opencode-go", "prefix": "opencode_go", "discovery": "openai", "base": "https://opencode.ai/inference/go/openai", "apply_base": False},
    {"label": "Ollama (OpenAI-kompatibel)", "name": "ollama", "prefix": "openai", "discovery": "openai", "base": "http://localhost:11434/v1", "apply_base": True},
    {"label": "Mistral", "name": "mistral", "prefix": "mistral", "discovery": "openai", "base": "https://api.mistral.ai/v1", "apply_base": True},
    {"label": "Groq", "name": "groq", "prefix": "groq", "discovery": "openai", "base": "https://api.groq.com/openai/v1", "apply_base": True},
    {"label": "DeepSeek", "name": "deepseek", "prefix": "deepseek", "discovery": "openai", "base": "https://api.deepseek.com/v1", "apply_base": True},
    {"label": "xAI (Grok)", "name": "xai", "prefix": "xai", "discovery": "openai", "base": "https://api.x.ai/v1", "apply_base": True},
    {"label": "Azure OpenAI", "name": "azure", "prefix": "azure", "discovery": "openai", "base": "", "apply_base": True},
    {"label": "TEI (Embeddings)", "name": "tei-embedding", "prefix": "openai", "discovery": "tei", "base": "", "apply_base": True, "mode": "chat"},
    {"label": "TEI Rerank", "name": "tei-reranker", "prefix": "openai", "discovery": "tei", "base": "http://localhost:8082", "apply_base": False, "mode": "rerank"},
    {"label": "Manuell (LiteLLM-fremd)", "name": "", "prefix": "", "discovery": "openai", "base": "", "apply_base": True},
]


def _atomic_write(path: Path, text: str, mode: int = 0o600, backup: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.chmod(tmp, mode)
    if backup and path.exists():
        shutil.copy2(path, path.with_name(path.name + ".bak"))
    os.replace(tmp, path)
    os.chmod(path, mode)


def _sha(pwd: str) -> str:
    return "sha256:" + hashlib.sha256(pwd.encode("utf-8")).hexdigest()


def _set_env_value(path: Path, key: str, value: str) -> None:
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    out: list[str] = []
    seen = False
    for line in lines:
        if "=" in line and not line.lstrip().startswith("#"):
            name = line.split("=", 1)[0].strip()
            if name == key:
                out.append(f"{key}={value}")
                seen = True
                continue
            if key == "ADMIN_PASSWORD_HASH" and name == "ADMIN_PASSWORD":
                continue
        out.append(line)
    if not seen:
        out.append(f"{key}={value}")
    _atomic_write(path, "\n".join(out) + "\n")


def _systemctl_env() -> dict[str, str]:
    env = dict(os.environ)
    uid = os.getuid()
    env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{uid}")
    env.setdefault("DBUS_SESSION_BUS_ADDRESS", f"unix:path=/run/user/{uid}/bus")
    return env


def build_admin_router(settings: Settings) -> APIRouter:
    router = APIRouter()
    sessions: dict[str, float] = {}
    lock = threading.Lock()
    auth_state = {"hash": settings.admin_password_hash, "password": settings.admin_password}

    def _cfg_ok() -> bool:
        return bool(auth_state["hash"] or auth_state["password"])

    def _verify_password(password: str) -> bool:
        if auth_state["hash"]:
            return hmac.compare_digest(_sha(password), auth_state["hash"])
        if auth_state["password"]:
            return hmac.compare_digest(password, auth_state["password"])
        return False

    def _session_valid(sid: str | None) -> bool:
        if not sid:
            return False
        with lock:
            exp = sessions.get(sid)
            if not exp or exp < time.time():
                sessions.pop(sid, None)
                return False
            return True

    def _is_admin(request: Request) -> bool:
        if _session_valid(request.cookies.get(ADMIN_COOKIE)):
            return True
        try:
            principal = request.app.state.tokens.authenticate(request.headers.get("authorization"))
            return principal.has_scope("admin")
        except TokenError:
            return False

    def _require_admin(request: Request, state_change: bool = False) -> None:
        if not _is_admin(request):
            raise HTTPException(status_code=401, detail="admin login required")
        if state_change and request.headers.get("x-admin-request") != "1":
            raise HTTPException(status_code=403, detail="missing x-admin-request header")

    def _providers_path() -> Path:
        return settings.gateway_path.parent / "providers.yaml"

    def _litellm_env_path() -> Path:
        return settings.litellm_env_path

    def _read(path: Path) -> str:
        return path.read_text(encoding="utf-8")

    def _schedule_restart(units: list[str], delay: float = 1.0) -> None:
        def _run():
            try:
                mode = os.environ.get("AI_GATEWAY_RESTART_MODE", "systemd").strip().lower()
                if mode == "none":
                    return
                if mode == "supervisor":
                    mapping = {
                        "ai-gateway-litellm.service": "litellm",
                        "ai-gateway.service": "gateway",
                    }
                    targets = [mapping[u] for u in units if u in mapping]
                    if not targets:
                        return
                    config = os.environ.get(
                        "AI_GATEWAY_SUPERVISOR_CONFIG",
                        "/app/deploy/docker/supervisord.conf")
                    if "gateway" in targets:
                        q = shlex.quote(config)
                        script = []
                        if "litellm" in targets:
                            script.append(f"supervisorctl -c {q} restart litellm")
                        script.extend([f"supervisorctl -c {q} stop gateway",
                                       "sleep 2",
                                       f"supervisorctl -c {q} start gateway"])
                        subprocess.Popen(
                            ["sh", "-c", "; ".join(script)],
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, start_new_session=True,
                            close_fds=True)
                    else:
                        subprocess.run(
                            ["supervisorctl", "-c", config, "restart", *targets],
                            timeout=60, check=False, start_new_session=True)
                    return
                subprocess.run(["systemctl", "--user", "restart", *units],
                               env=_systemctl_env(), timeout=60, check=False)
            except OSError:
                pass

        threading.Timer(delay, _run).start()

    async def _litellm_models() -> list[str]:
        token = os.environ.get("LITELLM_MASTER_KEY")
        if not token:
            return []
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get("http://127.0.0.1:4001/v1/models",
                                            headers={"Authorization": f"Bearer {token}"})
            data = response.json()
            return [m["id"] for m in data.get("data", []) if isinstance(m, dict) and "id" in m]
        except Exception:
            return []

    # ---- auth -----------------------------------------------------------
    @router.get("/admin", response_class=HTMLResponse)
    async def admin_page():
        page = STATIC / "admin.html"
        if not page.exists():
            return HTMLResponse("<h1>Admin UI missing</h1>", status_code=500)
        return HTMLResponse(page.read_text(encoding="utf-8"))

    @router.post("/admin/api/login")
    async def login(request: Request):
        if not _cfg_ok():
            return JSONResponse({"ok": False, "error": "admin not configured"}, status_code=503)
        body = await request.json()
        if not isinstance(body, dict) or not _verify_password(str(body.get("password", ""))):
            return JSONResponse({"ok": False, "error": "invalid password"}, status_code=401)
        sid = secrets.token_urlsafe(32)
        with lock:
            sessions[sid] = time.time() + settings.admin_session_ttl_seconds
        response = JSONResponse({"ok": True,
                                 "default_password": bool(auth_state["password"] == "admin"
                                                          and not auth_state["hash"])})
        response.set_cookie(ADMIN_COOKIE, sid, httponly=True, samesite="strict",
                            max_age=settings.admin_session_ttl_seconds, path="/admin")
        return response

    @router.post("/admin/api/logout")
    async def logout(request: Request):
        sid = request.cookies.get(ADMIN_COOKIE)
        with lock:
            sessions.pop(sid, None)
        response = JSONResponse({"ok": True})
        response.delete_cookie(ADMIN_COOKIE, path="/admin")
        return response

    @router.post("/admin/api/admin-password")
    async def change_admin_password(request: Request):
        _require_admin(request, state_change=True)
        body = await request.json()
        if not isinstance(body, dict):
            return JSONResponse({"ok": False, "error": "invalid request"}, status_code=400)
        current = str(body.get("current_password", ""))
        new = str(body.get("new_password", ""))
        confirm = str(body.get("confirm_password", ""))
        if not _verify_password(current):
            return JSONResponse({"ok": False, "error": "current password wrong"}, status_code=403)
        if len(new) < 10:
            return JSONResponse({"ok": False, "error": "new password too short (min 10)"},
                                status_code=400)
        if len(new) > 200 or "\n" in new or "\r" in new:
            return JSONResponse({"ok": False, "error": "invalid new password"}, status_code=400)
        if new != confirm:
            return JSONResponse({"ok": False, "error": "passwords do not match"}, status_code=400)
        if new == current:
            return JSONResponse({"ok": False, "error": "new password must differ"}, status_code=400)
        new_hash = _sha(new)
        env_path = settings.gateway_env_path
        password_path = env_path.parent / "admin-password.txt"
        try:
            _set_env_value(env_path, "ADMIN_PASSWORD_HASH", new_hash)
            _atomic_write(password_path, new + "\n")
        except OSError as exc:
            return JSONResponse({"ok": False, "error": f"write failed: {exc}"}, status_code=500)
        auth_state["hash"] = new_hash
        auth_state["password"] = None
        sid = request.cookies.get(ADMIN_COOKIE)
        with lock:
            for key in list(sessions):
                if key != sid:
                    sessions.pop(key, None)
        return {"ok": True, "restart_required": False}

    @router.get("/admin/api/me")
    async def me(request: Request):
        authenticated = _is_admin(request)
        return {"authenticated": authenticated,
                "default_password": bool(authenticated and auth_state["password"] == "admin"
                                         and not auth_state["hash"])}

    # ---- overview -------------------------------------------------------
    def _gateway_agents() -> list[dict]:
        gw = yaml.safe_load(_read(settings.gateway_path)) or {}
        projects = (gw.get("agents") or {}).get("projects") or {}
        return [{"name": k, "server": v.get("server", ""), "directory": v.get("directory", "")}
                for k, v in projects.items() if isinstance(v, dict)]

    @router.get("/admin/api/overview")
    async def overview(request: Request):
        _require_admin(request)
        env = _env_values()
        providers = [_fill(p, env) for p in _provider_settings()["providers"]]
        structured = _parse_providers(_read(_providers_path()) if _providers_path().exists() else "")
        models = structured.get("models", [])
        agents = _gateway_agents()
        gw = yaml.safe_load(_read(settings.gateway_path)) or {}
        if not isinstance(gw, dict):
            gw = {}
        rerank = gw.get("rerank_models") or {}
        origin = f"{request.url.scheme}://{request.url.netloc}"
        backends = [{"name": str(name), "url": str(cfg.get("url", ""))}
                    for name, cfg in (gw.get("model_backends") or {}).items()
                    if isinstance(cfg, dict)]
        agent_cfg = gw.get("agents") or {}
        agent_servers = [{"name": str(name), "url": str(url)}
                         for name, url in ((agent_cfg.get("servers") or {})
                                           if isinstance(agent_cfg, dict) else {}).items()]
        endpoints = [
            {"method": "GET", "path": "/v1/models", "description": "Modelle & Agenten (Token-gefiltert)"},
            {"method": "POST", "path": "/v1/chat/completions", "description": "Chat; Agenten: model=oc:<projekt>"},
            {"method": "POST", "path": "/v1/embeddings", "description": "Embeddings"},
            {"method": "POST", "path": "/v1/rerank", "description": "Rerank"},
            {"method": "GET", "path": "/health", "description": "Health (ohne Auth)"},
            {"method": "GET", "path": "/admin", "description": "Admin-UI"},
        ]
        return {
            "gateway": {"name": "ai-gateway", "base_url": origin + "/v1",
                        "admin_url": origin + "/admin", "health_url": origin + "/health",
                        "backends": backends, "agent_servers": agent_servers,
                        "endpoints": endpoints},
            "providers": [{"name": p.get("name"), "mode": p.get("mode") or "chat",
                           "base": p.get("base", ""),
                           "key_set": bool(env.get(p.get("api_key_env", ""), ""))} for p in providers],
            "chat_models": sum(1 for m in models if m.get("mode") != "embedding"),
            "embedding_models": [m["model_name"] for m in models if m.get("mode") == "embedding"],
            "models": [{"name": m["model_name"], "provider_model": m["provider_model"],
                        "mode": m.get("mode") or "chat"} for m in models],
            "agents": agents,
            "rerank_models": [{"name": k, "base": (v.get("base") if isinstance(v, dict) else v)}
                              for k, v in rerank.items()],
            "tokens": request.app.state.tokens.count(),
            "paths": {
                "gateway": str(settings.gateway_path),
                "providers": str(_providers_path()),
                "litellm_env": str(_litellm_env_path()),
                "clients": str(settings.clients_path),
            },
        }

    # ---- models ---------------------------------------------------------
    def _provider_for_model(m: dict, providers: list[dict]) -> dict | None:
        key_env = str(m.get("api_key_env", ""))
        base_env = str(m.get("api_base_env", ""))
        base_lit = str(m.get("api_base_literal", ""))
        for p in providers:
            if key_env and p.get("api_key_env") == key_env:
                return p
        for p in providers:
            if base_env and p.get("base_env") == base_env:
                return p
        for p in providers:
            pb = str(p.get("base", "")).rstrip("/")
            if pb and base_lit.startswith(pb):
                return p
        prefix = str(m.get("provider_model", "")).split("/", 1)[0]
        for p in providers:
            if p.get("prefix") == prefix or p.get("name") == prefix:
                return p
        return None

    @router.get("/admin/api/models")
    async def models(request: Request):
        _require_admin(request)
        env = _env_values()
        providers = [_fill(p, env) for p in _provider_settings()["providers"]]
        structured = _parse_providers(_read(_providers_path()) if _providers_path().exists() else "")
        models = structured.get("models", [])
        agent_provider = next((p.get("name") for p in providers
                               if "agent" in str(p.get("mode", "chat")).lower()), "opencode-agent")

        def entry(m: dict, typ: str) -> dict:
            p = _provider_for_model(m, providers)
            return {"id": m["model_name"], "provider_model": m["provider_model"], "type": typ,
                    "provider": p.get("name") if p else "",
                    "provider_type": p.get("prefix") if p else ""}

        gw = yaml.safe_load(_read(settings.gateway_path)) or {}
        if not isinstance(gw, dict):
            gw = {}
        rerank = gw.get("rerank_models") or {}
        origin = f"{request.url.scheme}://{request.url.netloc}"
        backends = [{"name": str(name), "url": str(cfg.get("url", ""))}
                    for name, cfg in (gw.get("model_backends") or {}).items()
                    if isinstance(cfg, dict)]
        agent_cfg = gw.get("agents") or {}
        agent_servers = [{"name": str(name), "url": str(url)}
                         for name, url in ((agent_cfg.get("servers") or {})
                                           if isinstance(agent_cfg, dict) else {}).items()]
        endpoints = [
            {"method": "GET", "path": "/v1/models", "description": "Modelle & Agenten (Token-gefiltert)"},
            {"method": "POST", "path": "/v1/chat/completions", "description": "Chat; Agenten: model=oc:<projekt>"},
            {"method": "POST", "path": "/v1/embeddings", "description": "Embeddings"},
            {"method": "POST", "path": "/v1/rerank", "description": "Rerank"},
            {"method": "GET", "path": "/health", "description": "Health (ohne Auth)"},
            {"method": "GET", "path": "/admin", "description": "Admin-UI"},
        ]
        return {
            "gateway": {"name": "ai-gateway", "base_url": origin + "/v1",
                        "admin_url": origin + "/admin", "health_url": origin + "/health",
                        "backends": backends, "agent_servers": agent_servers,
                        "endpoints": endpoints},
            "chat": [entry(m, "chat") for m in models if m.get("mode") != "embedding"],
            "embeddings": [entry(m, "embedding") for m in models if m.get("mode") == "embedding"],
            "agents": [{"id": f"oc:{a['name']}", "project": a["name"], "directory": a["directory"],
                        "provider": agent_provider}
                       for a in _gateway_agents()],
            "rerank": [{"id": k, "provider": (v.get("provider") if isinstance(v, dict) else None),
                        "type": "rerank"} for k, v in rerank.items()],
        }

    @router.post("/admin/api/models/test")
    async def model_test(request: Request):
        _require_admin(request, state_change=True)
        body = await request.json()
        model = str(body.get("model", ""))
        prompt = str(body.get("prompt", "Antworte mit OK."))
        from .registry import Registry as _Registry
        try:
            reg = _Registry.load(settings.gateway_path)
        except Exception:
            reg = request.app.state.registry
        structured = _parse_providers(_read(_providers_path()) if _providers_path().exists() else "")
        found = next((m for m in structured.get("models", []) if m.get("model_name") == model), None)
        if model.startswith("oc:"):
            test_type = "agent"
        elif model in getattr(reg, "rerank_models", {}):
            test_type = "rerank"
        elif found is not None and found.get("mode") == "embedding":
            test_type = "embedding"
        else:
            test_type = "chat"

        if test_type == "agent":
            import asyncio
            import uuid
            from .agent import AgentBlocked, AgentRunner
            text = prompt or "Antworte nur mit OK. Führe keine Tools aus."
            try:
                factory = getattr(request.app.state.agent_runner, "_client_factory", None)
                runner = AgentRunner(settings, reg, client_factory=factory,
                                     store=request.app.state.agent_runner.store,
                                     audit=request.app.state.agent_runner.audit)
                data = await asyncio.wait_for(
                    runner.run(
                        {"model": model, "messages": [{"role": "user", "content": text}]},
                        None,
                        "admin-test-" + uuid.uuid4().hex,
                    ),
                    timeout=180,
                )
                content = data.get("choices", [{}])[0].get("message", {}).get("content")
                return {"ok": True, "type": "agent", "content": content,
                        "note": "Agent-Test: echte Tools wurden ausgeführt."}
            except asyncio.TimeoutError:
                return {"ok": False, "type": "agent", "error": "agent test timeout (180s)"}
            except AgentBlocked as exc:
                return {"ok": False, "type": "agent", "error": f"agent_error: {exc.code}"}
            except Exception as exc:
                return {"ok": False, "type": "agent", "error": type(exc).__name__}

        if test_type == "rerank":
            lines = [ln.strip() for ln in prompt.splitlines() if ln.strip()]
            if len(lines) >= 2:
                query, documents = lines[0], lines[1:]
            else:
                query = lines[0] if lines else "Was ist die Hauptstadt von Frankreich?"
                documents = ["Paris ist die Hauptstadt von Frankreich.",
                             "Berlin ist die Hauptstadt von Deutschland.",
                             "Rom ist die Hauptstadt von Italien."]
            from .rerank import RerankForwarder
            transport = getattr(request.app.state.rerank_forwarder, "_transport", None)
            reranker = RerankForwarder(settings, reg, transport=transport)
            try:
                results = await reranker.rank(model, query, documents, top_n=len(documents))
                return {"ok": True, "type": "rerank", "model": model,
                        "query": query, "results": results}
            except Exception as exc:
                return {"ok": False, "type": "rerank", "error": type(exc).__name__}

        from .model_proxy import ModelForwarder, UpstreamError
        from .tokens import Principal
        principal = Principal(name="admin-ui", scopes=frozenset({"model"}), models=("*",), projects=())
        transport = getattr(request.app.state.model_forwarder, "_transport", None)
        forwarder = ModelForwarder(settings, reg, transport=transport)
        if test_type == "embedding":
            input_text = prompt or "hallo welt"
            try:
                kind, data = await forwarder.forward_embeddings(
                    {"model": model, "input": input_text}, principal, {})
                embedding = data.get("data", [{}])[0].get("embedding") if isinstance(data, dict) else None
                return {"ok": True, "type": "embedding", "model": model,
                        "dim": len(embedding) if isinstance(embedding, list) else None,
                        "sample": embedding[:3] if isinstance(embedding, list) else None}
            except UpstreamError as exc:
                return {"ok": False, "type": "embedding", "error": exc.code,
                        "status": exc.status_code, "detail": exc.detail}
            except Exception as exc:
                return {"ok": False, "type": "embedding", "error": type(exc).__name__}
        input_text = prompt or "Antworte exakt mit: PONG"
        try:
            kind, data = await forwarder.forward_chat(
                {"model": model, "messages": [{"role": "user", "content": input_text}]}, principal, {})
            content = data.get("choices", [{}])[0].get("message", {}).get("content") if isinstance(data, dict) else None
            return {"ok": True, "type": "chat", "content": content}
        except UpstreamError as exc:
            return {"ok": False, "type": "chat", "error": exc.code,
                    "status": exc.status_code, "detail": exc.detail}
        except Exception as exc:
            return {"ok": False, "type": "chat", "error": type(exc).__name__}

    def _per_million(value: Any) -> float | None:
        try:
            return round(float(value) * 1_000_000, 4)
        except (TypeError, ValueError):
            return None

    @router.post("/admin/api/models/info")
    async def model_info(request: Request):
        _require_admin(request)
        body = await request.json()
        model = str(body.get("model", "")) if isinstance(body, dict) else ""
        if not model:
            return JSONResponse({"ok": False, "error": "model required"}, status_code=400)
        try:
            reg = Registry.load(settings.gateway_path)
        except Exception:
            reg = request.app.state.registry
        structured = _parse_providers(_read(_providers_path()) if _providers_path().exists() else "")
        found = next((m for m in structured.get("models", []) if m.get("model_name") == model), None)
        if model.startswith("oc:"):
            test_type = "agent"
        elif model in getattr(reg, "rerank_models", {}):
            test_type = "rerank"
        elif found is not None and found.get("mode") == "embedding":
            test_type = "embedding"
        elif model in reg.embedding_models or model.split("/")[-1] in reg.embedding_models:
            test_type = "embedding"
        else:
            test_type = "chat"

        if test_type == "agent":
            try:
                project, server_url, directory, agent = reg.resolve_agent(model)
            except RegistryError as exc:
                return JSONResponse({"ok": False, "error": exc.code}, status_code=exc.status_code)
            return {"ok": True, "model": model, "type": "agent",
                    "info": {"mode": "agent", "project": project, "server": server_url,
                             "directory": directory, "agent": agent,
                             "capabilities": {"tools": True, "edit": True, "bash": True}}}

        if test_type == "rerank":
            try:
                base = reg.resolve_rerank(model)
            except RegistryError as exc:
                return JSONResponse({"ok": False, "error": exc.code}, status_code=exc.status_code)
            cfg = reg.rerank_models.get(model, {})
            info: dict[str, Any] = {"mode": "rerank", "provider": cfg.get("provider"),
                                    "base": base, "capabilities": {"rerank": True}}
            transport = getattr(request.app.state.rerank_forwarder, "_transport", None)
            try:
                async with httpx.AsyncClient(timeout=10.0, transport=transport) as client:
                    rr = await client.get(base.rstrip("/") + "/info")
                if rr.status_code == 200:
                    data = rr.json()
                    if isinstance(data, dict):
                        info.update({"model_id": data.get("model_id"),
                                     "max_input_length": data.get("max_input_length"),
                                     "max_batch_tokens": data.get("max_batch_tokens"),
                                     "max_client_batch_size": data.get("max_client_batch_size"),
                                     "dtype": data.get("model_dtype"),
                                     "version": data.get("version")})
            except Exception:
                pass
            return {"ok": True, "model": model, "type": "rerank", "info": info}

        try:
            backend, actual = reg.resolve_model(model)
        except RegistryError as exc:
            return JSONResponse({"ok": False, "error": exc.code}, status_code=exc.status_code)
        info: dict[str, Any] = {"mode": test_type, "provider": None, "upstream_model": None,
                                "capabilities": {}, "supported_openai_params": [], "pricing": {}}
        token = os.environ.get(backend.token_env) if backend.token_env else None
        params: list[str] = []
        if not token:
            info["error"] = "backend token missing"
        else:
            url = backend.url.rstrip("/")
            if url.endswith("/v1"):
                url = url[:-3]
            url += "/model/info"
            transport = getattr(request.app.state.model_forwarder, "_transport", None)
            try:
                async with httpx.AsyncClient(timeout=15.0, transport=transport) as client:
                    rr = await client.get(url, headers={"Authorization": f"Bearer {token}"})
                if rr.status_code != 200:
                    info["error"] = f"LiteLLM /model/info: HTTP {rr.status_code}"
                else:
                    data = rr.json()
                    items = data.get("data") if isinstance(data, dict) else None
                    if not isinstance(items, list):
                        info["error"] = "invalid LiteLLM /model/info response"
                    else:
                        wanted = {actual, model, actual.split("/")[-1], model.split("/")[-1]}
                        entry = next((it for it in items if isinstance(it, dict)
                                      and it.get("model_name") in wanted), None)
                        if entry is None:
                            info["error"] = "model not in LiteLLM /model/info"
                        else:
                            mi = entry.get("model_info") or {}
                            lp = entry.get("litellm_params") or {}
                            api_base = str(lp.get("api_base") or "")
                            params = [x for x in (mi.get("supported_openai_params") or [])
                                      if isinstance(x, str)]
                            info.update({
                                "mode": mi.get("mode") or test_type,
                                "provider": mi.get("litellm_provider"),
                                "upstream_model": lp.get("model"),
                                "max_tokens": mi.get("max_tokens"),
                                "max_input_tokens": mi.get("max_input_tokens"),
                                "max_output_tokens": mi.get("max_output_tokens"),
                                "supported_openai_params": params[:80],
                            })
                            caps = {
                                "vision": mi.get("supports_vision"),
                                "tools": mi.get("supports_function_calling"),
                                "tool_choice": mi.get("supports_tool_choice"),
                                "streaming": mi.get("supports_streaming"),
                                "system_messages": mi.get("supports_system_messages"),
                                "reasoning": mi.get("supports_reasoning"),
                                "prompt_caching": mi.get("supports_prompt_caching"),
                                "response_format": mi.get("supports_response_schema"),
                                "audio": mi.get("supports_audio_input"),
                                "pdf": mi.get("supports_pdf_input"),
                                "web_search": mi.get("supports_web_search"),
                            }
                            if caps["tools"] is None:
                                caps["tools"] = "tools" in params
                            if caps["tool_choice"] is None:
                                caps["tool_choice"] = "tool_choice" in params
                            if caps["streaming"] is None:
                                caps["streaming"] = "stream" in params
                            if caps["response_format"] is None:
                                caps["response_format"] = "response_format" in params
                            if caps["reasoning"] is None:
                                caps["reasoning"] = ("reasoning_effort" in params or "thinking" in params)
                            if caps["web_search"] is None:
                                caps["web_search"] = "web_search_options" in params
                            info["capabilities"] = caps
                            inp = mi.get("input_cost_per_token")
                            out = mi.get("output_cost_per_token")
                            info["pricing"] = {
                                "input_per_million": _per_million(inp),
                                "output_per_million": _per_million(out),
                                "free": ((inp == 0 and out == 0)
                                         or ":free" in model
                                         or ":free" in str(info.get("upstream_model") or "")),
                            }
                            ollama_prov = next((p for p in _provider_settings().get("providers", [])
                                                if str(p.get("name")) == "ollama"), None)
                            ollama_base = ""
                            if ollama_prov:
                                ollama_base = str(_effective(ollama_prov, _env_values()).get("resolved_base")
                                                  or ollama_prov.get("base") or "")
                            def _strip_v1(value: str) -> str:
                                value = value.rstrip("/")
                                return value[:-3] if value.endswith("/v1") else value
                            root = _strip_v1(api_base or ollama_base)
                            is_ollama = (mi.get("litellm_provider") == "ollama"
                                         or ":11434" in api_base
                                         or (ollama_base and api_base
                                             and _strip_v1(api_base).startswith(_strip_v1(ollama_base))))
                            if is_ollama and root:
                                ollama_model = str(info.get("upstream_model") or "")
                                for prefix in ("ollama/", "openai/"):
                                    if ollama_model.startswith(prefix):
                                        ollama_model = ollama_model[len(prefix):]
                                        break
                                if not ollama_model:
                                    ollama_model = actual
                                try:
                                    async with httpx.AsyncClient(timeout=10.0, transport=transport) as client:
                                        rr = await client.post(root + "/api/show",
                                                               json={"model": ollama_model})
                                    if rr.status_code != 200:
                                        info["note"] = f"Ollama /api/show: HTTP {rr.status_code}"
                                    else:
                                        data = rr.json()
                                        mids = data.get("model_info") or {}
                                        ctxs = [v for k, v in mids.items()
                                                if isinstance(v, int) and k.lower().endswith("context_length")]
                                        embs = [v for k, v in mids.items()
                                                if isinstance(v, int) and k.lower().endswith("embedding_length")]
                                        ctx = max(ctxs) if ctxs else None
                                        emb = max(embs) if embs else None
                                        details = data.get("details") or {}
                                        caps_list = [x for x in (data.get("capabilities") or [])
                                                     if isinstance(x, str)]
                                        info["provider"] = "ollama"
                                        info["litellm_provider"] = mi.get("litellm_provider")
                                        info["ollama_model"] = ollama_model
                                        info["api_base"] = root
                                        if details:
                                            info["ollama_details"] = {
                                                k: details.get(k) for k in
                                                ("family", "parameter_size", "quantization_level", "format")}
                                        if ctx:
                                            info["context_length"] = ctx
                                            info["max_input_tokens"] = ctx
                                            info["max_tokens"] = ctx
                                            if test_type == "chat":
                                                info["max_output_tokens"] = ctx
                                            info["context_note"] = "Ollama-Kontextfenster; kein separates Output-Limit"
                                        if emb:
                                            info["embedding_dimensions"] = emb
                                        caps = {"embedding": "embedding" in caps_list}
                                        if test_type == "chat":
                                            caps.update({
                                                "completion": "completion" in caps_list,
                                                "tools": "tools" in caps_list,
                                                "vision": "vision" in caps_list,
                                                "reasoning": ("thinking" in caps_list
                                                              or "reasoning" in caps_list),
                                                "streaming": True,
                                            })
                                        info["capabilities"] = {k: v for k, v in caps.items() if v}
                                        info["pricing"] = {"input_per_million": 0.0,
                                                           "output_per_million": 0.0, "free": True}
                                except Exception:
                                    info["note"] = "Ollama metadata unavailable"
            except Exception as exc:
                info["error"] = f"LiteLLM /model/info: {type(exc).__name__}"

        upstream = str(info.get("upstream_model") or "")
        if str(info.get("provider") or "").lower() == "openrouter" or upstream.startswith("openrouter/"):
            prov = next((p for p in _provider_settings().get("providers", [])
                         if str(p.get("name")) == "openrouter"), None)
            if prov:
                env = _env_values()
                eff = _effective(prov, env)
                base = eff.get("resolved_base") or prov.get("base") or ""
                key = env.get(str(prov.get("api_key_env") or ""), "")
                model_id = upstream[len("openrouter/"):] if upstream.startswith("openrouter/") else upstream
                if base and key and model_id:
                    try:
                        async with httpx.AsyncClient(timeout=20.0, transport=transport) as client:
                            rr = await client.get(base.rstrip("/") + "/models",
                                                  headers={"Authorization": f"Bearer {key}"})
                        if rr.status_code != 200:
                            info["note"] = f"OpenRouter /models: HTTP {rr.status_code}"
                        else:
                            items = rr.json().get("data", []) if isinstance(rr.json(), dict) else []
                            entry = next((it for it in items if isinstance(it, dict)
                                          and it.get("id") == model_id), None)
                            if entry is None:
                                info["note"] = "OpenRouter model metadata not found"
                            else:
                                arch = entry.get("architecture") or {}
                                inputs = [x for x in (arch.get("input_modalities") or []) if isinstance(x, str)]
                                outputs = [x for x in (arch.get("output_modalities") or []) if isinstance(x, str)]
                                params = [x for x in (entry.get("supported_parameters") or [])
                                          if isinstance(x, str)]
                                price = entry.get("pricing") or {}
                                info.update({"context_length": entry.get("context_length"),
                                             "modalities": {"input": inputs, "output": outputs},
                                             "top_provider": entry.get("top_provider"),
                                             "knowledge_cutoff": entry.get("knowledge_cutoff"),
                                             "is_open_weight": entry.get("is_open_weight")})
                                if params:
                                    info["supported_openai_params"] = params[:80]
                                caps = dict(info.get("capabilities") or {})
                                if inputs:
                                    caps["vision"] = any(x in inputs for x in ("image", "video"))
                                    caps["audio"] = "audio" in inputs
                                    caps["pdf"] = "file" in inputs
                                if params:
                                    caps["tools"] = "tools" in params
                                    caps["tool_choice"] = "tool_choice" in params
                                    caps["streaming"] = "stream" in params
                                    caps["response_format"] = "response_format" in params
                                    caps["reasoning"] = (bool(entry.get("reasoning"))
                                                         or "reasoning" in params
                                                         or "reasoning_effort" in params)
                                    caps["web_search"] = ("web_search_options" in params
                                                          or "web_search" in params)
                                info["capabilities"] = caps
                                free = str(price.get("prompt")) in ("0", "0.0", "0.00") and \
                                    str(price.get("completion")) in ("0", "0.0", "0.00")
                                info["pricing"] = {
                                    "input_per_million": _per_million(price.get("prompt")),
                                    "output_per_million": _per_million(price.get("completion")),
                                    "free": free or ":free" in model_id,
                                }
                    except Exception:
                        info["note"] = "OpenRouter metadata unavailable"
                else:
                    info["note"] = "OpenRouter key/base not configured"
        return {"ok": True, "model": model, "type": test_type, "info": info}

    # ---- file editors ---------------------------------------------------
    def _get_file(request: Request, path: Path, validate) -> JSONResponse:
        _require_admin(request)
        text = _read(path) if path.exists() else ""
        return JSONResponse({"path": str(path), "content": text})

    async def _put_file(request: Request, path: Path, validate) -> JSONResponse:
        _require_admin(request, state_change=True)
        body = await request.json()
        text = str(body.get("content", ""))
        error = validate(text)
        if error:
            return JSONResponse({"ok": False, "error": error}, status_code=400)
        _atomic_write(path, text)
        return JSONResponse({"ok": True})

    @router.get("/admin/api/providers")
    async def get_providers(request: Request):
        return _get_file(request, _providers_path(), None)

    def _validate_yaml(text: str) -> str | None:
        try:
            data = yaml.safe_load(text)
            return None if isinstance(data, dict) else "YAML root must be a mapping"
        except yaml.YAMLError as exc:
            return f"YAML error: {exc}"

    @router.put("/admin/api/providers")
    async def put_providers(request: Request):
        return await _put_file(request, _providers_path(), _validate_yaml)

    def _parse_providers(text: str) -> dict:
        data = yaml.safe_load(text) if text.strip() else {}
        data = data if isinstance(data, dict) else {}
        models = []
        for entry in data.get("model_list") or []:
            if not isinstance(entry, dict):
                continue
            lp = entry.get("litellm_params") or {}
            def split_env(value):
                if isinstance(value, str) and value.startswith("os.environ/"):
                    return value[len("os.environ/"):], ""
                if isinstance(value, str) and value:
                    return "", value
                return "", ""
            key_env, key_lit = split_env(lp.get("api_key"))
            base_env, base_lit = split_env(lp.get("api_base"))
            models.append({
                "model_name": entry.get("model_name", ""),
                "provider_model": lp.get("model", ""),
                "api_key_env": key_env, "api_key_literal": key_lit,
                "api_base_env": base_env, "api_base_literal": base_lit,
                "mode": (entry.get("model_info") or {}).get("mode") or "",
                "extra": {k: v for k, v in lp.items() if k not in ("model", "api_key", "api_base")},
            })
        return {"models": models,
                "general_settings": data.get("general_settings") or {},
                "litellm_settings": data.get("litellm_settings") or {}}

    def _build_providers(models, general_settings, litellm_settings) -> str:
        model_list = []
        for m in models:
            lp = {"model": str(m.get("provider_model", ""))}
            if m.get("api_key_env"):
                lp["api_key"] = "os.environ/" + str(m["api_key_env"])
            elif m.get("api_key_literal"):
                lp["api_key"] = m["api_key_literal"]
            if m.get("api_base_env"):
                lp["api_base"] = "os.environ/" + str(m["api_base_env"])
            elif m.get("api_base_literal"):
                lp["api_base"] = m["api_base_literal"]
            lp.update(m.get("extra") or {})
            entry = {"model_name": str(m.get("model_name", "")), "litellm_params": lp}
            if m.get("mode"):
                entry["model_info"] = {"mode": m["mode"]}
            model_list.append(entry)
        data = {"model_list": model_list}
        if general_settings:
            data["general_settings"] = general_settings
        if litellm_settings:
            data["litellm_settings"] = litellm_settings
        header = "# ai-gateway providers.yaml (via Admin-UI bearbeitet)\n"
        return header + yaml.safe_dump(data, sort_keys=False, allow_unicode=True)

    @router.get("/admin/api/providers/structured")
    async def get_providers_structured(request: Request):
        _require_admin(request)
        text = _read(_providers_path()) if _providers_path().exists() else ""
        return _parse_providers(text)

    @router.put("/admin/api/providers/structured")
    async def put_providers_structured(request: Request):
        _require_admin(request, state_change=True)
        body = await request.json()
        models = body.get("models") or []
        if not isinstance(models, list):
            return JSONResponse({"ok": False, "error": "models must be a list"}, status_code=400)
        current = _parse_providers(_read(_providers_path()) if _providers_path().exists() else "")
        names = set()
        for m in models:
            if not isinstance(m, dict) or not str(m.get("model_name", "")).strip():
                return JSONResponse({"ok": False, "error": "each model needs model_name"}, status_code=400)
            if not str(m.get("provider_model", "")).strip():
                return JSONResponse({"ok": False, "error": f"model {m['model_name']} needs provider_model"}, status_code=400)
            if m["model_name"] in names:
                return JSONResponse({"ok": False, "error": f"duplicate model_name {m['model_name']}"}, status_code=400)
            names.add(m["model_name"])
        text = _build_providers(models,
                                body.get("general_settings", current["general_settings"]),
                                body.get("litellm_settings", current["litellm_settings"]))
        error = _validate_yaml(text)
        if error:
            return JSONResponse({"ok": False, "error": error}, status_code=400)
        _atomic_write(_providers_path(), text)
        names = [str(m.get("model_name", "")) for m in models if isinstance(m, dict)]
        emb = [str(m.get("model_name", "")) for m in models
               if isinstance(m, dict) and m.get("mode") == "embedding"]
        try:
            gw = yaml.safe_load(_read(settings.gateway_path)) or {}
        except (yaml.YAMLError, OSError):
            gw = {}
        if isinstance(gw, dict):
            for backend in (gw.get("model_backends") or {}).values():
                if (isinstance(backend, dict)
                        and (backend.get("token_env") == "LITELLM_MASTER_KEY"
                             or str(backend.get("url", "")).endswith(":4001/v1"))):
                    backend["models"] = names
            existing = set(gw.get("embedding_models") or [])
            existing -= set(names)
            existing |= set(emb)
            gw["embedding_models"] = sorted(existing)
            _atomic_write(settings.gateway_path, yaml.safe_dump(gw, sort_keys=False, allow_unicode=True))
        return {"ok": True, "restart_required": ["litellm", "app"]}

    @router.get("/admin/api/env-keys")
    async def env_keys(request: Request):
        _require_admin(request)
        names = []
        path = _litellm_env_path()
        if path.exists():
            for line in _read(path).splitlines():
                if "=" in line and not line.lstrip().startswith("#"):
                    names.append(line.split("=", 1)[0].strip())
        return {"keys": sorted(set(names))}

    def _env_values() -> dict[str, str]:
        values = {}
        path = _litellm_env_path()
        if path.exists():
            for line in _read(path).splitlines():
                if "=" in line and not line.lstrip().startswith("#"):
                    key, value = line.split("=", 1)
                    values[key.strip()] = value.strip().strip("'").strip('"')
        return values

    EMBED_RE = re.compile(r"(embed|bge|nomic|mxbai|gte|e5[-_]|llm-embed|instructor)", re.I)
    RERANK_RE = re.compile(r"rerank", re.I)

    DEFAULT_BASES = {
        "opencode_go": "https://opencode.ai/inference/go/openai",
        "openai": "https://api.openai.com/v1",
        "anthropic": "https://api.anthropic.com",
        "gemini": "https://generativelanguage.googleapis.com",
        "openrouter": "https://openrouter.ai/api/v1",
    }

    def _project_allowed(directory: str) -> bool:
        if not isinstance(directory, str) or not directory:
            return False
        try:
            resolved = str(Path(directory).resolve())
        except Exception:
            return False
        if resolved == "/" or resolved == "/tmp" or resolved.startswith(
                ("/tmp/", "/proc/", "/sys/", "/dev/")):
            return False
        roots = os.environ.get("AGENT_PROJECT_ROOTS", "").strip()
        if not roots:
            return True
        for root in roots.split(","):
            root = root.strip()
            if not root:
                continue
            try:
                root_path = str(Path(root).resolve()).rstrip("/") or "/"
            except Exception:
                continue
            if resolved == root_path or resolved.startswith(root_path.rstrip("/") + "/"):
                return True
        return False

    def _convention(name: str) -> tuple[str, str]:
        token = re.sub(r"[^A-Za-z0-9]+", "_", str(name)).strip("_").upper()
        return f"{token}_API_KEY", f"{token}_BASE_URL"

    def _suggestion(provider: dict, env: dict[str, str]) -> str:
        name = str(provider.get("name", "")).lower()
        prefix = str(provider.get("prefix", ""))
        if "ollama" in name:
            return env.get("OLLAMA_OPENAI_BASE_URL", "") or "http://localhost:11434/v1"
        if "tei" in name:
            return ""
        return DEFAULT_BASES.get(prefix, "")

    def _fill(provider: dict, env: dict[str, str]) -> dict:
        item = dict(provider)
        conv_key, conv_base = _convention(str(item.get("name", "")))
        if not item.get("api_key_env"):
            item["api_key_env"] = conv_key
        if not item.get("base_env"):
            item["base_env"] = conv_base
        if not item.get("base"):
            item["base"] = env.get(item.get("base_env", ""), "") or _suggestion(item, env) or ""
        if "apply_base" not in item:
            item["apply_base"] = str(item.get("name", "")).lower() not in {
                "opencode-go", "openai", "anthropic", "gemini", "openrouter"}
        if not item.get("mode"):
            item["mode"] = "chat"
        return item

    def _effective(provider: dict, env: dict[str, str]) -> dict:
        item = _fill(provider, env)
        key_env = item.get("api_key_env", "")
        base_env = item.get("base_env", "")
        base = env.get(base_env, "") or item.get("base") or _suggestion(item, env)
        return {"key_env_effective": key_env, "base_env_effective": base_env,
                "key_set": bool(env.get(key_env, "")), "base_env_set": bool(env.get(base_env, "")),
                "apply_base": bool(item.get("apply_base")), "resolved_base": base,
                "suggestion": _suggestion(item, env)}

    def _update_env_file(updates: dict[str, str]) -> None:
        path = _litellm_env_path()
        lines = _read(path).splitlines() if path.exists() else []
        seen = set()
        out = []
        for line in lines:
            if "=" in line and not line.lstrip().startswith("#"):
                key = line.split("=", 1)[0].strip()
                if key in updates:
                    out.append(f"{key}='{updates[key]}'")
                    seen.add(key)
                    continue
            out.append(line)
        for key, value in updates.items():
            if key not in seen:
                out.append(f"{key}='{value}'")
        _atomic_write(path, "\n".join(out) + "\n")

    def _provider_settings() -> dict:
        path = settings.provider_settings_path
        try:
            data = yaml.safe_load(_read(path)) if path.exists() else {}
            data = data if isinstance(data, dict) else {}
        except (yaml.YAMLError, OSError):
            data = {}
        return {"providers": data.get("providers") or []}

    @router.get("/admin/api/provider-settings")
    async def get_provider_settings(request: Request):
        _require_admin(request)
        env = _env_values()
        providers = []
        for p in _provider_settings()["providers"]:
            if isinstance(p, dict):
                item = _fill(p, env)
                item.update(_effective(item, env))
                item["api_key_env_override"] = item.get("api_key_env") or ""
                item["base_env_override"] = item.get("base_env") or ""
                item["key_value"] = env.get(item.get("api_key_env", ""), "")
                item["mode"] = item.get("mode") or "chat"
                providers.append(item)
        return {"providers": providers, "env_keys": sorted(env), "presets": PROVIDER_PRESETS}

    @router.put("/admin/api/provider-settings")
    async def put_provider_settings(request: Request):
        _require_admin(request, state_change=True)
        body = await request.json()
        providers = body.get("providers") or []
        if not isinstance(providers, list):
            return JSONResponse({"ok": False, "error": "providers must be a list"}, status_code=400)
        allowed = {"openai", "anthropic", "gemini", "tei", "none"}
        for p in providers:
            if not isinstance(p, dict) or not str(p.get("name", "")).strip() or not str(p.get("prefix", "")).strip():
                return JSONResponse({"ok": False, "error": "each provider needs name and prefix"}, status_code=400)
            if str(p.get("discovery", "openai")) not in allowed:
                return JSONResponse({"ok": False, "error": f"invalid discovery {p.get('discovery')}"}, status_code=400)
        env = _env_values()
        providers = [_fill(p, env) for p in providers]
        updates = {}
        cleaned = []
        for p in providers:
            token = p.get("token")
            if token is None:
                token = p.get("key_value")
            token = str(token or "").strip()
            key_env = str(p.get("api_key_env", "")).strip()
            if token and key_env and token != env.get(key_env, ""):
                updates[key_env] = token
            base_env = str(p.get("base_env", "")).strip()
            base = str(p.get("base", "")).strip()
            if base_env and base:
                updates[base_env] = base
            cleaned.append({k: p.get(k) for k in ("name", "prefix", "discovery", "api_key_env",
                                                   "base_env", "base", "apply_base", "mode")})
        if updates:
            _update_env_file(updates)
        providers = cleaned
        header = "# Provider-Einstellungen (Admin-UI).\n# api_key_env/base_env/base sind die gueltigen Overrides.\n"
        text = header + yaml.safe_dump({"providers": providers}, sort_keys=False, allow_unicode=True)
        error = _validate_yaml(text)
        if error:
            return JSONResponse({"ok": False, "error": error}, status_code=400)
        _atomic_write(settings.provider_settings_path, text, mode=0o644)
        return {"ok": True}

    async def _discover(provider: dict) -> tuple[list[str], str | None]:
        env = _env_values()
        eff = _effective(provider, env)
        key = env.get(eff["key_env_effective"], "")
        base = eff["resolved_base"]
        dtype = provider.get("discovery", "openai")
        if dtype == "none":
            return [], None
        if not base:
            return [], "no base url (set base or base_env)"
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                if dtype == "tei":
                    b = base.rstrip("/")
                    if b.endswith("/v1"):
                        b = b[:-3]
                    response = await client.get(b + "/info")
                elif dtype == "gemini":
                    response = await client.get(base.rstrip("/") + "/v1beta/models", params={"key": key})
                elif dtype == "anthropic":
                    response = await client.get(base.rstrip("/") + "/v1/models",
                                                headers={"x-api-key": key, "anthropic-version": "2023-06-01"})
                else:
                    b = base.rstrip("/")
                    url = b + ("/models" if b.endswith("/v1") else "/v1/models")
                    headers = {"Authorization": f"Bearer {key}"} if key else {}
                    response = await client.get(url, headers=headers)
        except Exception as exc:
            return [], f"discovery failed: {type(exc).__name__}"
        if response.status_code != 200:
            hint = " (TEI nutzt discovery 'tei')" if dtype == "openai" and response.status_code == 404 else ""
            return [], f"provider HTTP {response.status_code}{hint}"
        try:
            data = response.json()
        except ValueError:
            ctype = response.headers.get("content-type", "?")
            return [], f"non-JSON response (HTTP {response.status_code}, {ctype}); passende discovery waehlen"
        if dtype == "tei":
            ids = [data.get("model_id") or data.get("model_name")] if isinstance(data, dict) else []
        elif dtype == "gemini":
            ids = [str(m.get("name", "")).split("/")[-1]
                   for m in data.get("models", []) if isinstance(m, dict) and m.get("name")]
        elif dtype == "anthropic":
            ids = [m.get("id") for m in data.get("data", []) if isinstance(m, dict) and m.get("id")]
        else:
            ids = [m.get("id") for m in data.get("data", []) if isinstance(m, dict) and m.get("id")]
        return sorted({str(i) for i in ids if i}), None

    @router.post("/admin/api/provider-models")
    async def provider_models(request: Request):
        _require_admin(request, state_change=True)
        body = await request.json()
        name = str(body.get("name", ""))
        provider = next((p for p in _provider_settings()["providers"] if p.get("name") == name), None)
        if not provider:
            return JSONResponse({"ok": False, "error": "unknown provider"}, status_code=404)
        if "agent" in str(provider.get("mode", "chat")).lower():
            registry = request.app.state.registry
            base = _effective(provider, _env_values()).get("resolved_base", "").rstrip("/")
            server_name = None
            for sname, surl in registry.agent_servers.items():
                if surl.rstrip("/") == base:
                    server_name = sname
                    break
            if not server_name:
                server_name = str(provider.get("name", "opencode-agent"))
            projects = [{"name": p.name, "server": p.server, "directory": p.directory}
                        for p in registry.agent_projects.values()]
            seen = {p["directory"] for p in projects}
            names = {p["name"] for p in projects}
            agents = []
            if base:
                try:
                    async with httpx.AsyncClient(timeout=10.0) as client:
                        response = await client.get(base + "/project")
                        if response.status_code == 200:
                            data = response.json()
                            for item in (data if isinstance(data, list) else []):
                                if not isinstance(item, dict):
                                    continue
                                worktree = item.get("worktree") or item.get("directory")
                                if not _project_allowed(worktree):
                                    continue
                                if worktree in seen:
                                    continue
                                pname = os.path.basename(worktree.rstrip("/")) or worktree
                                candidate = pname
                                n = 2
                                while candidate in names:
                                    candidate = f"{pname}-{n}"
                                    n += 1
                                projects.append({"name": candidate, "server": server_name, "directory": worktree})
                                seen.add(worktree)
                                names.add(candidate)
                        response = await client.get(base + "/session")
                        if response.status_code == 200:
                            sessions = response.json()
                            for sess in (sessions if isinstance(sessions, list) else []):
                                if not isinstance(sess, dict):
                                    continue
                                directory = sess.get("directory")
                                if not _project_allowed(directory) or directory in seen:
                                    continue
                                pname = os.path.basename(directory.rstrip("/")) or directory
                                candidate = pname
                                n = 2
                                while candidate in names:
                                    candidate = f"{pname}-{n}"
                                    n += 1
                                projects.append({"name": candidate, "server": server_name, "directory": directory})
                                seen.add(directory)
                                names.add(candidate)
                        response = await client.get(base + "/agent")
                        if response.status_code == 200:
                            data = response.json()
                            items = data if isinstance(data, list) else data.get("agents", [])
                            agents = [a.get("name") or a.get("id") for a in items if isinstance(a, dict)]
                except Exception:
                    pass
            return {"ok": True, "provider": name, "models": [], "projects": projects,
                    "agents": agents, "server": server_name}
        ids, error = await _discover(provider)
        if error:
            return {"ok": False, "error": error}
        return {"ok": True, "provider": name, "models": ids}

    @router.post("/admin/api/provider-apply")
    async def provider_apply(request: Request):
        _require_admin(request, state_change=True)
        body = await request.json()
        name = str(body.get("name", ""))
        ids = body.get("models") or []
        provider = next((p for p in _provider_settings()["providers"] if p.get("name") == name), None)
        if not provider:
            return JSONResponse({"ok": False, "error": "unknown provider"}, status_code=404)
        if "rerank" in str(provider.get("mode", "chat")).lower():
            selected = body.get("models") or []
            if not selected:
                return JSONResponse({"ok": False, "error": "no models selected"}, status_code=400)
            base = _effective(provider, _env_values()).get("resolved_base", "").rstrip("/")
            if not base:
                return JSONResponse({"ok": False, "error": "no base url for reranker"}, status_code=400)
            gw = yaml.safe_load(_read(settings.gateway_path)) or {}
            if not isinstance(gw, dict):
                gw = {}
            rerank = dict(gw.get("rerank_models") or {})
            added = []
            for raw in selected:
                name = str(raw)
                if name in rerank:
                    continue
                rerank[name] = {"base": base, "provider": provider.get("name", "")}
                added.append(name)
            if added:
                gw["rerank_models"] = rerank
                text = yaml.safe_dump(gw, sort_keys=False, allow_unicode=True)
                tmp = settings.gateway_path.with_name("gateway.validate.yaml")
                tmp.write_text(text, encoding="utf-8")
                try:
                    Registry.load(tmp)
                except Exception as exc:
                    tmp.unlink(missing_ok=True)
                    return JSONResponse({"ok": False, "error": f"invalid rerank: {exc}"}, status_code=400)
                finally:
                    tmp.unlink(missing_ok=True)
                _atomic_write(settings.gateway_path, text)
            return {"ok": True, "mode": "rerank", "added": added,
                    "skipped": len(selected) - len(added), "restart_required": ["app"]}
        if "agent" in str(provider.get("mode", "chat")).lower():
            selected = body.get("projects") or []
            if not selected:
                return JSONResponse({"ok": False, "error": "no projects selected"}, status_code=400)
            registry = request.app.state.registry
            base = _effective(provider, _env_values()).get("resolved_base", "").rstrip("/")
            server_name = None
            for sname, surl in registry.agent_servers.items():
                if surl.rstrip("/") == base:
                    server_name = sname
                    break
            if not server_name:
                server_name = str(provider.get("name", "opencode-agent"))
            servers = dict(registry.agent_servers)
            servers.setdefault(server_name, base)
            known = {p.name: p for p in registry.agent_projects.values()}
            projects = {}
            missing = []
            for item in selected:
                if isinstance(item, dict):
                    pname = str(item.get("name", "")).strip()
                    directory = str(item.get("directory", "")).strip()
                    server = str(item.get("server", "")).strip() or server_name
                else:
                    pname = str(item).strip()
                    spec = known.get(pname)
                    if spec is None:
                        missing.append(pname)
                        continue
                    directory = spec.directory
                    server = spec.server
                if not pname or not directory:
                    missing.append(pname)
                    continue
                if server not in servers:
                    servers[server] = base
                projects[pname] = {"server": server, "directory": directory}
            gw = yaml.safe_load(_read(settings.gateway_path)) or {}
            if not isinstance(gw, dict):
                gw = {}
            gw["agents"] = {"servers": servers, "projects": projects}
            text = yaml.safe_dump(gw, sort_keys=False, allow_unicode=True)
            tmp = settings.gateway_path.with_name("gateway.validate.yaml")
            tmp.write_text(text, encoding="utf-8")
            try:
                Registry.load(tmp)
            except Exception as exc:
                tmp.unlink(missing_ok=True)
                return JSONResponse({"ok": False, "error": f"invalid agents: {exc}"}, status_code=400)
            finally:
                tmp.unlink(missing_ok=True)
            _atomic_write(settings.gateway_path, text)
            return {"ok": True, "mode": "agent", "verified": sorted(projects), "missing": missing,
                    "added": [], "skipped": 0, "restart_required": ["app"]}
        if not isinstance(ids, list) or not ids:
            return JSONResponse({"ok": False, "error": "no models selected"}, status_code=400)
        current = _parse_providers(_read(_providers_path()) if _providers_path().exists() else "")
        existing = {m["model_name"] for m in current["models"]}
        added = []
        prefix = str(provider.get("prefix", ""))
        dtype = provider.get("discovery", "openai")
        env = _env_values()
        eff = _effective(provider, env)
        embedding_added = []
        skipped_rerank = []
        for raw in ids:
            model_name = str(raw)
            if model_name in existing:
                continue
            if RERANK_RE.search(model_name):
                skipped_rerank.append(model_name)
                continue
            is_embedding = dtype == "tei" or bool(EMBED_RE.search(model_name))
            if dtype == "tei":
                base = eff["resolved_base"]
                b = base.rstrip("/")
                api_base = b if b.endswith("/v1") else b + "/v1"
                entry = {"model_name": model_name, "provider_model": f"openai/{model_name}",
                         "api_key_env": "", "api_base_env": "", "api_base_literal": api_base,
                         "api_key_literal": "dummy", "mode": "embedding", "extra": {}}
            else:
                provider_model = model_name if (prefix and model_name.startswith(prefix + "/")) else f"{prefix}/{model_name}"
                apply_base = bool(provider.get("apply_base"))
                base_env_has_value = bool(env.get(eff["base_env_effective"], ""))
                entry = {"model_name": model_name, "provider_model": provider_model,
                         "api_key_env": eff["key_env_effective"],
                         "api_base_env": eff["base_env_effective"] if (apply_base and base_env_has_value) else "",
                         "api_base_literal": (eff["resolved_base"] if (apply_base and not base_env_has_value) else ""),
                         "mode": "embedding" if is_embedding else "",
                         "extra": {}}
            current["models"].append(entry)
            existing.add(model_name)
            added.append(model_name)
            if entry.get("mode") == "embedding":
                embedding_added.append(model_name)
        if added:
            _atomic_write(_providers_path(), _build_providers(
                current["models"], current["general_settings"], current["litellm_settings"]))
            gw = yaml.safe_load(_read(settings.gateway_path)) or {}
            for backend in (gw.get("model_backends") or {}).values():
                if not isinstance(backend, dict):
                    continue
                if backend.get("token_env") == "LITELLM_MASTER_KEY" or str(backend.get("url", "")).endswith(":4001/v1"):
                    models = backend.setdefault("models", [])
                    for n in added:
                        if n not in models:
                            models.append(n)
            embedding = set(gw.get("embedding_models") or [])
            embedding.update(embedding_added)
            gw["embedding_models"] = sorted(embedding)
            _atomic_write(settings.gateway_path, yaml.safe_dump(gw, sort_keys=False, allow_unicode=True))
        return {"ok": True, "added": added, "skipped": len(ids) - len(added),
                "embedding": embedding_added, "skipped_rerank": skipped_rerank,
                "restart_required": ["litellm", "app"]}

    @router.get("/admin/api/registry")
    async def get_registry(request: Request):
        return _get_file(request, settings.gateway_path, None)

    def _validate_registry(text: str) -> str | None:
        try:
            tmp = settings.gateway_path.with_name("gateway.validate.yaml")
            tmp.write_text(text, encoding="utf-8")
            try:
                Registry.load(tmp)
            finally:
                tmp.unlink(missing_ok=True)
            return None
        except (RegistryError, yaml.YAMLError, OSError, KeyError) as exc:
            return f"invalid registry: {exc}"

    @router.put("/admin/api/registry")
    async def put_registry(request: Request):
        return await _put_file(request, settings.gateway_path, _validate_registry)

    @router.get("/admin/api/agents")
    async def get_agents(request: Request):
        _require_admin(request)
        gw = yaml.safe_load(_read(settings.gateway_path)) or {}
        agents = gw.get("agents") or {}
        servers = agents.get("servers") or {}
        projects = agents.get("projects") or {}
        out = [{"name": k, "server": v.get("server", ""), "directory": v.get("directory", "")}
               for k, v in projects.items() if isinstance(v, dict)]
        return {"servers": servers, "projects": out}

    @router.put("/admin/api/agents")
    async def put_agents(request: Request):
        _require_admin(request, state_change=True)
        body = await request.json()
        servers = body.get("servers") or {}
        projects = body.get("projects") or []
        if not isinstance(servers, dict) or not isinstance(projects, list):
            return JSONResponse({"ok": False, "error": "invalid agents payload"}, status_code=400)
        server_names = set(str(k) for k in servers)
        new_projects = {}
        for p in projects:
            if not isinstance(p, dict):
                return JSONResponse({"ok": False, "error": "invalid project"}, status_code=400)
            name = str(p.get("name", "")).strip()
            server = str(p.get("server", "")).strip()
            directory = str(p.get("directory", "")).strip()
            if not name or not directory:
                return JSONResponse({"ok": False, "error": "project name and directory required"}, status_code=400)
            if name in new_projects:
                return JSONResponse({"ok": False, "error": f"duplicate project {name}"}, status_code=400)
            if server not in server_names:
                return JSONResponse({"ok": False, "error": f"unknown server {server}"}, status_code=400)
            new_projects[name] = {"server": server, "directory": directory}
        gw = yaml.safe_load(_read(settings.gateway_path)) or {}
        if not isinstance(gw, dict):
            gw = {}
        gw["agents"] = {"servers": {str(k): str(v) for k, v in servers.items()}, "projects": new_projects}
        text = yaml.safe_dump(gw, sort_keys=False, allow_unicode=True)
        tmp = settings.gateway_path.with_name("gateway.validate.yaml")
        tmp.write_text(text, encoding="utf-8")
        try:
            Registry.load(tmp)
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            return JSONResponse({"ok": False, "error": f"invalid agents: {exc}"}, status_code=400)
        finally:
            tmp.unlink(missing_ok=True)
        _atomic_write(settings.gateway_path, text)
        return {"ok": True, "restart_required": ["app"]}

    @router.get("/admin/api/litellm-env")
    async def get_litellm_env(request: Request):
        return _get_file(request, _litellm_env_path(), None)

    def _validate_env(text: str) -> str | None:
        for line in text.splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            if "=" not in line:
                return f"invalid line (no '='): {line[:40]}"
            value = line.split("=", 1)[1]
            if " #" in value or "\t#" in value:
                return "inline comments are not allowed in .env (systemd EnvironmentFile)"
        return None

    @router.put("/admin/api/litellm-env")
    async def put_litellm_env(request: Request):
        return await _put_file(request, _litellm_env_path(), _validate_env)

    # ---- clients --------------------------------------------------------
    def _normalize_sessions(raw: Any, projects: list[str]) -> tuple[dict[str, list[str]], str | None]:
        if raw is None:
            return {}, None
        if not isinstance(raw, dict):
            return {}, "sessions must be an object"
        out: dict[str, list[str]] = {}
        for project, ids in raw.items():
            if not isinstance(project, str) or not project.strip():
                return {}, "invalid sessions project"
            if not isinstance(ids, list) or not all(isinstance(x, str) for x in ids):
                return {}, f"sessions for {project.strip()} must be a list of strings"
            cleaned = list(dict.fromkeys(x.strip() for x in ids if x.strip()))
            if cleaned:
                out[project.strip()] = cleaned
        if projects and "*" not in projects:
            unknown = [p for p in out if p not in projects]
            if unknown:
                return {}, f"sessions project not in projects: {unknown[0]}"
        return out, None

    def _load_clients() -> dict[str, Any]:
        try:
            data = yaml.safe_load(_read(settings.clients_path))
            if isinstance(data, dict) and isinstance(data.get("clients"), list):
                return data
        except (FileNotFoundError, yaml.YAMLError, OSError):
            pass
        return {"clients": []}

    @router.get("/admin/api/clients")
    async def list_clients(request: Request):
        _require_admin(request)
        data = _load_clients()
        out = []
        for entry in data["clients"]:
            if not isinstance(entry, dict):
                continue
            out.append({
                "name": entry.get("name"),
                "scopes": entry.get("scopes") or [],
                "models": entry.get("models") or [],
                "projects": entry.get("projects") or [],
                "sessions": entry.get("sessions") or {},
                "disabled": bool(entry.get("disabled", False)),
                "has_token": "token" in entry,
                "has_hash": "token_hash" in entry,
            })
        return {"clients": out}

    def _save_clients(data: dict[str, Any]) -> None:
        _atomic_write(settings.clients_path, yaml.safe_dump(data, sort_keys=False, allow_unicode=True))

    @router.post("/admin/api/clients")
    async def create_client(request: Request):
        _require_admin(request, state_change=True)
        body = await request.json()
        name = str(body.get("name", "")).strip()
        if not name:
            return JSONResponse({"ok": False, "error": "name required"}, status_code=400)
        data = _load_clients()
        if any(isinstance(e, dict) and e.get("name") == name for e in data["clients"]):
            return JSONResponse({"ok": False, "error": "name exists"}, status_code=409)
        token = "sk-" + secrets.token_urlsafe(32)
        projects = list(body.get("projects") or [])
        sessions, error = _normalize_sessions(body.get("sessions"), projects)
        if error:
            return JSONResponse({"ok": False, "error": error}, status_code=400)
        entry = {
            "name": name,
            "token": token,
            "scopes": list(body.get("scopes") or ["model"]),
            "models": list(body.get("models") or ["*"]),
            "projects": projects,
            "disabled": False,
        }
        if sessions:
            entry["sessions"] = sessions
        data["clients"].append(entry)
        _save_clients(data)
        base = f"{request.url.scheme}://{request.url.netloc}/v1"
        return {"ok": True, "name": name, "token": token, "base_url": base,
                "example": f"Authorization: Bearer {token}"}

    @router.patch("/admin/api/clients/{name}")
    async def update_client(name: str, request: Request):
        _require_admin(request, state_change=True)
        body = await request.json()
        if not isinstance(body, dict):
            return JSONResponse({"ok": False, "error": "invalid request"}, status_code=400)
        data = _load_clients()
        allowed_scopes = {"model", "agent", "admin"}
        for entry in data["clients"]:
            if not (isinstance(entry, dict) and entry.get("name") == name):
                continue
            new_name = str(body.get("name", name)).strip()
            if not new_name:
                return JSONResponse({"ok": False, "error": "name required"}, status_code=400)
            if new_name != name and any(
                    isinstance(e, dict) and e.get("name") == new_name for e in data["clients"]):
                return JSONResponse({"ok": False, "error": "name exists"}, status_code=409)
            updates: dict[str, Any] = {}
            if "scopes" in body:
                raw = body["scopes"]
                if not isinstance(raw, list) or not all(isinstance(x, str) for x in raw):
                    return JSONResponse({"ok": False, "error": "scopes must be a list of strings"},
                                        status_code=400)
                scopes = list(dict.fromkeys(x.strip() for x in raw if x.strip()))
                unknown = [x for x in scopes if x not in allowed_scopes]
                if unknown:
                    return JSONResponse({"ok": False, "error": f"unknown scope: {unknown[0]}"},
                                        status_code=400)
                updates["scopes"] = scopes
            for field in ("models", "projects"):
                if field in body:
                    raw = body[field]
                    if not isinstance(raw, list) or not all(isinstance(x, str) for x in raw):
                        return JSONResponse({"ok": False, "error": f"{field} must be a list of strings"},
                                            status_code=400)
                    updates[field] = list(dict.fromkeys(x.strip() for x in raw if x.strip()))
            if "disabled" in body:
                if not isinstance(body["disabled"], bool):
                    return JSONResponse({"ok": False, "error": "disabled must be boolean"},
                                        status_code=400)
                updates["disabled"] = body["disabled"]
            if "token" in body:
                token = body["token"]
                if not isinstance(token, str) or not token.strip():
                    return JSONResponse({"ok": False, "error": "token must be a non-empty string"},
                                        status_code=400)
                updates["token"] = token.strip()
                entry.pop("token_hash", None)
            if "sessions" in body:
                final_projects = updates.get("projects", list(entry.get("projects") or []))
                sessions, error = _normalize_sessions(body["sessions"], final_projects)
                if error:
                    return JSONResponse({"ok": False, "error": error}, status_code=400)
                updates["sessions"] = sessions
            elif "projects" in updates:
                current = dict(entry.get("sessions") or {})
                if "*" not in updates["projects"]:
                    current = {k: v for k, v in current.items() if k in updates["projects"]}
                updates["sessions"] = current
            entry.update(updates)
            entry["name"] = new_name
            _save_clients(data)
            return {"ok": True, "name": new_name, "token_changed": "token_hash" in updates}
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)

    @router.get("/admin/api/clients/{name}/setup")
    async def client_setup(name: str, request: Request):
        _require_admin(request)
        data = _load_clients()
        for entry in data["clients"]:
            if not (isinstance(entry, dict) and entry.get("name") == name):
                continue
            token = entry.get("token")
            hashed = entry.get("token_hash")
            visible = isinstance(token, str) and bool(token) and (
                not isinstance(hashed, str) or hash_token(token) == hashed)
            base = f"{request.url.scheme}://{request.url.netloc}/v1"
            scopes = list(entry.get("scopes") or [])
            allowed_models = list(entry.get("models") or [])
            allowed_projects = list(entry.get("projects") or [])
            try:
                reg = Registry.load(settings.gateway_path)
            except Exception:
                reg = request.app.state.registry

            def model_ok(model_id: str) -> bool:
                return ("*" in allowed_models or model_id in allowed_models
                        or model_id.split("/")[-1] in allowed_models)

            available = {"chat": [], "embeddings": [], "rerank": [], "agents": []}
            if "model" in scopes:
                available["chat"] = [x["id"] for x in reg.catalog_models() if model_ok(x["id"])]
                available["embeddings"] = [x["id"] for x in reg.catalog_embeddings() if model_ok(x["id"])]
                available["rerank"] = [x["id"] for x in reg.catalog_rerank() if model_ok(x["id"])]
            if "agent" in scopes:
                client_sessions = entry.get("sessions") if isinstance(entry.get("sessions"), dict) else {}
                for item in reg.catalog_agents():
                    project = item.get("project")
                    if "*" not in allowed_projects and project not in allowed_projects:
                        continue
                    session_ids = client_sessions.get(project) or []
                    if isinstance(session_ids, list) and session_ids:
                        available["agents"].extend(f"oc:{project}#{sid}" for sid in session_ids
                                                   if isinstance(sid, str))
                    else:
                        available["agents"].append(item["id"])
            return {"ok": True, "name": name, "base_url": base,
                    "token": token if visible else None, "token_visible": visible,
                    "scopes": scopes,
                    "models": allowed_models,
                    "projects": allowed_projects,
                    "sessions": entry.get("sessions") or {},
                    "available": available,
                    "disabled": bool(entry.get("disabled", False))}
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)

    @router.get("/admin/api/clients/{name}/token")
    async def get_client_token(name: str, request: Request):
        _require_admin(request)
        data = _load_clients()
        for entry in data["clients"]:
            if isinstance(entry, dict) and entry.get("name") == name:
                token = entry.get("token")
                hashed = entry.get("token_hash")
                if isinstance(token, str) and token and (
                        not isinstance(hashed, str) or hash_token(token) == hashed):
                    return {"ok": True, "name": name, "token": token, "visible": True}
                return {"ok": True, "name": name, "token": None, "visible": False,
                        "reason": "token_hash_only"}
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)

    @router.get("/admin/api/projects/{project}/sessions")
    async def project_sessions(project: str, request: Request):
        _require_admin(request)
        from .opencode import OpenCodeClient, OpenCodeError
        try:
            reg = Registry.load(settings.gateway_path)
            name, server_url, directory, _agent = reg.resolve_agent(f"oc:{project}")
        except RegistryError:
            return JSONResponse({"ok": False, "error": f"unknown project: {project}"}, status_code=404)
        factory = getattr(request.app.state.agent_runner, "_client_factory", None)
        client = factory(server_url) if factory else OpenCodeClient(
            server_url, connect_timeout=settings.connect_timeout,
            request_timeout=settings.request_timeout)
        try:
            sessions = await client.list_sessions(directory)
        except OpenCodeError as exc:
            return JSONResponse({"ok": False, "error": f"opencode: {exc.code}"}, status_code=502)
        except Exception:
            return JSONResponse({"ok": False, "error": "opencode unavailable"}, status_code=502)
        out = []
        for entry in sessions:
            if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
                continue
            time_info = entry.get("time") if isinstance(entry.get("time"), dict) else {}
            out.append({"id": entry["id"], "title": entry.get("title") or "",
                        "updated": time_info.get("updated")})
        out.sort(key=lambda item: item.get("updated") or 0, reverse=True)
        return {"ok": True, "project": name, "directory": directory, "sessions": out}

    @router.post("/admin/api/clients/{name}/rotate")
    async def rotate_client(name: str, request: Request):
        _require_admin(request, state_change=True)
        data = _load_clients()
        for entry in data["clients"]:
            if isinstance(entry, dict) and entry.get("name") == name:
                token = "sk-" + secrets.token_urlsafe(32)
                entry["token"] = token
                entry.pop("token_hash", None)
                _save_clients(data)
                base = f"{request.url.scheme}://{request.url.netloc}/v1"
                return {"ok": True, "name": name, "token": token, "base_url": base,
                        "example": f"Authorization: Bearer {token}"}
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)

    @router.delete("/admin/api/clients/{name}")
    async def delete_client(name: str, request: Request):
        _require_admin(request, state_change=True)
        data = _load_clients()
        before = len(data["clients"])
        data["clients"] = [e for e in data["clients"] if not (isinstance(e, dict) and e.get("name") == name)]
        if len(data["clients"]) == before:
            return JSONResponse({"ok": False, "error": "not found"}, status_code=404)
        _save_clients(data)
        return {"ok": True}

    @router.get("/admin/api/clients-raw")
    async def get_clients_raw(request: Request):
        return _get_file(request, settings.clients_path, None)

    def _validate_clients(text: str) -> str | None:
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            return f"YAML error: {exc}"
        if not isinstance(data, dict) or not isinstance(data.get("clients"), list):
            return "clients must be a list"
        names: set[str] = set()
        for index, entry in enumerate(data["clients"]):
            if not isinstance(entry, dict):
                return f"client #{index + 1} must be an object"
            name = entry.get("name")
            if not isinstance(name, str) or not name.strip():
                return f"client #{index + 1}: name required"
            if name in names:
                return f"duplicate client name: {name}"
            names.add(name)
            token = entry.get("token")
            token_hash = entry.get("token_hash")
            if not ((isinstance(token, str) and token)
                    or (isinstance(token_hash, str) and token_hash)):
                return f"client {name}: token or token_hash required"
            for field in ("scopes", "models", "projects"):
                if field in entry and not (isinstance(entry[field], list)
                                           and all(isinstance(x, str) for x in entry[field])):
                    return f"client {name}: {field} must be a list of strings"
            if "sessions" in entry:
                sessions = entry["sessions"]
                if not isinstance(sessions, dict):
                    return f"client {name}: sessions must be an object"
                for project, ids in sessions.items():
                    if (not isinstance(project, str) or not isinstance(ids, list)
                            or not all(isinstance(x, str) for x in ids)):
                        return f"client {name}: invalid sessions entry for {project}"
            if "disabled" in entry and not isinstance(entry["disabled"], bool):
                return f"client {name}: disabled must be boolean"
        return None

    @router.put("/admin/api/clients-raw")
    async def put_clients_raw(request: Request):
        return await _put_file(request, settings.clients_path, _validate_clients)

    # ---- restart --------------------------------------------------------
    @router.post("/admin/api/restart")
    async def restart(request: Request):
        _require_admin(request, state_change=True)
        body = await request.json()
        service = str(body.get("service", "litellm"))
        if service == "litellm":
            _schedule_restart(["ai-gateway-litellm.service"], delay=0.5)
        elif service == "app":
            _schedule_restart(["ai-gateway.service"], delay=1.0)
        elif service == "all":
            _schedule_restart(["ai-gateway-litellm.service"], delay=1.0)
            _schedule_restart(["ai-gateway.service"], delay=2.0)
        else:
            return JSONResponse({"ok": False, "error": "unknown service"}, status_code=400)
        return {"ok": True, "scheduled": service}


    @router.get("/admin/api/rerank")
    async def get_rerank(request: Request):
        _require_admin(request)
        gw = yaml.safe_load(_read(settings.gateway_path)) or {}
        data = gw.get("rerank_models") or {}
        models = [{"name": k,
                   "base": (v.get("base") if isinstance(v, dict) else v),
                   "provider": (v.get("provider") if isinstance(v, dict) else None)}
                  for k, v in data.items()]
        return {"models": models}

    @router.put("/admin/api/rerank")
    async def put_rerank(request: Request):
        _require_admin(request, state_change=True)
        body = await request.json()
        models = body.get("models") or []
        if not isinstance(models, list):
            return JSONResponse({"ok": False, "error": "models must be a list"}, status_code=400)
        new = {}
        for m in models:
            if not isinstance(m, dict):
                return JSONResponse({"ok": False, "error": "invalid rerank model"}, status_code=400)
            name = str(m.get("name", "")).strip()
            base = str(m.get("base", "")).strip().rstrip("/")
            if not name or not base:
                return JSONResponse({"ok": False, "error": "rerank name and base required"}, status_code=400)
            if name in new:
                return JSONResponse({"ok": False, "error": f"duplicate rerank model {name}"}, status_code=400)
            new[name] = {"base": base, "provider": m.get("provider") or None}
        gw = yaml.safe_load(_read(settings.gateway_path)) or {}
        if not isinstance(gw, dict):
            gw = {}
        gw["rerank_models"] = new
        text = yaml.safe_dump(gw, sort_keys=False, allow_unicode=True)
        tmp = settings.gateway_path.with_name("gateway.validate.yaml")
        tmp.write_text(text, encoding="utf-8")
        try:
            Registry.load(tmp)
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            return JSONResponse({"ok": False, "error": f"invalid rerank: {exc}"}, status_code=400)
        finally:
            tmp.unlink(missing_ok=True)
        _atomic_write(settings.gateway_path, text)
        return {"ok": True, "restart_required": ["app"]}

    # ---- backup / restore ------------------------------------------------
    MAX_BACKUP_BYTES = 20_000_000
    MAX_BACKUP_UNCOMPRESSED = 50_000_000
    MAX_BACKUP_FILES = 50

    def _backup_mapping() -> dict[str, tuple[Path, bool]]:
        config_dir = BASE_DIR / "config"
        mapping: dict[str, tuple[Path, bool]] = {
            "config/gateway.yaml": (config_dir / "gateway.yaml", False),
            "config/gateway.docker.yaml": (config_dir / "gateway.docker.yaml", False),
            "config/providers.yaml": (_providers_path(), False),
            "config/providers.settings.yaml": (settings.provider_settings_path, False),
            ".secrets/gateway.env": (settings.gateway_env_path, True),
            ".secrets/litellm.env": (settings.litellm_env_path, True),
            ".secrets/clients.yaml": (settings.clients_path, True),
            ".secrets/tokens.json": (settings.tokens_path, True),
            ".secrets/admin-password.txt": (settings.gateway_env_path.parent / "admin-password.txt", True),
        }
        mapping[f"config/{settings.gateway_path.name}"] = (settings.gateway_path, False)
        return mapping

    def _env_value(text: str, key: str) -> str | None:
        for line in text.splitlines():
            if line.startswith(key + "="):
                return line.split("=", 1)[1].strip().strip("'\"")
        return None

    @router.post("/admin/api/backup/export")
    async def backup_export(request: Request):
        _require_admin(request, state_change=True)
        body = await request.json()
        if not isinstance(body, dict):
            return JSONResponse({"ok": False, "error": "invalid request"}, status_code=400)
        include_secrets = bool(body.get("include_secrets", True))
        mapping = _backup_mapping()
        active_logical = f"config/{settings.gateway_path.name}"
        if active_logical not in mapping or not settings.gateway_path.exists():
            return JSONResponse({"ok": False, "error": "active gateway config missing"},
                                status_code=500)
        if include_secrets:
            for required in (".secrets/gateway.env", ".secrets/litellm.env"):
                if not mapping[required][0].exists():
                    return JSONResponse({"ok": False, "error": f"{required} missing"},
                                        status_code=400)
        entries = []
        for logical, (path, secret) in mapping.items():
            if secret and not include_secrets:
                continue
            if not path.exists():
                continue
            data = path.read_bytes()
            entries.append({"path": logical, "sha256": hashlib.sha256(data).hexdigest(),
                            "size": len(data), "secret": secret})
        entries.sort(key=lambda item: item["path"])
        manifest = {
            "format": "ai-gateway-backup",
            "version": 1,
            "created": datetime.now().astimezone().isoformat(timespec="seconds"),
            "active_gateway_file": settings.gateway_path.name,
            "includes_secrets": include_secrets,
            "files": entries,
        }
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))
            for entry in entries:
                archive.writestr(entry["path"], mapping[entry["path"]][0].read_bytes())
        suffix = "" if include_secrets else "-config"
        filename = f"ai-gateway-backup-{datetime.now().strftime('%Y%m%d-%H%M%S')}{suffix}.zip"
        try:
            AuditLogger(settings.audit_path).write("backup_export", include_secrets=include_secrets,
                                                   files=len(entries))
        except Exception:
            pass
        headers = {"Content-Disposition": f'attachment; filename="{filename}"',
                   "Cache-Control": "no-store"}
        return Response(content=buffer.getvalue(), media_type="application/zip", headers=headers)

    @router.post("/admin/api/backup/import")
    async def backup_import(request: Request):
        _require_admin(request, state_change=True)
        body = await request.body()
        if not body or len(body) > min(MAX_BACKUP_BYTES, settings.max_request_bytes):
            return JSONResponse({"ok": False, "error": "backup too large or empty"}, status_code=413)
        try:
            archive = zipfile.ZipFile(io.BytesIO(body))
        except (zipfile.BadZipFile, OSError) as exc:
            return JSONResponse({"ok": False, "error": f"invalid zip: {type(exc).__name__}"},
                                status_code=400)
        infos = archive.infolist()
        if len(infos) > MAX_BACKUP_FILES:
            return JSONResponse({"ok": False, "error": "too many backup entries"}, status_code=400)
        if sum(info.file_size for info in infos) > MAX_BACKUP_UNCOMPRESSED:
            return JSONResponse({"ok": False, "error": "backup uncompressed too large"}, status_code=400)
        try:
            manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
        except (KeyError, ValueError, UnicodeDecodeError) as exc:
            return JSONResponse({"ok": False, "error": f"invalid manifest: {type(exc).__name__}"},
                                status_code=400)
        if not isinstance(manifest, dict) or manifest.get("format") != "ai-gateway-backup":
            return JSONResponse({"ok": False, "error": "unknown backup format"}, status_code=400)
        if manifest.get("version") != 1:
            return JSONResponse({"ok": False, "error": "unsupported backup version"}, status_code=400)
        include_secrets = manifest.get("includes_secrets")
        if not isinstance(include_secrets, bool):
            return JSONResponse({"ok": False, "error": "manifest includes_secrets invalid"},
                                status_code=400)
        active_name = manifest.get("active_gateway_file")
        if not isinstance(active_name, str) or active_name != settings.gateway_path.name:
            return JSONResponse({"ok": False, "error": "active gateway file mismatch"},
                                status_code=400)
        mapping = _backup_mapping()
        files: dict[str, str] = {}
        for info in infos:
            if info.filename == "manifest.json":
                continue
            if info.is_dir() or info.filename in files:
                return JSONResponse({"ok": False, "error": "invalid backup entry"}, status_code=400)
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                return JSONResponse({"ok": False, "error": "symlinks not allowed"}, status_code=400)
            if info.filename not in mapping:
                return JSONResponse({"ok": False, "error": f"unknown backup entry: {info.filename}"},
                                    status_code=400)
            try:
                files[info.filename] = archive.read(info.filename).decode("utf-8")
            except UnicodeDecodeError:
                return JSONResponse({"ok": False, "error": "backup files must be UTF-8"},
                                    status_code=400)
        manifest_files = manifest.get("files")
        if not isinstance(manifest_files, list):
            return JSONResponse({"ok": False, "error": "manifest files invalid"}, status_code=400)
        described = {}
        for item in manifest_files:
            if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                return JSONResponse({"ok": False, "error": "manifest file entry invalid"},
                                    status_code=400)
            described[item["path"]] = item
        if set(described) != set(files):
            return JSONResponse({"ok": False, "error": "manifest/file mismatch"}, status_code=400)
        for logical, text in files.items():
            item = described[logical]
            data = text.encode("utf-8")
            if item.get("size") != len(data) or item.get("sha256") != hashlib.sha256(data).hexdigest():
                return JSONResponse({"ok": False, "error": f"checksum mismatch: {logical}"},
                                    status_code=400)
            secret = mapping[logical][1]
            if secret and not include_secrets:
                return JSONResponse({"ok": False, "error": "secrets in config-only backup"},
                                    status_code=400)
        active_logical = f"config/{settings.gateway_path.name}"
        if active_logical not in files:
            return JSONResponse({"ok": False, "error": "active gateway missing in backup"},
                                status_code=400)
        if include_secrets:
            for required in (".secrets/gateway.env", ".secrets/litellm.env"):
                if required not in files:
                    return JSONResponse({"ok": False, "error": f"{required} missing"}, status_code=400)
            gateway_key = _env_value(files[".secrets/gateway.env"], "LITELLM_MASTER_KEY")
            litellm_key = _env_value(files[".secrets/litellm.env"], "LITELLM_MASTER_KEY")
            if not gateway_key or not litellm_key or gateway_key != litellm_key:
                return JSONResponse({"ok": False, "error": "LITELLM_MASTER_KEY mismatch"},
                                    status_code=400)
        for logical, text in files.items():
            if logical in ("config/gateway.yaml", "config/gateway.docker.yaml",
                           f"config/{settings.gateway_path.name}"):
                error = _validate_registry(text)
            elif logical == "config/providers.yaml":
                error = _validate_yaml(text)
                if not error:
                    data = yaml.safe_load(text) or {}
                    if not isinstance(data.get("model_list", []), list):
                        error = "providers model_list must be a list"
            elif logical == "config/providers.settings.yaml":
                error = _validate_yaml(text)
                if not error:
                    data = yaml.safe_load(text) or {}
                    if not isinstance(data.get("providers", []), list):
                        error = "providers must be a list"
            elif logical == ".secrets/clients.yaml":
                error = _validate_clients(text)
            elif logical in (".secrets/gateway.env", ".secrets/litellm.env"):
                error = _validate_env(text)
            elif logical == ".secrets/tokens.json":
                try:
                    data = json.loads(text)
                    error = None if isinstance(data, dict) and isinstance(data.get("tokens"), list)                         else "tokens.json invalid"
                except ValueError:
                    error = "tokens.json invalid"
            elif logical == ".secrets/admin-password.txt":
                error = None if text.strip() and "\x00" not in text else "admin password invalid"
            else:
                error = "unknown logical file"
            if error:
                return JSONResponse({"ok": False, "error": f"{logical}: {error}"}, status_code=400)

        targets = {logical: mapping[logical][0] for logical in files}
        tempdir = Path(tempfile.mkdtemp(prefix="ai-gateway-import-"))
        try:
            os.chmod(tempdir, 0o700)
            originals: dict[str, tuple[Path, Path | None]] = {}
            for logical, target in targets.items():
                if target.exists():
                    temp_path = tempdir / logical.replace("/", "__")
                    shutil.copy2(target, temp_path)
                    os.chmod(temp_path, 0o600)
                    originals[logical] = (target, temp_path)
                else:
                    originals[logical] = (target, None)
            try:
                for logical, text in files.items():
                    _atomic_write(targets[logical], text, backup=False)
            except Exception as exc:
                for logical, (target, temp_path) in originals.items():
                    try:
                        if temp_path is not None and temp_path.exists():
                            _atomic_write(target, temp_path.read_text(encoding="utf-8"), backup=False)
                        elif target.exists():
                            target.unlink()
                    except Exception:
                        pass
                return JSONResponse({"ok": False, "error": f"import failed: {type(exc).__name__}"},
                                    status_code=500)
        finally:
            shutil.rmtree(tempdir, ignore_errors=True)

        _schedule_restart(["ai-gateway-litellm.service"], delay=1.0)
        _schedule_restart(["ai-gateway.service"], delay=2.0)
        try:
            AuditLogger(settings.audit_path).write("backup_import", include_secrets=include_secrets,
                                                   files=len(files))
        except Exception:
            pass
        return {"ok": True, "included": sorted(files),
                "restart_required": ["litellm", "app"]}

    return router
