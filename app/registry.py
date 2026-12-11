from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class RegistryError(ValueError):
    code = "registry_error"
    status_code = 400


class UnknownModel(RegistryError):
    code = "unknown_model"
    status_code = 404


class AmbiguousModel(RegistryError):
    code = "ambiguous_model"
    status_code = 409


class UnknownProject(RegistryError):
    code = "unknown_project"
    status_code = 404


@dataclass(frozen=True)
class ModelBackend:
    name: str
    url: str
    models: tuple[str, ...]
    token_env: str | None = None


@dataclass(frozen=True)
class AgentProject:
    name: str
    server: str
    directory: str


class Registry:
    def __init__(self, model_backends: list[ModelBackend], agent_servers: dict[str, str],
                 agent_projects: dict[str, AgentProject], embedding_models: tuple[str, ...] = (),
                 agent_token_env: str | None = None, rerank_models: dict[str, dict] | None = None) -> None:
        self.model_backends = model_backends
        self.agent_servers = agent_servers
        self.agent_projects = agent_projects
        self.embedding_models = frozenset(embedding_models)
        self.agent_token_env = agent_token_env
        self.rerank_models = dict(rerank_models or {})

    @classmethod
    def load(cls, path: Path) -> "Registry":
        raw: Any = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise RegistryError("gateway config root must be a mapping")
        model_backends = []
        for name, cfg in (raw.get("model_backends") or {}).items():
            model_backends.append(ModelBackend(
                str(name), str(cfg["url"]).rstrip("/"),
                tuple(str(m) for m in (cfg.get("models") or [])), cfg.get("token_env"),
            ))
        agents = raw.get("agents") or {}
        servers = {str(k): str(v).rstrip("/") for k, v in (agents.get("servers") or {}).items()}
        projects: dict[str, AgentProject] = {}
        for name, cfg in (agents.get("projects") or {}).items():
            server = str(cfg.get("server", "default"))
            projects[str(name)] = AgentProject(str(name), server, str(cfg["directory"]))
        if not model_backends and not projects:
            raise RegistryError("no model_backends and no agent projects configured")
        for project in projects.values():
            if project.server not in servers:
                raise RegistryError(f"project {project.name!r} references unknown server {project.server!r}")
        embedding_models = tuple(str(m) for m in (raw.get("embedding_models") or []))
        rerank_models = {}
        for rname, cfg in (raw.get("rerank_models") or {}).items():
            if isinstance(cfg, dict):
                rbase = str(cfg.get("base", "")).rstrip("/")
                rprovider = cfg.get("provider")
            else:
                rbase = str(cfg).rstrip("/")
                rprovider = None
            if rbase:
                rerank_models[str(rname)] = {"base": rbase, "provider": rprovider}
        return cls(model_backends, servers, projects, embedding_models, agents.get("token_env"), rerank_models)

    # ---- models ---------------------------------------------------------
    def resolve_model(self, model: str) -> tuple[ModelBackend, str]:
        if not isinstance(model, str) or not model.strip():
            raise UnknownModel("empty model")
        if "/" in model:
            prefix, rest = model.split("/", 1)
            for backend in self.model_backends:
                if backend.name == prefix and rest in backend.models:
                    return backend, rest
        matches = [b for b in self.model_backends if model in b.models]
        if len(matches) == 1:
            return matches[0], model
        if len(matches) > 1:
            raise AmbiguousModel(f"model {model!r} exists in multiple backends; use backend/{model}")
        raise UnknownModel(f"unknown model: {model}")

    def catalog_models(self) -> list[dict[str, str]]:
        counts: dict[str, int] = {}
        for backend in self.model_backends:
            for model in backend.models:
                if model not in self.embedding_models:
                    counts[model] = counts.get(model, 0) + 1
        out = []
        for backend in self.model_backends:
            for model in backend.models:
                if model in self.embedding_models:
                    continue
                name = model if counts[model] == 1 else f"{backend.name}/{model}"
                out.append({"id": name, "object": "model", "type": "chat", "owned_by": backend.name})
        return out

    def catalog_embeddings(self) -> list[dict[str, str]]:
        counts: dict[str, int] = {}
        for backend in self.model_backends:
            for model in backend.models:
                if model in self.embedding_models:
                    counts[model] = counts.get(model, 0) + 1
        out = []
        for backend in self.model_backends:
            for model in backend.models:
                if model not in self.embedding_models:
                    continue
                name = model if counts[model] == 1 else f"{backend.name}/{model}"
                out.append({"id": name, "object": "model", "type": "embedding", "owned_by": backend.name})
        return out

    # ---- agents ---------------------------------------------------------
    def split_agent_session(self, model: str) -> tuple[str, str | None]:
        """Split `oc:<project>#<session>` into base model and session id."""
        if isinstance(model, str) and model.startswith("oc:") and "#" in model:
            base, session = model.split("#", 1)
            session = session.strip()
            if session:
                return base, session
        return model, None

    def resolve_agent(self, model: str) -> tuple[str, str, str, str | None]:
        """Return (project, server_url, directory, agent_or_none)."""
        base, _session = self.split_agent_session(model)
        if not isinstance(base, str) or not base.startswith("oc:"):
            raise UnknownProject("agent model must look like oc:<project>")
        rest = base[len("oc:"):]
        agent = None
        if "/" in rest:
            rest, agent = rest.split("/", 1)
            agent = agent.strip() or None
        server = None
        project = rest
        if "@" in rest:
            server, project = rest.split("@", 1)
        if project not in self.agent_projects:
            raise UnknownProject(f"unknown project: {project}")
        spec = self.agent_projects[project]
        if server is not None and server != spec.server:
            raise UnknownProject(f"project {project!r} is not on server {server!r}")
        url = self.agent_servers.get(spec.server)
        if not url:
            raise UnknownProject(f"unknown server: {spec.server}")
        return project, url, spec.directory, agent

    def resolve_rerank(self, model: str) -> str:
        if not isinstance(model, str) or model not in self.rerank_models:
            raise UnknownModel(f"unknown rerank model: {model}")
        return self.rerank_models[model]["base"]

    def catalog_rerank(self) -> list[dict[str, str]]:
        return [{"id": name, "object": "model", "type": "rerank",
                 "owned_by": (cfg.get("provider") or "tei")}
                for name, cfg in self.rerank_models.items()]

    def catalog_agents(self) -> list[dict[str, str]]:
        out = []
        for project in self.agent_projects.values():
            out.append({"id": f"oc:{project.name}", "object": "model", "type": "agent",
                        "project": project.name, "owned_by": project.server})
        return out
