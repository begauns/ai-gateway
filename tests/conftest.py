import json
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import httpx
import pytest

from app.agent import AgentRunner
from app.audit import AuditLogger
from app.config import Settings
from app.model_proxy import ModelForwarder
from app.rerank import RerankForwarder
from app.registry import AgentProject, ModelBackend, Registry
from app.store import SessionStore
from app.tokens import TokenStore, hash_token
from tests.fakes import FakeClient

os.environ.setdefault("MODEL_TOKEN", "backend-secret")
os.environ.setdefault("LITELLM_MASTER_KEY", "test-master")


class MockModel:
    def __init__(self) -> None:
        self.calls: list[httpx.Request] = []
        self.transport = httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        if request.url.path.endswith("/model/info"):
            return httpx.Response(200, json={"data": [
                {"model_name": "go-chat",
                 "model_info": {"mode": "chat", "litellm_provider": "openai",
                                "max_input_tokens": 128000, "max_output_tokens": 8192,
                                "supports_vision": True, "supports_function_calling": True,
                                "supports_streaming": True,
                                "input_cost_per_token": 0.000001,
                                "output_cost_per_token": 0.000002,
                                "supported_openai_params": ["tools", "tool_choice", "stream",
                                                            "response_format", "reasoning_effort"]},
                 "litellm_params": {"model": "openai/gpt-test"}},
                {"model_name": "qwen3-embedding",
                 "model_info": {"mode": "embedding", "litellm_provider": "ollama",
                                "max_input_tokens": 8192},
                 "litellm_params": {"model": "ollama/qwen3-embedding"}},
                {"model_name": "qwen3-8b",
                 "model_info": {"litellm_provider": "openai"},
                 "litellm_params": {"model": "openai/qwen3:8b",
                                    "api_base": "http://ollama.local:11434/v1"}},
            ]})
        if request.url.path.endswith("/api/show"):
            return httpx.Response(200, json={
                "capabilities": ["completion", "tools", "thinking"],
                "details": {"family": "qwen3", "parameter_size": "8.2B",
                            "quantization_level": "Q4_K_M", "format": "gguf"},
                "model_info": {"qwen3.context_length": 40960,
                               "qwen3.embedding_length": 4096},
            })
        body = json.loads(request.content or b"{}")
        if body.get("stream"):
            sse = b'data: {"object":"chat.completion.chunk","choices":[{"delta":{"content":"PONG"}}]}\n\ndata: [DONE]\n\n'
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(200, json={"object": "list", "data": [
                {"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
                "host": request.url.host, "path": request.url.path, "echo_model": body.get("model")})
        return httpx.Response(200, json={"object": "chat.completion", "echo_model": body.get("model"),
                                         "host": request.url.host, "path": request.url.path,
                                         "choices": [{"index": 0, "message": {"role": "assistant", "content": "PONG"}, "finish_reason": "stop"}]})


def build_registry() -> Registry:
    return Registry(
        model_backends=[
            ModelBackend("local", "http://model-local/v1", ("go-chat", "qwen3-8b", "qwen3-embedding"), "MODEL_TOKEN"),
            ModelBackend("cloud2", "http://model-cloud2/v1", ("go-chat", "kimi-k3"), "MODEL_TOKEN"),
        ],
        agent_servers={"main": "http://oc-main"},
        agent_projects={
            "alpha": AgentProject("alpha", "main", "/remote/alpha"),
            "beta": AgentProject("beta", "main", "/remote/beta"),
        },
        embedding_models=("qwen3-embedding",),
        rerank_models={"bge-rerank": {"base": "http://tei-rerank", "provider": "tei-reranker"}},
    )


@pytest.fixture
def registry() -> Registry:
    return build_registry()


@pytest.fixture
def settings(tmp_path) -> Settings:
    (tmp_path / "gateway.yaml").write_text("listen: {}\n", encoding="utf-8")
    tokens = tmp_path / "tokens.json"
    entries = [
        {"name": "admin", "hash": hash_token("admin-token"), "scopes": ["model", "agent"],
         "models": ["*"], "projects": ["*"]},
        {"name": "chat", "hash": hash_token("chat-token"), "scopes": ["model"], "models": ["*"], "projects": []},
        {"name": "agent", "hash": hash_token("agent-token"), "scopes": ["agent"], "models": [], "projects": ["alpha"]},
        {"name": "pinned-one", "hash": hash_token("pinned-one-token"), "scopes": ["agent"],
         "models": [], "projects": ["alpha"], "sessions": {"alpha": ["ses_a"]}},
        {"name": "pinned-two", "hash": hash_token("pinned-two-token"), "scopes": ["agent"],
         "models": [], "projects": ["alpha"], "sessions": {"alpha": ["ses_a", "ses_b"]}},
        {"name": "pinned-missing", "hash": hash_token("pinned-missing-token"), "scopes": ["agent"],
         "models": [], "projects": ["alpha"], "sessions": {"alpha": ["ses_missing"]}},
        {"name": "disabled", "hash": hash_token("disabled-token"), "scopes": ["model"], "disabled": True},
    ]
    tokens.write_text(json.dumps({"version": 1, "tokens": entries}), encoding="utf-8")
    return Settings(
        host="127.0.0.1", port=8040,
        gateway_path=tmp_path / "gateway.yaml",
        clients_path=tmp_path / "clients.yaml",
        tokens_path=tokens,
        gateway_env_path=tmp_path / "gateway.env",
        data_path=tmp_path / "conversations.json",
        audit_path=tmp_path / "audit.jsonl",
    )


@pytest.fixture
def model_mock() -> MockModel:
    return MockModel()


@pytest.fixture
def tokens(settings) -> TokenStore:
    return TokenStore(settings.tokens_path, settings.clients_path)


@pytest.fixture
def model_forwarder(settings, registry, model_mock) -> ModelForwarder:
    return ModelForwarder(settings, registry, transport=model_mock.transport)


class MockRerank:
    def __init__(self) -> None:
        self.calls: list[httpx.Request] = []
        self.transport = httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        if request.url.path.endswith("/model/info"):
            return httpx.Response(200, json={"data": [
                {"model_name": "go-chat",
                 "model_info": {"mode": "chat", "litellm_provider": "openai",
                                "max_input_tokens": 128000, "max_output_tokens": 8192,
                                "supports_vision": True, "supports_function_calling": True,
                                "supports_streaming": True,
                                "input_cost_per_token": 0.000001,
                                "output_cost_per_token": 0.000002,
                                "supported_openai_params": ["tools", "tool_choice", "stream",
                                                            "response_format", "reasoning_effort"]},
                 "litellm_params": {"model": "openai/gpt-test"}},
                {"model_name": "qwen3-embedding",
                 "model_info": {"mode": "embedding", "litellm_provider": "ollama",
                                "max_input_tokens": 8192},
                 "litellm_params": {"model": "ollama/qwen3-embedding"}},
                {"model_name": "qwen3-8b",
                 "model_info": {"litellm_provider": "openai"},
                 "litellm_params": {"model": "openai/qwen3:8b",
                                    "api_base": "http://ollama.local:11434/v1"}},
            ]})
        body = json.loads(request.content or b"{}")
        texts = body.get("texts") or []
        return httpx.Response(200, json=[{"index": i, "score": round(1.0 - 0.1 * i, 3)}
                                         for i in range(len(texts))])


@pytest.fixture
def rerank_mock() -> MockRerank:
    return MockRerank()


@pytest.fixture
def rerank_forwarder(settings, registry, rerank_mock) -> RerankForwarder:
    return RerankForwarder(settings, registry, transport=rerank_mock.transport)


@pytest.fixture
def fake_client() -> FakeClient:
    return FakeClient(create_ids=["ses_test"], event_session_id="ses_test")


@pytest.fixture
def agent_runner(settings, registry, fake_client) -> AgentRunner:
    return AgentRunner(settings, registry, client_factory=lambda _url: fake_client,
                       store=SessionStore(settings.data_path), audit=AuditLogger(settings.audit_path))


@pytest.fixture
def client(settings, registry, tokens, model_forwarder, agent_runner, rerank_forwarder):
    from fastapi.testclient import TestClient
    from app.main import create_app

    app = create_app(settings=settings, registry=registry, tokens=tokens,
                     model_forwarder=model_forwarder, agent_runner=agent_runner,
                     rerank_forwarder=rerank_forwarder)
    return TestClient(app)
