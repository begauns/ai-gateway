import hashlib
import io
import json
import zipfile

import httpx
import yaml

from fastapi.testclient import TestClient

from app.agent import AgentRunner
from app.audit import AuditLogger
from app.config import Settings
from app.main import create_app
from app.model_proxy import ModelForwarder
from app.store import SessionStore
from app.tokens import TokenStore, hash_token
from tests.conftest import MockRerank, build_registry
from app.rerank import RerankForwarder
from tests.fakes import FakeClient

PW = "pw-test"
STATE = {"X-Admin-Request": "1"}


def make(tmp_path, model_mock):
    (tmp_path / "gateway.yaml").write_text(
        "model_backends:\n  litellm: {url: 'http://127.0.0.1:4001/v1', token_env: LITELLM_MASTER_KEY, models: [go-chat]}\n"
        "agents:\n  servers:\n    main: 'http://127.0.0.1:4096'\n"
        "  projects:\n    alpha: {server: main, directory: '/remote/alpha'}\n"
        "rerank_models:\n  bge-rerank: {base: 'http://tei-rerank', provider: tei-reranker}\n",
        encoding="utf-8")
    (tmp_path / "providers.yaml").write_text("model_list: []\n", encoding="utf-8")
    pset = tmp_path / "providers.settings.yaml"
    pset.write_text("providers:\n  - {name: testp, prefix: openai, api_key_env: OPENAI_API_KEY, base: 'https://api.openai.com/v1', discovery: openai}\n  - {name: ollamax, prefix: openai, api_key_env: OLLAMA_API_KEY, base_env: OLLAMA_OPENAI_BASE_URL, discovery: openai}\n", encoding="utf-8")
    litellm_env = tmp_path / "litellm.env"
    litellm_env.write_text("# test\nOPENCODE_GO_API_KEY='x'\nOLLAMA_OPENAI_BASE_URL='http://ollama.local:11434/v1'\n", encoding="utf-8")
    tokens = tmp_path / "tokens.json"
    tokens.write_text(json.dumps({"tokens": [
        {"name": "admin", "hash": hash_token("admin-token"), "scopes": ["admin", "model", "agent"],
         "models": ["*"], "projects": ["*"]}
    ]}), encoding="utf-8")
    settings = Settings(
        host="127.0.0.1", port=8040,
        gateway_path=tmp_path / "gateway.yaml",
        clients_path=tmp_path / "clients.yaml",
        tokens_path=tokens,
        data_path=tmp_path / "conv.json",
        audit_path=tmp_path / "audit.jsonl",
        litellm_env_path=litellm_env,
        provider_settings_path=pset,
        gateway_env_path=tmp_path / "gateway.env",
        admin_password_hash="sha256:" + hashlib.sha256(PW.encode()).hexdigest(),
        admin_session_secret="s",
    )
    registry = build_registry()
    fake = FakeClient(create_ids=["ses_test"], event_session_id="ses_test",
                      sessions=[{"id": "ses_a", "title": "A", "time": {"updated": 1}},
                                {"id": "ses_b", "title": "B", "time": {"updated": 2}}])
    rerank_mock = MockRerank()
    app = create_app(
        settings=settings, registry=registry,
        tokens=TokenStore(tokens, settings.clients_path),
        model_forwarder=ModelForwarder(settings, registry, transport=model_mock.transport),
        agent_runner=AgentRunner(settings, registry, client_factory=lambda _u: fake,
                                 store=SessionStore(settings.data_path), audit=AuditLogger(settings.audit_path)),
        rerank_forwarder=RerankForwarder(settings, registry, transport=rerank_mock.transport),
    )
    return TestClient(app), settings


def login(client):
    response = client.post("/admin/api/login", json={"password": PW})
    assert response.status_code == 200
    return client


def test_admin_requires_login(tmp_path, model_mock):
    client, _ = make(tmp_path, model_mock)
    assert client.get("/admin/api/overview").status_code == 401
    assert client.post("/admin/api/login", json={"password": "wrong"}).status_code == 401


def test_login_and_overview(tmp_path, model_mock):
    client, _ = make(tmp_path, model_mock)
    login(client)
    assert client.get("/admin/api/me").json()["authenticated"] is True
    body = client.get("/admin/api/overview").json()
    assert body["tokens"] == 1 and isinstance(body["providers"], list)


def test_admin_page_served(tmp_path, model_mock):
    client, _ = make(tmp_path, model_mock)
    response = client.get("/admin")
    assert response.status_code == 200
    assert "ai-gateway admin" in response.text


def test_create_and_delete_client(tmp_path, model_mock):
    client, settings = make(tmp_path, model_mock)
    login(client)
    response = client.post("/admin/api/clients", headers=STATE,
                           json={"name": "openwebui", "scopes": ["model"],
                                 "models": ["go-chat"], "projects": []})
    assert response.status_code == 200
    body = response.json()
    assert body["token"].startswith("sk-")
    assert "/v1" in body["base_url"]
    # token is stored for later display, but never listed
    shown = client.get("/admin/api/clients/openwebui/token").json()
    assert shown["visible"] is True and shown["token"] == body["token"]
    setup = client.get("/admin/api/clients/openwebui/setup").json()
    assert setup["base_url"].endswith("/v1") and setup["token"] == body["token"]
    assert setup["token_visible"] is True and setup["scopes"] == ["model"]
    assert setup["models"] == ["go-chat"] and setup["projects"] == []
    assert setup["available"]["chat"] == ["go-chat"]
    assert setup["available"]["rerank"] == [] and setup["available"]["agents"] == []
    listed = client.get("/admin/api/clients").json()["clients"]
    assert listed[0]["name"] == "openwebui"
    assert "token" not in listed[0]
    assert client.delete("/admin/api/clients/openwebui", headers=STATE).status_code == 200


def test_update_client_fields_rename_and_validation(tmp_path, model_mock):
    client, settings = make(tmp_path, model_mock)
    login(client)
    r = client.post("/admin/api/clients", headers=STATE,
                    json={"name": "openwebui", "scopes": ["model"],
                          "models": ["go-chat"], "projects": []})
    assert r.status_code == 200
    r = client.patch("/admin/api/clients/openwebui", headers=STATE,
                     json={"name": "openwebui2", "scopes": ["model", "agent"],
                           "models": ["*"], "projects": ["alpha"], "disabled": True})
    assert r.status_code == 200 and r.json()["name"] == "openwebui2"
    listed = {c["name"]: c for c in client.get("/admin/api/clients").json()["clients"]}
    c = listed["openwebui2"]
    assert c["scopes"] == ["model", "agent"] and c["models"] == ["*"]
    assert c["projects"] == ["alpha"] and c["disabled"] is True
    assert client.get("/admin/api/clients/openwebui2/token").json()["token"].startswith("sk-")

    assert client.patch("/admin/api/clients/openwebui2", headers=STATE,
                        json={"scopes": ["nope"]}).status_code == 400
    client.post("/admin/api/clients", headers=STATE, json={"name": "other", "scopes": ["model"]})
    assert client.patch("/admin/api/clients/openwebui2", headers=STATE,
                        json={"name": "other"}).status_code == 409


def test_rotate_and_set_client_token(tmp_path, model_mock):
    import time

    client, settings = make(tmp_path, model_mock)
    login(client)
    r = client.post("/admin/api/clients", headers=STATE,
                    json={"name": "rot", "scopes": ["model"], "models": ["*"], "projects": []})
    old = r.json()["token"]
    assert client.get("/v1/models", headers={"Authorization": f"Bearer {old}"}).status_code == 200

    r = client.post("/admin/api/clients/rot/rotate", headers=STATE, json={})
    assert r.status_code == 200
    new = r.json()["token"]
    assert new != old
    assert client.get("/admin/api/clients/rot/token").json()["token"] == new
    time.sleep(0.02)
    assert client.get("/v1/models", headers={"Authorization": f"Bearer {old}"}).status_code == 401
    assert client.get("/v1/models", headers={"Authorization": f"Bearer {new}"}).status_code == 200

    assert client.patch("/admin/api/clients/rot", headers=STATE,
                        json={"token": "my-custom-token"}).status_code == 200
    time.sleep(0.02)
    assert client.get("/v1/models", headers={"Authorization": f"Bearer {new}"}).status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer my-custom-token"}).status_code == 200
    assert client.get("/admin/api/clients/rot/token").json()["token"] == "my-custom-token"


def test_hashed_client_token_not_visible_and_rotates(tmp_path, model_mock):
    client, settings = make(tmp_path, model_mock)
    login(client)
    data = {"clients": []}
    if settings.clients_path.exists():
        data = yaml.safe_load(settings.clients_path.read_text(encoding="utf-8")) or {"clients": []}
    data["clients"].append({"name": "hashed", "token_hash": hash_token("secret-token"),
                            "scopes": ["model"], "models": ["*"], "projects": []})
    settings.clients_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    r = client.get("/admin/api/clients/hashed/token").json()
    assert r["visible"] is False and r["token"] is None and r["reason"] == "token_hash_only"
    setup = client.get("/admin/api/clients/hashed/setup").json()
    assert setup["token"] is None and setup["token_visible"] is False
    assert client.get("/v1/models", headers={"Authorization": "Bearer secret-token"}).status_code == 200

    r = client.post("/admin/api/clients/hashed/rotate", headers=STATE, json={})
    new = r.json()["token"]
    assert client.get("/admin/api/clients/hashed/token").json()["token"] == new


def test_state_change_requires_header(tmp_path, model_mock):
    client, _ = make(tmp_path, model_mock)
    login(client)
    response = client.post("/admin/api/clients", json={"name": "x"})
    assert response.status_code == 403


def test_providers_validation(tmp_path, model_mock):
    client, settings = make(tmp_path, model_mock)
    login(client)
    bad = client.put("/admin/api/providers", headers=STATE, json={"content": "a: [unclosed"})
    assert bad.status_code == 400
    good = client.put("/admin/api/providers", headers=STATE, json={"content": "model_list: []\n"})
    assert good.status_code == 200
    assert "model_list" in (tmp_path / "providers.yaml").read_text()


def test_env_rejects_inline_comment(tmp_path, model_mock):
    client, settings = make(tmp_path, model_mock)
    login(client)
    bad = client.put("/admin/api/litellm-env", headers=STATE,
                     json={"content": "KEY='v'   # inline\n"})
    assert bad.status_code == 400
    good = client.put("/admin/api/litellm-env", headers=STATE,
                      json={"content": "# comment\nKEY='v'\n"})
    assert good.status_code == 200


def test_registry_validation(tmp_path, model_mock):
    client, settings = make(tmp_path, model_mock)
    login(client)
    bad = client.put("/admin/api/registry", headers=STATE, json={"content": "foo: bar\n"})
    assert bad.status_code == 400
    valid = "model_backends:\n  local: {url: 'http://x/v1', models: [m1]}\n"
    good = client.put("/admin/api/registry", headers=STATE, json={"content": valid})
    assert good.status_code == 200


def test_restart_unknown_service(tmp_path, model_mock):
    client, _ = make(tmp_path, model_mock)
    login(client)
    response = client.post("/admin/api/restart", headers=STATE, json={"service": "nope"})
    assert response.status_code == 400


def test_agent_model_test(tmp_path, model_mock):
    client, _ = make(tmp_path, model_mock)
    login(client)
    response = client.post("/admin/api/models/test", headers=STATE,
                           json={"model": "oc:alpha", "prompt": "hi"})
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True and body["content"] == "Hallo"


PROVIDERS = """model_list:
  - model_name: go-chat
    litellm_params:
      model: opencode_go/deepseek-v4.1-flash
      api_key: os.environ/OPENCODE_GO_API_KEY
  - model_name: emb
    litellm_params:
      model: ollama/qwen3-embedding:8b
      api_base: os.environ/OLLAMA_BASE_URL
    model_info:
      mode: embedding
general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
"""


def test_structured_providers_get_and_put(tmp_path, model_mock):
    client, settings = make(tmp_path, model_mock)
    (tmp_path / "providers.yaml").write_text(PROVIDERS, encoding="utf-8")
    login(client)
    data = client.get("/admin/api/providers/structured").json()
    by = {m["model_name"]: m for m in data["models"]}
    assert by["go-chat"]["api_key_env"] == "OPENCODE_GO_API_KEY"
    assert by["emb"]["mode"] == "embedding" and by["emb"]["api_base_env"] == "OLLAMA_BASE_URL"
    assert "general_settings" in data

    data["models"].append({"model_name": "new-model", "provider_model": "openai/gpt-4o",
                           "api_key_env": "OPENAI_API_KEY", "api_base_env": "",
                           "mode": "", "extra": {}})
    response = client.put("/admin/api/providers/structured", headers=STATE,
                          json={"models": data["models"],
                                "general_settings": data["general_settings"],
                                "litellm_settings": data["litellm_settings"]})
    assert response.status_code == 200
    text = (tmp_path / "providers.yaml").read_text()
    assert "new-model" in text and "general_settings" in text and "os.environ/OPENAI_API_KEY" in text


def test_structured_providers_validation(tmp_path, model_mock):
    client, _ = make(tmp_path, model_mock)
    login(client)
    bad = client.put("/admin/api/providers/structured", headers=STATE,
                     json={"models": [{"model_name": "x"}]})
    assert bad.status_code == 400
    dup = client.put("/admin/api/providers/structured", headers=STATE,
                     json={"models": [{"model_name": "a", "provider_model": "openai/a"},
                                      {"model_name": "a", "provider_model": "openai/b"}]})
    assert dup.status_code == 400


def test_env_keys_names_only(tmp_path, model_mock):
    client, _ = make(tmp_path, model_mock)
    login(client)
    keys = client.get("/admin/api/env-keys").json()["keys"]
    assert "OPENCODE_GO_API_KEY" in keys
    assert not any("=" in k for k in keys)


def test_provider_settings_get_put(tmp_path, model_mock):
    client, settings = make(tmp_path, model_mock)
    login(client)
    data = client.get("/admin/api/provider-settings").json()
    by = {p["name"]: p for p in data["providers"]}
    assert "testp" in by
    assert by["ollamax"]["resolved_base"] == "http://ollama.local:11434/v1"
    providers = data["providers"] + [{"name": "neu", "prefix": "openai", "api_key_env": "OPENAI_API_KEY", "discovery": "openai"}]
    response = client.put("/admin/api/provider-settings", headers=STATE, json={"providers": providers})
    assert response.status_code == 200
    assert "neu" in settings.provider_settings_path.read_text()


def test_provider_apply_adds_model_and_registry(tmp_path, model_mock):
    client, settings = make(tmp_path, model_mock)
    login(client)
    response = client.post("/admin/api/provider-apply", headers=STATE,
                           json={"name": "testp", "models": ["gpt-4o"], "mode": "chat"})
    assert response.status_code == 200
    body = response.json()
    assert body["added"] == ["gpt-4o"]
    providers = (tmp_path / "providers.yaml").read_text()
    assert "model_name: gpt-4o" in providers and "openai/gpt-4o" in providers
    gateway = (tmp_path / "gateway.yaml").read_text()
    assert "gpt-4o" in gateway


def test_provider_apply_skips_existing(tmp_path, model_mock):
    client, _ = make(tmp_path, model_mock)
    login(client)
    first = client.post("/admin/api/provider-apply", headers=STATE,
                        json={"name": "testp", "models": ["gpt-4o"], "mode": "chat"})
    assert first.json()["added"] == ["gpt-4o"]
    second = client.post("/admin/api/provider-apply", headers=STATE,
                         json={"name": "testp", "models": ["gpt-4o"], "mode": "chat"})
    assert second.json()["added"] == []


def test_provider_settings_rejects_invalid_discovery(tmp_path, model_mock):
    client, _ = make(tmp_path, model_mock)
    login(client)
    bad = client.put("/admin/api/provider-settings", headers=STATE,
                     json={"providers": [{"name": "x", "prefix": "openai", "discovery": "bogus"}]})
    assert bad.status_code == 400
    ok = client.put("/admin/api/provider-settings", headers=STATE,
                    json={"providers": [{"name": "tei", "prefix": "openai", "discovery": "tei",
                                         "base_env": "OLLAMA_OPENAI_BASE_URL"}]})
    assert ok.status_code == 200


def test_provider_apply_tei_embedding(tmp_path, model_mock):
    client, settings = make(tmp_path, model_mock)
    login(client)
    # configure a TEI provider
    assert client.put("/admin/api/provider-settings", headers=STATE, json={"providers": [
        {"name": "tei", "prefix": "openai", "discovery": "tei", "base": "http://tei.local:8081/"}
    ]}).status_code == 200
    response = client.post("/admin/api/provider-apply", headers=STATE,
                           json={"name": "tei", "models": ["org/model-x"], "mode": "chat"})
    assert response.status_code == 200
    assert response.json()["added"] == ["org/model-x"]
    providers = (tmp_path / "providers.yaml").read_text()
    assert "openai/org/model-x" in providers
    assert "api_base: http://tei.local:8081/v1" in providers
    assert "mode: embedding" in providers
    gateway = (tmp_path / "gateway.yaml").read_text()
    assert "org/model-x" in gateway


def test_provider_settings_convention_and_suggestion(tmp_path, model_mock):
    client, _ = make(tmp_path, model_mock)
    login(client)
    providers = [{"name": "my-cloud", "prefix": "openai", "discovery": "openai"}]
    assert client.put("/admin/api/provider-settings", headers=STATE, json={"providers": providers}).status_code == 200
    data = client.get("/admin/api/provider-settings").json()["providers"][0]
    assert data["key_env_effective"] == "MY_CLOUD_API_KEY"
    assert data["base_env_effective"] == "MY_CLOUD_BASE_URL"
    assert data["api_key_env_override"] == "MY_CLOUD_API_KEY"
    assert data["suggestion"] == "https://api.openai.com/v1"
    assert data["resolved_base"] == "https://api.openai.com/v1"


def test_provider_settings_writethrough_base_env(tmp_path, model_mock):
    client, settings = make(tmp_path, model_mock)
    login(client)
    providers = [{"name": "myprov", "prefix": "openai", "discovery": "openai",
                  "api_key_env": "MYPROV_API_KEY", "base_env": "MYPROV_BASE_URL",
                  "base": "http://myprov.local/v1", "apply_base": True}]
    assert client.put("/admin/api/provider-settings", headers=STATE, json={"providers": providers}).status_code == 200
    env_text = settings.litellm_env_path.read_text()
    assert "MYPROV_BASE_URL='http://myprov.local/v1'" in env_text


def test_apply_base_flag(tmp_path, model_mock):
    client, settings = make(tmp_path, model_mock)
    login(client)
    # cloud provider with apply_base=false -> no api_base in model entry
    client.put("/admin/api/provider-settings", headers=STATE, json={"providers": [
        {"name": "cloud", "prefix": "openai", "discovery": "openai", "api_key_env": "OPENAI_API_KEY",
         "base_env": "", "base": "https://api.openai.com/v1", "apply_base": False}
    ]})
    client.post("/admin/api/provider-apply", headers=STATE,
                json={"name": "cloud", "models": ["gpt-x"], "mode": "chat"})
    text = (tmp_path / "providers.yaml").read_text()
    entry = text.split("model_name: gpt-x", 1)[1].split("- model_name:", 1)[0]
    assert "api_base" not in entry


def test_provider_token_writethrough_not_stored(tmp_path, model_mock):
    client, settings = make(tmp_path, model_mock)
    login(client)
    providers = [{"name": "tokp", "prefix": "openai", "discovery": "openai",
                  "api_key_env": "TOKP_API_KEY", "base_env": "TOKP_BASE_URL",
                  "base": "http://tokp.local/v1", "apply_base": True, "token": "sk-secret"}]
    assert client.put("/admin/api/provider-settings", headers=STATE, json={"providers": providers}).status_code == 200
    assert "TOKP_API_KEY='sk-secret'" in settings.litellm_env_path.read_text()
    assert "sk-secret" not in settings.provider_settings_path.read_text()
    listed = client.get("/admin/api/provider-settings").json()["providers"][0]
    assert listed["key_value"] == "sk-secret"


def test_provider_key_value_and_mode(tmp_path, model_mock):
    client, settings = make(tmp_path, model_mock)
    login(client)
    providers = [{"name": "kp", "prefix": "openai", "discovery": "openai",
                  "api_key_env": "KP_API_KEY", "base_env": "KP_BASE_URL",
                  "base": "http://kp.local/v1", "apply_base": True, "mode": "agent",
                  "token": "sk-kp"}]
    assert client.put("/admin/api/provider-settings", headers=STATE, json={"providers": providers}).status_code == 200
    listed = client.get("/admin/api/provider-settings").json()["providers"][0]
    assert listed["key_value"] == "sk-kp"
    assert listed["mode"] == "agent"
    assert "sk-kp" not in settings.provider_settings_path.read_text()


def test_agent_provider_discovery_and_projects(tmp_path, model_mock):
    client, _ = make(tmp_path, model_mock)
    login(client)
    providers = [{"name": "agentp", "prefix": "opencode", "mode": "agent", "discovery": "none",
                  "base": "http://127.0.0.1:65535", "api_key_env": "", "base_env": ""}]
    assert client.put("/admin/api/provider-settings", headers=STATE, json={"providers": providers}).status_code == 200
    data = client.post("/admin/api/provider-models", headers=STATE, json={"name": "agentp"}).json()
    assert data["ok"] is True and data["models"] == []
    assert any(p["name"] == "alpha" for p in data["projects"])
    applied = client.post("/admin/api/provider-apply", headers=STATE,
                          json={"name": "agentp", "projects": ["alpha", "nope"]}).json()
    assert applied["mode"] == "agent"
    assert applied["verified"] == ["alpha"] and applied["missing"] == ["nope"]
    gw = yaml.safe_load((tmp_path / "gateway.yaml").read_text())
    assert list(gw["agents"]["projects"].keys()) == ["alpha"]


def test_apply_auto_embedding_and_skip_rerank(tmp_path, model_mock):
    client, settings = make(tmp_path, model_mock)
    login(client)
    client.put("/admin/api/provider-settings", headers=STATE, json={"providers": [
        {"name": "auto", "prefix": "openai", "discovery": "openai", "api_key_env": "OPENAI_API_KEY",
         "base_env": "", "base": "https://api.openai.com/v1", "apply_base": False}
    ]})
    r = client.post("/admin/api/provider-apply", headers=STATE,
                    json={"name": "auto", "models": ["text-embedding-3-small", "gpt-x", "bge-reranker-large"]})
    body = r.json()
    assert "text-embedding-3-small" in body["embedding"]
    assert body["skipped_rerank"] == ["bge-reranker-large"]
    providers = (tmp_path / "providers.yaml").read_text()
    assert "mode: embedding" in providers


def test_structured_mode_override_syncs_gateway(tmp_path, model_mock):
    client, settings = make(tmp_path, model_mock)
    login(client)
    base_models = [
        {"model_name": "go-chat", "provider_model": "opencode_go/deepseek-v4.1-flash", "mode": ""},
        {"model_name": "embed-x", "provider_model": "openai/embed-x", "mode": "embedding"},
    ]
    r = client.put("/admin/api/providers/structured", headers=STATE,
                   json={"models": base_models, "general_settings": {}, "litellm_settings": {}})
    assert r.status_code == 200
    gw = yaml.safe_load((tmp_path / "gateway.yaml").read_text())
    assert "embed-x" in gw["embedding_models"] and "go-chat" not in gw["embedding_models"]
    # override embed-x -> chat
    base_models[1]["mode"] = ""
    client.put("/admin/api/providers/structured", headers=STATE,
               json={"models": base_models, "general_settings": {}, "litellm_settings": {}})
    gw = yaml.safe_load((tmp_path / "gateway.yaml").read_text())
    assert "embed-x" not in gw["embedding_models"]


def test_agents_get_and_put(tmp_path, model_mock):
    client, settings = make(tmp_path, model_mock)
    login(client)
    data = client.get("/admin/api/agents").json()
    assert "main" in data["servers"] and data["projects"][0]["name"] == "alpha"
    payload = {"servers": {"main": "http://127.0.0.1:4096", "lab": "http://127.0.0.1:4097"},
               "projects": [{"name": "alpha", "server": "main", "directory": "/remote/alpha"},
                            {"name": "pr", "server": "lab", "directory": "/remote/pr"}]}
    assert client.put("/admin/api/agents", headers=STATE, json=payload).status_code == 200
    data = client.get("/admin/api/agents").json()
    assert {p["name"] for p in data["projects"]} == {"alpha", "pr"}
    assert data["servers"]["lab"] == "http://127.0.0.1:4097"
    gw = yaml.safe_load(settings.gateway_path.read_text())
    assert gw["agents"]["projects"]["pr"]["server"] == "lab"


def test_agents_validation(tmp_path, model_mock):
    client, _ = make(tmp_path, model_mock)
    login(client)
    bad = client.put("/admin/api/agents", headers=STATE,
                     json={"servers": {"main": "http://x"}, "projects": [{"name": "p", "server": "nope", "directory": "/d"}]})
    assert bad.status_code == 400
    dup = client.put("/admin/api/agents", headers=STATE,
                     json={"servers": {"main": "http://x"}, "projects": [
                         {"name": "p", "server": "main", "directory": "/a"},
                         {"name": "p", "server": "main", "directory": "/b"}]})
    assert dup.status_code == 400


def test_agent_apply_new_project_object(tmp_path, model_mock):
    client, settings = make(tmp_path, model_mock)
    login(client)
    client.put("/admin/api/provider-settings", headers=STATE, json={"providers": [
        {"name": "agentp", "prefix": "opencode", "mode": "agent", "discovery": "none",
         "base": "http://127.0.0.1:4096", "api_key_env": "", "base_env": ""}]})
    r = client.post("/admin/api/provider-apply", headers=STATE, json={"name": "agentp", "projects": [
        {"name": "neu", "server": "main", "directory": "/remote/neu"}]})
    assert r.status_code == 200 and r.json()["verified"] == ["neu"]
    gw = yaml.safe_load(settings.gateway_path.read_text())
    assert gw["agents"]["projects"]["neu"]["directory"] == "/remote/neu"


def test_overview_and_models_reflect_config(tmp_path, model_mock):
    client, settings = make(tmp_path, model_mock)
    (tmp_path / "providers.yaml").write_text(
        "model_list:\n"
        "  - model_name: go-chat\n    litellm_params: {model: opencode_go/deepseek-v4.1-flash, api_key: os.environ/OPENCODE_GO_API_KEY}\n"
        "  - model_name: emb-x\n    litellm_params: {model: ollama/emb-x, api_base: os.environ/OLLAMA_BASE_URL}\n"
        "    model_info: {mode: embedding}\n", encoding="utf-8")
    login(client)
    ov = client.get("/admin/api/overview").json()
    assert ov["chat_models"] == 1 and ov["embedding_models"] == ["emb-x"]
    assert any(a["name"] == "alpha" for a in ov["agents"])
    g = ov["gateway"]
    assert g["name"] == "ai-gateway"
    assert g["base_url"].endswith("/v1") and g["admin_url"].endswith("/admin")
    assert g["health_url"].endswith("/health")
    assert any(e["path"] == "/v1/chat/completions" for e in g["endpoints"])
    assert any(b["name"] == "litellm" for b in g["backends"])
    assert any(s["name"] == "main" for s in g["agent_servers"])
    m = client.get("/admin/api/models").json()
    assert [c["id"] for c in m["chat"]] == ["go-chat"]
    assert [e["id"] for e in m["embeddings"]] == ["emb-x"]
    assert any(a["id"] == "oc:alpha" for a in m["agents"])


def test_provider_presets_present(tmp_path, model_mock):
    client, _ = make(tmp_path, model_mock)
    login(client)
    data = client.get("/admin/api/provider-settings").json()
    labels = [p["label"] for p in data["presets"]]
    assert "OpenAI" in labels and any("Manuell" in l for l in labels)


def test_models_show_provider(tmp_path, model_mock):
    client, _ = make(tmp_path, model_mock)
    (tmp_path / "providers.yaml").write_text(
        "model_list:\n  - model_name: go-chat\n    litellm_params: {model: opencode_go/deepseek-v4.1-flash, api_key: os.environ/OPENCODE_GO_API_KEY}\n",
        encoding="utf-8")
    login(client)
    client.put("/admin/api/provider-settings", headers=STATE, json={"providers": [
        {"name": "ocg", "prefix": "opencode_go", "api_key_env": "OPENCODE_GO_API_KEY", "base_env": "", "base": "https://opencode.ai/inference/go/openai", "apply_base": False, "mode": "chat"}]})
    m = client.get("/admin/api/models").json()
    assert m["chat"][0]["provider"] == "ocg"
    assert m["chat"][0]["provider_type"] == "opencode_go"


def test_model_test_chat_type(tmp_path, model_mock):
    client, _ = make(tmp_path, model_mock)
    (tmp_path / "providers.yaml").write_text(
        "model_list:\n  - model_name: go-chat\n    litellm_params: {model: opencode_go/deepseek-v4.1-flash, api_key: os.environ/OPENCODE_GO_API_KEY}\n",
        encoding="utf-8")
    login(client)
    r = client.post("/admin/api/models/test", headers=STATE,
                    json={"model": "go-chat", "prompt": "Antworte exakt mit: PONG"}).json()
    assert r["ok"] and r["type"] == "chat" and r["content"] == "PONG"


def test_model_test_embedding_type(tmp_path, model_mock):
    client, settings = make(tmp_path, model_mock)
    (tmp_path / "providers.yaml").write_text(
        "model_list:\n  - model_name: emb-x\n    litellm_params: {model: ollama/emb-x, api_base: os.environ/OLLAMA_BASE_URL}\n    model_info: {mode: embedding}\n",
        encoding="utf-8")
    settings.gateway_path.write_text(
        "model_backends:\n  litellm: {url: 'http://127.0.0.1:4001/v1', token_env: LITELLM_MASTER_KEY, models: [emb-x]}\n",
        encoding="utf-8")
    login(client)
    r = client.post("/admin/api/models/test", headers=STATE,
                    json={"model": "emb-x", "prompt": "hallo"}).json()
    assert r["ok"] and r["type"] == "embedding" and r["dim"] == 3


def test_provider_apply_rerank_and_admin_api(tmp_path, model_mock):
    client, settings = make(tmp_path, model_mock)
    login(client)
    providers = client.get("/admin/api/provider-settings").json()["providers"]
    providers.append({"name": "tei-reranker", "prefix": "openai", "discovery": "tei",
                      "base": "http://tei:8082", "mode": "rerank",
                      "api_key_env": "", "base_env": ""})
    assert client.put("/admin/api/provider-settings", headers=STATE,
                      json={"providers": providers}).status_code == 200
    r = client.post("/admin/api/provider-apply", headers=STATE,
                    json={"name": "tei-reranker", "models": ["bge-rerank-2"], "projects": []})
    assert r.status_code == 200 and r.json()["mode"] == "rerank"
    assert r.json()["added"] == ["bge-rerank-2"]
    gw = yaml.safe_load(settings.gateway_path.read_text(encoding="utf-8"))
    assert gw["rerank_models"]["bge-rerank-2"]["base"] == "http://tei:8082"

    listing = {m["name"] for m in client.get("/admin/api/rerank").json()["models"]}
    assert {"bge-rerank", "bge-rerank-2"} <= listing
    assert client.put("/admin/api/rerank", headers=STATE,
                      json={"models": [{"name": "x", "base": "http://x"}]}).status_code == 200
    gw = yaml.safe_load(settings.gateway_path.read_text(encoding="utf-8"))
    assert list(gw["rerank_models"]) == ["x"]
    assert client.get("/admin/api/overview").json()["rerank_models"][0]["name"] == "x"
    assert any(m["id"] == "x" for m in client.get("/admin/api/models").json()["rerank"])


def test_model_test_rerank(tmp_path, model_mock):
    client, _ = make(tmp_path, model_mock)
    login(client)
    r = client.post("/admin/api/models/test", headers=STATE,
                    json={"model": "bge-rerank",
                          "prompt": "France?\nParis is the capital of France.\nBerlin is the capital of Germany."})
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] and body["type"] == "rerank"
    assert body["query"] == "France?"
    assert [x["index"] for x in body["results"]] == [0, 1]
    assert body["results"][0]["document"].startswith("Paris")


def test_client_sessions_update_and_validation(tmp_path, model_mock):
    client, settings = make(tmp_path, model_mock)
    login(client)
    r = client.post("/admin/api/clients", headers=STATE,
                    json={"name": "sess", "scopes": ["agent"], "models": [],
                          "projects": ["alpha"], "sessions": {"alpha": ["ses_a"]}})
    assert r.status_code == 200
    listed = {c["name"]: c for c in client.get("/admin/api/clients").json()["clients"]}
    assert listed["sess"]["sessions"] == {"alpha": ["ses_a"]}
    setup = client.get("/admin/api/clients/sess/setup").json()
    assert setup["available"]["agents"] == ["oc:alpha#ses_a"]

    bad = client.patch("/admin/api/clients/sess", headers=STATE,
                       json={"sessions": {"beta": ["ses_x"]}})
    assert bad.status_code == 400
    bad = client.patch("/admin/api/clients/sess", headers=STATE,
                       json={"sessions": {"alpha": "ses_a"}})
    assert bad.status_code == 400

    ok = client.patch("/admin/api/clients/sess", headers=STATE,
                      json={"sessions": {"alpha": ["ses_a", "ses_b"]}})
    assert ok.status_code == 200
    assert client.get("/admin/api/clients/sess/token").json()["visible"] is True
    listed = {c["name"]: c for c in client.get("/admin/api/clients").json()["clients"]}
    assert listed["sess"]["sessions"] == {"alpha": ["ses_a", "ses_b"]}
    setup = client.get("/admin/api/clients/sess/setup").json()
    assert set(setup["available"]["agents"]) == {"oc:alpha#ses_a", "oc:alpha#ses_b"}

    # removing the project drops its session restriction
    assert client.patch("/admin/api/clients/sess", headers=STATE,
                        json={"projects": ["beta"]}).status_code == 200
    listed = {c["name"]: c for c in client.get("/admin/api/clients").json()["clients"]}
    assert listed["sess"]["sessions"] == {}
    assert client.get("/admin/api/clients/sess/setup").json()["available"]["agents"] == []


def test_project_sessions_endpoint(tmp_path, model_mock):
    client, _ = make(tmp_path, model_mock)
    login(client)
    r = client.get("/admin/api/projects/alpha/sessions")
    assert r.status_code == 200
    body = r.json()
    assert body["project"] == "alpha" and body["directory"] == "/remote/alpha"
    assert [s["id"] for s in body["sessions"]] == ["ses_b", "ses_a"]
    assert client.get("/admin/api/projects/nope/sessions").status_code == 404


class ErrorModel:
    def __init__(self):
        self.transport = httpx.MockTransport(
            lambda request: httpx.Response(
                402, json={"error": {"message": "Insufficient credits.", "code": 402}}))


def test_model_test_surfaces_upstream_detail(tmp_path):
    client, _ = make(tmp_path, ErrorModel())
    login(client)
    r = client.post("/admin/api/models/test", headers=STATE,
                    json={"model": "go-chat", "prompt": "PONG"})
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is False
    assert body["error"] == "upstream_rejected"
    assert body["status"] == 400
    assert "402" in body["detail"] and "Insufficient credits" in body["detail"]


def test_client_setup_available_models(tmp_path, model_mock):
    client, _ = make(tmp_path, model_mock)
    login(client)
    r = client.post("/admin/api/clients", headers=STATE,
                    json={"name": "all", "scopes": ["model", "agent"], "models": ["*"],
                          "projects": ["*"]})
    assert r.status_code == 200
    setup = client.get("/admin/api/clients/all/setup").json()
    assert setup["available"]["chat"] == ["go-chat"]
    assert setup["available"]["rerank"] == ["bge-rerank"]
    assert setup["available"]["agents"] == ["oc:alpha"]
    assert setup["available"]["embeddings"] == []


def test_clients_raw_editor(tmp_path, model_mock):
    import time

    client, _ = make(tmp_path, model_mock)
    login(client)
    assert client.get("/admin/api/clients-raw").status_code == 200
    assert client.put("/admin/api/clients-raw", headers=STATE,
                      json={"content": "clients: [\n"}).status_code == 400
    assert client.put("/admin/api/clients-raw", headers=STATE,
                      json={"content": "clients: nope\n"}).status_code == 400
    missing_token = "clients:\n  - name: x\n    scopes: [model]\n"
    assert client.put("/admin/api/clients-raw", headers=STATE,
                      json={"content": missing_token}).status_code == 400

    good = ("clients:\n"
            "  - name: raw\n"
            "    token: raw-token\n"
            "    scopes: [model]\n"
            "    models: [\"*\"]\n"
            "    projects: []\n")
    assert client.put("/admin/api/clients-raw", headers=STATE,
                      json={"content": good}).status_code == 200
    listed = {c["name"]: c for c in client.get("/admin/api/clients").json()["clients"]}
    assert "raw" in listed
    time.sleep(0.02)
    assert client.get("/v1/models", headers={"Authorization": "Bearer raw-token"}).status_code == 200

    duplicate = ("clients:\n"
                 "  - name: dup\n    token: a\n"
                 "  - name: dup\n    token: b\n")
    assert client.put("/admin/api/clients-raw", headers=STATE,
                      json={"content": duplicate}).status_code == 400


def test_model_info_chat_agent_rerank(tmp_path, model_mock):
    client, _ = make(tmp_path, model_mock)
    login(client)
    r = client.post("/admin/api/models/info", headers=STATE, json={"model": "go-chat"})
    assert r.status_code == 200
    body = r.json()
    info = body["info"]
    assert body["type"] == "chat"
    assert info["provider"] == "openai" and info["upstream_model"] == "openai/gpt-test"
    assert info["max_input_tokens"] == 128000
    assert info["capabilities"]["vision"] is True and info["capabilities"]["tools"] is True
    assert info["pricing"]["input_per_million"] == 1.0
    assert info["pricing"]["output_per_million"] == 2.0
    assert info["pricing"]["free"] is False

    agent = client.post("/admin/api/models/info", headers=STATE,
                        json={"model": "oc:alpha"}).json()
    assert agent["type"] == "agent" and agent["info"]["project"] == "alpha"
    assert agent["info"]["directory"] == "/remote/alpha"

    rerank = client.post("/admin/api/models/info", headers=STATE,
                         json={"model": "bge-rerank"}).json()
    assert rerank["type"] == "rerank"
    assert rerank["info"]["base"] == "http://tei-rerank"

    assert client.post("/admin/api/models/info", headers=STATE,
                       json={"model": "nope"}).status_code == 404


def test_model_info_ollama_context(tmp_path, model_mock):
    client, settings = make(tmp_path, model_mock)
    login(client)
    gw = yaml.safe_load(settings.gateway_path.read_text(encoding="utf-8"))
    gw["model_backends"]["litellm"]["models"].append("qwen3-8b")
    settings.gateway_path.write_text(yaml.safe_dump(gw, sort_keys=False), encoding="utf-8")
    r = client.post("/admin/api/models/info", headers=STATE, json={"model": "qwen3-8b"})
    assert r.status_code == 200
    info = r.json()["info"]
    assert info["provider"] == "ollama" and info["ollama_model"] == "qwen3:8b"
    assert info["context_length"] == 40960
    assert info["max_input_tokens"] == 40960
    assert info["max_output_tokens"] == 40960
    assert info["max_tokens"] == 40960
    assert info["capabilities"]["tools"] is True
    assert info["capabilities"]["reasoning"] is True
    assert info["ollama_details"]["parameter_size"] == "8.2B"
    assert info["embedding_dimensions"] == 4096
    assert info["pricing"]["free"] is True


def test_change_admin_password(tmp_path, model_mock):
    import stat

    client, settings = make(tmp_path, model_mock)
    login(client)
    bad = client.post("/admin/api/admin-password", headers=STATE,
                      json={"current_password": "wrong", "new_password": "new-password-123",
                            "confirm_password": "new-password-123"})
    assert bad.status_code == 403
    short = client.post("/admin/api/admin-password", headers=STATE,
                        json={"current_password": PW, "new_password": "short",
                              "confirm_password": "short"})
    assert short.status_code == 400
    mismatch = client.post("/admin/api/admin-password", headers=STATE,
                           json={"current_password": PW, "new_password": "new-password-123",
                                 "confirm_password": "different-123"})
    assert mismatch.status_code == 400

    settings.gateway_env_path.write_text("ADMIN_PASSWORD=legacy\nADMIN_SESSION_SECRET=s\n",
                                         encoding="utf-8")
    ok = client.post("/admin/api/admin-password", headers=STATE,
                     json={"current_password": PW, "new_password": "new-password-123",
                           "confirm_password": "new-password-123"})
    assert ok.status_code == 200 and ok.json()["restart_required"] is False
    env_text = settings.gateway_env_path.read_text(encoding="utf-8")
    expected = "sha256:" + hashlib.sha256(b"new-password-123").hexdigest()
    assert f"ADMIN_PASSWORD_HASH={expected}" in env_text
    assert "ADMIN_PASSWORD=" not in "\n".join(
        line for line in env_text.splitlines() if not line.startswith("ADMIN_PASSWORD_HASH="))
    assert "ADMIN_SESSION_SECRET=s" in env_text
    password_file = settings.gateway_env_path.parent / "admin-password.txt"
    assert password_file.read_text(encoding="utf-8").strip() == "new-password-123"
    assert stat.S_IMODE(password_file.stat().st_mode) == 0o600

    client.post("/admin/api/logout")
    assert client.post("/admin/api/login", json={"password": PW}).status_code == 401
    assert client.post("/admin/api/login", json={"password": "new-password-123"}).status_code == 200


def test_restart_supervisor_mode(tmp_path, model_mock, monkeypatch):
    import time

    client, _ = make(tmp_path, model_mock)
    login(client)
    calls = []
    monkeypatch.setenv("AI_GATEWAY_RESTART_MODE", "supervisor")
    monkeypatch.setenv("AI_GATEWAY_SUPERVISOR_CONFIG", "/app/deploy/docker/supervisord.conf")
    monkeypatch.setattr("app.admin.subprocess.run",
                        lambda cmd, **kwargs: calls.append(cmd))
    r = client.post("/admin/api/restart", headers=STATE, json={"service": "litellm"})
    assert r.status_code == 200
    time.sleep(1.2)
    assert any(cmd and cmd[0] == "supervisorctl" and "litellm" in cmd for cmd in calls)


def test_restart_supervisor_gateway_helper(tmp_path, model_mock, monkeypatch):
    import time

    client, _ = make(tmp_path, model_mock)
    login(client)
    calls = []
    monkeypatch.setenv("AI_GATEWAY_RESTART_MODE", "supervisor")
    monkeypatch.setenv("AI_GATEWAY_SUPERVISOR_CONFIG", "/app/deploy/docker/supervisord.conf")
    monkeypatch.setattr("app.admin.subprocess.Popen",
                        lambda cmd, **kwargs: calls.append(cmd))
    r = client.post("/admin/api/restart", headers=STATE, json={"service": "app"})
    assert r.status_code == 200
    time.sleep(1.2)
    assert any(cmd and cmd[0] == "sh" and "stop gateway" in cmd[2]
               and "start gateway" in cmd[2] for cmd in calls)


def _prepare_backup_secrets(settings):
    settings.gateway_env_path.write_text(
        "LITELLM_MASTER_KEY='test-master'\nADMIN_PASSWORD_HASH=sha256:x\n", encoding="utf-8")
    litellm = settings.litellm_env_path.read_text(encoding="utf-8")
    if "LITELLM_MASTER_KEY" not in litellm:
        settings.litellm_env_path.write_text("LITELLM_MASTER_KEY='test-master'\n" + litellm,
                                             encoding="utf-8")


def _zip_entries(data):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        return {name: z.read(name) for name in z.namelist()}


def test_backup_export_import_roundtrip(tmp_path, model_mock, monkeypatch):
    client, settings = make(tmp_path, model_mock)
    _prepare_backup_secrets(settings)
    login(client)
    monkeypatch.setenv("AI_GATEWAY_RESTART_MODE", "none")
    original_providers = settings.gateway_path.parent.joinpath("providers.yaml").read_text()
    r = client.post("/admin/api/backup/export", headers=STATE, json={"include_secrets": True})
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/zip"
    assert "attachment" in r.headers["content-disposition"]
    entries = _zip_entries(r.content)
    assert "manifest.json" in entries and "config/gateway.yaml" in entries
    assert ".secrets/gateway.env" in entries and ".secrets/litellm.env" in entries
    manifest = json.loads(entries["manifest.json"])
    assert manifest["includes_secrets"] is True and manifest["active_gateway_file"] == "gateway.yaml"
    assert all("sha256" in item and "size" in item for item in manifest["files"])

    # alternative Inhalt, der durch den Import wieder ersetzt wird
    settings.gateway_path.parent.joinpath("providers.yaml").write_text(
        original_providers + "\n# marker\n", encoding="utf-8")
    r = client.post("/admin/api/backup/import", headers={**STATE, "Content-Type": "application/zip"},
                    content=r.content)
    assert r.status_code == 200
    assert "config/providers.yaml" in r.json()["included"]
    assert settings.gateway_path.parent.joinpath("providers.yaml").read_text() == original_providers
    assert not settings.gateway_env_path.parent.joinpath("backups").exists()
    assert not settings.gateway_path.with_name("gateway.yaml.bak").exists()


def test_backup_export_without_secrets_and_validation(tmp_path, model_mock, monkeypatch):
    client, settings = make(tmp_path, model_mock)
    _prepare_backup_secrets(settings)
    login(client)
    monkeypatch.setenv("AI_GATEWAY_RESTART_MODE", "none")
    r = client.post("/admin/api/backup/export", headers=STATE, json={"include_secrets": False})
    assert r.status_code == 200
    entries = _zip_entries(r.content)
    assert not any(name.startswith(".secrets/") for name in entries)
    manifest = json.loads(entries["manifest.json"])
    assert manifest["includes_secrets"] is False

    secret_before = settings.gateway_env_path.read_text()
    r = client.post("/admin/api/backup/import", headers={**STATE, "Content-Type": "application/zip"},
                    content=r.content)
    assert r.status_code == 200
    assert settings.gateway_env_path.read_text() == secret_before

    assert client.post("/admin/api/backup/import", headers=STATE,
                       content=b"not a zip").status_code == 400

    valid = client.post("/admin/api/backup/export", headers=STATE,
                        json={"include_secrets": True}).content
    with zipfile.ZipFile(io.BytesIO(valid)) as src:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as dst:
            for info in src.infolist():
                dst.writestr(info, src.read(info.filename))
            dst.writestr("../evil.txt", "x")
    assert client.post("/admin/api/backup/import", headers={**STATE, "Content-Type": "application/zip"},
                       content=buf.getvalue()).status_code == 400


def test_backup_import_rollback_on_write_error(tmp_path, model_mock, monkeypatch):
    import app.admin as admin_module

    client, settings = make(tmp_path, model_mock)
    _prepare_backup_secrets(settings)
    login(client)
    monkeypatch.setenv("AI_GATEWAY_RESTART_MODE", "none")
    backup = client.post("/admin/api/backup/export", headers=STATE,
                         json={"include_secrets": True}).content
    gateway_path = settings.gateway_path
    gateway_path.write_text(gateway_path.read_text() + "\n# keep-me\n", encoding="utf-8")

    real_write = admin_module._atomic_write
    failed = {"once": False}

    def flaky(path, text, mode=0o600, backup=True):
        if path.name == "providers.yaml" and not failed["once"]:
            failed["once"] = True
            raise OSError("disk full")
        return real_write(path, text, mode, backup)

    monkeypatch.setattr(admin_module, "_atomic_write", flaky)
    r = client.post("/admin/api/backup/import", headers={**STATE, "Content-Type": "application/zip"},
                    content=backup)
    assert r.status_code == 500
    assert "# keep-me" in gateway_path.read_text()
    assert not settings.gateway_env_path.parent.joinpath("backups").exists()
