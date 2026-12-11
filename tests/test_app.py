import json

AUTH = {"Authorization": "Bearer admin-token"}
MODEL = {"Authorization": "Bearer chat-token"}
AGENT = {"Authorization": "Bearer agent-token"}
PINNED1 = {"Authorization": "Bearer pinned-one-token"}
PINNED2 = {"Authorization": "Bearer pinned-two-token"}
PINNEDM = {"Authorization": "Bearer pinned-missing-token"}


def test_auth_invalid_and_disabled(client):
    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer nope"}).status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer disabled-token"}).status_code == 401


def test_catalog_filtered_by_scope(client):
    admin = [m["id"] for m in client.get("/v1/models", headers=AUTH).json()["data"]]
    assert "qwen3-8b" in admin and "oc:alpha" in admin
    assert "qwen3-embedding" not in admin

    chat = [m["id"] for m in client.get("/v1/models", headers=MODEL).json()["data"]]
    assert "qwen3-8b" in chat and not any(x.startswith("oc:") for x in chat)

    agent = [m["id"] for m in client.get("/v1/models", headers=AGENT).json()["data"]]
    assert agent == ["oc:alpha"]
    pinned1 = [m["id"] for m in client.get("/v1/models", headers=PINNED1).json()["data"]]
    assert pinned1 == ["oc:alpha#ses_a"]
    pinned2 = [m["id"] for m in client.get("/v1/models", headers=PINNED2).json()["data"]]
    assert set(pinned2) == {"oc:alpha#ses_a", "oc:alpha#ses_b"}
    assert "bge-rerank" in admin and "bge-rerank" in chat and "bge-rerank" not in agent


def test_model_routing_and_prefix(client, model_mock):
    r = client.post("/v1/chat/completions", headers=MODEL,
                    json={"model": "kimi-k3", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200 and r.json()["host"] == "model-cloud2"
    assert model_mock.calls[-1].headers["authorization"] == "Bearer backend-secret"
    assert "x-session-id" in model_mock.calls[-1].headers

    r = client.post("/v1/chat/completions", headers=MODEL,
                    json={"model": "local/go-chat", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200 and r.json()["echo_model"] == "go-chat"


def test_ambiguous_and_unknown_model(client):
    r = client.post("/v1/chat/completions", headers=MODEL,
                    json={"model": "go-chat", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 409
    r = client.post("/v1/chat/completions", headers=MODEL,
                    json={"model": "nope", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 404


def test_scope_and_project_enforcement(client):
    r = client.post("/v1/chat/completions", headers=MODEL,
                    json={"model": "oc:alpha", "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 403 and r.json()["error"]["code"] == "scope_required:agent"
    r = client.post("/v1/chat/completions", headers=AGENT,
                    json={"model": "go-chat", "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 403 and r.json()["error"]["code"] == "scope_required:model"
    r = client.post("/v1/chat/completions", headers=AGENT,
                    json={"model": "oc:beta", "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 403 and r.json()["error"]["code"] == "project_not_allowed"


def test_agent_run(client):
    r = client.post("/v1/chat/completions", headers=AUTH,
                    json={"model": "oc:alpha", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200
    assert r.json()["choices"][0]["message"]["content"] == "Hallo"


def test_agent_stream(client):
    with client.stream("POST", "/v1/chat/completions", headers=AUTH,
                       json={"model": "oc:alpha", "stream": True,
                             "messages": [{"role": "user", "content": "hi"}]}) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        body = "".join(response.iter_text())
    assert "Hallo" in body and "data: [DONE]" in body


def test_embeddings(client, model_mock):
    r = client.post("/v1/embeddings", headers=MODEL, json={"model": "qwen3-embedding", "input": "hi"})
    assert r.status_code == 200
    assert r.json()["path"] == "/v1/embeddings" and r.json()["host"] == "model-local"


def test_model_stream(client):
    with client.stream("POST", "/v1/chat/completions", headers=MODEL,
                       json={"model": "kimi-k3", "stream": True,
                             "messages": [{"role": "user", "content": "hi"}]}) as response:
        assert response.status_code == 200
        body = "".join(response.iter_text())
    assert "PONG" in body and "data: [DONE]" in body


def test_rerank_forwarding(client, rerank_mock):
    r = client.post("/v1/rerank", headers=MODEL,
                    json={"model": "bge-rerank", "query": "hello",
                          "documents": ["a", "b", "c"], "top_n": 2})
    assert r.status_code == 200
    data = r.json()
    assert data["object"] == "rerank" and data["model"] == "bge-rerank"
    assert len(data["results"]) == 2
    assert data["results"][0]["relevance_score"] >= data["results"][1]["relevance_score"]
    payload = json.loads(rerank_mock.calls[-1].content)
    assert payload == {"query": "hello", "texts": ["a", "b", "c"]}


def test_rerank_validation_scope_and_alias(client):
    assert client.post("/v1/rerank", headers=MODEL,
                       json={"model": "bge-rerank", "query": "x", "documents": []}).status_code == 400
    assert client.post("/v1/rerank", headers=MODEL,
                       json={"model": "nope", "query": "x", "documents": ["a"]}).status_code == 404
    assert client.post("/v1/rerank", headers=AGENT,
                       json={"model": "bge-rerank", "query": "x", "documents": ["a"]}).status_code == 403
    r = client.post("/v1/rerank", headers=MODEL,
                    json={"model": "bge-rerank", "query": "x", "texts": [{"text": "a"}]})
    assert r.status_code == 200 and r.json()["results"][0]["index"] == 0
    assert client.post("/v1/rerank", headers=MODEL, json=["not", "a", "dict"]).status_code == 400


def test_agent_session_allowlist_single_and_no_create(client, fake_client):
    fake_client.event_session_id = "ses_a"
    fake_client.sessions = [{"id": "ses_a", "title": "A"}]
    r = client.post("/v1/chat/completions", headers=PINNED1,
                    json={"model": "oc:alpha", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200
    assert fake_client.prompts[0][0] == "ses_a"
    assert fake_client.created == []

    r = client.post("/v1/chat/completions", headers=PINNED1,
                    json={"model": "oc:alpha#ses_a", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200
    assert fake_client.prompts[-1][0] == "ses_a"
    assert fake_client.created == []


def test_agent_session_allowlist_multiple_requires_choice(client, fake_client):
    fake_client.sessions = [{"id": "ses_a"}, {"id": "ses_b"}]
    r = client.post("/v1/chat/completions", headers=PINNED2,
                    json={"model": "oc:alpha", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 400 and r.json()["error"]["code"] == "session_required"

    fake_client.event_session_id = "ses_b"
    r = client.post("/v1/chat/completions",
                    headers={**PINNED2, "X-OpenCode-Session": "ses_b"},
                    json={"model": "oc:alpha", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200 and fake_client.prompts[-1][0] == "ses_b"

    r = client.post("/v1/chat/completions", headers=PINNED2,
                    json={"model": "oc:alpha#ses_b", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200 and fake_client.prompts[-1][0] == "ses_b"

    r = client.post("/v1/chat/completions",
                    headers={**PINNED2, "X-OpenCode-Session": "ses_x"},
                    json={"model": "oc:alpha", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 403 and r.json()["error"]["code"] == "session_not_allowed"

    r = client.post("/v1/chat/completions", headers=PINNED2,
                    json={"model": "oc:alpha#ses_x", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 403 and r.json()["error"]["code"] == "session_not_allowed"


def test_agent_session_unknown_and_unrestricted_header(client, fake_client):
    r = client.post("/v1/chat/completions", headers=PINNEDM,
                    json={"model": "oc:alpha", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 404 and r.json()["error"]["code"] == "unknown_session"

    r = client.post("/v1/chat/completions",
                    headers={**AGENT, "X-OpenCode-Session": "ses_a"},
                    json={"model": "oc:alpha", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 403 and r.json()["error"]["code"] == "session_not_allowed"

    r = client.post("/v1/chat/completions", headers=AGENT,
                    json={"model": "oc:alpha#ses_a", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 403 and r.json()["error"]["code"] == "session_not_allowed"


def test_agent_pinned_session_404_does_not_create(client, fake_client):
    fake_client.sessions = [{"id": "ses_a"}]
    fake_client.fail_stale_for = "ses_a"
    r = client.post("/v1/chat/completions", headers=PINNED1,
                    json={"model": "oc:alpha", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 404 and r.json()["error"]["code"] == "unknown_session"
    assert fake_client.created == []
