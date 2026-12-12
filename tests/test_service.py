import json

import pytest
from fastapi.testclient import TestClient

from schengen_agent.service import create_app


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENT_PROVIDER", "mock")
    monkeypatch.setenv("AGENT_SESSION_DB", str(tmp_path / "sessions.sqlite3"))
    monkeypatch.setenv(
        "AGENT_SESSION_TOKENS", json.dumps({"token-a": "alice", "token-b": "bob"})
    )
    return TestClient(create_app(), headers={"Authorization": "Bearer token-a"})


def test_service_authentication_and_session_ownership(client):
    assert client.post("/sessions", headers={"Authorization": "Bearer invalid"}).status_code == 401
    session = client.post("/sessions", json={"user_id": "bob"})
    assert session.status_code == 201
    url = "/sessions/" + session.json()["session_id"]

    bob = {"Authorization": "Bearer token-b"}
    assert client.get(url, headers=bob).status_code == 404
    assert client.post(url + "/messages", headers=bob, json={"text": "Привет"}).status_code == 404
    assert client.post(
        url + "/confirm", headers=bob, json={"action_id": "action", "approved": True}
    ).status_code == 404
    assert client.get(url).status_code == 200


def test_card_persists_and_only_its_exact_plan_is_saved(client):
    url = "/sessions/" + client.post("/sessions").json()["session_id"]
    response = client.post(url + "/messages", json={"plan": {"country": "france", "city": "moscow"}})
    card = response.json()
    assert card["status"] == "needs_confirmation"
    action = card["action"]
    plan = action["plan"]
    assert plan["steps"] and all(plan["steps"])
    assert client.get(url).json()["saved_plans"] == []

    restarted = TestClient(create_app(), headers=client.headers)
    assert restarted.get(url).json()["pending_action"] == action
    confirm = url + "/confirm"
    assert restarted.post(confirm, json={"action_id": "wrong", "approved": True}).status_code == 409
    decision = {"action_id": action["id"], "approved": True}
    assert restarted.post(confirm, json=decision).json() == {"status": "saved", "plan": plan}
    assert restarted.post(confirm, json=decision).status_code == 409

    state = restarted.get(url).json()
    assert state["pending_action"] is None
    assert state["saved_plans"] == [plan]


def test_question_after_service_restart_uses_session_history(client):
    url = "/sessions/" + client.post("/sessions").json()["session_id"]
    assert client.post(url + "/messages", json={"text": "Какие документы для Франции?"}).status_code == 200
    restarted = TestClient(create_app(), headers=client.headers)
    reply = restarted.post(url + "/messages", json={"text": "А похожие кейсы?"}).json()

    assert any(step["tool"] == "search_visa_cases" for step in reply["trace"])
    assert len(restarted.get(url).json()["history"]) == 4


def test_service_search_returns_real_case_reports(client):
    url = "/sessions/" + client.post("/sessions").json()["session_id"]
    reply = client.post(url + "/messages", json={"text": "Найди похожие кейсы по Франции"})
    assert reply.status_code == 200
    assert "Найдено 46 самоотчётов" in reply.json()["text"]
    assert "синтетическ" not in reply.json()["text"]


def test_model_failure_returns_request_id_without_storing_turn(client, monkeypatch):
    from schengen_agent import service

    def fail(*args, **kwargs):
        raise RuntimeError("private provider details")

    monkeypatch.setattr(service, "make_provider", fail)
    url = "/sessions/" + client.post("/sessions").json()["session_id"]
    result = client.post(url + "/messages", json={"text": "Кейсы по Франции"})
    assert result.status_code == 503
    assert result.json()["error"]["code"] == "model_unavailable"
    assert result.json()["request_id"] == result.headers["X-Request-ID"]
    assert "private provider details" not in result.text
    assert client.get(url).json()["history"] == []


def test_idempotency_scope_and_conflicting_reuse(client):
    key = {"Idempotency-Key": "once"}
    created = client.post("/sessions", headers=key)
    assert client.post("/sessions", headers=key).json() == created.json()
    url = "/sessions/" + created.json()["session_id"]
    body = {"text": "Найди кейсы Франции"}
    first = client.post(url + "/messages", headers=key, json=body)
    restarted = TestClient(create_app(), headers=client.headers)
    assert restarted.post(url + "/messages", headers=key, json=body).json() == first.json()
    conflict = restarted.post(url + "/messages", headers=key, json={"text": "Кейсы Испании"})
    assert conflict.status_code == 409
    assert len(restarted.get(url).json()["history"]) == 2

    bob = {**key, "Authorization": "Bearer token-b"}
    assert restarted.post("/sessions", headers=bob).json() != created.json()
    assert restarted.post(url + "/messages", headers=bob, json=body).status_code == 404


def test_inflight_request_is_rejected_without_second_model_call(client, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from schengen_agent import service
    from schengen_agent.providers import ModelReply

    started = Event()
    release = Event()

    class WaitingProvider:
        def complete(self, messages, tools):
            started.set()
            assert release.wait(timeout=5)
            return ModelReply(content="Готово")

    monkeypatch.setattr(service, "make_provider", lambda *args, **kwargs: WaitingProvider())
    url = "/sessions/" + client.post("/sessions").json()["session_id"]
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(client.post, url + "/messages", json={"text": "Первый запрос"})
        try:
            assert started.wait(timeout=5)
            second = client.post(url + "/messages", json={"text": "Второй запрос"})
            assert second.status_code == 409
        finally:
            release.set()
        assert first.result(timeout=5).status_code == 200
    assert len(client.get(url).json()["history"]) == 2


def test_service_timeout_rolls_back_turn(client, monkeypatch):
    from threading import Event

    from schengen_agent import service
    from schengen_agent.providers import ModelReply

    release = Event()

    class WaitingProvider:
        def complete(self, messages, tools):
            release.wait(timeout=2)
            return ModelReply(content="Поздний ответ")

    monkeypatch.setattr(service, "make_provider", lambda *args, **kwargs: WaitingProvider())
    monkeypatch.setenv("AGENT_REQUEST_TIMEOUT_SEC", "0.05")
    deadline_client = TestClient(create_app(), headers=client.headers)
    url = "/sessions/" + deadline_client.post("/sessions").json()["session_id"]
    try:
        result = deadline_client.post(url + "/messages", json={"text": "Найди кейсы Франции"})
        assert result.status_code == 504
        assert result.json()["error"]["code"] == "request_timeout"
    finally:
        release.set()
    assert deadline_client.get(url).json()["history"] == []


def test_dashboard_page_and_authenticated_statistics(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "text/html" in page.headers["content-type"]
    assert "Schengen" in page.text
    assert client.get("/dashboard", headers={"Authorization": "Bearer invalid"}).status_code == 401
    result = client.get("/dashboard?period_days=365")
    assert result.status_code == 200
    payload = result.json()
    assert payload["total_cases"] == 161
    assert {r["country"]: r["total_cases"] for r in payload["countries"]} == {
        "france": 46, "italy": 66, "spain": 49,
    }
    assert payload["period_days"] == 365
    for row in payload["countries"]:
        if row["statistics"] is not None:
            assert row["statistics"]["observed_approval_rate"] is None
            assert row["statistics"]["difficulty_index_0_100"] is None
    assert client.get("/dashboard?period_days=1").status_code == 422
    assert client.get("/dashboard?city=unknown").status_code == 422


def test_dashboard_city_filter_and_no_state_mutation(client):
    path = "/sessions/" + client.post("/sessions").json()["session_id"]
    before = client.get(path).json()
    result = client.get("/dashboard?period_days=90&city=moscow")
    assert result.status_code == 200
    for row in result.json()["countries"]:
        if row["statistics"] is not None:
            assert row["statistics"]["city"] == "moscow"
    assert client.get(path).json() == before
