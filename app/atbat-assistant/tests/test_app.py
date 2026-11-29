"""Minimal tests for the At-Bat Assistant API layer.

These tests exercise the request/response models, the output-extraction
helpers, and the /health route WITHOUT constructing the agent (no live
Databricks workspace required). The agent is only built on the first
/chat or /chat/stream request, which these tests do not trigger.
"""

import os
import sys

import pytest
from fastapi.testclient import TestClient

# Make `import main` work when pytest is run from the repo root or the app dir.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main  # noqa: E402
from main import (  # noqa: E402
    ChatRequest,
    Message,
    extract_assistant_text,
    extract_tool_calls,
)


@pytest.fixture()
def client():
    return TestClient(main.app)


def test_health_does_not_load_agent(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    # /health must never construct the agent.
    assert body["agent_loaded"] is False


def test_chat_request_model_with_thread_id():
    req = ChatRequest(
        messages=[Message(role="user", content="How does Max Fried pitch to lefties?")],
        thread_id="abc-123",
    )
    assert req.thread_id == "abc-123"
    assert req.messages[0].role == "user"


def test_chat_request_model_thread_id_optional():
    req = ChatRequest(messages=[Message(role="user", content="hi")])
    assert req.thread_id is None


def test_chat_request_rejects_missing_fields():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Message(role="user")  # missing content


def test_extract_assistant_text_from_message_items():
    output = [
        {"type": "function_call", "call_id": "c1", "name": "lookup", "arguments": "{}"},
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Hello world"}],
        },
    ]
    assert extract_assistant_text(output) == "Hello world"


def test_extract_assistant_text_handles_string_content():
    output = [{"type": "message", "role": "assistant", "content": "plain text"}]
    assert extract_assistant_text(output) == "plain text"


def test_extract_tool_calls_pairs_calls_and_outputs():
    output = [
        {"type": "function_call", "call_id": "c1", "name": "get_batters", "arguments": '{"team": "LAD"}'},
        {"type": "function_call_output", "call_id": "c1", "output": "result-rows"},
        {"type": "message", "role": "assistant", "content": "done"},
    ]
    calls = extract_tool_calls(output)
    assert len(calls) == 1
    assert calls[0].name == "get_batters"
    assert calls[0].call_id == "c1"
    assert calls[0].output == "result-rows"


def test_chat_rejects_empty_messages(client):
    resp = client.post("/chat", json={"messages": []})
    assert resp.status_code == 422


def test_message_model_rejects_system_role():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Message(role="system", content="you are a helpful bot")


def test_chat_rejects_system_role_with_422(client):
    resp = client.post(
        "/chat",
        json={"messages": [{"role": "system", "content": "be terse"}]},
    )
    assert resp.status_code == 422
    # Must not have constructed the agent just to reject a bad role.
    assert main._agent is None


def test_chat_error_path_returns_generic_payload(client, monkeypatch):
    """A failing agent must yield a generic error + request_id, never raw text."""

    class _BoomAgent:
        def predict(self, request):
            raise RuntimeError("secret-host.internal: password=hunter2 leaked")

    monkeypatch.setattr(main, "get_agent", lambda: _BoomAgent())
    # Avoid importing mlflow (heavy) just to build a request object in this test.
    monkeypatch.setattr(main, "_build_request", lambda req: req)
    resp = client.post("/chat", json={"messages": [{"role": "user", "content": "hi"}]})
    assert resp.status_code == 502
    detail = resp.json()["detail"]
    assert detail["error"] == "Agent prediction failed"
    assert "request_id" in detail and detail["request_id"]
    # The raw internal exception text must not leak to the client.
    assert "hunter2" not in resp.text
    assert "secret-host.internal" not in resp.text


def test_chat_stream_error_path_emits_generic_event(client, monkeypatch):
    class _BoomAgent:
        def predict_stream(self, request):
            raise RuntimeError("secret-host.internal: password=hunter2 leaked")
            yield  # pragma: no cover (makes this a generator)

    monkeypatch.setattr(main, "get_agent", lambda: _BoomAgent())
    monkeypatch.setattr(main, "_build_request", lambda req: req)
    resp = client.post(
        "/chat/stream", json={"messages": [{"role": "user", "content": "hi"}]}
    )
    assert resp.status_code == 200
    body = resp.text
    assert "Agent streaming failed" in body
    assert "[DONE]" in body
    assert "hunter2" not in body
    assert "secret-host.internal" not in body
