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
