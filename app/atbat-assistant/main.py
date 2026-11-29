"""
At-Bat Assistant — API-only Databricks App.

This FastAPI application runs the At-Bat Assistant LangGraph agent **in-process**
(the App itself IS the agent + API). There is NO separate Model Serving endpoint
to call: the full agent runtime — UC function tools (via MCP), Genie fallback,
vector search, and Lakebase conversation memory — is constructed and executed
inside this process.

External callers (e.g. a customer app deployed in AWS) authenticate to this App
using native Databricks Apps OAuth (M2M service principal, client-credentials
flow) and send a Bearer token on every request. Authentication/authorization is
enforced by the Databricks Apps platform *before* requests reach this code, so
there is no custom API-key layer here. See README.md for the full auth flow.

Endpoints:
  GET  /health        -> liveness/readiness probe (does NOT construct the agent)
  POST /chat          -> single JSON response
  POST /chat/stream   -> Server-Sent Events (SSE) streaming of agent events

The agent is constructed lazily (on first /chat or /chat/stream request) so that
the ASGI app object can be imported without a live Databricks workspace — this
keeps `uvicorn main:app` import and the test suite green in CI.
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from threading import Lock
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger("atbat_assistant.api")

app = FastAPI(
    title="At-Bat Assistant API",
    description=(
        "API-only Databricks App that runs the At-Bat Assistant LangGraph agent "
        "in-process. Authenticate with a Databricks Apps OAuth Bearer token."
    ),
    version="1.0.0",
)


# ---------------------------------------------------------------------------
# Request / response models (simple custom contract)
# ---------------------------------------------------------------------------
ALLOWED_ROLES = ("user", "assistant")


class Message(BaseModel):
    """A single chat message in the conversation.

    Only ``user`` and ``assistant`` roles are accepted. Caller-supplied
    ``system`` messages are explicitly REJECTED (HTTP 422): the agent runs its
    own registered production system prompt, and accepting an external system
    message would silently override or conflict with it. This avoids both silent
    data loss and silent behavior changes.
    """

    role: str = Field(..., description="One of: user, assistant.")
    content: str = Field(..., description="The message text.")

    @field_validator("role")
    @classmethod
    def _validate_role(cls, value: str) -> str:
        if value not in ALLOWED_ROLES:
            raise ValueError(
                f"Unsupported role '{value}'. Allowed roles: {', '.join(ALLOWED_ROLES)}. "
                f"The agent uses its own registered system prompt, so caller "
                f"'system' messages are not accepted."
            )
        return value


class ChatRequest(BaseModel):
    """Request body for /chat and /chat/stream."""

    messages: list[Message] = Field(
        ..., description="Conversation messages, oldest first."
    )
    thread_id: Optional[str] = Field(
        default=None,
        description=(
            "Optional conversation/thread id. Passed through to the agent's "
            "Lakebase checkpointing so multi-turn memory persists across calls. "
            "If omitted, the agent generates a new thread id and returns it."
        ),
    )


class ToolCall(BaseModel):
    """A tool invocation surfaced by the agent during its run."""

    name: Optional[str] = None
    call_id: Optional[str] = None
    arguments: Optional[Any] = None
    output: Optional[str] = None


class ChatResponse(BaseModel):
    """Response body for /chat."""

    content: str = Field(..., description="The assistant's final answer (markdown).")
    thread_id: str = Field(
        ..., description="The thread id used; reuse it to continue the conversation."
    )
    tool_calls: list[ToolCall] = Field(
        default_factory=list,
        description="Tool calls the agent made while producing the answer.",
    )


class HealthResponse(BaseModel):
    status: str
    agent_loaded: bool


# ---------------------------------------------------------------------------
# Lazy agent construction
# ---------------------------------------------------------------------------
_agent = None
_agent_lock = Lock()


def get_agent():
    """Return the in-process agent singleton, constructing it on first use.

    Importing ``agent`` triggers config loading, WorkspaceClient creation, UC
    toolkit loading, skill loading and Lakebase pool creation — all of which
    require a live Databricks workspace. We defer that to the first request so
    the ASGI app can be imported without one.
    """
    global _agent
    if _agent is None:
        with _agent_lock:
            if _agent is None:
                logger.info("Constructing in-process At-Bat Assistant agent...")
                from agent import AGENT  # noqa: WPS433 (deferred import by design)

                _agent = AGENT
                logger.info("Agent constructed and ready.")
    return _agent


def _build_request(chat_request: ChatRequest):
    """Translate the API request into the agent's ResponsesAgentRequest."""
    from mlflow.types.responses import ResponsesAgentRequest

    input_messages = [
        {"role": m.role, "content": m.content} for m in chat_request.messages
    ]
    custom_inputs = {"thread_id": chat_request.thread_id} if chat_request.thread_id else None
    return ResponsesAgentRequest(input=input_messages, custom_inputs=custom_inputs)


# ---------------------------------------------------------------------------
# Output extraction helpers
#
# The agent emits Responses-API "output items": message items carry the final
# assistant text, function_call / function_call_output items carry tool activity.
# These helpers mirror the extraction the previous Streamlit UI did, adapted to
# operate on the agent's output items directly.
# ---------------------------------------------------------------------------
def _as_dict(item: Any) -> dict:
    if isinstance(item, dict):
        return item
    for attr in ("model_dump", "as_dict", "to_dict"):
        fn = getattr(item, attr, None)
        if callable(fn):
            try:
                return fn()
            except Exception:  # noqa: BLE001
                pass
    return {}


def _text_from_message_item(item: dict) -> str:
    content = item.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            c.get("text")
            for c in content
            if isinstance(c, dict) and isinstance(c.get("text"), str)
        ]
        return "".join(parts)
    return ""


def extract_assistant_text(output_items: list) -> str:
    """Concatenate text from all assistant message items, in order."""
    texts: list[str] = []
    for raw in output_items:
        item = _as_dict(raw)
        if item.get("type") == "message" and item.get("role") in ("assistant", "ASSISTANT"):
            text = _text_from_message_item(item)
            if text:
                texts.append(text)
    return "\n\n".join(texts).strip()


def extract_tool_calls(output_items: list) -> list[ToolCall]:
    """Collect function_call / function_call_output items into ToolCall records."""
    calls: dict[str, ToolCall] = {}
    order: list[str] = []
    for raw in output_items:
        item = _as_dict(raw)
        itype = item.get("type")
        if itype == "function_call":
            call_id = item.get("call_id") or item.get("id") or str(len(order))
            if call_id not in calls:
                order.append(call_id)
            calls[call_id] = ToolCall(
                name=item.get("name"),
                call_id=call_id,
                arguments=item.get("arguments"),
            )
        elif itype == "function_call_output":
            call_id = item.get("call_id") or ""
            if call_id in calls:
                calls[call_id].output = item.get("output")
            else:
                order.append(call_id)
                calls[call_id] = ToolCall(call_id=call_id, output=item.get("output"))
    return [calls[c] for c in order]


def _resolve_thread_id(response: Any, fallback_request) -> str:
    custom_outputs = getattr(response, "custom_outputs", None) or {}
    if isinstance(custom_outputs, dict) and custom_outputs.get("thread_id"):
        return custom_outputs["thread_id"]
    ci = getattr(fallback_request, "custom_inputs", None) or {}
    return ci.get("thread_id", "")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness/readiness probe. Never constructs the agent."""
    return HealthResponse(status="ok", agent_loaded=_agent is not None)


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Run the agent and return a single JSON response."""
    if not request.messages:
        raise HTTPException(status_code=422, detail="messages must not be empty")

    request_id = uuid.uuid4().hex
    agent = get_agent()
    agent_request = _build_request(request)
    try:
        response = agent.predict(agent_request)
    except Exception as exc:  # noqa: BLE001
        # Log full details server-side; return a generic payload to the client
        # so internal hosts / resource names / SDK diagnostics are not leaked.
        logger.exception("Agent prediction failed (request_id=%s)", request_id)
        raise HTTPException(
            status_code=502,
            detail={"error": "Agent prediction failed", "request_id": request_id},
        ) from exc

    output_items = list(getattr(response, "output", []) or [])
    return ChatResponse(
        content=extract_assistant_text(output_items),
        thread_id=_resolve_thread_id(response, agent_request),
        tool_calls=extract_tool_calls(output_items),
    )


@app.post("/chat/stream")
def chat_stream(request: ChatRequest) -> StreamingResponse:
    """Run the agent and stream its events as Server-Sent Events (SSE).

    Each SSE ``data:`` line is a JSON object mirroring a Responses-API stream
    event (tool calls, tool outputs, and the final assistant message). The
    stream terminates with a ``data: [DONE]`` sentinel.

    Note: the underlying agent emits its final answer as a single message item
    (it does not emit per-token deltas), so consumers receive tool-activity
    events as they happen and then the complete answer text in one message event.
    """
    if not request.messages:
        raise HTTPException(status_code=422, detail="messages must not be empty")

    request_id = uuid.uuid4().hex
    agent = get_agent()
    agent_request = _build_request(request)

    def event_generator():
        try:
            for event in agent.predict_stream(agent_request):
                payload = _as_dict(event)
                yield f"data: {json.dumps(payload, default=str)}\n\n"
        except Exception:  # noqa: BLE001
            # Log full details server-side; emit a GENERIC error event (no raw
            # exception text) so internals are not leaked over the stream.
            logger.exception("Agent streaming failed (request_id=%s)", request_id)
            err = {"type": "error", "error": "Agent streaming failed", "request_id": request_id}
            yield f"data: {json.dumps(err)}\n\n"
        finally:
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",  # noqa: S104 (bind all interfaces inside the App sandbox)
        port=int(os.getenv("PORT", "8000")),
    )
