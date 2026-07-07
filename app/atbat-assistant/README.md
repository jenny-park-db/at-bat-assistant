# At-Bat Assistant — Databricks App (MLflow AgentServer)

LangGraph agent hosted on Databricks Apps following the Databricks-recommended
[Author an AI agent and deploy it on Databricks Apps](https://docs.databricks.com/aws/en/generative-ai/agent-framework/author-agent)
pattern. Built on
[`mlflow.genai.agent_server.AgentServer`](https://mlflow.org/docs/latest/genai/serving/agent-server/)
— an async FastAPI server that auto-exposes `POST /invocations` matching the
OpenAI Responses API shape.

This app is **API-only**. No chat UI. Callers consume `/invocations` directly.

The structure mirrors the official template at
[`databricks/app-templates/agent-langgraph`](https://github.com/databricks/app-templates/tree/main/agent-langgraph).

## Architecture

```
┌───────────────────────────────────────────────────────────────────────────┐
│  Caller (Python SDK, curl, another service)                              │
│                                                                          │
│  client = DatabricksOpenAI(workspace_client=w)                           │
│  client.responses.create(                                                │
│      model="apps/atbat-assistant",                                       │
│      input=[{"role": "user", "content": "..."}],                         │
│      stream=True,                                                        │
│  )                                                                       │
└───────────────────────────────────┬───────────────────────────────────────┘
                                    │ POST /invocations  (OAuth bearer)
┌───────────────────────────────────▼───────────────────────────────────────┐
│  Databricks App                                                          │
│    agent_server/start_server.py                                          │
│      AgentServer("ResponsesAgent", enable_chat_proxy=False)              │
│         │                                                                │
│         ├── @invoke()  ─► non-streaming /invocations                     │
│         └── @stream()  ─► streaming /invocations (SSE)                   │
│                                                                          │
│    agent_server/agent.py                                                 │
│      LangGraph state machine                                             │
│        ├─ UC functions (parallel MCP)                                    │
│        ├─ load_skill tool   (Lakebase)                                   │
│        ├─ Sufficiency evaluator (LLM)                                    │
│        ├─ Genie fallback (skill-augmented)                               │
│        └─ PostgresSaver checkpointer (Lakebase)                          │
└───────────────────────────────────────────────────────────────────────────┘
```

## Structure

```
app/atbat-assistant/
├── app.yaml               # Apps runtime config (command + env)
├── pyproject.toml         # uv-native deps + start-server entrypoint
└── agent_server/
    ├── __init__.py
    ├── start_server.py    # AgentServer wiring  (enable_chat_proxy=False)
    ├── agent.py           # LangGraph internals + @invoke()/@stream() handlers
    └── utils.py           # session-ID extraction, OBO helper
```

The agent's `predict_stream` (kept as an MLflow `ResponsesAgent` subclass so the
notebook-based Model Serving path still works) is bridged into the async
`@stream()` handler via a thread + asyncio.Queue. All LangGraph internals,
UC/MCP, Genie fallback, Lakebase pool, and skill loading are unchanged.

## API

Single endpoint, MLflow ResponsesAgent shape (matches Model Serving):

```http
POST /invocations
{
  "input": [{"role": "user", "content": "How does Max Fried pitch to lefties?"}],
  "stream": true,                   # optional; false (default) returns one JSON
  "custom_inputs": {"session_id": "abc-123"},  # optional; enables Lakebase memory
  "context": {"conversation_id": "abc-123"}    # alternative to custom_inputs
}
```

Streaming response (SSE) emits `ResponsesAgentStreamEvent` frames — same as
Model Serving streaming. Non-streaming returns `{"output": [...items...], "custom_outputs": {...}}`.

## Calling from Python

```python
from databricks.sdk import WorkspaceClient
from databricks_openai import DatabricksOpenAI

w = WorkspaceClient()
client = DatabricksOpenAI(workspace_client=w)

# Non-streaming
response = client.responses.create(
    model="apps/atbat-assistant",
    input=[{"role": "user", "content": "What batters are similar to Kyle Schwarber?"}],
)
print(response)

# Streaming
for chunk in client.responses.create(
    model="apps/atbat-assistant",
    input=[{"role": "user", "content": "..."}],
    stream=True,
):
    print(chunk)
```

## Calling from curl

```bash
# Mint a Databricks OAuth bearer token
TOKEN=$(databricks auth token --host https://<workspace> --profile DEFAULT | jq -r .access_token)

# Streaming
curl -X POST https://<app-url>/invocations \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"input":[{"role":"user","content":"hi"}],"stream":true}'
```

## Local development

```bash
cd app/atbat-assistant
uv sync
export DATABRICKS_CONFIG_PROFILE=DEFAULT
export ATBAT_ASSISTANT_CONFIG_JSON="$(cat ../../config/atbat_assistant.json)"

# Start the agent server (uvicorn on :8000)
uv run start-server
```

Verify:

```bash
curl -X POST http://localhost:8000/invocations \
  -H "Content-Type: application/json" \
  -d '{"input":[{"role":"user","content":"hi"}]}'
```

`uv run start-server --reload` hot-reloads on file changes.

## Deploy via DAB

From the repo root:

```bash
databricks bundle validate -t dev
databricks bundle deploy -t dev \
  --var "lakebase_instance_name=<your-lakebase>" \
  --var "genie_space_id=<your-space-id>" \
  --var "warehouse_id=<your-warehouse>" \
  --var "experiment_id=<your-experiment-id>" \
  --var "atbat_assistant_config_json=$(cat ../../config/atbat_assistant.json)"
databricks bundle run atbat_assistant -t dev
```

`bundle deploy` uploads code + configures resource grants. `bundle run` starts
or restarts the app.
