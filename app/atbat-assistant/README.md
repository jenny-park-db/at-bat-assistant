# At-Bat Assistant — API-only Databricks App

This is an **API-only** Databricks App. There is **no UI**. The App runs the
At-Bat Assistant LangGraph agent **in-process** — the App itself *is* the agent
plus an HTTP API. There is **no separate Model Serving endpoint** to call: the
full agent runtime (UC function tools via MCP, Genie fallback, vector search,
and Lakebase conversation memory) is constructed and executed inside this
FastAPI process.

An external client — for example the customer's own application deployed in AWS
— calls this App's HTTPS URL directly, authenticating with a native Databricks
Apps OAuth Bearer token.

```
┌────────────────────┐     HTTPS + Bearer token      ┌──────────────────────────────┐
│  Customer app (AWS) │ ─────────────────────────────▶│  Databricks App (this repo)  │
│  M2M service princ. │   POST /chat, /chat/stream    │  FastAPI + LangGraph agent   │
└────────────────────┘                                │  (agent runs in-process)     │
                                                       │   ├─ LLM serving endpoint    │
                                                       │   ├─ ~12 UC functions (MCP)  │
                                                       │   ├─ Vector search indexes   │
                                                       │   ├─ Genie space + warehouse │
                                                       │   └─ Lakebase memory         │
                                                       └──────────────────────────────┘
```

## Endpoints

| Method | Path           | Description |
|--------|----------------|-------------|
| GET    | `/health`      | Liveness/readiness probe. Never constructs the agent. |
| POST   | `/chat`        | Run the agent, return a single JSON response. |
| POST   | `/chat/stream` | Run the agent, stream events as Server-Sent Events (SSE). |

### Request body (both `/chat` and `/chat/stream`)

```json
{
  "messages": [
    {"role": "user", "content": "How might Aaron Nola pitch to Mookie Betts?"}
  ],
  "thread_id": "optional-conversation-id"
}
```

- `messages`: conversation messages, oldest first. `role` must be `user` or
  `assistant`. **`system` (and any other role) is rejected with HTTP 422** —
  the agent runs its own registered production system prompt, so a
  caller-supplied system message would silently override or conflict with it.
  This is an explicit reject (no silent data loss); if you need to influence the
  agent's behavior, put your instruction in a `user` message.
- `thread_id` *(optional)*: passed straight through to the agent's **Lakebase
  checkpointing**, so multi-turn memory persists across calls. Omit it on the
  first turn; the response returns the generated `thread_id`, which you should
  send back on subsequent turns to continue the same conversation.

### `/chat` response

```json
{
  "content": "# At-Bat Assistant Assessment\n## Data collected ...",
  "thread_id": "a1b2c3d4-...",
  "tool_calls": [
    {"name": "get_batter_pitcher_matchup", "call_id": "call_1", "arguments": "{...}", "output": "..."}
  ]
}
```

- `content`: the assistant's final answer (markdown).
- `thread_id`: the thread id used — reuse it to continue the conversation.
- `tool_calls`: the tool invocations the agent made (UC functions, `load_skill`,
  and the Genie fallback surface here).

### `/chat/stream` response (SSE)

`Content-Type: text/event-stream`. Each `data:` line is a JSON object mirroring a
Responses-API stream event — tool calls, tool outputs, then the final assistant
message. The stream ends with a `data: [DONE]` sentinel.

> Note: the underlying agent emits its final answer as a single message item (it
> does not emit per-token deltas). Consumers receive tool-activity events as they
> happen, then the complete answer text in one `message` event, then `[DONE]`.

## Authentication — Databricks Apps OAuth (M2M)

There are two distinct identities involved — keep them separate:

1. **Inbound (caller → App):** the external AWS caller authenticates as a
   machine-to-machine (M2M) **service principal** using the OAuth
   **client-credentials** flow and sends the resulting token as
   `Authorization: Bearer <token>`. Authentication/authorization is enforced by
   the **Databricks Apps platform** *before* requests reach this code — there is
   **no custom API-key layer**, and this applies to **every** route including
   `/health` (there is no route-specific auth in the app).
2. **Outbound (App → Databricks resources):** the App authenticates to the LLM
   endpoint, UC functions (MCP), vector search, Genie, and Lakebase as its
   **own built-in service principal** via the SDK's default auth (the platform
   injects that SP's OAuth credentials). Grant *that* app SP all the resources
   listed under "Resources" — it is the working, single auth path. The agent
   does **not** require a separate secret-scope SP. If you prefer a dedicated SP,
   expose its credentials as `ATBAT_OAUTH_CLIENT_ID` / `ATBAT_OAUTH_CLIENT_SECRET`
   env vars (from a Secret resource) and the agent will use them instead; then
   that SP needs all the resource grants.

The rest of this section covers the inbound flow.

### One-time setup (workspace admin)

1. Create a service principal for the external caller (or reuse one).
2. Generate an **OAuth secret** (client ID + client secret) for that service
   principal.
3. Grant the service principal **access to the App** (App → Permissions → add
   the service principal with *Can use*).

### Per-request flow (from the AWS client)

1. **Get a token** via client-credentials against the workspace OIDC endpoint:

   ```bash
   export DATABRICKS_HOST="https://<your-workspace-host>"
   export CLIENT_ID="<service-principal-application-id>"
   export CLIENT_SECRET="<service-principal-oauth-secret>"

   ACCESS_TOKEN=$(curl -s --request POST \
     "${DATABRICKS_HOST}/oidc/v1/token" \
     --user "${CLIENT_ID}:${CLIENT_SECRET}" \
     --data 'grant_type=client_credentials&scope=all-apis' \
     | python3 -c 'import sys,json; print(json.load(sys.stdin)["access_token"])')
   ```

2. **Call the App** with the token. The App URL looks like
   `https://<app-name>-<id>.aws.databricksapps.com`.

   ```bash
   export APP_URL="https://<app-name>-<id>.aws.databricksapps.com"

   # /chat — single JSON response
   curl -s --request POST "${APP_URL}/chat" \
     --header "Authorization: Bearer ${ACCESS_TOKEN}" \
     --header "Content-Type: application/json" \
     --data '{
       "messages": [
         {"role": "user", "content": "How might Aaron Nola pitch to Mookie Betts?"}
       ]
     }'
   ```

   ```bash
   # /chat/stream — Server-Sent Events
   curl -N --request POST "${APP_URL}/chat/stream" \
     --header "Authorization: Bearer ${ACCESS_TOKEN}" \
     --header "Content-Type: application/json" \
     --data '{
       "messages": [
         {"role": "user", "content": "What batters are similar to Kyle Schwarber?"}
       ],
       "thread_id": "my-conversation-1"
     }'
   ```

   ```bash
   # /health — still behind the same platform auth (send the Bearer token).
   # The route itself does no extra auth and never constructs the agent.
   curl -s "${APP_URL}/health" --header "Authorization: Bearer ${ACCESS_TOKEN}"
   ```

OAuth access tokens are short-lived (typically ~1 hour); the client should cache
and refresh them via the client-credentials call above.

## Configuration

The in-process agent (`agent.py`, reused verbatim from
`notebooks/08_create_agent_with_skills.ipynb`) loads its configuration from:

1. `config/atbat_assistant.json` if the file is present, otherwise
2. the `ATBAT_ASSISTANT_CONFIG_JSON` environment variable.

Produce the real config by running `notebooks/00_setup.ipynb` (it writes
`config/atbat_assistant.json`). For the App, either ship that file in this
directory or paste its contents into `ATBAT_ASSISTANT_CONFIG_JSON` in `app.yaml`.
See [`config/atbat_assistant.example.json`](config/atbat_assistant.example.json)
for the schema and the keys the agent reads.

Useful env toggles (already wired in `agent.py`):

| Variable | Purpose |
|----------|---------|
| `DISABLE_LAKEBASE=true` | Run without Lakebase memory (no checkpointing) — handy for local smoke tests. |
| `DB_POOL_MIN_SIZE` / `DB_POOL_MAX_SIZE` | Lakebase connection pool sizing. |
| `MLFLOW_TRACKING_URI` | MLflow tracing target (defaults to `databricks`). |

## Resources (attach to the App)

Because the agent runs in-process, the **App's built-in service principal** needs
scoped credentials to every resource the agent uses (this same SP is the
outbound identity described under "Authentication"). Attach these in the
Databricks Apps UI (**Configure → + Add resource**) or via a Databricks Asset
Bundle, using the keys referenced by `valueFrom:` in [`app.yaml`](app.yaml):

| Resource | Type | Permission | `app.yaml` key | Real name source |
|----------|------|------------|----------------|------------------|
| LLM serving endpoint | Model serving endpoint | Can query | `serving-endpoint` | `llm.endpoint_name` (default `databricks-claude-sonnet-4-5`) |
| Genie SQL warehouse | SQL warehouse | Can use | `sql-warehouse` | `genie.warehouse_id` |
| Genie space | Genie space | Can run | `genie-space` | `genie.space_id` |
| Lakebase database | Lakebase database | Can connect and create | `database` | `lakebase.instance_name` |
| Batter vector index | Vector search index | Can select | `batter-vector-search-index` | `vector_search.batter_index_name` |
| Pitcher vector index | Vector search index | Can select | `pitcher-vector-search-index` | `vector_search.pitcher_index_name` |

> No OAuth client-id/secret Secret resources are required: the App uses its own
> built-in service principal for outbound auth. Only add an
> `ATBAT_OAUTH_CLIENT_ID` / `ATBAT_OAUTH_CLIENT_SECRET` Secret resource if you
> deliberately want the agent to run as a *separate* dedicated SP (which then
> needs every grant in this table).

> The resource **names** (which endpoint, which warehouse, which index) come from
> the config blob; these resource grants give the service principal the
> **permissions** to call them. All `valueFrom:` keys in `app.yaml` are
> placeholders — create matching resources, or rename both sides to taste.

### UC functions and Genie tables (grants, not app.yaml resources)

The ~12 UC functions the agent calls **via MCP** cannot each map to an `app.yaml`
env var. Grant the App's service principal:

- `EXECUTE` on each function in `<catalog>.<schema>` (default
  `users.at_bat_assistant`) — see `tools.uc_tool_names` in the config for the
  full list (`get_batter_pitcher_matchup`, `get_pitcher_tendency_by_count`,
  `get_pitcher_tendency_with_runners`, `pitcher_embedding_query`,
  `pitcher_embedding_lookup`, `pitcher_arsenal_lookup`, `batter_embedding_query`,
  `batter_embedding_lookup`, `lookup_player_by_name`, `batter_embeddings_for_ids`,
  `recommend_batter_matchups_by_team`, `get_team_batters`).
- `USE CATALOG` / `USE SCHEMA` on their parents.
- `SELECT` on the Genie tables (`genie.tables` in the config).

## Local development

```bash
# From this directory:
./run.sh
# -> uvicorn main:app --host 0.0.0.0 --port 8000
```

`run.sh` creates a virtualenv, installs `requirements.txt`, and starts uvicorn.
For a real run you need a configured Databricks CLI profile / OAuth (the agent
uses `WorkspaceClient`) and a valid config (file or `ATBAT_ASSISTANT_CONFIG_JSON`).
Set `DISABLE_LAKEBASE=true` to skip Lakebase while testing.

### Import smoke check (no workspace required)

```bash
python -c "import main; print('ASGI app:', main.app.title)"
```

The agent is constructed lazily on the first `/chat` request, so importing the
ASGI app — and running the tests — does not require a live workspace.

### Tests

```bash
pip install pytest fastapi
pytest tests/
```

## Files

| File | Description |
|------|-------------|
| `main.py` | FastAPI app: `/health`, `/chat`, `/chat/stream`; request/response models; output extraction. |
| `agent.py` | The in-process LangGraph agent (reused verbatim from notebook 08). |
| `app.yaml` | Databricks App config: uvicorn start command + resource/env declarations. |
| `requirements.txt` | FastAPI/uvicorn + the agent runtime dependencies. |
| `run.sh` | Local dev runner (uvicorn). |
| `config/atbat_assistant.example.json` | Config schema template (real file from notebook 00). |
| `tests/test_app.py` | Tests for models, extraction helpers, and `/health`. |
