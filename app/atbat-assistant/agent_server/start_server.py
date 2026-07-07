"""AgentServer entrypoint for the At-Bat Assistant.

This is the file referenced by `[project.scripts] start-server` in
`pyproject.toml`. `app.yaml` runs this on the Databricks App via
`uv run start-server`.

`AgentServer` is an async FastAPI server provided by MLflow that
auto-exposes `POST /invocations` (with optional `?stream=true`-style
streaming via SSE) matching the OpenAI Responses API shape. Importing
`agent_server.agent` registers the `@invoke()` / `@stream()` handlers
defined there with this server instance.

`enable_chat_proxy=False` disables the bundled chat UI proxy — this app
is API-only; callers consume `/invocations` directly via
`databricks_openai.DatabricksOpenAI(...).responses.create(model="apps/<name>", ...)`.
"""

from pathlib import Path

from dotenv import load_dotenv
from mlflow.genai.agent_server import AgentServer, setup_mlflow_git_based_version_tracking

# Load env vars from .env before importing the agent so config / auth
# resolution sees them. No-op when the file is absent.
load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env", override=True)

# Importing this module registers the @invoke() / @stream() handlers.
import agent_server.agent  # noqa: E402, F401

agent_server = AgentServer("ResponsesAgent", enable_chat_proxy=False)

# Expose `app` at module level so uvicorn workers can import it directly.
app = agent_server.app  # noqa: F841

setup_mlflow_git_based_version_tracking()


def main() -> None:
    """Entry point invoked by `uv run start-server`."""
    agent_server.run(app_import_string="agent_server.start_server:app")
