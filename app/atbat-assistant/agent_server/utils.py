"""Helpers shared between invoke / stream handlers."""

from typing import Optional

from databricks.sdk import WorkspaceClient
from mlflow.genai.agent_server import get_request_headers
from mlflow.types.responses import ResponsesAgentRequest


def get_session_id(request: ResponsesAgentRequest) -> Optional[str]:
    """Return the conversation thread / session ID, if any.

    Used as the LangGraph checkpointer key so multi-turn memory works across
    HTTP requests. Falls back to None when neither field is set; the agent
    will then run statelessly.
    """
    if request.context and request.context.conversation_id:
        return request.context.conversation_id
    if request.custom_inputs and isinstance(request.custom_inputs, dict):
        return (
            request.custom_inputs.get("session_id")
            or request.custom_inputs.get("thread_id")
        )
    return None


def get_user_workspace_client() -> WorkspaceClient:
    """Return a WorkspaceClient that authenticates as the calling user (OBO).

    Reads the user's forwarded access token from the request headers.
    Use this in handlers when per-user UC access control is required;
    otherwise the default `WorkspaceClient()` (service principal) is fine.
    """
    token = get_request_headers().get("x-forwarded-access-token")
    return WorkspaceClient(token=token, auth_type="pat")
