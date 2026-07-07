"""
Combined Agent with Skills: UC-First with Genie Fallback + Lakebase Memory + Parallel MCP Tool Calling

This module is shared between two deployment paths:

1. **In-process inside the Databricks App** (FastAPI backend imports `AGENT`).
   Auth comes from the App's service principal via the auto-injected
   DATABRICKS_CLIENT_ID / DATABRICKS_CLIENT_SECRET env vars, and config comes
   from `ATBAT_ASSISTANT_CONFIG_JSON` (a JSON blob set in app.yaml).

2. **Model Serving endpoint** (notebook 03/08 logs this module as the MLflow
   pyfunc model). Auth comes from `dbutils.secrets` and config comes from
   `config/atbat_assistant.json` on the bundle's working tree.

The detection is automatic:
- `dbutils` is set if the import happens inside a notebook/serving environment.
- File-based config is preferred; the env-var blob is the in-app fallback.
"""

import asyncio
import json
import logging
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from typing import Annotated, Any, Generator, Literal, Optional, Sequence, TypedDict

import mlflow
import psycopg
from databricks.sdk import WorkspaceClient
from databricks.sdk.config import Config
from databricks_langchain import ChatDatabricks, UCFunctionToolkit
from databricks_langchain.genie import GenieAgent
from databricks_mcp import DatabricksMCPClient
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from mlflow.entities import SpanType
from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
)
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from pydantic import BaseModel

logger = logging.getLogger(__name__)

########################################
# UTILITIES
########################################

def get_dbutils():
    """Return dbutils if available, otherwise None.

    In Databricks Apps there's no Spark / dbutils — credentials come from
    the app's service principal via env vars instead.
    """
    try:
        from pyspark.dbutils import DBUtils
        from pyspark.sql import SparkSession
        spark = SparkSession.builder.getOrCreate()
        return DBUtils(spark)
    except (ImportError, Exception):
        try:
            import IPython
            ipython = IPython.get_ipython()
            if ipython and "dbutils" in ipython.user_ns:
                return ipython.user_ns["dbutils"]
        except Exception:
            pass
    return None

dbutils = get_dbutils()

########################################
# CONFIGURATION
########################################

_CONFIG_PATH = Path("config/atbat_assistant.json")
if _CONFIG_PATH.exists():
    CONFIG = json.loads(_CONFIG_PATH.read_text())
else:
    config_env = os.getenv("ATBAT_ASSISTANT_CONFIG_JSON")
    if config_env:
        CONFIG = json.loads(config_env)
    else:
        raise FileNotFoundError(
            "config/atbat_assistant.json not found and ATBAT_ASSISTANT_CONFIG_JSON env var is not set"
        )

PROMPT_NAME = CONFIG["prompt_registry"]["prompt_name"]
LLM_ENDPOINT_NAME = CONFIG["llm"]["endpoint_name"]
UC_TOOL_NAMES = CONFIG["tools"]["uc_tool_names"]
CATALOG = CONFIG["workspace"]["catalog"]
SCHEMA = CONFIG["workspace"]["schema"]

GENIE_SPACE_ID = CONFIG["genie"]["space_id"]
GENIE_NAME = CONFIG["genie"]["name"]

SECRET_SCOPE_NAME = CONFIG["prompt_registry_auth"]["secret_scope_name"]
CLIENT_ID_KEY = CONFIG["prompt_registry_auth"]["oauth_client_id_key"]
CLIENT_SECRET_KEY = CONFIG["prompt_registry_auth"]["oauth_client_secret_key"]
DATABRICKS_HOST = CONFIG["prompt_registry_auth"]["databricks_host"]

if DATABRICKS_HOST and not os.getenv("DATABRICKS_HOST"):
    os.environ["DATABRICKS_HOST"] = DATABRICKS_HOST.rstrip("/")

# OAuth credentials:
# - In notebook/serving: read from dbutils.secrets (the SP credentials saved
#   by 00_setup) so the agent can speak as the SP rather than the human user.
# - In Databricks Apps: don't read secrets. The app's SP credentials are
#   auto-injected as DATABRICKS_CLIENT_ID / DATABRICKS_CLIENT_SECRET and the
#   default WorkspaceClient() picks them up.
_SP_CLIENT_ID = None
_SP_CLIENT_SECRET = None
if dbutils:
    try:
        _SP_CLIENT_ID = dbutils.secrets.get(scope=SECRET_SCOPE_NAME, key=CLIENT_ID_KEY).strip()
        _SP_CLIENT_SECRET = dbutils.secrets.get(scope=SECRET_SCOPE_NAME, key=CLIENT_SECRET_KEY).strip()
    except Exception:
        pass

if _SP_CLIENT_ID and _SP_CLIENT_SECRET:
    WORKSPACE_CLIENT = WorkspaceClient(config=Config(
        host=os.environ.get("DATABRICKS_HOST"),
        client_id=_SP_CLIENT_ID,
        client_secret=_SP_CLIENT_SECRET,
        auth_type="oauth-m2m",
    ))
else:
    WORKSPACE_CLIENT = WorkspaceClient()

if not os.environ.get("DATABRICKS_HOST") and WORKSPACE_CLIENT.config.host:
    os.environ["DATABRICKS_HOST"] = WORKSPACE_CLIENT.config.host.rstrip("/")

if os.environ.get("DATABRICKS_HOST") and not os.environ.get("MLFLOW_TRACKING_URI"):
    os.environ["MLFLOW_TRACKING_URI"] = "databricks"

mlflow.set_registry_uri("databricks-uc")
MLFLOW_EXPERIMENT_ID = CONFIG["mlflow"]["experiment_id"]
if MLFLOW_EXPERIMENT_ID:
    try:
        mlflow.set_experiment(experiment_id=MLFLOW_EXPERIMENT_ID)
        logger.info(f"MLflow experiment set to {MLFLOW_EXPERIMENT_ID}")
    except Exception as e:
        logger.warning(f"Could not set MLflow experiment: {e}")

try:
    PROMPT_URI_AGENT = f"prompts:/{PROMPT_NAME}@production"
    SYSTEM_PROMPT = mlflow.genai.load_prompt(PROMPT_URI_AGENT)
except Exception:
    SYSTEM_PROMPT = None
    logger.warning("Could not load system prompt from registry, using None")

DISABLE_LAKEBASE = os.getenv("DISABLE_LAKEBASE", "false").lower() == "true"

if DISABLE_LAKEBASE:
    print("[CONFIG] Lakebase DISABLED via DISABLE_LAKEBASE env var")
    LAKEBASE_CONFIG = {"instance_name": "", "conn_host": ""}
else:
    LAKEBASE_CONFIG = {
        "instance_name": CONFIG["lakebase"]["instance_name"],
        "conn_host": CONFIG["lakebase"]["conn_host"],
        "conn_db_name": "databricks_postgres",
        "conn_ssl_mode": "require",
    }
    print(f"[CONFIG] Lakebase instance: {LAKEBASE_CONFIG['instance_name']}")
    print(f"[CONFIG] Lakebase host: {LAKEBASE_CONFIG['conn_host'] or '(not configured)'}")

########################################
# LAKEBASE SKILL QUERIES
########################################

_skill_db_cache = {"token": None, "timestamp": 0, "username": None}


def _get_skill_db_conn():
    """Short-lived psycopg connection for skill table queries.

    Caches the OAuth credential for 50 minutes and the username for the
    process lifetime. Used for occasional reads from the `skills` table so
    we don't tie up a slot in the main checkpoint pool.
    """
    now = time.time()
    if now - _skill_db_cache["timestamp"] > 3000:
        cred = WORKSPACE_CLIENT.database.generate_database_credential(
            request_id=str(uuid.uuid4()),
            instance_names=[LAKEBASE_CONFIG["instance_name"]],
        )
        _skill_db_cache["token"] = cred.token
        _skill_db_cache["timestamp"] = now
    if _skill_db_cache["username"] is None:
        try:
            sp = WORKSPACE_CLIENT.current_service_principal.me()
            _skill_db_cache["username"] = sp.application_id
        except Exception:
            _skill_db_cache["username"] = WORKSPACE_CLIENT.current_user.me().user_name

    return psycopg.connect(
        f"dbname={LAKEBASE_CONFIG.get('conn_db_name', 'databricks_postgres')} "
        f"user={_skill_db_cache['username']} "
        f"host={LAKEBASE_CONFIG['conn_host']} sslmode=require",
        password=_skill_db_cache["token"],
        autocommit=True,
        row_factory=dict_row,
    )


def _query_skills_metadata():
    conn = _get_skill_db_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT name, description, filename FROM skills ORDER BY name")
            return cur.fetchall()
    finally:
        conn.close()


def _query_skill_content(filename):
    conn = _get_skill_db_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT content FROM skills WHERE filename = %s", (filename,))
            row = cur.fetchone()
            return row["content"] if row else f"Skill '{filename}' not found in database."
    finally:
        conn.close()


SKILL_METADATA_BLOCK = ""
_skill_rows = []

if LAKEBASE_CONFIG.get("conn_host"):
    try:
        _skill_rows = _query_skills_metadata()
        if _skill_rows:
            _skills_xml = []
            _genie_skill_count = 0
            for _s in _skill_rows:
                _name_lower = _s["name"].lower()
                _desc_lower = _s["description"].lower()
                if "genie" in _name_lower or "genie" in _desc_lower:
                    _genie_skill_count += 1
                    logger.info(f"Genie skill excluded from prompt metadata: {_s['name']}")
                    continue
                _skills_xml.append(
                    f'<skill>\n  <name>{_s["name"]}</name>\n'
                    f'  <description>{_s["description"]}</description>\n'
                    f'  <filename>{_s["filename"]}</filename>\n</skill>'
                )
            if _genie_skill_count:
                logger.info(f"Excluded {_genie_skill_count} Genie skill(s) (auto-loaded in fallback path)")
            SKILL_METADATA_BLOCK = (
                "\n\n<available_skills>\n"
                + "\n".join(_skills_xml)
                + "\n</available_skills>\n\n"
                "SKILL LOADING INSTRUCTIONS:\n"
                "- ALWAYS call load_skill with the matching skill's filename BEFORE "
                "calling any UC functions. Read the full skill instructions first, "
                "then use them to guide your tool selection, workflow, and response "
                "formatting.\n"
                "- If multiple skills could match, load the most specific one.\n"
                "- Do NOT skip this step. Skills contain critical workflow guidance, "
                "fallback paths, and quality checklists that you cannot infer alone.\n"
                "- After completing your response, verify it satisfies the skill's "
                "'Before Responding' checklist before returning.\n\n"
                "GENIE ROUTING (IMPORTANT):\n"
                "- Some skills reference `genie_space_query` or `sufficiency_eval`. "
                "These are NOT tools you call directly. They are handled automatically "
                "by the system after your UC tool calls are evaluated for sufficiency.\n"
                "- Your job: use the available UC tools to answer as much as possible. "
                "If a query is outside the scope of your UC tools, clearly state what "
                "you found and what remains unanswered. The system will automatically "
                "route unanswered portions to a data exploration service (Genie).\n"
                "- NEVER say you cannot answer because genie_space_query is unavailable. "
                "Instead, attempt the query with your available tools and let the system "
                "handle the fallback."
            )
            logger.info(f"Loaded {len(_skill_rows)} skill(s) from Lakebase")
        else:
            logger.info("Skills table exists but is empty, skills disabled")
    except Exception as e:
        logger.warning(f"Could not load skills from Lakebase: {e}")
        logger.info("Skills disabled (table may not exist yet -- run 07-AgentSkillsGeneration)")
else:
    logger.info("Lakebase not configured, skills disabled")

########################################
# MCP PARALLEL EXECUTION
########################################

_CACHED_HOST = os.environ.get("DATABRICKS_HOST")
_CACHED_TOKEN = os.environ.get("DATABRICKS_TOKEN")


def _execute_uc_function_mcp(tool_name: str, args: dict) -> str:
    """Execute a UC function using Databricks MCP with per-thread client isolation."""
    host = os.environ.get("DATABRICKS_HOST", "").rstrip("/")
    if not host:
        host = WORKSPACE_CLIENT.config.host.rstrip("/")
    mcp_server_url = f"{host}/api/2.0/mcp/functions/{CATALOG}/{SCHEMA}"

    mcp_tool_name = _resolve_tool_name(tool_name.replace(".", "__") if "." in tool_name else tool_name)

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    try:
        if _SP_CLIENT_ID and _SP_CLIENT_SECRET:
            thread_workspace_client = WorkspaceClient(config=Config(
                host=_CACHED_HOST,
                client_id=_SP_CLIENT_ID,
                client_secret=_SP_CLIENT_SECRET,
                auth_type="oauth-m2m",
            ))
        elif _CACHED_TOKEN:
            thread_workspace_client = WorkspaceClient(config=Config(
                host=_CACHED_HOST,
                token=_CACHED_TOKEN,
                auth_type="pat",
            ))
        else:
            thread_workspace_client = WorkspaceClient()

        mcp_client = DatabricksMCPClient(
            server_url=mcp_server_url,
            workspace_client=thread_workspace_client
        )

        result = mcp_client.call_tool(mcp_tool_name, args)

        if hasattr(result, 'content'):
            if isinstance(result.content, list):
                return "\n".join(
                    str(item.text if hasattr(item, 'text') else item)
                    for item in result.content
                )
            return str(result.content)
        return str(result)

    except Exception as e:
        logger.error(f"MCP call failed for {tool_name}: {e}")
        raise
    finally:
        loop.close()


########################################
# LAKEBASE CONNECTION POOLING
########################################

class CredentialConnection(psycopg.Connection):
    """psycopg connection class that injects a cached OAuth password per connect."""

    workspace_client = None
    instance_name = None
    _cached_credential = None
    _cache_timestamp = None
    _cache_duration = 3000  # 50 minutes
    _cache_lock = Lock()

    @classmethod
    def connect(cls, conninfo='', **kwargs):
        if cls.workspace_client is None or cls.instance_name is None:
            raise ValueError("workspace_client and instance_name must be set")
        kwargs['password'] = cls._get_cached_credential()
        return super().connect(conninfo, **kwargs)

    @classmethod
    def _get_cached_credential(cls):
        with cls._cache_lock:
            current_time = time.time()
            if (cls._cached_credential is not None and
                cls._cache_timestamp is not None and
                current_time - cls._cache_timestamp < cls._cache_duration):
                return cls._cached_credential

            credential = cls.workspace_client.database.generate_database_credential(
                request_id=str(uuid.uuid4()),
                instance_names=[cls.instance_name]
            )
            cls._cached_credential = credential.token
            cls._cache_timestamp = current_time
            return cls._cached_credential


########################################
# GENIE CONFIGURATION
########################################

class GenieConfig(BaseModel):
    space_id: str
    name: str
    description: str = ""
    max_retries: int = 2


GENIE_CONFIG = GenieConfig(
    space_id=GENIE_SPACE_ID,
    name=GENIE_NAME,
    description="""This agent is a FALLBACK for when UC functions cannot answer the question.
The Genie space contains comprehensive baseball Statcast pitch-level data including:
- Pitch characteristics (velocity, spin, movement, release point)
- Batter outcomes (launch speed, angle, hit distance, wOBA)
- Player and team information
- Historical matchup data
Use this for flexible, novel queries that predefined UC functions cannot handle.""",
    max_retries=2,
)


########################################
# AGENT STATE
########################################

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    original_query: str
    uc_response: str | None
    uc_answered_parts: str | None
    unanswered_parts: str | None
    uc_sufficient: bool
    genie_response: str | None
    genie_error: str | None
    final_response: str | None
    tool_calls_made: list[dict[str, Any]]
    custom_inputs: Optional[dict[str, Any]]
    custom_outputs: Optional[dict[str, Any]]


########################################
# LOAD UC TOOLS
########################################

tools = []
if UC_TOOL_NAMES:
    try:
        print(f"[STARTUP] Loading {len(UC_TOOL_NAMES)} UC tools...")
        uc_toolkit = UCFunctionToolkit(function_names=UC_TOOL_NAMES)
        tools.extend(uc_toolkit.tools)
        print(f"[STARTUP] UC tools loaded successfully: {len(tools)} tools")
    except Exception as e:
        print(f"[STARTUP ERROR] Failed to load UC toolkit: {e}")
        logger.error(f"Failed to load UC toolkit: {e}")
else:
    print("[STARTUP] No UC tools configured")

if SKILL_METADATA_BLOCK:
    from langchain_core.tools import tool as _lc_tool

    @_lc_tool
    def load_skill(filename: str) -> str:
        """Load detailed instructions for a specific agent skill from the Lakebase
        skills table. Call this when a user query matches one of the available skills
        listed in the system prompt. Pass the filename exactly as shown in the
        available_skills block."""
        with mlflow.start_span(name="load_skill", span_type=SpanType.RETRIEVER) as span:
            span.set_inputs({"filename": filename})
            content = _query_skill_content(filename)
            span.set_outputs({"content_length": len(content), "filename": filename})
            return content

    tools.append(load_skill)
    print(f"[STARTUP] load_skill tool registered ({len(_skill_rows)} skills from Lakebase)")


_TOOL_NAME_SUFFIX_MAP = {}
for _tn in UC_TOOL_NAMES:
    _mcp_name = _tn.replace(".", "__")
    _TOOL_NAME_SUFFIX_MAP[_mcp_name] = _mcp_name
    _func_name = _tn.split(".")[-1]
    _TOOL_NAME_SUFFIX_MAP[_func_name] = _mcp_name


def _resolve_tool_name(name: str) -> str:
    """Resolve a potentially truncated tool name to the correct full MCP name.

    The LLM sometimes truncates long catalog names (e.g. 'cmegdemos_catalog' -> 'mos_catalog').
    Match by exact name, then by function-name suffix, then by endswith.
    """
    if name in _TOOL_NAME_SUFFIX_MAP:
        return _TOOL_NAME_SUFFIX_MAP[name]
    parts = name.split("__")
    func_suffix = parts[-1] if parts else name
    if func_suffix in _TOOL_NAME_SUFFIX_MAP:
        resolved = _TOOL_NAME_SUFFIX_MAP[func_suffix]
        logger.info(f"Resolved truncated tool name '{name}' -> '{resolved}'")
        return resolved
    for full_name in _TOOL_NAME_SUFFIX_MAP.values():
        if full_name.endswith(func_suffix):
            logger.info(f"Resolved truncated tool name '{name}' -> '{full_name}'")
            return full_name
    return name


########################################
# MAIN AGENT CLASS
########################################

class CombinedLangGraphAgent(ResponsesAgent):
    """UC-first, Genie-fallback agent with Lakebase memory and parallel MCP tool execution."""

    def __init__(self, lakebase_config: dict[str, Any], genie_config: GenieConfig):
        self.lakebase_config = lakebase_config
        self.genie_config = genie_config
        self.workspace_client = WORKSPACE_CLIENT

        self.model = ChatDatabricks(endpoint=LLM_ENDPOINT_NAME)
        self.system_prompt = SYSTEM_PROMPT
        self.model_with_tools = self.model.bind_tools(tools) if tools else self.model

        self.genie_agent = GenieAgent(
            genie_space_id=genie_config.space_id,
            genie_agent_name=genie_config.name,
            description=genie_config.description,
        )

        self.pool_min_size = int(os.getenv("DB_POOL_MIN_SIZE", "1"))
        self.pool_max_size = int(os.getenv("DB_POOL_MAX_SIZE", "10"))
        self.pool_timeout = float(os.getenv("DB_POOL_TIMEOUT", "30.0"))

        cache_duration_minutes = int(os.getenv("DB_TOKEN_CACHE_MINUTES", "50"))
        CredentialConnection._cache_duration = cache_duration_minutes * 60

        self._connection_pool = None
        if self.lakebase_config.get("conn_host"):
            try:
                self._connection_pool = self._create_rotating_pool()
            except Exception as e:
                logger.warning(f"Failed to create Lakebase connection pool: {e}")

        mlflow.langchain.autolog()

    def _get_username(self) -> str:
        try:
            sp = self.workspace_client.current_service_principal.me()
            return sp.application_id
        except Exception:
            user = self.workspace_client.current_user.me()
            return user.user_name

    def _create_rotating_pool(self) -> ConnectionPool:
        CredentialConnection.workspace_client = self.workspace_client
        CredentialConnection.instance_name = self.lakebase_config["instance_name"]

        username = self._get_username()
        host = self.lakebase_config["conn_host"]
        database = self.lakebase_config.get("conn_db_name", "databricks_postgres")

        pool = ConnectionPool(
            conninfo=f"dbname={database} user={username} host={host} sslmode=require",
            connection_class=CredentialConnection,
            min_size=self.pool_min_size,
            max_size=self.pool_max_size,
            timeout=self.pool_timeout,
            open=True,
            check=ConnectionPool.check_connection,
            kwargs={
                "autocommit": True,
                "row_factory": dict_row,
                "keepalives": 1,
                "keepalives_idle": 60,
                "keepalives_interval": 10,
                "keepalives_count": 5,
            }
        )

        with pool.connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute("SELECT 1")

        return pool

    @contextmanager
    def get_connection(self):
        if not self._connection_pool:
            yield None
            return

        max_retries = 3
        retry_count = 0

        while retry_count < max_retries:
            try:
                with self._connection_pool.connection() as conn:
                    with conn.cursor() as cursor:
                        cursor.execute("SELECT 1")
                    yield conn
                    return
            except (psycopg.OperationalError, psycopg.InterfaceError):
                retry_count += 1
                if retry_count >= max_retries:
                    self._connection_pool = self._create_rotating_pool()
                    with self._connection_pool.connection() as conn:
                        yield conn
                        return
                time.sleep(0.5 * retry_count)

    def _parallel_tool_node(self, state: AgentState) -> dict:
        """Execute all tool calls in parallel using MCP with MLflow tracing.

        Skill-first prioritization: when the LLM requests load_skill alongside
        UC functions, execute ONLY the skill calls first and defer the rest
        with a placeholder ToolMessage. This way the next LLM turn reads the
        skill instructions before choosing which UC functions to call.
        """
        messages = state["messages"]
        last_message = messages[-1] if messages else None

        if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
            return {"messages": [], "tool_calls_made": []}

        tool_calls = last_message.tool_calls

        skill_calls = [tc for tc in tool_calls if tc["name"] == "load_skill"]
        other_calls = [tc for tc in tool_calls if tc["name"] != "load_skill"]

        _deferred_calls = []
        if skill_calls and other_calls:
            logger.info(
                f"Skill-first: executing {len(skill_calls)} load_skill call(s), "
                f"deferring {len(other_calls)} other tool call(s)"
            )
            _deferred_calls = other_calls
            tool_calls = skill_calls

        start_time = time.time()

        with ThreadPoolExecutor(max_workers=min(len(tool_calls), 10)) as executor:
            futures = {}
            tool_start_times = {}
            for tc in tool_calls:
                tool_start_times[tc["id"]] = time.time()
                if tc["name"] == "load_skill":
                    future = executor.submit(load_skill.invoke, tc["args"])
                elif tc["name"].startswith("$GENIE"):
                    future = executor.submit(
                        lambda: "Genie is not a direct tool. It will be consulted automatically "
                                "if the UC function results are insufficient. Continue with your "
                                "analysis using the UC function data you already have."
                    )
                else:
                    future = executor.submit(_execute_uc_function_mcp, tc["name"], tc["args"])
                futures[future] = {"id": tc["id"], "name": tc["name"], "args": tc["args"]}

            tool_results = []
            for future in as_completed(futures):
                tool_info = futures[future]
                elapsed_tool = time.time() - tool_start_times[tool_info["id"]]
                try:
                    result = future.result()
                    error = False
                except Exception as e:
                    result = f"Error: {str(e)}"
                    error = True

                tool_results.append({
                    "id": tool_info["id"],
                    "name": tool_info["name"],
                    "args": tool_info["args"],
                    "result": result,
                    "duration": elapsed_tool,
                    "error": error
                })

        elapsed = time.time() - start_time
        logger.info(f"Parallel tool execution: {len(tool_results)} tools in {elapsed:.2f}s")

        with mlflow.start_span(
            name=f"parallel_tools ({len(tool_results)} tools, {elapsed:.2f}s)",
            span_type=SpanType.TOOL
        ) as parent_span:
            parent_span.set_inputs({
                "num_tools": len(tool_results),
                "execution_mode": "parallel_mcp",
                "tool_names": [tr["name"] for tr in tool_results]
            })
            parent_span.set_attribute("wall_time_seconds", elapsed)

            for tr in tool_results:
                with mlflow.start_span(
                    name=f"{tr['name']} ({tr['duration']:.2f}s)",
                    span_type=SpanType.TOOL
                ) as span:
                    span.set_inputs({"tool_name": tr["name"], "args": tr["args"]})
                    span.set_outputs({
                        "execution_time_seconds": tr["duration"],
                        "result_preview": tr["result"][:500] if tr["result"] else "",
                        "error": tr["error"]
                    })

            parent_span.set_outputs({
                "completed": len(tool_results),
                "total_wall_time_seconds": elapsed,
            })

        tool_messages = [
            ToolMessage(content=tr["result"], tool_call_id=tr["id"])
            for tr in tool_results
        ]

        for dtc in _deferred_calls:
            tool_messages.append(
                ToolMessage(
                    content=(
                        "This tool was not executed yet. You loaded a skill first. "
                        "Now that you have read the skill instructions, please call "
                        "this tool again with the appropriate parameters."
                    ),
                    tool_call_id=dtc["id"],
                )
            )

        return {"messages": tool_messages, "tool_calls_made": tool_results}

    def _evaluate_sufficiency(self, state: AgentState) -> dict:
        original_query = state.get("original_query", "")
        uc_response = state.get("uc_response", "")

        eval_prompt = f"""You are evaluating whether a response adequately answers a user's question.
The question may have MULTIPLE parts. Evaluate EACH part separately.

Original Question: {original_query}

Response from UC Functions Agent: {uc_response}

Analyze the response and categorize it:
1. FULLY_ANSWERED - The response completely answers ALL parts with relevant data
2. PARTIALLY_ANSWERED - The response answers SOME parts but not others
3. NOT_ANSWERED - The response doesn't answer the question (just "I cannot answer" or errors)

If PARTIALLY_ANSWERED, identify what parts were NOT answered.

Respond in this EXACT format:
STATUS: [FULLY_ANSWERED or PARTIALLY_ANSWERED or NOT_ANSWERED]
ANSWERED_PARTS: [Brief summary of what was answered, or "None"]
UNANSWERED_PARTS: [Specific questions that still need answers, or "None"]

Your evaluation:"""

        eval_result = self.model.invoke([HumanMessage(content=eval_prompt)])
        eval_content = eval_result.content.upper()

        is_sufficient = "FULLY_ANSWERED" in eval_content
        is_partial = "PARTIALLY_ANSWERED" in eval_content

        answered_parts = None
        unanswered_parts = None

        try:
            lines = eval_result.content.split('\n')
            for line in lines:
                if line.upper().startswith("ANSWERED_PARTS:"):
                    answered_parts = line.split(":", 1)[1].strip()
                    if answered_parts.upper() == "NONE":
                        answered_parts = None
                elif line.upper().startswith("UNANSWERED_PARTS:"):
                    unanswered_parts = line.split(":", 1)[1].strip()
                    if unanswered_parts.upper() == "NONE":
                        unanswered_parts = None
        except Exception as e:
            logger.warning(f"Failed to parse sufficiency evaluation: {e}")

        if is_partial and unanswered_parts:
            status = "PARTIALLY_ANSWERED"
            result = {
                "uc_sufficient": False,
                "uc_answered_parts": answered_parts,
                "unanswered_parts": unanswered_parts,
            }
        elif is_sufficient:
            status = "FULLY_ANSWERED"
            result = {"uc_sufficient": True, "uc_answered_parts": answered_parts, "unanswered_parts": None}
        else:
            status = "NOT_ANSWERED"
            result = {"uc_sufficient": False, "uc_answered_parts": None, "unanswered_parts": original_query}

        with mlflow.start_span(name=f"sufficiency_eval ({status})", span_type=SpanType.LLM) as span:
            span.set_inputs({"original_query": original_query})
            span.set_outputs({"status": status, "will_fallback_to_genie": not result["uc_sufficient"]})

        return result

    def _genie_fallback_node(self, state: AgentState) -> dict:
        """Fall back to Genie for unanswered parts. Dynamically loads Genie skills first."""
        original_query = state.get("original_query", "")
        unanswered_parts = state.get("unanswered_parts", "")

        if SKILL_METADATA_BLOCK:
            try:
                conn = _get_skill_db_conn()
                try:
                    with conn.cursor() as cur:
                        cur.execute(
                            "SELECT name, content FROM skills "
                            "WHERE lower(description) LIKE '%genie%' "
                            "OR lower(name) LIKE '%genie%'"
                        )
                        genie_skills = cur.fetchall()
                finally:
                    conn.close()

                if genie_skills:
                    with mlflow.start_span(name="load_genie_skills", span_type=SpanType.RETRIEVER) as span:
                        span.set_inputs({"count": len(genie_skills), "names": [s["name"] for s in genie_skills]})
                        for gs in genie_skills:
                            logger.info(f"Loaded Genie skill: {gs['name']}")
                        span.set_outputs({"loaded": [s["name"] for s in genie_skills]})
            except Exception as e:
                genie_skills = []
                logger.warning(f"Could not load Genie skills: {e}")
        else:
            genie_skills = []

        if unanswered_parts and unanswered_parts != original_query:
            genie_query = f"""I need help answering a specific part of a question about baseball data.
The user's full question was: {original_query}

I was able to answer part of it, but I need your help with:
{unanswered_parts}

Please focus on answering ONLY the part I couldn't answer."""
        else:
            genie_query = f"""I need help answering this question about baseball data.
Question: {original_query}
Please use your data access capabilities to answer this question."""

        if genie_skills:
            skill_guidance = "\n\n".join(
                f"[Skill: {gs['name']}]\n{gs['content']}" for gs in genie_skills
            )
            genie_query = (
                f"The following skill guidance applies to this query:\n\n"
                f"{skill_guidance}\n\n---\n\n{genie_query}"
            )

        genie_messages = [HumanMessage(content=genie_query)]

        genie_response = ""
        genie_error = None
        start_time = time.time()

        for attempt in range(self.genie_config.max_retries + 1):
            try:
                logger.info(f"Genie fallback attempt {attempt + 1}")
                result = self.genie_agent.invoke({"messages": genie_messages})

                for msg in reversed(result.get("messages", [])):
                    if hasattr(msg, "content") and msg.content:
                        genie_response = msg.content
                        break

                if genie_response:
                    break

            except Exception as e:
                genie_error = f"Genie error: {str(e)}"
                logger.warning(f"Genie error on attempt {attempt + 1}: {e}")
                if attempt < self.genie_config.max_retries:
                    time.sleep(2 ** attempt)

        elapsed = time.time() - start_time

        with mlflow.start_span(name=f"genie_fallback ({elapsed:.2f}s)", span_type=SpanType.CHAIN) as span:
            span.set_inputs({"genie_space_id": self.genie_config.space_id, "original_query": original_query})
            span.set_outputs({"success": bool(genie_response), "duration_seconds": elapsed})

        return {"genie_response": genie_response, "genie_error": genie_error}

    def _synthesize_response(self, state: AgentState) -> dict:
        uc_response = state.get("uc_response", "")
        genie_response = state.get("genie_response", "")
        genie_error = state.get("genie_error")
        uc_sufficient = state.get("uc_sufficient", False)
        uc_answered_parts = state.get("uc_answered_parts")
        unanswered_parts = state.get("unanswered_parts")
        original_query = state.get("original_query", "")

        if uc_sufficient:
            final_response = uc_response
        elif genie_response:
            if uc_answered_parts and unanswered_parts != original_query:
                synthesis_prompt = f"""Combine two partial responses into a unified answer.

CURRENT QUESTION (answer ONLY this): {original_query}

PART 1 - From UC Functions:
{uc_response}

PART 2 - From Genie:
{genie_response}

IMPORTANT: Only include information that DIRECTLY answers the current question above.
Do NOT include information from prior conversation turns unless explicitly referenced.
Create a UNIFIED response that presents all relevant information clearly without mentioning different systems."""
            else:
                synthesis_prompt = f"""Synthesize a response based on available information.

CURRENT QUESTION (answer ONLY this): {original_query}

Available Information:
- UC Functions: {uc_response}
- Genie: {genie_response}

IMPORTANT: Only include information that DIRECTLY answers the current question.
Provide a clear, focused response."""

            synthesis_result = self.model.invoke([HumanMessage(content=synthesis_prompt)])
            final_response = synthesis_result.content

        elif genie_error:
            if uc_response and uc_answered_parts:
                final_response = f"""{uc_response}

---
Note: I answered part of your question above but couldn't get additional information for: {unanswered_parts}
Please try asking about that specific part again."""
            else:
                final_response = f"I couldn't fully answer your question. Error: {genie_error}"
        else:
            final_response = uc_response or "I wasn't able to find an answer."

        return {"final_response": final_response, "messages": [AIMessage(content=final_response)]}

    def _create_graph(self, checkpointer=None):
        def should_continue_tools(state: AgentState):
            messages = state["messages"]
            last_message = messages[-1] if messages else None
            if isinstance(last_message, AIMessage) and last_message.tool_calls:
                return "tools"
            return "evaluate"

        def route_after_evaluation(state: AgentState) -> Literal["genie_fallback", "synthesize"]:
            if state.get("uc_sufficient", False):
                return "synthesize"
            return "genie_fallback"

        if self.system_prompt:
            base_prompt_text = self.system_prompt.format() if hasattr(self.system_prompt, 'format') else str(self.system_prompt)
            prompt_text = (base_prompt_text + SKILL_METADATA_BLOCK) if SKILL_METADATA_BLOCK else base_prompt_text
            preprocessor = RunnableLambda(
                lambda state: [{"role": "system", "content": prompt_text}] + list(state["messages"])
            )
        else:
            preprocessor = RunnableLambda(lambda state: list(state["messages"]))

        model_runnable = preprocessor | self.model_with_tools

        def call_model(state: AgentState, config: RunnableConfig):
            response = model_runnable.invoke(state, config)
            original_query = state.get("original_query", "")
            if not original_query:
                for msg in reversed(state["messages"]):
                    if isinstance(msg, HumanMessage):
                        original_query = msg.content
                        break
            return {"messages": [response], "original_query": original_query}

        def extract_uc_response(state: AgentState):
            messages = state["messages"]
            uc_response = ""
            for msg in reversed(messages):
                if isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
                    uc_response = msg.content
                    break
            return {"uc_response": uc_response}

        workflow = StateGraph(AgentState)
        workflow.add_node("agent", RunnableLambda(call_model))
        workflow.add_node("tools", self._parallel_tool_node)
        workflow.add_node("extract_response", extract_uc_response)
        workflow.add_node("evaluate", self._evaluate_sufficiency)
        workflow.add_node("genie_fallback", self._genie_fallback_node)
        workflow.add_node("synthesize", self._synthesize_response)

        workflow.set_entry_point("agent")
        workflow.add_conditional_edges(
            "agent",
            should_continue_tools,
            {"tools": "tools", "evaluate": "extract_response"}
        )
        workflow.add_edge("tools", "agent")
        workflow.add_edge("extract_response", "evaluate")
        workflow.add_conditional_edges(
            "evaluate",
            route_after_evaluation,
            {"genie_fallback": "genie_fallback", "synthesize": "synthesize"}
        )
        workflow.add_edge("genie_fallback", "synthesize")
        workflow.add_edge("synthesize", END)

        return workflow.compile(checkpointer=checkpointer)

    def _get_or_create_thread_id(self, request: ResponsesAgentRequest) -> str:
        ci = dict(request.custom_inputs or {})
        if "thread_id" in ci:
            return ci["thread_id"]
        if request.context and getattr(request.context, "conversation_id", None):
            return request.context.conversation_id
        return str(uuid.uuid4())

    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        thread_id = self._get_or_create_thread_id(request)
        ci = dict(request.custom_inputs or {})
        ci["thread_id"] = thread_id
        request.custom_inputs = ci

        outputs = [
            event.item
            for event in self.predict_stream(request)
            if event.type == "response.output_item.done"
        ]
        return ResponsesAgentResponse(output=outputs, custom_outputs={"thread_id": thread_id})

    def predict_stream(
        self,
        request: ResponsesAgentRequest,
    ) -> Generator[ResponsesAgentStreamEvent, None, None]:
        thread_id = self._get_or_create_thread_id(request)

        ci = dict(request.custom_inputs or {})
        ci["thread_id"] = thread_id
        request.custom_inputs = ci

        cc_msgs = self.prep_msgs_for_cc_llm([i.model_dump() for i in request.input])
        checkpoint_config = {"configurable": {"thread_id": thread_id}}

        lc_messages = []
        for msg in cc_msgs:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "user":
                lc_messages.append(HumanMessage(content=content))
            elif role == "assistant":
                lc_messages.append(AIMessage(content=content))

        with mlflow.start_span(name="lakebase_session", span_type=SpanType.RETRIEVER) as db_span:
            db_span.set_inputs({
                "thread_id": thread_id,
                "lakebase_instance": self.lakebase_config.get("instance_name", "unknown"),
                "memory_enabled": bool(self._connection_pool)
            })

            with self.get_connection() as conn:
                checkpointer = PostgresSaver(conn) if conn else None
                graph = self._create_graph(checkpointer=checkpointer)

                node_count = 0
                final_response = None
                emitted_tool_calls = set()
                tracked_unanswered_parts = ""

                for event in graph.stream(
                    {"messages": lc_messages},
                    checkpoint_config,
                    stream_mode=["updates", "messages"]
                ):
                    if event[0] == "updates":
                        node_count += 1
                        node_name = list(event[1].keys())[0] if event[1] else ""
                        node_data = event[1].get(node_name, {})

                        if node_name == "tools" and "tool_calls_made" in node_data:
                            for tc in node_data["tool_calls_made"]:
                                if tc["id"] not in emitted_tool_calls:
                                    emitted_tool_calls.add(tc["id"])
                                    yield ResponsesAgentStreamEvent(
                                        type="response.output_item.done",
                                        item=self.create_function_call_item(
                                            id=str(uuid.uuid4()),
                                            call_id=tc["id"],
                                            name=tc["name"],
                                            arguments=json.dumps(tc["args"]) if isinstance(tc["args"], dict) else tc["args"],
                                        ),
                                        custom_outputs={"thread_id": thread_id}
                                    )
                                    yield ResponsesAgentStreamEvent(
                                        type="response.output_item.done",
                                        item=self.create_function_call_output_item(
                                            call_id=tc["id"],
                                            output=tc["result"][:2000] if tc["result"] else "",
                                        ),
                                        custom_outputs={"thread_id": thread_id}
                                    )

                        if node_name == "evaluate" and "unanswered_parts" in node_data:
                            tracked_unanswered_parts = node_data.get("unanswered_parts", "")

                        if node_name == "genie_fallback":
                            genie_call_id = f"genie-{uuid.uuid4()}"
                            genie_response = node_data.get("genie_response", "")
                            query_display = tracked_unanswered_parts if tracked_unanswered_parts else "Genie fallback query"
                            yield ResponsesAgentStreamEvent(
                                type="response.output_item.done",
                                item=self.create_function_call_item(
                                    id=str(uuid.uuid4()),
                                    call_id=genie_call_id,
                                    name="genie_space_query",
                                    arguments=json.dumps({"query": query_display[:200]}),
                                ),
                                custom_outputs={"thread_id": thread_id}
                            )
                            yield ResponsesAgentStreamEvent(
                                type="response.output_item.done",
                                item=self.create_function_call_output_item(
                                    call_id=genie_call_id,
                                    output=genie_response[:500] if genie_response else "(queried Genie space)",
                                ),
                                custom_outputs={"thread_id": thread_id}
                            )

                        if node_name == "synthesize" and "final_response" in node_data:
                            final_response = node_data["final_response"]
                        elif node_name == "synthesize" and "messages" in node_data:
                            for msg in node_data["messages"]:
                                if isinstance(msg, AIMessage) and msg.content:
                                    final_response = msg.content

                if final_response:
                    yield ResponsesAgentStreamEvent(
                        type="response.output_item.done",
                        item=self.create_text_output_item(
                            text=final_response,
                            id=str(uuid.uuid4()),
                        ),
                        custom_outputs={"thread_id": thread_id}
                    )

                db_span.set_outputs({
                    "status": "completed",
                    "thread_id": thread_id,
                    "nodes_executed": node_count,
                    "tool_calls_emitted": len(emitted_tool_calls)
                })


########################################
# INSTANTIATE AGENT
########################################

AGENT = CombinedLangGraphAgent(LAKEBASE_CONFIG, GENIE_CONFIG)
mlflow.models.set_model(AGENT)


########################################
# AGENTSERVER HANDLERS (Databricks Apps deployment path)
########################################
#
# These two async functions are what `mlflow.genai.agent_server.AgentServer`
# wires onto `POST /invocations` (and the streaming variant) when the module
# is imported by `start_server.py`.
#
# The MLflow `ResponsesAgent` subclass above (CombinedLangGraphAgent) is kept
# intact so the notebook deployment path (notebook 03/08 logging the module
# as a pyfunc model + Model Serving endpoint) continues to work unchanged.
# The handlers below just bridge that sync `predict` / `predict_stream`
# interface into the async generator shape AgentServer expects.

from typing import AsyncGenerator  # noqa: E402

from mlflow.genai.agent_server import invoke, stream  # noqa: E402

from agent_server.utils import get_session_id  # noqa: E402


@invoke()
async def invoke_handler(request: ResponsesAgentRequest) -> ResponsesAgentResponse:
    """Non-streaming /invocations entrypoint.

    Collects all events from the streaming handler and returns them as a
    single ResponsesAgentResponse — same pattern as the official template.
    """
    if session_id := get_session_id(request):
        mlflow.update_current_trace(metadata={"mlflow.trace.session": session_id})

    outputs = [
        event.item
        async for event in stream_handler(request)
        if event.type == "response.output_item.done"
    ]
    return ResponsesAgentResponse(
        output=outputs,
        custom_outputs={"thread_id": session_id} if session_id else None,
    )


@stream()
async def stream_handler(
    request: ResponsesAgentRequest,
) -> AsyncGenerator[ResponsesAgentStreamEvent, None]:
    """Streaming /invocations entrypoint.

    Bridges `AGENT.predict_stream` (a synchronous generator that drives the
    LangGraph state machine, opens a Lakebase connection, etc.) into an
    async generator by running the producer on a thread and shuttling
    events through an asyncio.Queue.
    """
    if session_id := get_session_id(request):
        mlflow.update_current_trace(metadata={"mlflow.trace.session": session_id})

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue(maxsize=64)
    SENTINEL = object()

    def producer():
        try:
            for event in AGENT.predict_stream(request):
                asyncio.run_coroutine_threadsafe(queue.put(event), loop).result()
        except Exception as exc:
            logger.exception("agent stream failed")
            asyncio.run_coroutine_threadsafe(
                queue.put(("__error__", exc)), loop
            ).result()
        finally:
            asyncio.run_coroutine_threadsafe(queue.put(SENTINEL), loop).result()

    loop.run_in_executor(None, producer)

    while True:
        item = await queue.get()
        if item is SENTINEL:
            return
        if isinstance(item, tuple) and item and item[0] == "__error__":
            raise item[1]
        yield item
