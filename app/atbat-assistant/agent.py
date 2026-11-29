"""
Combined Agent with Skills: UC-First with Genie Fallback + Lakebase Memory + Parallel MCP Tool Calling

This agent combines:
1. UC functions tried FIRST via parallel MCP execution (deterministic, fast)
2. Sufficiency evaluation with partial answer detection
3. Genie fallback for unanswered parts (flexible, novel queries)
4. Lakebase PostgreSQL memory for conversation persistence
5. Connection pooling and OAuth credential caching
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
    """Get dbutils for secrets access."""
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
        except:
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

# Extract configuration values
PROMPT_NAME = CONFIG["prompt_registry"]["prompt_name"]
LLM_ENDPOINT_NAME = CONFIG["llm"]["endpoint_name"]
UC_TOOL_NAMES = CONFIG["tools"]["uc_tool_names"]
CATALOG = CONFIG["workspace"]["catalog"]
SCHEMA = CONFIG["workspace"]["schema"]

# Genie configuration
GENIE_SPACE_ID = CONFIG["genie"]["space_id"]
GENIE_NAME = CONFIG["genie"]["name"]

# Auth configuration
SECRET_SCOPE_NAME = CONFIG["prompt_registry_auth"]["secret_scope_name"]
CLIENT_ID_KEY = CONFIG["prompt_registry_auth"]["oauth_client_id_key"]
CLIENT_SECRET_KEY = CONFIG["prompt_registry_auth"]["oauth_client_secret_key"]
DATABRICKS_HOST = CONFIG["prompt_registry_auth"]["databricks_host"]

# Set DATABRICKS_HOST if configured
if DATABRICKS_HOST and not os.getenv("DATABRICKS_HOST"):
    os.environ["DATABRICKS_HOST"] = DATABRICKS_HOST.rstrip("/")

# Resolve OAuth M2M credentials for an OPTIONAL dedicated service principal.
#
# Auth resolution order (single, documented path):
#   1. Databricks App process: read an *optional* dedicated SP from the env vars
#      ATBAT_OAUTH_CLIENT_ID / ATBAT_OAUTH_CLIENT_SECRET (surfaced by app.yaml
#      `valueFrom` secret resources). `dbutils` does NOT exist in an App process,
#      so the env path is the one that works there.
#   2. Notebook runtime: fall back to reading the SP from the secret scope via
#      dbutils (the original notebook behavior).
#   3. Default (recommended for Databricks Apps): if neither is set, use the
#      App's built-in service-principal identity via the SDK's default auth
#      (`WorkspaceClient()` auto-detects the injected DATABRICKS_CLIENT_ID/SECRET).
#      Grant THAT app SP the backing resources (see app.yaml / README).
_SP_CLIENT_ID = os.getenv("ATBAT_OAUTH_CLIENT_ID")
_SP_CLIENT_SECRET = os.getenv("ATBAT_OAUTH_CLIENT_SECRET")
if (not _SP_CLIENT_ID or not _SP_CLIENT_SECRET) and dbutils:
    try:
        _SP_CLIENT_ID = dbutils.secrets.get(scope=SECRET_SCOPE_NAME, key=CLIENT_ID_KEY).strip()
        _SP_CLIENT_SECRET = dbutils.secrets.get(scope=SECRET_SCOPE_NAME, key=CLIENT_SECRET_KEY).strip()
    except Exception:
        _SP_CLIENT_ID = _SP_CLIENT_ID or None
        _SP_CLIENT_SECRET = _SP_CLIENT_SECRET or None

# Create WorkspaceClient: use an explicit OAuth M2M SP only if one was provided;
# otherwise rely on default SDK auth (the App's built-in service principal).
# Explicit auth_type prevents the SDK from discovering a stray DATABRICKS_TOKEN
# in the environment and raising a dual-auth conflict.
if _SP_CLIENT_ID and _SP_CLIENT_SECRET:
    logger.info("Using explicit OAuth M2M service principal for Databricks auth")
    WORKSPACE_CLIENT = WorkspaceClient(config=Config(
        host=os.environ.get("DATABRICKS_HOST"),
        client_id=_SP_CLIENT_ID,
        client_secret=_SP_CLIENT_SECRET,
        auth_type="oauth-m2m",
    ))
else:
    logger.info("Using default SDK auth (Databricks App built-in service principal)")
    WORKSPACE_CLIENT = WorkspaceClient()

# Ensure DATABRICKS_HOST is set
if not os.environ.get("DATABRICKS_HOST") and WORKSPACE_CLIENT.config.host:
    os.environ["DATABRICKS_HOST"] = WORKSPACE_CLIENT.config.host.rstrip("/")

# MLflow setup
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

# Load system prompt.
#
# The registered production prompt is core to the agent's behavior (analysis
# format, tool-use rules, skill routing). Running without it is a material
# behavior change, so we FAIL FAST if it cannot load. The original notebook
# tolerated a None fallback; to preserve that escape hatch set
# ALLOW_MISSING_SYSTEM_PROMPT=true, in which case we proceed with NO system
# prompt but log loudly.
PROMPT_URI_AGENT = f"prompts:/{PROMPT_NAME}@production"
_ALLOW_MISSING_PROMPT = os.getenv("ALLOW_MISSING_SYSTEM_PROMPT", "false").lower() == "true"
try:
    SYSTEM_PROMPT = mlflow.genai.load_prompt(PROMPT_URI_AGENT)
except Exception as e:
    if _ALLOW_MISSING_PROMPT:
        SYSTEM_PROMPT = None
        logger.error(
            "WARNING: could not load registered system prompt '%s' and "
            "ALLOW_MISSING_SYSTEM_PROMPT=true; agent will run with NO system "
            "prompt, which materially degrades its behavior.",
            PROMPT_URI_AGENT,
        )
    else:
        raise RuntimeError(
            f"Failed to load the registered production system prompt "
            f"'{PROMPT_URI_AGENT}'. The agent will not behave correctly without "
            f"it. Verify the prompt is registered and the service principal can "
            f"read it, or set ALLOW_MISSING_SYSTEM_PROMPT=true to run without it."
        ) from e

# Lakebase Configuration (moved before skills -- skills are loaded from Lakebase)
DISABLE_LAKEBASE = os.getenv("DISABLE_LAKEBASE", "false").lower() == "true"

if DISABLE_LAKEBASE:
    logger.info("Lakebase DISABLED via DISABLE_LAKEBASE env var")
    LAKEBASE_CONFIG = {"instance_name": "", "conn_host": ""}
else:
    LAKEBASE_CONFIG = {
        "instance_name": CONFIG["lakebase"]["instance_name"],
        "conn_host": CONFIG["lakebase"]["conn_host"],
        "conn_db_name": "databricks_postgres",
        "conn_ssl_mode": "require",
    }
    # Avoid logging the Lakebase host/instance at info level (potentially sensitive).
    logger.info("Lakebase configured: %s", bool(LAKEBASE_CONFIG["conn_host"]))
    logger.debug("Lakebase instance: %s", LAKEBASE_CONFIG["instance_name"])

########################################
# LAKEBASE SKILL QUERIES
########################################

# Lightweight credential cache for skill-related DB queries.
# Avoids creating a full ConnectionPool just for occasional skill reads.
_skill_db_cache = {"token": None, "timestamp": 0, "username": None}


def _get_skill_db_conn():
    """Return a short-lived psycopg connection for skill table queries.

    Caches the database credential for 50 minutes (matching CredentialConnection)
    and the username for the lifetime of the process.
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
    """Load skill name/description/filename from the Lakebase skills table."""
    conn = _get_skill_db_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT name, description, filename FROM skills ORDER BY name")
            return cur.fetchall()
    finally:
        conn.close()


def _query_skill_content(filename):
    """Load a single skill's full content from the Lakebase skills table."""
    conn = _get_skill_db_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT content FROM skills WHERE filename = %s", (filename,))
            row = cur.fetchone()
            return row["content"] if row else f"Skill '{filename}' not found in database."
    finally:
        conn.close()


# Load skill metadata from Lakebase at startup
SKILL_METADATA_BLOCK = ""

if LAKEBASE_CONFIG.get("conn_host"):
    try:
        _skill_rows = _query_skills_metadata()
        if _skill_rows:
            _skills_xml = []
            _genie_skill_count = 0
            for _s in _skill_rows:
                # Exclude Genie-related skills from the metadata block.
                # They are loaded automatically in _genie_fallback_node.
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

# Cache auth for per-thread MCP clients (reuse the same local SP creds)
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
        # Create per-thread client — explicit auth_type avoids dual-auth
        # conflicts when the notebook runtime re-injects DATABRICKS_TOKEN.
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
    """Custom connection class with OAuth token caching."""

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
    """State for the combined agent with memory and Genie fallback."""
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

# Add skill loader tool if skills are available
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


# Build lookup for resolving potentially truncated tool names from LLM
_TOOL_NAME_SUFFIX_MAP = {}
for _tn in UC_TOOL_NAMES:
    # Full dotted name -> underscored MCP name
    _mcp_name = _tn.replace(".", "__")
    _TOOL_NAME_SUFFIX_MAP[_mcp_name] = _mcp_name
    # Also map by just the function name (last segment)
    _func_name = _tn.split(".")[-1]
    _TOOL_NAME_SUFFIX_MAP[_func_name] = _mcp_name


def _resolve_tool_name(name: str) -> str:
    """Resolve a potentially truncated tool name to the correct full MCP name.
    
    The LLM sometimes truncates long catalog names (e.g. 'cmegdemos_catalog' -> 'mos_catalog').
    This resolves by matching the function suffix.
    """
    if name in _TOOL_NAME_SUFFIX_MAP:
        return _TOOL_NAME_SUFFIX_MAP[name]
    # Try matching by suffix (function name after last __)
    parts = name.split("__")
    func_suffix = parts[-1] if parts else name
    if func_suffix in _TOOL_NAME_SUFFIX_MAP:
        resolved = _TOOL_NAME_SUFFIX_MAP[func_suffix]
        logger.info(f"Resolved truncated tool name '{name}' -> '{resolved}'")
        return resolved
    # Try endswith matching
    for full_name in _TOOL_NAME_SUFFIX_MAP.values():
        if full_name.endswith(func_suffix):
            logger.info(f"Resolved truncated tool name '{name}' -> '{full_name}'")
            return full_name
    return name


########################################
# MAIN AGENT CLASS
########################################

class CombinedLangGraphAgent(ResponsesAgent):
    """
    Combined agent with:
    - UC-first, Genie-fallback architecture
    - Parallel MCP tool execution
    - Lakebase PostgreSQL memory
    - Partial answer detection
    """

    def __init__(self, lakebase_config: dict[str, Any], genie_config: GenieConfig):
        self.lakebase_config = lakebase_config
        self.genie_config = genie_config
        self.workspace_client = WORKSPACE_CLIENT

        # LLM setup
        self.model = ChatDatabricks(endpoint=LLM_ENDPOINT_NAME)
        self.system_prompt = SYSTEM_PROMPT
        self.model_with_tools = self.model.bind_tools(tools) if tools else self.model

        # Genie agent
        self.genie_agent = GenieAgent(
            genie_space_id=genie_config.space_id,
            genie_agent_name=genie_config.name,
            description=genie_config.description,
        )

        # Connection pool settings
        self.pool_min_size = int(os.getenv("DB_POOL_MIN_SIZE", "1"))
        self.pool_max_size = int(os.getenv("DB_POOL_MAX_SIZE", "10"))
        self.pool_timeout = float(os.getenv("DB_POOL_TIMEOUT", "30.0"))

        cache_duration_minutes = int(os.getenv("DB_TOKEN_CACHE_MINUTES", "50"))
        CredentialConnection._cache_duration = cache_duration_minutes * 60

        # Only create pool if Lakebase is configured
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

        # Test connection
        with pool.connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute("SELECT 1")

        return pool

    @contextmanager
    def get_connection(self):
        """Get a validated connection from the pool with retry logic."""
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
            except (psycopg.OperationalError, psycopg.InterfaceError) as e:
                retry_count += 1
                if retry_count >= max_retries:
                    self._connection_pool = self._create_rotating_pool()
                    with self._connection_pool.connection() as conn:
                        yield conn
                        return
                time.sleep(0.5 * retry_count)

    def _parallel_tool_node(self, state: AgentState) -> dict:
        """Execute all tool calls in parallel using MCP with MLflow tracing.

        Skill-first prioritization: if any tool call is load_skill, execute ONLY
        those calls and return early. The LLM will see the skill instructions
        before deciding which UC functions to call on the next turn.
        """
        messages = state["messages"]
        last_message = messages[-1] if messages else None

        if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
            return {"messages": [], "tool_calls_made": []}

        tool_calls = last_message.tool_calls

        # Separate load_skill calls from other tool calls
        skill_calls = [tc for tc in tool_calls if tc["name"] == "load_skill"]
        other_calls = [tc for tc in tool_calls if tc["name"] != "load_skill"]

        # If there are skill calls, execute ONLY those first so the LLM reads
        # the skill instructions before issuing UC function calls.
        # We must still return ToolMessage placeholders for the deferred calls
        # because the API requires every tool_use to have a matching tool_result.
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
                # Route local tools directly, Genie gracefully, UC tools through MCP
                if tc["name"] == "load_skill":
                    future = executor.submit(load_skill.invoke, tc["args"])
                elif tc["name"].startswith("$GENIE"):
                    # Genie is handled by the genie_fallback graph node, not as a tool call.
                    # Return a message so the LLM knows it will be consulted automatically.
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

        # MLflow tracing for parallel tool execution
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

        # For deferred tool calls, return placeholder ToolMessages so every
        # tool_use block has a matching tool_result (required by the API).
        # The message tells the LLM to re-issue these calls now that it has
        # the skill instructions in context.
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
        """Evaluate if UC response is sufficient, partial, or not answered."""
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

        # MLflow tracing
        with mlflow.start_span(name=f"sufficiency_eval ({status})", span_type=SpanType.LLM) as span:
            span.set_inputs({"original_query": original_query})
            span.set_outputs({"status": status, "will_fallback_to_genie": not result["uc_sufficient"]})

        return result

    def _genie_fallback_node(self, state: AgentState) -> dict:
        """Fall back to Genie for unanswered parts.

        Before executing the Genie query, dynamically loads any skills whose
        description mentions Genie so the agent has relevant guidance.
        """
        original_query = state.get("original_query", "")
        unanswered_parts = state.get("unanswered_parts", "")

        # Dynamically load Genie-related skills before the fallback query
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

        # If Genie skills were loaded, prepend their guidance to the query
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
        """Synthesize final response from UC and Genie outputs."""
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
        """Create the LangGraph workflow with UC-first, Genie-fallback pattern."""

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

        # Preprocessor with system prompt (append skill metadata if available)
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

        # Add nodes
        workflow.add_node("agent", RunnableLambda(call_model))
        workflow.add_node("tools", self._parallel_tool_node)
        workflow.add_node("extract_response", extract_uc_response)
        workflow.add_node("evaluate", self._evaluate_sufficiency)
        workflow.add_node("genie_fallback", self._genie_fallback_node)
        workflow.add_node("synthesize", self._synthesize_response)

        # Add edges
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
        """Streaming prediction with PostgreSQL checkpointing and MLflow tracing."""
        thread_id = self._get_or_create_thread_id(request)

        ci = dict(request.custom_inputs or {})
        ci["thread_id"] = thread_id
        request.custom_inputs = ci

        cc_msgs = self.prep_msgs_for_cc_llm([i.model_dump() for i in request.input])
        checkpoint_config = {"configurable": {"thread_id": thread_id}}

        # Convert to LangChain messages
        lc_messages = []
        for msg in cc_msgs:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "user":
                lc_messages.append(HumanMessage(content=content))
            elif role == "assistant":
                lc_messages.append(AIMessage(content=content))

        # MLflow tracing for Lakebase session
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

                        # Emit function_call events when tools node executes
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

                        # Emit Genie fallback event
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

                        # Track final response from synthesize node
                        if node_name == "synthesize" and "final_response" in node_data:
                            final_response = node_data["final_response"]
                        elif node_name == "synthesize" and "messages" in node_data:
                            for msg in node_data["messages"]:
                                if isinstance(msg, AIMessage) and msg.content:
                                    final_response = msg.content

                # Emit final synthesized response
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
