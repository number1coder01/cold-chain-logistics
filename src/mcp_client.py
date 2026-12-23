"""Persistent MCP client manager for tool discovery and JSON-RPC execution over stdio."""

# it connects to MCP servers, discovers their tools, invokes them, and 
# converts them into LangChain tools that LangGraph can use.
# In simple terms, this is your MCP Client Manager / Bridge between MCP
# and LangGraph.

from __future__ import annotations

import asyncio
import atexit
import json
import logging
import os
import sys
import threading
import time
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any, Sequence

from langchain_core.tools import StructuredTool
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, Field, create_model

from src.config import PROJECT_ROOT, Settings, get_settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MCPServerSpec:
    """Configuration defining an internal stdio MCP server module."""

    name: str
    module: str
    description: str

# Maintains a registry of MCP servers -> tells the client which MCP servers exist
# which python module launches each server 
# what each server provides
MCP_SERVER_REGISTRY: dict[str, MCPServerSpec] = {
    "fleet-data": MCPServerSpec(
        name="fleet-data",
        module="src.mcp_servers.fleet_server",
        description="Read-only fleet telemetry, trends, and validated SQL over VW_ACTIVE_FLEET.",
    ),
    "corridor-knowledge": MCPServerSpec(
        name="corridor-knowledge",
        module="src.mcp_servers.corridor_knowledge_server",
        description="Open-Meteo weather telemetry and Pinecone compliance SOP retrieval.",
    ),
    "operations": MCPServerSpec(
        name="operations",
        module="src.mcp_servers.operations_server",
        description="Operational alerts, human approval tracking, and simulated execution.",
    ),
}

# Their job is to automatically convert an MCP tool's input schema 
# into a Pydantic model, so LangChain knows what arguments the tool accepts.
def _json_type_to_python(prop_schema: dict[str, Any]) -> Any:
    """Map JSON Schema property definitions to Python typing annotations for Pydantic."""
    if "anyOf" in prop_schema:
        types_list = [_json_type_to_python(sub) for sub in prop_schema["anyOf"] if sub.get("type") != "null"]
        has_null = any(sub.get("type") == "null" for sub in prop_schema["anyOf"])
        base = types_list[0] if len(types_list) == 1 else Any
        return (base | None) if has_null else base

    json_type = prop_schema.get("type")
    mapping: dict[str, Any] = {
        "string": str,
        "integer": int,
        "number": float,
        "boolean": bool,
        "object": dict[str, Any],
        "array": list[Any],
    }
    return mapping.get(json_type, Any)


def build_args_model_from_schema(tool_name: str, input_schema: dict[str, Any] | None) -> type[BaseModel]:
    """Create a Pydantic args schema dynamically from an MCP tool's JSON Schema."""
    schema = input_schema or {}
    properties: dict[str, Any] = schema.get("properties", {}) or {}
    required = set(schema.get("required", []) or [])

    fields: dict[str, tuple[Any, Any]] = {}
    for field_name, prop in properties.items():
        py_type = _json_type_to_python(prop)
        description = prop.get("description") or ""
        if field_name in required and "default" not in prop:
            fields[field_name] = (py_type, Field(..., description=description))
        elif "default" in prop and prop["default"] is not None:
            fields[field_name] = (py_type, Field(default=prop["default"], description=description))
        else:
            fields[field_name] = (py_type | None, Field(default=None, description=description))

    model_name = "".join(part.capitalize() for part in tool_name.split("_")) + "Args"
    return create_model(model_name, **fields)


def _format_mcp_tool_result(result: types.CallToolResult) -> dict[str, Any]:
    """Normalize MCP CallToolResult content and structured_content into a Python dict."""
    if getattr(result, "structured_content", None) is not None:
        payload = result.structured_content
        if isinstance(payload, dict):
            return payload
        return {"result": payload}

    text_blocks = [
        block.text
        for block in (result.content or [])
        if isinstance(block, types.TextContent)
    ]
    joined = "\n".join(text_blocks).strip()
    if joined:
        try:
            parsed = json.loads(joined)
            if isinstance(parsed, dict):
                return parsed
            return {"result": parsed}
        except json.JSONDecodeError:
            return {"text": joined}
    return {"result": None}


class MCPClientManager:
    """Thread-safe persistent MCP stdio client manager bridging sync LangGraph/UI and async MCP."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._init_lock = threading.Lock()
        self._sessions: dict[str, ClientSession] = {}
        self._stacks: dict[str, AsyncExitStack] = {}
        self._tools_cache: dict[str, list[types.Tool]] = {}

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        with self._init_lock:
            if self._loop is None or not self._loop.is_running():
                ready = threading.Event()
                loop = asyncio.new_event_loop()

                def _runner() -> None:
                    asyncio.set_event_loop(loop)
                    ready.set()
                    loop.run_forever()

                thread = threading.Thread(
                    target=_runner,
                    name="mcp-stdio-event-loop",
                    daemon=True,
                )
                thread.start()
                ready.wait(timeout=5.0)
                self._loop = loop
                self._thread = thread
            return self._loop

    def _run_coro(self, coro: Any, timeout_sec: float | None = None) -> Any:
        loop = self._ensure_loop()
        future = asyncio.run_coroutine_threadsafe(coro, loop)
        timeout = timeout_sec or self._settings.mcp_tool_timeout_sec
        return future.result(timeout=timeout)
 # This constructs the instructions for launching an MCP server as a 
 # separate Python process.
 # This establishes communication between the client 
 # and server through standard input/output.
    def _server_params(self, server_name: str) -> StdioServerParameters:
        if server_name not in MCP_SERVER_REGISTRY:
            raise ValueError(
                f"Unknown MCP server '{server_name}'. Valid servers: {list(MCP_SERVER_REGISTRY)}"
            )
        spec = MCP_SERVER_REGISTRY[server_name]
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONPATH"] = str(PROJECT_ROOT)
        return StdioServerParameters(
            command=sys.executable,
            args=["-m", spec.module, "--transport", "stdio"],
            cwd=str(PROJECT_ROOT),
            env=env,
        )

    async def _get_or_open_session(self, server_name: str) -> ClientSession:
        session = self._sessions.get(server_name)
        if session is not None:
            return session

        stack = AsyncExitStack()
        params = self._server_params(server_name)
        try:
            read_stream, write_stream = await stack.enter_async_context(stdio_client(params))
            session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
            await session.initialize()
            self._stacks[server_name] = stack
            self._sessions[server_name] = session
            logger.info("Initialized MCP stdio session for server '%s'.", server_name)
            return session
        except Exception:
            await stack.aclose()
            raise

    async def _close_server_async(self, server_name: str) -> None:
        self._sessions.pop(server_name, None)
        self._tools_cache.pop(server_name, None)
        stack = self._stacks.pop(server_name, None)
        if stack is not None:
            try:
                await stack.aclose()
            except Exception:
                logger.debug("Ignoring MCP exit stack cleanup warning for %s", server_name, exc_info=True)

    async def _list_tools_async(self, server_name: str, refresh: bool = False) -> list[types.Tool]:
        if not refresh and server_name in self._tools_cache:
            return self._tools_cache[server_name]
        session = await self._get_or_open_session(server_name)
        result = await session.list_tools()
        self._tools_cache[server_name] = list(result.tools)
        return self._tools_cache[server_name]

    async def _call_tool_async(
        self,
        server_name: str,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        cleaned_args = {k: v for k, v in (arguments or {}).items() if v is not None}
        started = time.perf_counter()
        last_exc: Exception | None = None

        for attempt in range(2):
            try:
                session = await self._get_or_open_session(server_name)
                result = await session.call_tool(
                    name=tool_name,
                    arguments=cleaned_args,
                    read_timeout_seconds=timeout_sec or self._settings.mcp_tool_timeout_sec,
                )
                duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
                if getattr(result, "is_error", False):
                    err_payload = _format_mcp_tool_result(result)
                    return {
                        "status": "error",
                        "server": server_name,
                        "tool": tool_name,
                        "duration_ms": duration_ms,
                        "error": err_payload,
                    }
                payload = _format_mcp_tool_result(result)
                return {
                    "status": payload.get("status", "ok"),
                    "server": server_name,
                    "tool": tool_name,
                    "duration_ms": duration_ms,
                    "data": payload,
                }
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "MCP call %s.%s failed on attempt %d (%s); resetting session.",
                    server_name,
                    tool_name,
                    attempt + 1,
                    exc,
                )
                await self._close_server_async(server_name)

        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return {
            "status": "error",
            "server": server_name,
            "tool": tool_name,
            "duration_ms": duration_ms,
            "error": str(last_exc),
        }

    def discover_tools(
        self,
        server_names: Sequence[str] | None = None,
        refresh: bool = False,
        timeout_sec: float | None = None,
    ) -> list[dict[str, Any]]:
        """Discover tool metadata across configured MCP servers via JSON-RPC tools/list."""
        targets = list(server_names) if server_names is not None else list(MCP_SERVER_REGISTRY.keys())
        discovered: list[dict[str, Any]] = []
        for server_name in targets:
            tools = self._run_coro(
                self._list_tools_async(server_name, refresh=refresh),
                timeout_sec=timeout_sec or self._settings.mcp_tool_timeout_sec,
            )
            for tool in tools:
                discovered.append(
                    {
                        "server": server_name,
                        "name": tool.name,
                        "description": tool.description or "",
                        "input_schema": tool.input_schema or {},
                    }
                )
        return discovered

    def call_tool(
        self,
        server_name: str,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        """Synchronously invoke an MCP tool over stdio JSON-RPC."""
        effective_timeout = timeout_sec or self._settings.mcp_tool_timeout_sec
        try:
            return self._run_coro(
                self._call_tool_async(
                    server_name=server_name,
                    tool_name=tool_name,
                    arguments=arguments,
                    timeout_sec=effective_timeout,
                ),
                timeout_sec=effective_timeout + 5.0,
            )
        except Exception as exc:
            logger.exception("MCP call_tool(%s.%s) timed out or failed", server_name, tool_name)
            return {
                "status": "error",
                "server": server_name,
                "tool": tool_name,
                "error": str(exc),
            }
# Converts MCP tools into LangChain tools
# ADAPTER {MOST IMP}
# It converts the MCP tool's JSON Schema into a Pydantic model.
    def build_langchain_tools(
        self,
        server_names: Sequence[str] | None = None,
    ) -> list[StructuredTool]: #This wraps the MCP tool as a LangChain StructuredTool.
        """Wrap discovered MCP tools into LangChain StructuredTools for LangGraph agents."""
        targets = list(server_names) if server_names is not None else ["fleet-data", "corridor-knowledge"]
        lc_tools: list[StructuredTool] = []

        for tool_meta in self.discover_tools(server_names=targets):
            server_name = tool_meta["server"]
            tool_name = tool_meta["name"]
            description = f"[MCP:{server_name}] {tool_meta['description']}".strip()
            args_schema = build_args_model_from_schema(tool_name, tool_meta["input_schema"])

            def _make_runner(srv: str, tname: str):
                def _run(**kwargs: Any) -> str:
                    res = self.call_tool(srv, tname, kwargs)
                    return json.dumps(res, default=str, ensure_ascii=False)

                return _run

            lc_tools.append(
                StructuredTool.from_function(
                    func=_make_runner(server_name, tool_name),
                    name=tool_name,
                    description=description,
                    args_schema=args_schema,
                )
            )

        return lc_tools

    def shutdown(self) -> None:
        """Close all open MCP stdio subprocess sessions and stop the background event loop."""
        if self._loop is not None and self._loop.is_running():
            async def _close_all() -> None:
                for srv in list(self._sessions.keys()):
                    await self._close_server_async(srv)

            try:
                future = asyncio.run_coroutine_threadsafe(_close_all(), self._loop)
                future.result(timeout=5.0)
            except Exception:
                logger.debug("MCP shutdown cleanup warning", exc_info=True)
            self._loop.call_soon_threadsafe(self._loop.stop)
            if self._thread is not None:
                self._thread.join(timeout=2.0)
        self._loop = None
        self._thread = None


_CLIENT_LOCK = threading.Lock()
_DEFAULT_CLIENT: MCPClientManager | None = None

# This creates a Singleton pattern for the MCPClientManager.
# ensures only one instance exists and is reused throughout the application.
def get_mcp_client() -> MCPClientManager:
    """Return the shared persistent MCPClientManager singleton."""
    global _DEFAULT_CLIENT
    with _CLIENT_LOCK:
        if _DEFAULT_CLIENT is None:
            _DEFAULT_CLIENT = MCPClientManager()
        return _DEFAULT_CLIENT


def shutdown_mcp_client() -> None:
    """Cleanly terminate the default MCPClientManager if initialized."""
    global _DEFAULT_CLIENT
    with _CLIENT_LOCK:
        if _DEFAULT_CLIENT is not None:
            _DEFAULT_CLIENT.shutdown()
            _DEFAULT_CLIENT = None


atexit.register(shutdown_mcp_client)


# MCP CLIENT ARCHITECTURE
#
# 1. TRANSPORT & PROCESS ISOLATION
#    Each MCP server runs as an independent Python child process using
#    `python -m <server_module> --transport stdio`.
#    The client communicates through stdin/stdout using MCP's JSON-RPC
#    protocol. Server logging must use stderr so ordinary log messages
#    never corrupt protocol communication on stdout.
#
# 2. PERSISTENT SESSION LIFECYCLE
#    MCPClientManager maintains a background asyncio event loop and
#    long-lived ClientSession instances for configured MCP servers.
#    Sessions are initialized once and reused across tool calls, allowing
#    server-side resources such as SQLAlchemy connection pools and loaded
#    embedding models to remain available while their processes stay alive.
#    Failed sessions are closed and retried once to support reconnection.
#
# 3. DYNAMIC TOOL DISCOVERY & LANGCHAIN INTEGRATION
#    The client discovers server capabilities through MCP `tools/list`
#    requests. Each tool's JSON Schema is converted into a runtime Pydantic
#    argument model, then wrapped as a LangChain StructuredTool.
#    This allows LangGraph agents to use MCP tools without manually
#    redefining every tool and its argument schema.
#
# 4. WORKFLOW-LEVEL ACCESS CONTROL
#    Investigation tools are exposed by default from fleet-data and
#    corridor-knowledge. Operations tools are intentionally excluded from
#    the default tool set so operational mutations can be controlled by
#    the LangGraph approval workflow.
#    The approval_gate must enforce the actual human approval boundary
#    before Operations tools are invoked; this client manager alone does
#    not enforce that restriction.
#
# ARCHITECTURAL FLOW:
#    LangGraph Agent
#         -> LangChain StructuredTools
#         -> MCPClientManager
#         -> MCP ClientSession / JSON-RPC
#         -> Isolated MCP Server Process
#         -> Service Module
#         -> Database / External API / Vector Store
