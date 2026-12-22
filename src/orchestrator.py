"""LangGraph ReAct orchestrator with lazy initialization and consistent prompt injection."""

from __future__ import annotations

import logging
import sys
import threading
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Sequence, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

# ==========================================
# 1. SETUP & PATH RESOLUTION
# ==========================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent_tools import (
    fetch_corridor_conditions,
    query_telemetry_db,
    search_compliance_sop,
)
from src.config import Settings, get_settings

logger = logging.getLogger(__name__)

PROMPT_PATH = PROJECT_ROOT / "src" / "prompts" / "system_prompt.txt"
DEFAULT_TOOLS = [query_telemetry_db, fetch_corridor_conditions, search_compliance_sop]


class AgentState(TypedDict):
    """Conversation graph state."""

    messages: Annotated[list[BaseMessage], add_messages]


@lru_cache(maxsize=1)
def load_system_prompt(prompt_path: Path = PROMPT_PATH) -> str:
    """Load system instructions from disk with a safe fallback."""
    # Load the business-structured system prompt from the external file
    try:
        content = prompt_path.read_text(encoding="utf-8").strip()
        if content:
            return content
    except OSError as exc:
        logger.warning("Could not read system prompt at %s: %s", prompt_path, exc)
    return "You are a helpful cold-chain logistics AI assistant." # Basic fallback


# ==========================================
# 2. FACTORY INITIALIZATION: AGENT REASONER LLM
# ==========================================
def build_llm(settings: Settings | None = None) -> BaseChatModel:
    """Construct the configured LLM client (NVIDIA NIM or OpenAI-compatible local Ollama)."""
    cfg = settings or get_settings()
    provider = cfg.normalized_agent_llm

    if provider == "NVIDIA":
        from langchain_nvidia_ai_endpoints import ChatNVIDIA

        logger.info("Initializing NVIDIA NIM LLM [%s].", cfg.nvidia_model)
        kwargs: dict[str, Any] = {
            "model": cfg.nvidia_model,
            "temperature": 0,
        }
        if cfg.nvidia_api_key and cfg.nvidia_api_key.get_secret_value():
            kwargs["api_key"] = cfg.nvidia_api_key.get_secret_value()
        return ChatNVIDIA(**kwargs)

    # FALLBACK / DEFAULT RUNNER MODE
    # Local Ollama fallback via OpenAI-compatible /v1 endpoint (supports tool calling cleanly)
    from langchain_openai import ChatOpenAI

    logger.info("Initializing Ollama OpenAI-compatible LLM [%s] at %s.", cfg.ollama_model, cfg.ollama_base_url)
    return ChatOpenAI(
        model=cfg.ollama_model,
        base_url=cfg.ollama_base_url,
        api_key="ollama",
        temperature=0,
        max_tokens=1024,
        timeout=cfg.llm_timeout_sec,
    )


# ==========================================
# 3. GRAPH ARCHITECTURE ASSEMBLY
# ==========================================
def build_agent_graph(
    llm: BaseChatModel | None = None,
    tools: Sequence[Any] | None = None,
    checkpointer: Any = None,
    system_prompt: str | None = None,
):
    """Compile the stateful LangGraph agent with guaranteed system prompt injection."""
    active_tools = list(tools) if tools is not None else list(DEFAULT_TOOLS)
    active_llm = llm if llm is not None else build_llm()
    llm_with_tools = active_llm.bind_tools(active_tools)
    prompt_text = system_prompt if system_prompt is not None else load_system_prompt()

    def reasoning_node(state: AgentState) -> dict[str, list[BaseMessage]]:
        messages = list(state["messages"])
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=prompt_text), *messages]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    graph_builder = StateGraph(AgentState)
    graph_builder.add_node("reasoner", reasoning_node)
    graph_builder.add_node("tools", ToolNode(active_tools))
    graph_builder.add_edge(START, "reasoner")
    graph_builder.add_conditional_edges("reasoner", tools_condition)
    graph_builder.add_edge("tools", "reasoner")

    active_checkpointer = checkpointer if checkpointer is not None else MemorySaver()
    return graph_builder.compile(checkpointer=active_checkpointer)


_DEFAULT_AGENT_LOCK = threading.Lock()
_DEFAULT_AGENT: Any = None


def get_default_agent():
    """Return lazily compiled default LangGraph agent singleton."""
    global _DEFAULT_AGENT
    with _DEFAULT_AGENT_LOCK:
        if _DEFAULT_AGENT is None:
            _DEFAULT_AGENT = build_agent_graph()
        return _DEFAULT_AGENT


def reset_default_agent() -> None:
    """Reset compiled singleton agent (intended for tests or settings reload)."""
    global _DEFAULT_AGENT
    with _DEFAULT_AGENT_LOCK:
        _DEFAULT_AGENT = None


class _LazyAgentProxy:
    """Backwards-compatible proxy exposing `fde_agent` without import-time network side effects."""

    def __getattr__(self, item: str) -> Any:
        return getattr(get_default_agent(), item)


fde_agent = _LazyAgentProxy()


# ==========================================
# 4. CHAT LOOP TESTING PANEL
# ==========================================
if __name__ == "__main__":
    cfg = get_settings()
    print("\n" + "=" * 55)
    print("🚀 FDE Supply Chain Orchestrator State Machine Online")
    print(f"   Configured Execution: [LLM: {cfg.normalized_agent_llm}] -> [Embeddings: {cfg.normalized_embeddings_model}]")
    print("=" * 55 + "\n")

    thread_config = {"configurable": {"thread_id": "production_test_1"}}

    while True:
        user_input = input("\nDispatcher > ")
        if user_input.lower() in ["exit", "quit"]:
            break

        events = fde_agent.stream(
            {"messages": [("user", user_input)]},
            config=thread_config,
            stream_mode="updates",
        )
        for event in events:
            for node_name, node_state in event.items():
                if node_name == "tools":
                    print("   [System] 🔄 Retrieving external data elements via ToolNode...")
                elif node_name == "reasoner":
                    latest_msg = node_state["messages"][-1]
                    if latest_msg.content:
                        print(f"\n🤖 FDE Agent:\n{latest_msg.content}")
