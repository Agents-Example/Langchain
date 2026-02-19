"""
Comprehensive agent: init_chat_model; tools = custom + retriever + MCP + integration (Tavily, DuckDuckGo).
Uses custom middleware (class + decorator). Ref: middleware/overview
"""
import asyncio
from langchain.agents import create_agent
from config import get_model_init_chat_model, use_mcp, use_rag
from store import memory_store
from tools.custom_tools import (
    get_weather,
    calculator,
    get_current_time,
    get_user_preference,
    set_user_preference,
)
from tools.retriever_tool import retriever_tool
from tools.integration_tools import get_all_integration_tools
from middleware.custom_middleware import get_custom_middleware


def _build_tools_sync():
    """Build tool list: custom + retriever + integration tools (Tavily, DuckDuckGo)."""
    tools = [
        get_weather,
        calculator,
        get_current_time,
        get_user_preference,
        set_user_preference,
    ]
    if use_rag():
        tools.append(retriever_tool)
    tools.extend(get_all_integration_tools())
    return tools


async def _get_mcp_tools():
    """Load MCP tools if enabled (external integration)."""
    if not use_mcp():
        return []
    try:
        from langchain_mcp_adapters.client import MultiServerMCPClient
        import os
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        mcp_server_path = os.path.join(base, "mcp", "math_server.py")
        client = MultiServerMCPClient({
            "math": {
                "transport": "stdio",
                "command": "python",
                "args": [mcp_server_path],
            }
        })
        return await client.get_tools()
    except Exception as e:
        # MCP optional; log and continue without
        import warnings
        warnings.warn(f"MCP tools not loaded: {e}")
        return []


def get_comprehensive_agent_sync():
    """Build comprehensive agent synchronously (no MCP tools). Model via init_chat_model."""
    model = get_model_init_chat_model()
    tools = _build_tools_sync()
    return create_agent(
        model,
        tools=tools,
        system_prompt=(
            "You are a helpful assistant with access to tools: "
            "weather, calculator, current time, user preferences (get/set), "
            "retrieval from a knowledge base, and optional web search (Tavily/DuckDuckGo). Use them as needed."
        ),
        store=memory_store,
        middleware=get_custom_middleware(use_decorators=True),
        name="comprehensive langchain",
    )


async def get_comprehensive_agent_async():
    """Build comprehensive agent with optional MCP tools (async)."""
    model = get_model_init_chat_model()
    tools = _build_tools_sync()
    mcp_tools = await _get_mcp_tools()
    tools = tools + mcp_tools
    return create_agent(
        model,
        tools=tools,
        system_prompt=(
            "You are a helpful assistant with access to tools: "
            "weather, calculator, current time, user preferences (get/set), "
            "retrieval, optional web search, and optional math tools from MCP. Use them as needed."
        ),
        store=memory_store,
        middleware=get_custom_middleware(use_decorators=True),
        name="comprehensive langchain with MCP",
    )


def get_comprehensive_agent():
    """Return comprehensive agent. If MCP enabled, run async builder and return; else sync."""
    if use_mcp():
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        return loop.run_until_complete(get_comprehensive_agent_async())
    return get_comprehensive_agent_sync()
