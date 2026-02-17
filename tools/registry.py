"""
Central registry of tools by name (single source for inventory / code parser).
Aggregates custom_tools (decorator) and retriever_tool (StructuredTool).
"""
from .custom_tools import (
    get_weather,
    calculator,
    get_current_time,
    get_user_preference,
    set_user_preference,
)
from .retriever_tool import retriever_tool

# Dict of name -> tool for discovery and inventory
TOOLS_BY_NAME = {
    "get_weather": get_weather,
    "calculator": calculator,
    "get_current_time": get_current_time,
    "get_user_preference": get_user_preference,
    "set_user_preference": set_user_preference,
    "retrieve_context": retriever_tool,
}


def get_all_tools(include_retriever: bool = True):
    """Return list of all registered tools. Optionally exclude retriever (e.g. when RAG disabled)."""
    tools = [
        get_weather,
        calculator,
        get_current_time,
        get_user_preference,
        set_user_preference,
    ]
    if include_retriever:
        tools.append(retriever_tool)
    return tools
