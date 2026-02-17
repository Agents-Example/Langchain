"""
External tool integrations (2–3): Tavily search, DuckDuckGo search.
Ref: https://docs.langchain.com/oss/python/integrations/providers/overview (Tools and toolkits)
"""
from typing import List

from config import use_tavily, use_duckduckgo


def get_tavily_tools():
    """Tavily search (langchain-tavily). Set TAVILY_API_KEY and LANGCHAIN_USE_TAVILY=true."""
    if not use_tavily():
        return []
    try:
        from langchain_tavily import TavilySearchResults
        return [TavilySearchResults(max_results=3)]
    except Exception:
        return []


def get_duckduckgo_tools():
    """DuckDuckGo search (langchain-community). LANGCHAIN_USE_DUCKDUCKGO=true (default)."""
    if not use_duckduckgo():
        return []
    try:
        from langchain_community.tools import DuckDuckGoSearchRun
        return [DuckDuckGoSearchRun()]
    except Exception:
        return []


def get_all_integration_tools() -> List:
    """Return list of integration tools (Tavily + DuckDuckGo) for the agent."""
    tools = []
    tools.extend(get_tavily_tools())
    tools.extend(get_duckduckgo_tools())
    return tools
