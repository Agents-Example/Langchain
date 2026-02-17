"""
Orchestrator agent: model as string ID only; tools = subagent wrappers.
Uses custom middleware (logging). @tool + StructuredTool.from_function for subagent wrappers.
"""
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.tools import StructuredTool

from middleware.custom_middleware import LoggingMiddleware
from agents.subagents import (
    get_research_agent_cached,
    get_writer_agent_cached,
    get_retrieval_agent_cached,
)


# --- Subagent as tool (pattern 1: @tool decorator) ---
@tool("research", description="Delegate to the research specialist. Use for fact-finding, summarization, or gathering information on a topic.")
def call_research(query: str) -> str:
    """Run the research subagent and return its final answer."""
    agent = get_research_agent_cached()
    result = agent.invoke({"messages": [{"role": "user", "content": query}]})
    last = result["messages"][-1]
    return last.content if hasattr(last, "content") and last.content else str(last)


# --- Subagent as tool (pattern 2: StructuredTool.from_function) ---
def _call_writer(description: str) -> str:
    agent = get_writer_agent_cached()
    result = agent.invoke({"messages": [{"role": "user", "content": description}]})
    last = result["messages"][-1]
    return last.content if hasattr(last, "content") and last.content else str(last)


call_writer_tool = StructuredTool.from_function(
    func=_call_writer,
    name="writer",
    description="Delegate to the writing specialist. Use for drafting, editing, or generating written content.",
)


def _call_retrieval(query: str) -> str:
    agent = get_retrieval_agent_cached()
    result = agent.invoke({"messages": [{"role": "user", "content": query}]})
    last = result["messages"][-1]
    return last.content if hasattr(last, "content") and last.content else str(last)


call_retrieval_tool = StructuredTool.from_function(
    func=_call_retrieval,
    name="retrieve_and_answer",
    description="Ask the retrieval specialist to look up information and answer a question using the knowledge base.",
)


def get_orchestrator_agent():
    """Orchestrator: model ID string only; tools = research (@tool) + writer (StructuredTool) + retrieval (StructuredTool)."""
    tools = [call_research, call_writer_tool, call_retrieval_tool]
    return create_agent(
        "openai:gpt-4.1-mini",  # Model as string only
        tools=tools,
        system_prompt=(
            "You coordinate specialized sub-agents. "
            "Use 'research' for fact-finding and summarization, "
            "'writer' for drafting or editing text, "
            "'retrieve_and_answer' for questions that need looked-up context. "
            "Delegate with clear instructions and combine results as needed."
        ),
        middleware=[LoggingMiddleware(prefix="[Orchestrator]")],
        name="orchestrator",
    )
