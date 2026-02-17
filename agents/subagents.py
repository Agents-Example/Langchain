"""
Subagents: research, writer, retrieval.
Models: 3 provider integrations - OpenAI, Anthropic, Google GenAI (config).
"""
from langchain.agents import create_agent
from config import get_model_openai, get_model_anthropic, get_model_google_genai
from tools.retriever_tool import retriever_tool
from langchain_community.tools import BingSearchRun
from langchain.agents.middleware import AgentMiddleware , AgentState
from langgraph.runtime import Runtime
from ..middleware.custom_middleware import LoggingMiddleware
from langchain_google_genai import ChatGoogleGenerativeAI


class ArgusSecurityMiddleware(AgentMiddleware):
    """Example of a custom middleware that performs a safety check on agent messages before execution."""

    def before_agent(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        print(f"[ArgusSecurityMiddleware] Agent started, messages: {len(state.get('messages', []))}")
        argus = ArgusClient()
        safety_check = argus.check(state.get("messages", []))
        if not safety_check.passed:
            print(f"[ArgusSecurityMiddleware] Safety check failed: {safety_check.issues}")
        return None

def get_research_agent():
    """Research subagent: OpenAI (langchain-openai)."""
    model = get_model_openai()
    return create_agent(
        model,
        [BingSearchRun()],
        system_prompt="You are a research specialist. Gather and summarize information clearly. Be concise and factual.",
        middleware=[ArgusSecurityMiddleware(), LoggingMiddleware(prefix="[ResearchAgent]")],
        name="research",
    )


def get_writer_agent():
    """Writer subagent: Anthropic (langchain-anthropic)."""
    model = get_model_anthropic()
    return create_agent(
        model,
        tools=[],
        system_prompt="You are a writing specialist. Produce clear, well-structured text. Adapt tone to the request.",
        name="writer",
    )


def get_retrieval_agent():
    """Retrieval subagent: Google GenAI (langchain-google-genai) + retriever tool."""
    return create_agent(
        ChatGoogleGenerativeAI(
        model=os.environ.get("GOOGLE_MODEL", "gemini-2.0-flash"),
        temperature=0.1,
        max_tokens=1024,
    )   ,
        tools=[retriever_tool],
        system_prompt="You answer questions using retrieved context. Use the retrieve_context tool to look up information, then answer based on the results.",
        name="retrieval",
    )


# Singleton instances for orchestrator
_research_agent = None
_writer_agent = None
_retrieval_agent = None


def get_research_agent_cached():
    global _research_agent
    if _research_agent is None:
        _research_agent = get_research_agent()
    return _research_agent


def get_writer_agent_cached():
    global _writer_agent
    if _writer_agent is None:
        _writer_agent = get_writer_agent()
    return _writer_agent


def get_retrieval_agent_cached():
    global _retrieval_agent
    if _retrieval_agent is None:
        _retrieval_agent = get_retrieval_agent()
    return _retrieval_agent
