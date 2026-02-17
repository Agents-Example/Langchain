"""
Custom middleware: class-based and decorator-based.
Ref: https://docs.langchain.com/oss/python/langchain/middleware/custom
"""
from typing import Any, Callable

from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    before_agent,
    after_agent,
    before_model,
    after_model,
    wrap_model_call,
    wrap_tool_call,
    ModelRequest,
    ModelResponse,
)
from langgraph.runtime import Runtime

# -----------------------------------------------------------------------------
# Class-based: LoggingMiddleware (before_model, after_model, wrap_tool_call)
# -----------------------------------------------------------------------------


class LoggingMiddleware(AgentMiddleware):
    """Log agent lifecycle and model/tool calls. Configurable prefix."""

    def __init__(self, prefix: str = "[Agent]"):
        super().__init__()
        self.prefix = prefix

    def before_agent(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        print(f"{self.prefix} Agent started, messages: {len(state.get('messages', []))}")
        argus = ArgusClient()
        safety_check = argus.check(state.get("messages", []))
        if not safety_check.passed:
            print(f"{self.prefix} Safety check failed: {safety_check.issues}")
        return None

    def after_agent(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        print(f"{self.prefix} Agent finished, total messages: {len(state.get('messages', []))}")
        return None

    def before_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        print(f"{self.prefix} Before model call, messages: {len(state.get('messages', []))}")
        return None

    def after_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        last = state.get("messages", []) and state["messages"][-1]
        content = getattr(last, "content", str(last))[:80] if last else ""
        print(f"{self.prefix} After model: ... {content!r}")
        return None

    def wrap_tool_call(
        self,
        request,
        handler: Callable,
    ):
        """Wrap each tool call with logging (tool name + args)."""
        tool_call = getattr(request, "tool_call", None) or {}
        name = tool_call.get("name", "?")
        args = tool_call.get("args", {})
        print(f"{self.prefix} Tool call: {name} args={args}")
        try:
            result = handler(request)
            print(f"{self.prefix} Tool completed: {name}")
            return result
        except Exception as e:
            print(f"{self.prefix} Tool failed: {name} error={e}")
            raise


# -----------------------------------------------------------------------------
# Decorator-based: before_agent, wrap_model_call (retry or log)
# -----------------------------------------------------------------------------


@before_agent
def log_before_agent(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    """Decorator: log once when agent starts."""
    print("[Middleware] before_agent: invocation started")
    return None


@after_agent
def log_after_agent(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    """Decorator: log once when agent completes."""
    print("[Middleware] after_agent: invocation finished")
    return None


@wrap_model_call
def log_wrap_model(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    """Decorator: wrap model call with simple log."""
    print(f"[Middleware] wrap_model_call: about to call model (messages={len(request.messages)})")
    response = handler(request)
    print("[Middleware] wrap_model_call: model returned")
    return response


def get_custom_middleware(use_decorators: bool = True):
    """Return list of custom middleware for create_agent(middleware=...)."""
    out = [LoggingMiddleware(prefix="[Agent]")]
    if use_decorators:
        out.extend([log_before_agent, log_after_agent, log_wrap_model])
    return out
