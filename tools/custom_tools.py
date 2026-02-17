"""
Custom tools defined with @tool decorator only.
Includes one store-backed tool using ToolRuntime (runtime.store).
"""
from datetime import datetime
from typing import Annotated

from langchain.tools import tool, ToolRuntime


@tool
def get_weather(location: str) -> str:
    """Get current weather for a location. Use for any weather-related questions."""
    # Stub: real implementation would call a weather API
    return f"Weather in {location}: Sunny, 72°F (22°C). Low humidity."


@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression. Input should be a valid expression, e.g. '2 + 3 * 4'."""
    try:
        # Restrict to safe builtins only
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)
    except Exception as e:
        return f"Error: {e}"


@tool
def get_current_time(timezone: str = "UTC") -> str:
    """Get the current date and time. Optional timezone (e.g. UTC, America/New_York)."""
    now = datetime.utcnow()
    return f"Current time (UTC): {now.strftime('%Y-%m-%d %H:%M:%S')} UTC. (Timezone {timezone} not resolved in stub.)"


@tool
def get_user_preference(
    key: str,
    runtime: Annotated[object, ToolRuntime],
) -> str:
    """Get a user preference value stored in long-term memory. Key is the preference name, e.g. 'theme' or 'language'."""
    from langchain.tools import ToolRuntime
    r = runtime  # type: ToolRuntime
    store = r.store
    # Use a namespace like ("preferences",) and key = key or a user_id from context
    namespace = ("preferences",)
    try:
        val = store.get(namespace, key)
        return str(val.value) if val and val.value is not None else f"No preference set for '{key}'"
    except Exception as e:
        return f"Error reading preference: {e}"


@tool
def set_user_preference(
    key: str,
    value: str,
    runtime: Annotated[object, ToolRuntime],
) -> str:
    """Save a user preference in long-term memory. Key is the preference name, value is the value to store."""
    from langchain.tools import ToolRuntime
    r = runtime  # type: ToolRuntime
    store = r.store
    namespace = ("preferences",)
    try:
        store.put(namespace, key, {"value": value})
        return f"Saved preference '{key}' = '{value}'"
    except Exception as e:
        return f"Error saving preference: {e}"


def get_all_custom_tools():
    """Return list of all custom tools (decorator-defined)."""
    return [
        get_weather,
        calculator,
        get_current_time,
        get_user_preference,
        set_user_preference,
    ]
