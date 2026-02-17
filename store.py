"""
LangGraph store (core): InMemoryStore for long-term memory across conversations.
Pass to create_agent(..., store=store). Tools access via runtime.store.
For production persistence, use PostgresStore (external integration).
"""
from langgraph.store.memory import InMemoryStore

# Single shared store instance; agents that need long-term memory receive this
memory_store = InMemoryStore()
