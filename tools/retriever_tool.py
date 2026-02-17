"""
Retriever tool built with StructuredTool.from_function (no @tool decorator).
Used for RAG: wraps vector store similarity_search so the agent can retrieve context.
"""
from langchain_core.tools import StructuredTool


def _retrieve_context_fn(query: str, k: int = 3) -> str:
    from retrieval import get_vector_store
    store = get_vector_store()  # backend from config (in_memory, chroma, qdrant)
    docs = store.similarity_search(query, k=k)
    return "\n\n".join(
        f"Source: {d.metadata}\nContent: {d.page_content}" for d in docs
    )


def build_retriever_tool():
    """Build the RAG retriever tool programmatically (StructuredTool.from_function)."""
    return StructuredTool.from_function(
        func=_retrieve_context_fn,
        name="retrieve_context",
        description="Retrieve relevant context from the knowledge base to answer a query. Use this when you need to look up information before answering.",
        args_schema=None,  # inferred from func: query (str), k (int)
    )


# Single instance for reuse
retriever_tool = build_retriever_tool()
