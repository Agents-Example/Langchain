"""
RAG pipeline: load, split, embed, vector store.
Vector store integrations: InMemory (core), Chroma (langchain-chroma), Qdrant (langchain-qdrant).
https://docs.langchain.com/oss/python/integrations/providers/overview
"""
from typing import Optional, Literal

# Per-backend cache
_vector_stores: dict[str, object] = {}


def _load_sample_docs():
    """Load docs: WebBaseLoader (community) or fallback inline."""
    try:
        from langchain_community.document_loaders import WebBaseLoader
        import bs4
        loader = WebBaseLoader(
            web_paths=("https://lilianweng.github.io/posts/2023-06-23-agent/",),
            bs_kwargs=dict(
                parse_only=bs4.SoupStrainer(
                    class_=("post-content", "post-title", "post-header")
                )
            ),
        )
        return loader.load()
    except Exception:
        from langchain_core.documents import Document
        return [
            Document(
                page_content="Task decomposition breaks a complex task into smaller subtasks. Common methods include chain-of-thought and tree-of-thought.",
                metadata={"source": "inline"},
            ),
            Document(
                page_content="LLM agents use tools to take actions: search, compute, call APIs. The agent loop: reason, act, observe, repeat.",
                metadata={"source": "inline"},
            ),
        ]


def get_vector_store(backend: Literal["in_memory", "chroma", "qdrant"] | None = None):
    """Build or return cached vector store. backend from config if not passed."""
    from config import get_vector_store_backend, get_embeddings
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    backend = backend or get_vector_store_backend()
    if backend in _vector_stores:
        return _vector_stores[backend]

    embeddings = get_embeddings()
    docs = _load_sample_docs()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    splits = splitter.split_documents(docs)

    if backend == "in_memory":
        from langchain_core.vectorstores import InMemoryVectorStore
        store = InMemoryVectorStore(embeddings=embeddings)
        store.add_documents(splits)
    elif backend == "chroma":
        from langchain_chroma import Chroma
        store = Chroma.from_documents(
            documents=splits,
            embedding=embeddings,
            collection_name="langchain_agent_docs",
        )
    elif backend == "qdrant":
        from langchain_qdrant import QdrantVectorStore
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams
        client = QdrantClient(":memory:")
        dim = len(embeddings.embed_query("test"))
        client.create_collection(
            "langchain_agent_docs",
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        store = QdrantVectorStore(
            client=client,
            collection_name="langchain_agent_docs",
            embedding=embeddings,
        )
        store.add_documents(splits)
    else:
        from langchain_core.vectorstores import InMemoryVectorStore
        store = InMemoryVectorStore(embeddings=embeddings)
        store.add_documents(splits)

    _vector_stores[backend] = store
    return store
