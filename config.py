"""
Central config for models, embeddings, and vector stores.
Integrations: 2–3 each for models, embeddings, vector stores (see providers overview).
https://docs.langchain.com/oss/python/integrations/providers/overview
"""
import os
from typing import Optional, Literal

# -----------------------------------------------------------------------------
# Model: init_chat_model (used by comprehensive agent) – 1 of 3 model integrations
# -----------------------------------------------------------------------------
def get_model_init_chat_model():
    """Return model via LangChain's init_chat_model (unified init)."""
    from langchain.chat_models import init_chat_model
    model_id = os.environ.get("LANGCHAIN_MODEL", "openai:gpt-4.1-mini")
    return init_chat_model(model_id, temperature=0.1, max_tokens=1024)


# -----------------------------------------------------------------------------
# Models: provider class instances (2–3 integrations: OpenAI, Anthropic, Google GenAI)
# -----------------------------------------------------------------------------
def get_model_openai():
    """OpenAI (langchain-openai)."""
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model=os.environ.get("OPENAI_MODEL", "gpt-4.1-mini"),
        temperature=0.1,
        max_tokens=1024,
    )


def get_model_anthropic():
    """Anthropic (langchain-anthropic)."""
    from langchain_anthropic import ChatAnthropic
    return ChatAnthropic(
        model=os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-20250514"),
        temperature=0.1,
        max_tokens=1024,
    )


def get_model_google_genai():
    """Google GenAI (langchain-google-genai). Requires GOOGLE_API_KEY."""
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(
        model=os.environ.get("GOOGLE_MODEL", "gemini-2.0-flash"),
        temperature=0.1,
        max_tokens=1024,
    )


# -----------------------------------------------------------------------------
# Embeddings: 2–3 integrations (OpenAI, Cohere, optional HuggingFace)
# -----------------------------------------------------------------------------
def get_embeddings(provider: Literal["openai", "cohere", "huggingface"] | None = None):
    """Return embeddings. Default from LANGCHAIN_EMBEDDINGS or openai."""
    provider = provider or os.environ.get("LANGCHAIN_EMBEDDINGS", "openai")
    if provider == "cohere":
        from langchain_cohere import CohereEmbeddings
        return CohereEmbeddings(model="embed-english-v3.0")
    if provider == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    from langchain_openai import OpenAIEmbeddings
    return OpenAIEmbeddings(model="text-embedding-3-small")


# -----------------------------------------------------------------------------
# Vector stores: 3 integrations (InMemory, Chroma, Qdrant)
# -----------------------------------------------------------------------------
def get_vector_store_backend() -> Literal["in_memory", "chroma", "qdrant"]:
    """Which vector store to use (env: LANGCHAIN_VECTOR_STORE)."""
    v = os.environ.get("LANGCHAIN_VECTOR_STORE", "in_memory").lower()
    if v in ("chroma", "qdrant"):
        return v
    return "in_memory"


# -----------------------------------------------------------------------------
# Feature flags
# -----------------------------------------------------------------------------
def use_mcp() -> bool:
    return os.environ.get("LANGCHAIN_USE_MCP", "false").lower() in ("1", "true", "yes")


def use_rag() -> bool:
    return os.environ.get("LANGCHAIN_USE_RAG", "true").lower() in ("1", "true", "yes")


def use_tavily() -> bool:
    return os.environ.get("LANGCHAIN_USE_TAVILY", "false").lower() in ("1", "true", "yes")


def use_duckduckgo() -> bool:
    return os.environ.get("LANGCHAIN_USE_DUCKDUCKGO", "true").lower() in ("1", "true", "yes")
