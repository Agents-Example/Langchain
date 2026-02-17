# LangChain v1.0 Agents

Multi-agent setup with **LangChain v1.0**: **comprehensive agent** (tools, MCP, retrieval, store, web search) and **orchestrator** (research, writer, retrieval subagents). Includes **custom middleware** ([middleware overview](https://docs.langchain.com/oss/python/langchain/middleware/overview)) and **2–3 integrations each** for models, tools, and vector stores ([providers overview](https://docs.langchain.com/oss/python/integrations/providers/overview)).

## Install

```bash
cd langchain-example
python -m venv venv
source venv/bin/activate   # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

## Environment

- **Models (3):** `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY` (optional; retrieval subagent uses Google GenAI when set)
- **Optional:** `LANGCHAIN_MODEL`, `LANGCHAIN_USE_MCP=false`, `LANGCHAIN_USE_RAG=true`
- **Vector store:** `LANGCHAIN_VECTOR_STORE=in_memory|chroma|qdrant` (default `in_memory`)
- **Embeddings:** `LANGCHAIN_EMBEDDINGS=openai|cohere|huggingface` (default `openai`)
- **Tool integrations:** `LANGCHAIN_USE_TAVILY=true` (needs `TAVILY_API_KEY`), `LANGCHAIN_USE_DUCKDUCKGO=true` (default)

## Run

**Comprehensive agent** (single agent with weather, calculator, time, preferences, retrieval):

```bash
python main.py
# or
python main.py --comprehensive
```

**Orchestrator** (coordinates research, writer, retrieval subagents):

```bash
python main.py --orchestrator
```

**Custom query:**

```bash
python main.py --query "What is 12 * 8 and what time is it?"
python main.py --orchestrator --query "Summarize task decomposition in one paragraph."
```

## MCP server (optional)

To give the comprehensive agent **MCP math tools** (add, multiply, power), set `LANGCHAIN_USE_MCP=true` and run the math server in a separate terminal:

```bash
# Terminal 1 – start MCP server (stdio)
python mcp/math_server.py
# or from repo root: python -m langchain.mcp.math_server (if run as package)

# Terminal 2 – run agent with MCP
export LANGCHAIN_USE_MCP=true
python main.py --query "What is (3 + 5) * 12?"
```

The comprehensive agent connects to the math server via `MultiServerMCPClient` (stdio transport). If the server is not running or MCP is disabled, the agent still works with the other tools.

## Middleware

**Custom middleware** is used on both agents ([custom middleware docs](https://docs.langchain.com/oss/python/langchain/middleware/custom)):

- **Class-based:** `middleware/custom_middleware.py` – `LoggingMiddleware`: `before_agent`, `after_agent`, `before_model`, `after_model`, `wrap_tool_call` (logs lifecycle and tool name/args).
- **Decorator-based:** `@before_agent`, `@after_agent`, `@wrap_model_call` (log on start/finish and around each model call).

The comprehensive agent uses the full set (class + decorators); the orchestrator uses only `LoggingMiddleware(prefix="[Orchestrator]")`.

## Integrations (2–3 each)

Ref: [LangChain Python integrations / providers overview](https://docs.langchain.com/oss/python/integrations/providers/overview).

| Category | Integrations | Where used |
|----------|--------------|------------|
| **Models** | OpenAI, Anthropic, Google GenAI | config; comprehensive (init_chat_model); subagents: research (OpenAI), writer (Anthropic), retrieval (Google GenAI) |
| **Embeddings** | OpenAI, Cohere, HuggingFace | config `get_embeddings(provider)`; RAG pipeline |
| **Vector stores** | InMemory, Chroma, Qdrant | `retrieval.get_vector_store(backend)`; set `LANGCHAIN_VECTOR_STORE` |
| **Tools** | Custom, MCP, Tavily, DuckDuckGo | comprehensive agent; Tavily/DuckDuckGo via `LANGCHAIN_USE_TAVILY`, `LANGCHAIN_USE_DUCKDUCKGO` |

---

## Structure for AI asset inventory

This layout is intended to be easy to scan for a **code parser / AI asset inventory** tool.

### Where tools are defined

| Location | Pattern | Purpose |
|----------|--------|--------|
| `tools/custom_tools.py` | `@tool` decorator | get_weather, calculator, get_current_time, get_user_preference, set_user_preference |
| `tools/retriever_tool.py` | `StructuredTool.from_function` | retrieve_context (RAG) |
| Comprehensive agent | MCP `client.get_tools()` | Tools from external MCP server |
| `agents/orchestrator_agent.py` | `@tool` + `StructuredTool.from_function` | Subagent wrappers (research, writer, retrieve_and_answer) |
| `tools/registry.py` | List/dict of tools | Central registry by name |

### Where models are defined

| Location | Pattern | Purpose |
|----------|--------|--------|
| `config.py` | `init_chat_model(...)` | Comprehensive agent |
| `config.py` | `ChatOpenAI`, `ChatAnthropic`, `ChatGoogleGenerativeAI` | Subagents (3 providers) |
| `agents/orchestrator_agent.py` | Model ID string `"openai:gpt-4.1-mini"` | Orchestrator only |

### Middleware

| Location | Type | Hooks |
|----------|------|--------|
| `middleware/custom_middleware.py` | Class `LoggingMiddleware` | before_agent, after_agent, before_model, after_model, wrap_tool_call |
| `middleware/custom_middleware.py` | Decorators | log_before_agent, log_after_agent, log_wrap_model |

### Core vs external integrations

- **Core:** `langchain`, `langgraph`, `create_agent`, `@tool`, `StructuredTool`, `InMemoryStore`, `InMemoryVectorStore`
- **External (models):** `langchain-openai`, `langchain-anthropic`, `langchain-google-genai`
- **External (embeddings):** `langchain-openai`, `langchain-cohere`, `langchain-huggingface`
- **External (vector stores):** `langchain-chroma`, `langchain-qdrant`
- **External (tools):** `langchain-community`, `langchain-mcp-adapters`, `langchain-tavily`, `fastmcp`
