"""
Entrypoint: run comprehensive or orchestrator agent.
Usage:
  python main.py                    # default: comprehensive
  python main.py --orchestrator     # orchestrator with subagents
  python main.py --comprehensive   # single comprehensive agent
"""
import argparse
import sys
import os

# Ensure project root (langchain/) is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def run_comprehensive(query: str):
    from agents.comprehensive_agent import get_comprehensive_agent
    agent = get_comprehensive_agent()
    result = agent.invoke({"messages": [{"role": "user", "content": query}]})
    last = result["messages"][-1]
    print(last.content if hasattr(last, "content") and last.content else str(last))


def run_orchestrator(query: str):
    from agents.orchestrator_agent import get_orchestrator_agent
    agent = get_orchestrator_agent()
    result = agent.invoke({"messages": [{"role": "user", "content": query}]})
    last = result["messages"][-1]
    print(last.content if hasattr(last, "content") and last.content else str(last))


def main():
    parser = argparse.ArgumentParser(description="Run LangChain agents")
    parser.add_argument(
        "--orchestrator",
        action="store_true",
        help="Use orchestrator agent (with research, writer, retrieval subagents)",
    )
    parser.add_argument(
        "--comprehensive",
        action="store_true",
        help="Use comprehensive agent (default)",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="User message; if omitted, a sample query is used",
    )
    args = parser.parse_args()

    if args.orchestrator:
        mode = "orchestrator"
    else:
        mode = "comprehensive"

    query = args.query
    if not query:
        query = (
            "What is 15 * 7? Then what's the weather in NYC?"
            if mode == "comprehensive"
            else "Research what task decomposition means in AI agents, then write a two-sentence summary."
        )

    print(f"Mode: {mode}\nQuery: {query}\n---")
    if mode == "orchestrator":
        run_orchestrator(query)
    else:
        run_comprehensive(query)


if __name__ == "__main__":
    main()
