"""
FastMCP math server (external integration).
Run with: python -m mcp.math_server  (from langchain directory)
Or: python mcp/math_server.py
Comprehensive agent connects via MultiServerMCPClient stdio transport.
"""
from fastmcp import FastMCP

mcp = FastMCP("Math")


@mcp.tool()
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


@mcp.tool()
def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b


@mcp.tool()
def power(base: float, exponent: float) -> float:
    """Raise base to the power of exponent."""
    return base ** exponent


if __name__ == "__main__":
    mcp.run(transport="stdio")
