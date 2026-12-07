"""A small Groq tool-calling agent for web search and arithmetic."""

from __future__ import annotations

import ast
import json
import operator
import os
import urllib.error
import urllib.request
from typing import Any

from dotenv import load_dotenv
from groq import Groq


load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

MODEL = "openai/gpt-oss-120b"
TAVILY_SEARCH_URL = "https://api.tavily.com/search"


def web_search(query: str) -> str:
    """Search the web with Tavily and return a concise answer with source URLs."""
    if not TAVILY_API_KEY:
        raise RuntimeError("TAVILY_API_KEY is missing from the .env file.")

    payload = json.dumps(
        {
            "api_key": TAVILY_API_KEY,
            "query": query,
            "search_depth": "basic",
            "max_results": 5,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        TAVILY_SEARCH_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Tavily search failed ({exc.code}): {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach Tavily: {exc.reason}") from exc

    # print(data)
    parts: list[str] = []
    if data.get("answer"):
        parts.append(f"Tavily summary: {data['answer']}")
    for result in data.get("results", []):
        parts.append(
            f"- {result.get('title', 'Untitled')}: {result.get('content', '')}\n"
            f"  Source: {result.get('url', '')}"
        )
    # print(parts)
    return "\n".join(parts) if parts else "Tavily returned no results."


_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def calculate(expression: str) -> str:
    """Evaluate basic numeric arithmetic without using Python's eval()."""
    try:
        tree = ast.parse(expression, mode="eval")
        result = _evaluate_math_node(tree.body)
    except (SyntaxError, TypeError, ValueError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError(f"Invalid arithmetic expression: {expression!r}") from exc
    if isinstance(result, bool) or not isinstance(result, (int, float)):
        raise ValueError("Expression must evaluate to a number.")
    if isinstance(result, float) and not __import__("math").isfinite(result):
        raise ValueError("Calculation produced a non-finite number.")
    return str(result)


def _evaluate_math_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluate_math_node(node.left)
        right = _evaluate_math_node(node.right)
        # Keep exponentiation useful while avoiding accidental enormous computations.
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent is too large (maximum magnitude is 1000).")
        result = _BINARY_OPERATORS[type(node.op)](left, right)
        if isinstance(result, int) and result.bit_length() > 10000:
            raise ValueError("Calculation result is too large.")
        return result
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_evaluate_math_node(node.operand))
    raise ValueError("Only numeric literals and +, -, *, /, //, %, **, and parentheses are supported.")


tools = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current or factual information using Tavily.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to search for."}
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a basic arithmetic expression, such as (20 + 10) * 2.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "A numeric arithmetic expression.",
                    }
                },
                "required": ["expression"],
                "additionalProperties": False,
            },
        },
    },
]

_TOOL_FUNCTIONS = {"web_search": web_search, "calculate": calculate}


def run_agent(user_input: str) -> str:
    """Send a user message to Groq and execute any tools it chooses."""
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is missing from the .env file.")

    client = Groq(api_key=GROQ_API_KEY)
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant. Use web_search for questions requiring "
                "current or sourced information, and calculate for arithmetic. Use the "
                "tools when appropriate, then answer clearly. Never invent tool results."
            ),
        },
        {"role": "user", "content": user_input},
    ]

    # Allow multiple tool rounds while preventing an accidental infinite tool loop.
    for _ in range(8):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )
        message = response.choices[0].message
        if not message.tool_calls:
            return message.content or ""

        messages.append(message.model_dump(exclude_none=True))
        for tool_call in message.tool_calls:
            name = tool_call.function.name
            try:
                arguments = json.loads(tool_call.function.arguments)
                function = _TOOL_FUNCTIONS[name]
                result = function(**arguments)
            except Exception as exc:
                result = f"Tool error: {exc}"
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": str(result),
                }
            )

    raise RuntimeError("The agent exceeded the maximum of 8 tool-call rounds.")


if __name__ == "__main__":
    try:
        prompt = input("You: ").strip()
        if prompt:
            print(f"Assistant: {run_agent(prompt)}")
    except (KeyboardInterrupt, EOFError):
        print()
