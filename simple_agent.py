#!/usr/bin/env python3
"""Minimal local tool-calling agent backed by Qwen3 on cuba001."""

from __future__ import annotations

import ast
import json
import operator
import sys
import urllib.error
import urllib.request
from typing import Any


OLLAMA_URL = "http://127.0.0.1:11435/api/chat"
MODEL = "qwen2.5:7b"

OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate an arithmetic expression accurately.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Arithmetic expression, for example (17 * 23) + 5",
                    }
                },
                "required": ["expression"],
            },
        },
    }
]


def evaluate_expression(expression: str) -> int | float:
    """Evaluate arithmetic without allowing arbitrary Python execution."""
    if len(expression) > 200:
        raise ValueError("Expression is too long")

    def evaluate(node: ast.AST) -> int | float:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            left = evaluate(node.left)
            right = evaluate(node.right)
            result = OPERATORS[type(node.op)](left, right)
            if abs(result) > 10**100:
                raise ValueError("Result is too large")
            return result
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](evaluate(node.operand))
        raise ValueError("Only arithmetic expressions are allowed")

    return evaluate(ast.parse(expression, mode="eval"))


def chat(messages: list[dict[str, Any]]) -> dict[str, Any]:
    payload = json.dumps(
        {
            "model": MODEL,
            "messages": messages,
            "tools": TOOLS,
            "stream": False,
            "think": False,
        }
    ).encode()
    request = urllib.request.Request(
        OLLAMA_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.load(response)["message"]
    except urllib.error.URLError as error:
        raise RuntimeError(
            "Cannot reach Qwen3. Run ./ask_cuba_llm.sh once to open the SSH tunnel."
        ) from error


def run_agent(question: str) -> str:
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a concise assistant. Use the calculator for arithmetic. "
                "Never calculate arithmetic yourself when the tool is available."
            ),
        },
        {"role": "user", "content": question},
    ]

    for _ in range(3):
        assistant_message = chat(messages)
        messages.append(assistant_message)
        tool_calls = assistant_message.get("tool_calls", [])

        if not tool_calls:
            return assistant_message.get("content", "").strip()

        for call in tool_calls:
            function = call.get("function", {})
            name = function.get("name")
            arguments = function.get("arguments", {})
            print(f"[agent] Tool call: {name}({arguments})", file=sys.stderr)

            if name != "calculator":
                result = f"Error: unknown tool {name}"
            else:
                try:
                    result = str(evaluate_expression(arguments["expression"]))
                except (KeyError, SyntaxError, TypeError, ValueError, ZeroDivisionError) as error:
                    result = f"Error: {error}"

            print(f"[tool] Result: {result}", file=sys.stderr)
            messages.append(
                {"role": "tool", "tool_name": name, "content": result}
            )

    raise RuntimeError("Agent exceeded the maximum number of tool rounds")


def main() -> None:
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
    else:
        question = input("Question: ").strip()

    if not question:
        raise SystemExit("Question cannot be empty")
    print(run_agent(question))


if __name__ == "__main__":
    main()
