from __future__ import annotations

import ast
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any


class Tool(ABC):
    name: str

    @abstractmethod
    async def run(self, args: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError


class TimeTool(Tool):
    name = "time.now"

    async def run(self, args: dict[str, Any]) -> dict[str, Any]:
        return {"now": datetime.now(timezone.utc).isoformat()}


class CalculatorTool(Tool):
    name = "calculator.eval"

    async def run(self, args: dict[str, Any]) -> dict[str, Any]:
        expr = str(args.get("expression", "0")).strip()
        if not expr:
            return {"value": 0}
        node = ast.parse(expr, mode="eval")
        allowed = (
            ast.Expression,
            ast.BinOp,
            ast.UnaryOp,
            ast.Constant,
            ast.Add,
            ast.Sub,
            ast.Mult,
            ast.Div,
            ast.Mod,
            ast.Pow,
            ast.UAdd,
            ast.USub,
            ast.FloorDiv,
            ast.Load,
        )
        if any(not isinstance(n, allowed) for n in ast.walk(node)):
            raise ValueError("Expression contains unsupported syntax")
        value = eval(compile(node, "<calculator>", "eval"), {"__builtins__": {}}, {})
        return {"expression": expr, "value": value}


class KVMemoryTool(Tool):
    name = "memory.kv"

    def __init__(self) -> None:
        self._data: dict[str, str] = {}

    async def run(self, args: dict[str, Any]) -> dict[str, Any]:
        action = args.get("action", "get")
        key = str(args.get("key", "")).strip()
        if not key:
            raise ValueError("key is required")
        if action == "set":
            value = str(args.get("value", ""))
            self._data[key] = value
            return {"action": "set", "key": key, "value": value}
        return {"action": "get", "key": key, "value": self._data.get(key)}


class ToolExecutor:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def list_tool_names(self) -> list[str]:
        return sorted(self._tools.keys())

    async def execute(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        tool = self._tools.get(tool_name)
        if tool is None:
            raise ValueError(f"Unknown tool: {tool_name}")
        return await tool.run(args)


def build_default_tool_executor() -> ToolExecutor:
    executor = ToolExecutor()
    executor.register(TimeTool())
    executor.register(CalculatorTool())
    executor.register(KVMemoryTool())
    return executor
