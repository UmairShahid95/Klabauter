"""Provider-neutral tool format + registry.

Tools are declared once with `Param`s and translated to the OpenAI
function-calling schema that LiteLLM normalizes across providers (§5.1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# Tools whose *effect* is control flow, handled by the loop rather than
# dispatched to a .run() (§5.2).
INTERCEPTED = {"done", "switch_model"}


@dataclass
class Param:
    name: str
    type: str = "string"  # JSON Schema type
    description: str = ""
    required: bool = True
    enum: list[str] | None = None


class Tool:
    name: str = ""
    description: str = ""
    params: list[Param] = []

    def run(self, **kwargs: Any) -> str:
        raise NotImplementedError

    def schema(self) -> dict:
        properties: dict[str, dict] = {}
        required: list[str] = []
        for p in self.params:
            spec: dict[str, Any] = {"type": p.type}
            if p.description:
                spec["description"] = p.description
            if p.enum:
                spec["enum"] = p.enum
            properties[p.name] = spec
            if p.required:
                required.append(p.name)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                    "additionalProperties": False,
                },
            },
        }


class ToolRegistry:
    def __init__(self, tools: list[Tool]):
        self._tools = {t.name: t for t in tools}

    def names(self) -> list[str]:
        return list(self._tools)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self._tools.values()]

    def dispatch(self, name: str, args: dict) -> str:
        if name in INTERCEPTED:
            raise RuntimeError(f"'{name}' must be handled by the loop, not dispatched")
        tool = self._tools.get(name)
        if tool is None:
            return f"error: unknown tool '{name}'"
        missing = [p.name for p in tool.params if p.required and p.name not in args]
        if missing:
            return f"error: missing required arg(s): {', '.join(missing)}"
        try:
            return tool.run(**args)
        except Exception as exc:  # a tool must never crash the loop
            return f"error: {exc}"
