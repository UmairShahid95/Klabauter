"""Shared test helpers: build fake provider responses (OpenAI/litellm shape)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest


def _tool_call(cid: str, name: str, args: dict):
    return SimpleNamespace(
        id=cid,
        type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(args)),
    )


def make_response(content: str | None = None, tool_calls: list[dict] | None = None):
    calls = [_tool_call(c["id"], c["name"], c.get("args", {})) for c in (tool_calls or [])]
    message = SimpleNamespace(content=content, tool_calls=calls or None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


@pytest.fixture
def resp_factory():
    return make_response
