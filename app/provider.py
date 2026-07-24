"""The single seam to the LLM provider.

Every model call in the app goes through `complete()`. litellm is imported
lazily here so unit tests can monkeypatch this function without litellm
installed and without touching the network.
"""

from __future__ import annotations

from typing import Any


def complete(
    *,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
    **kwargs: Any,
) -> Any:
    import litellm  # lazy: keeps unit tests import- and network-free

    return litellm.completion(
        model=model,
        messages=messages,
        tools=tools or None,
        api_base=api_base,
        api_key=api_key,
        **kwargs,
    )
