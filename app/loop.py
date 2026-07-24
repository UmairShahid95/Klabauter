"""The agentic loop (§5.2).

Calls the active model with tools, executes returned tool calls sequentially,
appends results, repeats. Guards: max iterations, wall-clock limit, and
no-progress detection (same tool + same args N times in a row).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Callable

from . import provider
from .config import Settings
from .models import ModelError, Router
from .tools.base import ToolRegistry


@dataclass
class TurnResult:
    status: str  # "done" | "answered" | "aborted" | "error"
    summary: str
    iterations: int
    history: list = field(default_factory=list)


def _normalize(resp) -> tuple[str | None, list[tuple[str, str, dict]]]:
    """Reduce a provider response to (text, [(call_id, name, args), ...])."""
    msg = resp.choices[0].message
    content = getattr(msg, "content", None)
    raw_calls = getattr(msg, "tool_calls", None) or []
    calls: list[tuple[str, str, dict]] = []
    for tc in raw_calls:
        fn = tc.function
        args = fn.arguments
        if isinstance(args, str):
            args = json.loads(args) if args.strip() else {}
        calls.append((tc.id, fn.name, args or {}))
    return content, calls


def _assistant_msg(content: str | None, calls: list[tuple[str, str, dict]]) -> dict:
    msg: dict = {"role": "assistant", "content": content or ""}
    if calls:
        msg["tool_calls"] = [
            {
                "id": cid,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
            for cid, name, args in calls
        ]
    return msg


def _signature(calls: list[tuple[str, str, dict]]) -> str:
    return json.dumps([[name, args] for _, name, args in calls], sort_keys=True)


def run_turn(
    *,
    router: Router,
    registry: ToolRegistry,
    history: list,
    user_text: str,
    settings: Settings,
    on_speak: Callable[[str], None] = print,
    clock: Callable[[], float] = time.monotonic,
) -> TurnResult:
    history.append({"role": "user", "content": user_text})
    start = clock()
    last_sig: str | None = None
    repeats = 0

    for i in range(1, settings.max_tool_iterations + 1):
        if clock() - start > settings.task_wall_clock_s:
            return TurnResult("aborted", "wall-clock limit reached", i, history)

        try:
            rm = router.resolve()
        except ModelError as exc:
            return TurnResult("error", str(exc), i, history)

        resp = provider.complete(
            model=rm.litellm_model,
            messages=history,
            tools=registry.schemas(),
            **rm.call_kwargs,
        )
        content, calls = _normalize(resp)
        history.append(_assistant_msg(content, calls))

        if not calls:
            if content:
                on_speak(content)
            return TurnResult("answered", content or "", i, history)

        sig = _signature(calls)
        if sig == last_sig:
            repeats += 1
        else:
            repeats, last_sig = 1, sig
        if repeats >= settings.no_progress_repeats:
            return TurnResult(
                "aborted",
                f"no progress: repeated the same tool call {repeats}x",
                i,
                history,
            )

        for cid, name, args in calls:
            if name == "done":
                return TurnResult("done", args.get("summary", ""), i, history)
            if name == "switch_model":
                try:
                    result = router.switch(args.get("name", ""))
                except ModelError as exc:
                    result = f"error: {exc}"
            else:
                result = registry.dispatch(name, args)
            history.append({"role": "tool", "tool_call_id": cid, "content": result})

    return TurnResult(
        "aborted", "max tool iterations reached", settings.max_tool_iterations, history
    )
