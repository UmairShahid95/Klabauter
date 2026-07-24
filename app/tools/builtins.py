"""M0 built-in tools: speak, wait, note_correction, plus the control-flow
tools (done, switch_model) that the loop intercepts."""

from __future__ import annotations

from typing import Callable

from .base import Param, Tool, ToolRegistry


class SpeakTool(Tool):
    name = "speak"
    description = "Say something to the user out loud. One or two sentences."
    params = [Param("text", description="What to say.")]

    def __init__(self, sink: Callable[[str], None] = print):
        self._sink = sink

    def run(self, text: str) -> str:
        self._sink(f"[speak] {text}")
        return "spoken"


class WaitTool(Tool):
    name = "wait"
    description = "Pause briefly before continuing."
    params = [Param("seconds", type="number", description="How long to wait, in seconds.")]

    def run(self, seconds: float) -> str:
        return f"waited {float(seconds):g}s"  # M0: no real sleep


class NoteCorrectionTool(Tool):
    name = "note_correction"
    description = (
        "Record that speech-to-text mis-heard a word — what it heard vs what the "
        "user meant — so future transcriptions improve (§5.5)."
    )
    params = [
        Param("heard", description="What was transcribed."),
        Param("meant", description="What the user actually said."),
    ]

    def __init__(self, store: list | None = None):
        self.store = store if store is not None else []

    def run(self, heard: str, meant: str) -> str:
        self.store.append((heard, meant))
        return f"noted correction: '{heard}' -> '{meant}'"


class DoneTool(Tool):
    name = "done"
    description = "Finish the task and report a short status summary."
    params = [Param("summary", description="One-line status.")]

    def run(self, **kwargs) -> str:
        raise RuntimeError("done is handled by the loop")


class SwitchModelTool(Tool):
    name = "switch_model"
    description = "Switch the active reasoning model (e.g. 'local', 'claude', 'gpt', 'gemini')."
    params = [Param("name", description="Model name as defined in the config.")]

    def run(self, **kwargs) -> str:
        raise RuntimeError("switch_model is handled by the loop")


def build_default_registry(
    sink: Callable[[str], None] = print,
    correction_store: list | None = None,
) -> ToolRegistry:
    return ToolRegistry(
        [
            SpeakTool(sink),
            WaitTool(),
            NoteCorrectionTool(correction_store),
            SwitchModelTool(),
            DoneTool(),
        ]
    )
