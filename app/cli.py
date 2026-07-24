"""M0 CLI text loop: `python -m app.cli`.

Proves the tool loop, model switching, and graceful degradation against a live
backend (default: local ollama). No voice, no screen yet.
"""

from __future__ import annotations

import os
from pathlib import Path

from .config import load_config
from .loop import run_turn
from .models import Router
from .tools.builtins import build_default_registry


def main() -> None:
    cfg = load_config()
    # Dev convenience: KLABAUTER_MODEL overrides the default model's litellm tag
    # so you can smoke-test with a small model without editing the config.
    override = os.environ.get("KLABAUTER_MODEL")
    if override:
        cfg.models[cfg.default_model].litellm_model = override
    router = Router(cfg)
    corrections: list = []
    registry = build_default_registry(sink=print, correction_store=corrections)
    system_prompt = Path("config/system_prompt.md").read_text()
    history: list = [{"role": "system", "content": system_prompt}]

    availability = cfg.availability()
    listed = ", ".join(f"{n}{'' if ok else ' (unavailable)'}" for n, ok in availability.items())
    print("Klabauter M0 — text loop")
    print(f"models: {listed}")
    print(f"active: {router.active}   (type 'quit' to exit)")
    if override:
        print(f"(model overridden -> {override})")
    print()

    while True:
        try:
            user = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user in {"quit", "exit"}:
            break
        try:
            result = run_turn(
                router=router,
                registry=registry,
                history=history,
                user_text=user,
                settings=cfg.settings,
            )
        except Exception as exc:  # pragma: no cover - live-only path
            print(f"[error] {exc}\n")
            continue
        print(f"[{result.status}] {result.summary}\n")


if __name__ == "__main__":
    main()
