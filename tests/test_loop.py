from app import provider
from app.config import load_config
from app.loop import run_turn
from app.models import Router
from app.tools.builtins import build_default_registry

CFG = "config/klabauter.yaml"


def _run(monkeypatch, scripted):
    """Drive run_turn with a scripted sequence of provider responses."""
    seq = iter(scripted)
    monkeypatch.setattr(provider, "complete", lambda **kw: next(seq))
    out: list[str] = []
    cfg = load_config(CFG)
    registry = build_default_registry(sink=out.append)
    history = [{"role": "system", "content": "sys"}]
    result = run_turn(
        router=Router(cfg),
        registry=registry,
        history=history,
        user_text="hi",
        settings=cfg.settings,
        on_speak=out.append,
    )
    return result, out


def test_speak_then_done(monkeypatch, resp_factory):
    scripted = [
        resp_factory(tool_calls=[{"id": "1", "name": "speak", "args": {"text": "working"}}]),
        resp_factory(tool_calls=[{"id": "2", "name": "done", "args": {"summary": "finished"}}]),
    ]
    result, out = _run(monkeypatch, scripted)
    assert result.status == "done"
    assert result.summary == "finished"
    assert "[speak] working" in out


def test_plain_text_answer(monkeypatch, resp_factory):
    result, out = _run(monkeypatch, [resp_factory(content="here is your answer")])
    assert result.status == "answered"
    assert result.summary == "here is your answer"
    assert "here is your answer" in out


def test_no_progress_aborts(monkeypatch, resp_factory):
    same = [
        resp_factory(tool_calls=[{"id": "x", "name": "speak", "args": {"text": "loop"}}])
        for _ in range(10)
    ]
    result, _ = _run(monkeypatch, same)
    assert result.status == "aborted"
    assert "no progress" in result.summary


def test_max_iterations_aborts(monkeypatch, resp_factory):
    # distinct args each turn so no-progress never triggers; never calls done
    scripted = [
        resp_factory(tool_calls=[{"id": str(i), "name": "wait", "args": {"seconds": i}}])
        for i in range(100)
    ]
    result, _ = _run(monkeypatch, scripted)
    assert result.status == "aborted"
    assert "max tool iterations" in result.summary


def test_switch_model_unavailable_is_reported(monkeypatch, resp_factory):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    scripted = [
        resp_factory(tool_calls=[{"id": "1", "name": "switch_model", "args": {"name": "claude"}}]),
        resp_factory(tool_calls=[{"id": "2", "name": "done", "args": {"summary": "ok"}}]),
    ]
    result, _ = _run(monkeypatch, scripted)
    assert result.status == "done"
    assert any(
        m.get("role") == "tool" and "unavailable" in m.get("content", "")
        for m in result.history
    )
