import pytest

from app.tools.builtins import build_default_registry


def test_registry_has_expected_tools():
    reg = build_default_registry()
    assert {"speak", "wait", "note_correction", "done", "switch_model"} <= set(reg.names())


def test_schema_shape():
    reg = build_default_registry()
    schemas = {s["function"]["name"]: s for s in reg.schemas()}
    speak = schemas["speak"]
    assert speak["type"] == "function"
    params = speak["function"]["parameters"]
    assert params["type"] == "object"
    assert "text" in params["properties"]
    assert params["required"] == ["text"]
    assert params["additionalProperties"] is False


def test_speak_dispatch_is_captured():
    out: list[str] = []
    reg = build_default_registry(sink=out.append)
    assert reg.dispatch("speak", {"text": "hi"}) == "spoken"
    assert out == ["[speak] hi"]


def test_note_correction_records():
    store: list = []
    reg = build_default_registry(correction_store=store)
    reg.dispatch("note_correction", {"heard": "club outer", "meant": "Klabauter"})
    assert store == [("club outer", "Klabauter")]


def test_missing_required_arg():
    reg = build_default_registry()
    assert reg.dispatch("speak", {}).startswith("error: missing required")


def test_unknown_tool():
    reg = build_default_registry()
    assert reg.dispatch("nope", {}).startswith("error: unknown tool")


def test_intercepted_tools_are_not_dispatchable():
    reg = build_default_registry()
    with pytest.raises(RuntimeError):
        reg.dispatch("done", {"summary": "x"})
