from app.config import load_config

CFG = "config/klabauter.yaml"


def test_loads_default_config():
    cfg = load_config(CFG)
    assert "local" in cfg.models
    assert cfg.default_model == "local"
    assert cfg.models["local"].api_base
    assert cfg.settings.max_tool_iterations == 25


def test_local_available_without_key():
    cfg = load_config(CFG)
    assert cfg.is_available("local") is True  # no api_key_env


def test_cloud_availability_follows_env(monkeypatch):
    cfg = load_config(CFG)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert cfg.is_available("claude") is False
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    assert cfg.is_available("claude") is True


def test_availability_map(monkeypatch):
    cfg = load_config(CFG)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    avail = cfg.availability()
    assert avail["local"] is True
    assert avail["gpt"] is False


def test_bad_default_raises(tmp_path):
    bad = tmp_path / "c.yaml"
    bad.write_text("models:\n  local:\n    litellm_model: ollama/x\ndefault_model: nope\n")
    try:
        load_config(bad)
    except Exception:
        return
    raise AssertionError("expected load_config to reject an unknown default_model")
