import runpy
from pathlib import Path

import pytest
from click import UsageError


@pytest.fixture
def config(tmp_path, monkeypatch):
    # Import just the config module without initializing the CLI or its clients.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    for key in ("OPENAI_API_KEY", "DEFAULT_TEMPERATURE", "SAMPLE_SETTING"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr("getpass.getpass", lambda prompt: "offline-test")
    module = Path(__file__).resolve().parents[1] / "sgpt" / "config.py"
    return runpy.run_path(str(module))["cfg"]


def test_first_temperature_matches_reload(config):
    assert config.get("DEFAULT_TEMPERATURE") == "0.0"
    assert type(config)(config.config_path).get("DEFAULT_TEMPERATURE") == "0.0"


def test_zero_cache_limit(config):
    config["SAMPLE_SETTING"] = 0
    assert config.get("SAMPLE_SETTING") == "0"


def test_normal_defaults_and_environment_precedence(config, monkeypatch):
    config["SAMPLE_SETTING"] = 60
    assert config.get("SAMPLE_SETTING") == "60"
    monkeypatch.setenv("SAMPLE_SETTING", "0")
    assert config.get("SAMPLE_SETTING") == "0"
    monkeypatch.setenv("SAMPLE_SETTING", "")
    assert config.get("SAMPLE_SETTING") == "60"


def test_missing_and_empty_values_still_fail(config):
    with pytest.raises(UsageError, match="Missing config key: SAMPLE_SETTING"):
        config.get("SAMPLE_SETTING")
    config["SAMPLE_SETTING"] = ""
    with pytest.raises(UsageError, match="Missing config key: SAMPLE_SETTING"):
        config.get("SAMPLE_SETTING")


def test_existing_configuration_preserved(config, tmp_path):
    path = tmp_path / "existing"
    path.write_bytes(b"# custom settings\nSAMPLE_SETTING=0\n")
    existing = type(config)(path, SAMPLE_SETTING=60)
    assert existing.get("SAMPLE_SETTING") == "0"
    assert path.read_bytes() == b"# custom settings\nSAMPLE_SETTING=0\n"
