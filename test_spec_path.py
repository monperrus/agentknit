"""Tests for the ``spec_path`` parameter of ``load_specification`` (issue #13)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentknit import AgentSpecInvalidError, load_specification


def _write_spec(tmp_path: Path, name: str = "agent_spec.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps({
        "model": "deepseek-v4-flash-free",
        "endpoint": "https://example.test/v1",
        "tool_specs": [{"type": "function",
                        "function": {"name": "read_file", "parameters": {}}}],
        "tools": ["t_read"],
    }))
    return path


def test_spec_path_loads_file_directly(tmp_path, capsys) -> None:
    path = _write_spec(tmp_path)
    schema = load_specification("deepseek-v4-flash-free", "https://example.test/v1",
                                spec_path=str(path))
    assert schema["model"] == "deepseek-v4-flash-free"
    assert schema["tool_specs"][0]["function"]["name"] == "read_file"


def test_spec_path_skips_name_based_lookup(tmp_path, monkeypatch) -> None:
    """spec_path wins even when a same-named cached spec exists elsewhere."""
    path = _write_spec(tmp_path)
    # A spec named after the model in the cwd would otherwise be picked up.
    (tmp_path / "agent_spec_deepseek-v4-flash-free.json").write_text(
        json.dumps({"model": "wrong", "endpoint": "e", "tool_specs": [], "tools": []}))
    monkeypatch.chdir(tmp_path)
    schema = load_specification("deepseek-v4-flash-free", "", spec_path=str(path))
    assert schema["model"] == "deepseek-v4-flash-free"


def test_spec_path_composes_with_run_uri(tmp_path) -> None:
    """The issue's use case: run:// endpoint + spec at an arbitrary location."""
    path = _write_spec(tmp_path)
    schema = load_specification(
        "deepseek-v4-flash-free",
        "run:///home/user/bin/completions.py",
        spec_path=str(path),
    )
    # The spec file is returned verbatim — no in-memory default, no run:// rewrite.
    assert schema["endpoint"] == "https://example.test/v1"
    assert schema["tool_specs"][0]["function"]["name"] == "read_file"


def test_spec_path_relative_to_cwd(tmp_path, monkeypatch) -> None:
    _write_spec(tmp_path)
    monkeypatch.chdir(tmp_path)
    schema = load_specification("m", "e", spec_path="agent_spec.json")
    assert schema["model"] == "deepseek-v4-flash-free"


def test_spec_path_expands_user(monkeypatch, tmp_path) -> None:
    fake_home = tmp_path / "home"
    (fake_home / ".config" / "agentknit").mkdir(parents=True)
    _write_spec(fake_home / ".config" / "agentknit")
    monkeypatch.setenv("HOME", str(fake_home))
    schema = load_specification("m", "e",
                                spec_path="~/.config/agentknit/agent_spec.json")
    assert schema["model"] == "deepseek-v4-flash-free"


def test_spec_path_missing_file_raises_typed_error(tmp_path) -> None:
    with pytest.raises(AgentSpecInvalidError, match="not found"):
        load_specification("m", "e", spec_path=str(tmp_path / "nope.json"))


def test_spec_path_invalid_json_raises_typed_error(tmp_path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(AgentSpecInvalidError, match="not valid JSON"):
        load_specification("m", "e", spec_path=str(bad))


def test_without_spec_path_behaviour_unchanged(tmp_path, monkeypatch) -> None:
    """Default in-memory spec is still returned for an unknown model + endpoint."""
    monkeypatch.chdir(tmp_path)
    schema = load_specification("unknown-model", "https://example.test/v1")
    assert schema["status"] == "default"


def test_cli_accepts_spec_path_flag() -> None:
    import agentknit._core as core
    # parse_args reads sys.argv; exercise it directly.
    import sys
    old = sys.argv
    sys.argv = ["agentknit", "some-model", "--spec-path", "/tmp/spec.json", "do", "it"]
    try:
        parsed = core.parse_args()
    finally:
        sys.argv = old
    assert parsed.spec_path == "/tmp/spec.json"
    assert parsed.model == "some-model"
    assert parsed.task == ["do", "it"]


# ── spec provenance: the file a session's spec was loaded from ──────────────

def _session_from(schema, tmp_path, monkeypatch):
    """A session started from *schema*, with its logs under tmp_path."""
    import agentknit._core as core
    monkeypatch.setattr(core, "LOG_BASE", tmp_path)
    return core.init_session(schema)


def test_loaded_spec_records_its_file(tmp_path) -> None:
    """Known-positive: a spec read from a file carries that file's path."""
    path = _write_spec(tmp_path)
    schema = load_specification("deepseek-v4-flash-free", spec_path=str(path))
    assert schema["_spec_path"] == str(path)


def test_session_records_the_spec_file_and_the_cap(tmp_path, monkeypatch) -> None:
    """Known-positive: the session keeps the file its spec came from and the
    cap that spec sets, so an error inside a turn can name the file to edit."""
    path = _write_spec(tmp_path)
    schema = load_specification("deepseek-v4-flash-free", spec_path=str(path))
    schema["command_timeout"] = 900

    session = _session_from(schema, tmp_path, monkeypatch)

    assert session["spec_path"] == str(path)
    assert session["command_timeout"] == 900


def test_in_memory_spec_has_no_file_and_the_default_cap(tmp_path, monkeypatch) -> None:
    """Known-negative: a spec built in memory has no file to name, and the
    cap is the default."""
    monkeypatch.chdir(tmp_path)
    schema = load_specification("unknown-model", "https://example.test/v1")
    assert "_spec_path" not in schema

    session = _session_from(schema, tmp_path, monkeypatch)

    assert "spec_path" not in session
    assert session["command_timeout"] == 300.0


def test_spec_found_by_name_records_its_file(tmp_path, monkeypatch) -> None:
    """Known-boundary: a spec found in the working directory by model name
    is a file too, and is recorded like an explicit one."""
    monkeypatch.chdir(tmp_path)
    _write_spec(tmp_path, name="agent_spec_by-name-model.json")

    schema = load_specification("by-name-model", "https://example.test/v1")

    assert schema["_spec_path"] == str(tmp_path / "agent_spec_by-name-model.json")


def test_restored_session_takes_the_file_of_the_spec_it_is_run_with(
        tmp_path, monkeypatch) -> None:
    """Known-boundary: a session restored with another spec reports that
    spec's file and cap, the ones in effect now, not the ones it started with."""
    import agentknit._core as core
    monkeypatch.setattr(core, "LOG_BASE", tmp_path)
    old = _write_spec(tmp_path, name="old.json")
    new = _write_spec(tmp_path, name="new.json")
    session = core.init_session(load_specification("m", spec_path=str(old)))
    session["command_timeout"] = 300.0

    schema = load_specification("m", spec_path=str(new))
    schema["command_timeout"] = 600
    restored = core.init_session(schema, session=session)

    assert restored["spec_path"] == str(new)
    assert restored["command_timeout"] == 600


def test_restored_session_drops_a_file_the_new_spec_does_not_have(
        tmp_path, monkeypatch) -> None:
    """Known-negative: restored with an in-memory spec, the session no longer
    names the file it was started from."""
    import agentknit._core as core
    monkeypatch.setattr(core, "LOG_BASE", tmp_path)
    old = _write_spec(tmp_path)
    session = core.init_session(load_specification("m", spec_path=str(old)))
    assert session["spec_path"] == str(old)

    restored = core.init_session({"model": "m", "endpoint": "https://e.test/v1",
                                  "tool_specs": []}, session=session)

    assert "spec_path" not in restored


def test_session_start_log_names_the_spec_file_and_the_cap(tmp_path, monkeypatch) -> None:
    """The session log records both, for whoever reads it after the fact."""
    import json
    path = _write_spec(tmp_path)
    schema = load_specification("deepseek-v4-flash-free", spec_path=str(path))
    schema["command_timeout"] = 900

    session = _session_from(schema, tmp_path, monkeypatch)
    core_log = session["log_path"]
    # Lifecycle records are held back until the first record of substance.
    import agentknit._core as core
    core._log(session, {"type": "user", "msg": "hello"})
    first = json.loads(core_log.read_text().splitlines()[0])

    assert first["type"] == "session_start"
    assert first["spec_path"] == str(path)
    assert first["command_timeout"] == 900
