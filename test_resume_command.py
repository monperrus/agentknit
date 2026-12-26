from __future__ import annotations

import agentknit._core as core
from agentknit._core import _build_resume_cmd, _is_framework_cli


def test_resume_command_includes_model_for_framework_cli(monkeypatch):
    monkeypatch.setattr(core.sys, "argv", ["agent-probe"])
    assert (
        _build_resume_cmd("test/model", "abc123")
        == "agent-probe test/model --session abc123"
    )


def test_resume_command_drops_model_for_wrapper_executable(monkeypatch):
    # A wrapper script pins its model; the resume hint must be the wrapper
    # itself, without the model repeated as a positional argument.
    monkeypatch.setattr(core.sys, "argv", ["/home/martin/bin/agent-glm-5.2.py"])
    assert (
        _build_resume_cmd("glm-5.2", "4e55afe7c1ce")
        == "/home/martin/bin/agent-glm-5.2.py --session 4e55afe7c1ce"
    )


def test_resume_command_ignores_a_resume_variable_in_the_shell(monkeypatch):
    """Known-negative: no environment variable overrides the program.

    A variable inherited from the shell (a wrapper's export, a test runner)
    used to replace the running program; the command is now the program
    that runs, whatever the environment holds.
    """
    monkeypatch.setattr(core.sys, "argv", ["/opt/bin/agent-glm-5.2.py"])
    monkeypatch.setenv("AGENTKNIT_RESUME_COMMAND", "/opt/bin/agent-zen")
    assert (
        _build_resume_cmd("glm-5.2", "abc123")
        == "/opt/bin/agent-glm-5.2.py --session abc123"
    )


def test_is_framework_cli_matches_known_names():
    assert _is_framework_cli("agent-probe")
    assert _is_framework_cli("/home/martin/.local/bin/agentknit")
    assert not _is_framework_cli("/home/martin/bin/agent-glm-5.2.py")
    assert not _is_framework_cli("")


def test_is_framework_cli_matches_module_entry_point():
    assert _is_framework_cli(core.__file__)


def test_include_model_can_be_forced(monkeypatch):
    monkeypatch.setattr(core.sys, "argv", ["/home/martin/bin/agent-glm-5.2.py"])
    assert (
        _build_resume_cmd("glm-5.2", "abc", include_model=True)
        == "/home/martin/bin/agent-glm-5.2.py glm-5.2 --session abc"
    )
    monkeypatch.setattr(core.sys, "argv", ["agent-probe"])
    assert (
        _build_resume_cmd("test/model", "abc", include_model=False)
        == "agent-probe --session abc"
    )
