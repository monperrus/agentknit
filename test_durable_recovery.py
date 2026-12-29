"""Integration tests for durable recovery: journaling inside the agent loop.

Covers the failure model the journal exists for: a crash mid-turn loses the
snapshot's view of the turn, but the journal replays it — completed tool
results are re-injected and in-flight tool calls are flagged as unknown.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import agentknit._core as core
from agentknit._core import (
    _handle_tool_call,
    _journal_path,
    init_session,
)
from agentknit._journal import SessionJournal, replay_journal


# ── fixtures ──────────────────────────────────────────────────────────────────

def _schema(tmp_path: Path, **extra) -> dict:
    return {
        "model": "test/model",
        "endpoint": "https://api.example.com/v1",
        "inferred_tool_schema": [],
        "tool_dispatch": {
            "read_file": {"python_function": "t_read"},
        },
        **extra,
    }


def _session(tmp_path: Path, monkeypatch, **schema_extra) -> dict:
    monkeypatch.setattr(core, "LOG_BASE", tmp_path)
    schema = _schema(tmp_path, **schema_extra)
    session = init_session(schema)
    return session


class _Recorder:
    """Tool that records invocations and can simulate a crash."""

    def __init__(self, result: str = "ok", crash: bool = False) -> None:
        self.calls: list[dict] = []
        self.result = result
        self.crash = crash
        self.__name__ = "t_read_file_recorder"

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.crash:
            raise KeyboardInterrupt  # simulates kill -9 mid-tool
        return self.result, {"result": "ok"}


# ── _handle_tool_call journals both sides of the call ─────────────────────────

def test_handle_tool_call_writes_tool_start_and_end(tmp_path, monkeypatch):
    session = _session(tmp_path, monkeypatch)
    session["tool_dispatch"]["read_file"] = {
        "python_function": _Recorder("file body")}
    monkeypatch.setattr(core._tool_module, "_tool_context",
                        MagicMock(session_id="s", tool_dispatch={}))

    _handle_tool_call("read_file", {"path": "a.txt"}, session)

    state = replay_journal(_journal_path("test/model", session["session_id"]))
    assert state.pending_tool_calls == []
    # tool_start + tool_end both present → replay knows the outcome.
    lines = _journal_path("test/model", session["session_id"]).read_text().splitlines()
    types = [json.loads(ln)["type"] for ln in lines]
    assert types == ["tool_start", "tool_end"]


def test_handle_tool_call_unknown_tool_feeds_error_back(tmp_path, monkeypatch):
    """Unknown tool: error becomes the tool result, loop continues (no SystemExit)."""
    session = _session(tmp_path, monkeypatch)
    monkeypatch.setattr(core._tool_module, "_tool_context",
                        MagicMock(session_id="s", tool_dispatch={}))

    result = _handle_tool_call("exec_command", {"command": "ls"}, session)

    assert result.startswith("ERROR: no dispatch entry for tool 'exec_command'")
    assert "'read_file'" in result  # available tools are listed
    state = replay_journal(_journal_path("test/model", session["session_id"]))
    assert state.pending_tool_calls == []
    lines = _journal_path("test/model", session["session_id"]).read_text().splitlines()
    types = [json.loads(ln)["type"] for ln in lines]
    assert types == ["tool_start", "tool_end"]


def test_handle_tool_call_crash_mid_tool_leaves_pending(tmp_path, monkeypatch):
    session = _session(tmp_path, monkeypatch)
    session["tool_dispatch"]["read_file"] = {
        "python_function": _Recorder(crash=True)}
    monkeypatch.setattr(core._tool_module, "_tool_context",
                        MagicMock(session_id="s", tool_dispatch={}))

    try:
        _handle_tool_call("read_file", {"path": "a.txt"}, session)
    except KeyboardInterrupt:
        pass

    state = replay_journal(_journal_path("test/model", session["session_id"]))
    # tool_start persisted, no tool_end → recovery must treat side effects
    # as unknown rather than assuming the tool never ran.
    assert len(state.pending_tool_calls) == 1
    assert state.pending_tool_calls[0].name == "read_file"
    assert state.pending_tool_calls[0].args == {"path": "a.txt"}


# ── durability flag plumbing ──────────────────────────────────────────────────

def test_durable_default_on(tmp_path, monkeypatch):
    session = _session(tmp_path, monkeypatch)
    assert isinstance(session["_journal"], SessionJournal)
    assert session["durable"] is True


def test_durable_schema_opt_out(tmp_path, monkeypatch):
    session = _session(tmp_path, monkeypatch, durable=False)
    assert session["_journal"] is None
    assert session["durable"] is False


def test_durable_param_overrides_schema(tmp_path, monkeypatch):
    session = _session(tmp_path, monkeypatch, durable=True)
    assert isinstance(session["_journal"], SessionJournal)


# ── recovery on resume ────────────────────────────────────────────────────────

def test_resume_recovers_journal_state_over_stale_snapshot(tmp_path, monkeypatch):
    """Snapshot is a turn behind the journal → journal wins."""
    monkeypatch.setattr(core, "LOG_BASE", tmp_path)
    schema = _schema(tmp_path)

    # First process: run one turn, then crash *before* the turn-boundary
    # snapshot is written (the exact window durable recovery targets).
    session = init_session(schema)
    sid = session["session_id"]
    jpath = _journal_path("test/model", sid)
    j = SessionJournal(jpath)
    j.turn_start("deploy")
    j.message({"role": "user", "content": "deploy"})
    j.message({"role": "assistant", "tool_calls": [
        {"id": "c1", "type": "function",
         "function": {"name": "t_run", "arguments": '{"command": "deploy.sh"}'}}]})
    j.tool_start("c1", "t_run", {"command": "deploy.sh"})
    j.tool_end("c1", "deploy ok", name="t_run")  # side effects happened

    # No snapshot exists at all (crash before turn end).

    events: list[tuple[str, dict]] = []
    session2 = init_session(schema, resumed_from=sid,
                            on_event=lambda et, d: events.append((et, d)))

    kinds = [e for e, _ in events]
    assert "journal_recovered" in kinds
    contents = [m.get("content") for m in session2["messages"]]
    assert "deploy" in contents
    # The tool ran and finished — its result digest is re-injected, never
    # re-run.
    notes = [c for c in contents if c and "RECOVERY NOTE" in c]
    assert any("deploy ok" in n and "as observed" in n for n in notes)


def test_resume_skips_unreceived_results_from_before_compaction(tmp_path, monkeypatch):
    """Results of calls summarized away by compaction must not be re-injected.

    A long session can finish hundreds of tools; if compaction replaced the
    transcript, re-injecting every finished call's raw result resurrects
    context the session deliberately dropped (observed: a >2.5 MB recovery
    note that survived /compact and overflowed DeepSeek's 1M window).
    """
    monkeypatch.setattr(core, "LOG_BASE", tmp_path)
    schema = _schema(tmp_path)

    session = init_session(schema)
    sid = session["session_id"]
    j = SessionJournal(_journal_path("test/model", sid))
    j.turn_start("work")
    j.message({"role": "user", "content": "work"})
    j.message({"role": "assistant", "tool_calls": [
        {"id": "old", "type": "function",
         "function": {"name": "t_run", "arguments": "{}"}}]})
    j.tool_start("old", "t_run", {})
    j.tool_end("old", "HUGE" * 500_000, name="t_run")
    # Compaction replaced the history; the old call id is gone.
    j.reset_messages([{"role": "system", "content": "sys"},
                      {"role": "assistant", "content": "summary",
                       "compacted_summary": True}],
                     reason="compaction")

    session2 = init_session(schema, resumed_from=sid)
    total = sum(len(m.get("content") or "") for m in session2["messages"])
    assert total < 10_000
    assert not any("HUGE" in (m.get("content") or "")
                   for m in session2["messages"])


def test_resume_unreceived_results_note_is_capped(tmp_path, monkeypatch):
    """Even for live calls, the recovery note carries digests, not payloads."""
    monkeypatch.setattr(core, "LOG_BASE", tmp_path)
    schema = _schema(tmp_path)

    session = init_session(schema)
    sid = session["session_id"]
    j = SessionJournal(_journal_path("test/model", sid))
    j.turn_start("work")
    j.message({"role": "user", "content": "work"})
    big_args = " ".join(f"x{i}" for i in range(5000))
    for i in range(30):
        cid = f"c{i}"
        j.message({"role": "assistant", "tool_calls": [
            {"id": cid, "type": "function",
             "function": {"name": "t_run", "arguments": "{}"}}]})
        j.tool_start(cid, "t_run", {})
        j.tool_end(cid, "R" * 5000, name="t_run")

    session2 = init_session(schema, resumed_from=sid)
    notes = [m.get("content") or "" for m in session2["messages"]
             if "RECOVERY NOTE" in (m.get("content") or "")]
    assert notes
    assert all(len(n) <= core._UNRECEIVED_RESULTS_MAX_CHARS + 500 for n in notes)


def test_resume_flags_pending_tool_calls(tmp_path, monkeypatch):
    """Crash mid-tool → resume injects a verify-state note for the model."""
    monkeypatch.setattr(core, "LOG_BASE", tmp_path)
    schema = _schema(tmp_path)

    session = init_session(schema)
    sid = session["session_id"]
    j = SessionJournal(_journal_path("test/model", sid))
    j.turn_start("deploy")
    j.message({"role": "user", "content": "deploy"})
    j.tool_start("c1", "t_run", {"command": "deploy.sh"})
    # crash: no tool_end

    session2 = init_session(schema, resumed_from=sid)
    last = session2["messages"][-1]
    assert last["role"] == "user"
    assert "UNKNOWN" in last["content"]
    assert "t_run" in last["content"]
    assert "verify" in last["content"].lower()


def test_resume_keeps_structured_tool_calls_by_default(tmp_path, monkeypatch):
    """Default resume must not flatten tool calls into imitable prose (issue #25).

    Feeding the model a transcript where every prior tool call/result is
    plain assistant text — while tools are still declared for the request —
    teaches it to write tool calls as text and fabricate the results itself.
    """
    monkeypatch.setattr(core, "LOG_BASE", tmp_path)
    schema = _schema(tmp_path)

    session = init_session(schema)
    sid = session["session_id"]
    j = SessionJournal(_journal_path("test/model", sid))
    j.turn_start("deploy")
    j.message({"role": "user", "content": "deploy"})
    j.message({"role": "assistant", "tool_calls": [
        {"id": "c1", "type": "function",
         "function": {"name": "t_run", "arguments": '{"command": "deploy.sh"}'}}]})
    j.tool_start("c1", "t_run", {"command": "deploy.sh"})
    j.tool_end("c1", "deploy ok", name="t_run")

    session2 = init_session(schema, resumed_from=sid)

    assert any("tool_calls" in m for m in session2["messages"])
    for m in session2["messages"]:
        content = m.get("content") or ""
        assert "[Tool call:" not in content
        assert "[Tool result:" not in content
        assert "prior tool use:" not in content


def test_resume_flattens_tool_calls_when_provider_opts_in(tmp_path, monkeypatch):
    """behaviour.resume_rejects_stale_tool_call_ids=True still flattens, safely."""
    monkeypatch.setattr(core, "LOG_BASE", tmp_path)
    schema = _schema(
        tmp_path,
        behaviour={"resume_rejects_stale_tool_call_ids": True},
    )

    session = init_session(schema)
    sid = session["session_id"]
    j = SessionJournal(_journal_path("test/model", sid))
    j.turn_start("deploy")
    j.message({"role": "user", "content": "deploy"})
    j.message({"role": "assistant", "tool_calls": [
        {"id": "c1", "type": "function",
         "function": {"name": "t_run", "arguments": '{"command": "deploy.sh"}'}}]})
    j.tool_start("c1", "t_run", {"command": "deploy.sh"})
    j.tool_end("c1", "deploy ok", name="t_run")

    session2 = init_session(schema, resumed_from=sid)

    assert not any("tool_calls" in m for m in session2["messages"])
    assistant_contents = [m.get("content") or "" for m in session2["messages"]
                          if m.get("role") == "assistant"]
    assert any("prior tool use: t_run" in c for c in assistant_contents)
    assert not any("[Tool call:" in c or "[Tool result:" in c
                  for c in assistant_contents)
    # The raw tool result must never appear inside assistant-authored text —
    # that's exactly what teaches the model to fabricate results (issue #25).
    assert not any("deploy ok" in c for c in assistant_contents)


def test_resume_without_journal_falls_back_to_snapshot(tmp_path, monkeypatch):
    """No journal (old session or durable=False) → snapshot resume, unchanged."""
    monkeypatch.setattr(core, "LOG_BASE", tmp_path)
    schema = _schema(tmp_path)

    session = init_session(schema, durable=False)
    sid = session["session_id"]
    session["messages"].append({"role": "user", "content": "from snapshot"})
    core._save_messages_snapshot(session)

    session2 = init_session(schema, resumed_from=sid)
    contents = [m.get("content") for m in session2["messages"]
                if m.get("role") != "system"]
    assert any("from snapshot" in c for c in contents if c)


def test_handle_tool_call_unknown_tool_hides_dispatch_only_legacy_alias(tmp_path, monkeypatch):
    """The available-tools hint must not recommend dispatch-only retired names.

    Legacy aliases are invisible plumbing: the model never saw them, so
    listing them in an error only invites the model to adopt a retired name.
    """
    session = _session(tmp_path, monkeypatch)
    session["tool_dispatch"]["exec_shell"] = {"python_function": "t_run", "param_map": {}}
    session["tool_dispatch"]["execute_shell_command"] = {"python_function": "t_run", "param_map": {}}
    monkeypatch.setattr(core._tool_module, "_tool_context",
                        MagicMock(session_id="s", tool_dispatch={}))

    result = _handle_tool_call("bogus_tool", {}, session)

    assert "Available tools: 'exec_shell'" in result
    assert "execute_shell_command" not in result


# ── the system prompt of a reopened session ───────────────────────────────────

def test_each_resume_keeps_one_system_prompt(tmp_path, monkeypatch):
    """Every open of a session_dir journals the system prompt; the history must still have one."""
    monkeypatch.setattr(core, "LOG_BASE", tmp_path)
    schema = _schema(tmp_path)
    session = init_session(schema, session_dir=tmp_path / "one")
    sid, prompt = session["session_id"], session["messages"][0]["content"]
    for i in range(3):
        session["_journal"].message({"role": "user", "content": f"q{i}"})
        session["_journal"].message({"role": "assistant", "content": f"a{i}"})
        session["_journal"].close()
        session = init_session(schema, resumed_from=sid, session_dir=tmp_path / "one")
    session["_journal"].close()

    assert [m["role"] for m in session["messages"]] == ["system"] + ["user", "assistant"] * 3
    assert session["messages"][0]["content"] == prompt


def test_resume_keeps_the_system_messages_that_reveal_tools(tmp_path):
    journal = SessionJournal(tmp_path / "s_journal.jsonl")
    reveal = {"role": "system", "tools": [{"type": "function", "function": {"name": "later"}}]}
    for msg in ({"role": "system", "content": "first"}, {"role": "user", "content": "q"}, reveal,
                {"role": "system", "content": "reopened"}):
        journal.message(msg)
    journal.close()

    messages = replay_journal(tmp_path / "s_journal.jsonl").messages
    assert [m.get("content") for m in messages] == ["first", "q", None]
    assert messages[2]["tools"] == reveal["tools"]


def test_system_prompt_after_an_emptying_reset_is_kept(tmp_path):
    journal = SessionJournal(tmp_path / "s_journal.jsonl")
    journal.message({"role": "system", "content": "first"})
    journal.reset_messages([], reason="clear")
    journal.message({"role": "system", "content": "reopened"})
    journal.close()
    assert [m["content"] for m in replay_journal(tmp_path / "s_journal.jsonl").messages] == ["reopened"]


# ── an ordinary session, whose journal has no system prompt ───────────────────

def _one_turn(session: dict, number: int) -> None:
    for msg in ({"role": "user", "content": f"q{number}"},
                {"role": "assistant", "content": f"a{number}"}):
        session["messages"].append(msg)
        session["_journal"].message(msg)


def _roles(session: dict) -> list[str]:
    return [m["role"] for m in session["messages"]]


def test_resume_from_the_journal_alone_has_a_system_prompt(tmp_path, monkeypatch):
    """No snapshot was written (a crash, or an embedder): the prompt is made anew."""
    monkeypatch.setattr(core, "LOG_BASE", tmp_path)
    schema = _schema(tmp_path)
    session = init_session(schema)
    prompt = session["messages"][0]
    for number in range(3):
        _one_turn(session, number)
        session = init_session(schema, resumed_from=session["session_id"])
        assert _roles(session) == ["system"] + ["user", "assistant"] * (number + 1)
        assert session["messages"][0]["content"].startswith(prompt["content"][:60])


def test_resume_keeps_the_system_prompt_of_the_snapshot(tmp_path, monkeypatch):
    """The original prompt, not a new one: the provider's prefix cache depends on it."""
    monkeypatch.setattr(core, "LOG_BASE", tmp_path)
    schema = _schema(tmp_path)
    session = init_session(schema)
    session["messages"][0]["content"] = "the original prompt"
    _one_turn(session, 0)
    core._save_messages_snapshot(session)
    _one_turn(session, 1)  # not in the snapshot

    session = init_session(schema, resumed_from=session["session_id"])
    assert _roles(session) == ["system"] + ["user", "assistant"] * 2
    assert session["messages"][0]["content"] == "the original prompt"


def test_resume_repairs_a_snapshot_that_lost_its_system_prompt(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "LOG_BASE", tmp_path)
    schema = _schema(tmp_path)
    session = init_session(schema, durable=False)
    session["messages"] = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    core._save_messages_snapshot(session)

    session = init_session(schema, durable=False, resumed_from=session["session_id"])
    assert _roles(session) == ["system", "user", "assistant"]
