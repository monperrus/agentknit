"""Providers that omit their cache fields on a miss (`reports_cache_on_hit_only`).

The payloads are what Kimi's Coding Plan returned on 2026-12-24 for k3: no
cache field on a miss at any prompt size (327 to 15,111 tokens), and
`cached_tokens` once the prefix was reused.
"""

from __future__ import annotations

import pytest

from agentknit import _core as core
from agentknit._core import (
    _enforce_cache_proof,
    init_session,
)
from agentknit.exceptions import CacheProofError
from agentknit.openai_compat import _parse_response

STREAMED_MISS = {"prompt_tokens": 4531, "completion_tokens": 16, "total_tokens": 4547,
                 "prompt_tokens_details": {}}
PLAIN_MISS = {"prompt_tokens": 15111, "completion_tokens": 16, "total_tokens": 15127}
HIT = {"prompt_tokens": 12167, "completion_tokens": 16, "total_tokens": 12183,
       "cached_tokens": 12032, "prompt_tokens_details": {"cached_tokens": 12032}}


def _session(call, **schema_extra):
    session = init_session({"model": "m", "endpoint": "run:///bin/true",
                            "tool_specs": [], "tool_dispatch": {}, **schema_extra})
    session["llm_call_count"] = call
    events: list[str] = []
    session["on_event"] = lambda name, data: events.append(name)
    return session, events


def _check(session, usage):
    _enforce_cache_proof(session, _parse_response({"choices": [], "usage": usage}).usage)


@pytest.mark.parametrize("miss", [STREAMED_MISS, PLAIN_MISS])
def test_first_call_miss_passes_when_declared(miss):
    session, events = _session(1, reports_cache_on_hit_only=True)
    _check(session, miss)
    assert events == []


@pytest.mark.parametrize("miss", [STREAMED_MISS, PLAIN_MISS])
def test_first_call_miss_still_aborts_when_not_declared(miss):
    session, _ = _session(1)
    with pytest.raises(CacheProofError):
        _check(session, miss)


def test_response_without_usage_still_aborts():
    session, _ = _session(1, reports_cache_on_hit_only=True)
    with pytest.raises(CacheProofError):
        _check(session, {})


def test_later_miss_warns_and_a_hit_clears_it():
    session, events = _session(2, reports_cache_on_hit_only=True)
    _check(session, STREAMED_MISS)
    assert events == ["cache_proof_missing"]
    assert session["_cache_status"] == "missing"
    _check(session, HIT)
    assert session["_cache_status"] == "ok"


def test_resume_by_the_generic_cli_keeps_the_declaration(monkeypatch):
    """The snapshot records the field, and an undeclared schema inherits it."""
    monkeypatch.setattr(core, "_load_snapshot_metadata",
                        lambda model, sid: {"cache": {"reports_cache_on_hit_only": True}})
    schema = core._bind_schema_to_resumed_session({"model": "m"}, "s1")
    assert schema["reports_cache_on_hit_only"] is True
