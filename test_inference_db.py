"""Tests for reading endpoint, key and quirks from an inference-db entry."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import agentknit._core as _core
from agentknit import inference_db, load_specification, run_task
from agentknit.exceptions import AgentSpecInvalidError, AuthenticationError
from test_injected_client import RecordingOpenAI, _stub_completions

DB = """
[endpoints.az]
name = "Azure"
url = "https://az.example/openai/deployments/{model}"
type = "chat-completions"
auth = "api-key"
[[endpoints.az.key]]
source = "env"
var = "AGENTKNIT_TEST_AZ_KEY"
[[endpoints.az.key]]
source = "file"
path = "{creds}"
field = "*.token"
[endpoints.az.headers]
x-extra = "1"
[endpoints.az.query]
api-version = "2024-12-01-preview"
[endpoints.az.params]
seed = 7
[endpoints.az.model_params.k3]
temperature = 1

[endpoints.free]
name = "Free"
url = "https://free.example/v1"
type = "chat-completions"
auth = "none"
[[endpoints.free.key]]
source = "none"

[endpoints.goog]
name = "Google (rejects unknown body fields)"
url = "https://goog.example/v1beta/openai"
type = "chat-completions"
options = ["exclude-prompt_cache_key"]
[[endpoints.goog.key]]
source = "none"
"""


@pytest.fixture
def db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    creds = tmp_path / "creds.json"
    creds.write_text(json.dumps({"app": {"token": "from-file"}}))
    path = tmp_path / "endpoints.toml"
    path.write_text(DB.replace("{creds}", str(creds)))
    monkeypatch.setenv("INFERENCE_DB", str(path))
    monkeypatch.delenv("AGENTKNIT_TEST_AZ_KEY", raising=False)
    return path


def test_load_specification_applies_entry(db: Path) -> None:
    schema = load_specification("k3", "https://ignored.example/v1", inference_db="az")
    assert schema["inference_db"] == "az"
    assert schema["endpoint"] == "https://az.example/openai/deployments/k3?api-version=2024-12-01-preview"
    assert schema["auth_header"] == "api-key"
    assert schema["extra_headers"] == {"x-extra": "1"}
    assert schema["request_params"] == {"seed": 7, "temperature": 1}


def test_tool_loading_from_entry() -> None:
    entry = {"id": "x", "url": "https://x.example/v1", "tool_loading": "defer-loading-tool-reference",
             "model_tool_loading": {"k3": "system-message-tools"}}
    assert inference_db.tool_loading(entry, "k3") == "system-message-tools"
    assert inference_db.tool_loading(entry, "other") == "defer-loading-tool-reference"
    assert inference_db.tool_loading({"id": "y"}, "k3") == "none"
    schema = inference_db.apply_entry({"model": "k3"}, entry)
    assert schema["tool_loading"] == "system-message-tools"
    # An explicit spec choice wins over the entry.
    assert inference_db.apply_entry({"model": "k3", "tool_loading": "eager"}, entry)["tool_loading"] == "eager"
    # Endpoints without native support leave the spec untouched.
    assert "tool_loading" not in inference_db.apply_entry({"model": "k3"}, {"id": "y", "url": "u"})


def test_unknown_entry_is_a_spec_error(db: Path) -> None:
    with pytest.raises(AgentSpecInvalidError, match="no entry 'nope'"):
        load_specification("m", inference_db="nope")


def test_entry_options_are_merged(db: Path) -> None:
    schema = load_specification("k3", inference_db="goog")
    assert schema["options"] == ["exclude-prompt_cache_key"]
    # The spec's own flags are kept; the entry's are appended, once.
    merged = inference_db.apply_entry(
        {"model": "k3", "options": ["own-flag"]}, inference_db.load_entry("goog"))
    assert merged["options"] == ["own-flag", "exclude-prompt_cache_key"]
    # Entries without options leave the spec untouched.
    assert "options" not in inference_db.apply_entry({"model": "k3"}, {"id": "y", "url": "u"})


def test_entry_option_reaches_the_request(db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_completions(monkeypatch)
    client = RecordingOpenAI()
    run_task(load_specification("k3", inference_db="goog"), "hi", client=client, durable=False)
    assert "prompt_cache_key" not in client.requests[0]["extra_body"]


def test_key_sources_in_order(db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    schema = load_specification("k3", inference_db="az")
    assert _core._get_key_for_schema(schema) == "from-file"
    monkeypatch.setenv("AGENTKNIT_TEST_AZ_KEY", "from-env")
    assert _core._get_key_for_schema(schema) == "from-env"


def test_explicit_key_env_beats_entry(db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    schema = load_specification("k3", inference_db="az")
    schema["key_env"] = "AGENTKNIT_TEST_PROXY"
    monkeypatch.setenv("AGENTKNIT_TEST_PROXY", "proxy-token")
    assert _core._get_key_for_schema(schema) == "proxy-token"


def test_no_key_found(tmp_path: Path, db: Path) -> None:
    (tmp_path / "creds.json").unlink()
    with pytest.raises(AuthenticationError, match="no key found"):
        _core._get_key_for_schema(load_specification("k3", inference_db="az"))


def test_create_client_uses_entry(db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTKNIT_TEST_AZ_KEY", "k")
    # A schema that names the entry after loading (wrapper style) is applied too.
    schema = load_specification("k3", "https://stale.example/v1")
    schema["inference_db"] = "az"
    client = _core.create_client(schema)
    assert client._base_url == "https://az.example/openai/deployments/k3?api-version=2024-12-01-preview"
    assert client._auth_header == "api-key"
    assert client._api_key == "k"
    assert client._extra_headers == {"x-extra": "1"}


def test_endpoint_override_after_load_is_kept(db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTKNIT_TEST_AZ_KEY", "k")
    schema = load_specification("k3", inference_db="az")
    schema["endpoint"] = "https://gateway.example/v1"
    client = _core.create_client(schema)
    assert client._base_url == "https://gateway.example/v1"
    assert client._auth_header == "api-key"


def test_auth_none(db: Path) -> None:
    schema = load_specification("m", inference_db="free")
    assert _core._get_key_for_schema(schema) == ""


def test_request_params_reach_the_request(db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_completions(monkeypatch)
    schema = load_specification("k3", inference_db="az")
    schema["request_params"]["reasoning_effort"] = "high"
    client = RecordingOpenAI()
    run_task(schema, "hi", client=client, durable=False)
    assert client.requests[0]["temperature"] == 1
    assert client.requests[0]["extra_body"]["seed"] == 7
    assert client.requests[0]["extra_body"]["reasoning_effort"] == "high"


def test_request_params_reach_http_payload(db: Path) -> None:
    """Custom endpoint fields use extra_body, not unsupported Python kwargs."""
    from agentknit.openai_compat import OpenAI

    schema = load_specification("k3", inference_db="az")
    schema["request_params"]["reasoning_effort"] = "high"
    session = _core.init_session(schema, durable=False, bare=True)
    client = OpenAI(api_key="test", base_url="https://az.example/v1")
    requests: list[dict] = []

    class Response:
        status_code = 200

        def json(self) -> dict:
            return {"choices": [{"message": {"role": "assistant", "content": "ok"}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2,
                              "prompt_tokens_details": {"cached_tokens": 1}}}

    def send(request, *, stream=False):
        requests.append(json.loads(request.content))
        return Response()

    client._http.send = send
    response = _core._complete(client, session, model="k3",
                               messages=[{"role": "user", "content": "hi"}])
    assert response.choices[0].message.content == "ok"
    assert requests[0]["temperature"] == 1
    assert requests[0]["seed"] == 7
    assert requests[0]["reasoning_effort"] == "high"


def test_session_records_entry_for_resume(db: Path) -> None:
    session = _core.init_session(load_specification("k3", inference_db="az"), durable=False)
    assert session["auth"]["inference_db"] == "az"


def test_openrouter_entry_keeps_rotation(db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_core, "get_api_key", lambda: "rotated")
    schema = {"model": "m", "endpoint": "https://openrouter.ai/api/v1", "inference_db": "free"}
    assert _core._get_key_for_schema(schema) == "rotated"


def test_entry_url_without_query() -> None:
    assert inference_db.entry_url({"url": "https://x.example/v1/"}) == "https://x.example/v1"


# Key source semantics shared with inference-db: a `command` is always run, a
# `described` source is words only, and a broken source fails loudly.

def test_command_with_command_substitution_runs(tmp_path: Path) -> None:
    marker = tmp_path / "ran"
    entry = {"id": "cs", "key": [{"source": "command",
                                  "command": f"touch {marker}; echo $(printf 'from-%s' cmd)"}]}
    assert inference_db.resolve_key(entry) == "from-cmd"
    assert marker.exists()


def test_described_is_no_key_and_never_run(tmp_path: Path) -> None:
    marker = tmp_path / "ran"
    entry = {"id": "wrapped", "key": [{"source": "described",
                                       "description": f"minted by `touch {marker}` in a wrapper"}]}
    with pytest.raises(AuthenticationError, match="no key found") as e:
        inference_db.resolve_key(entry)
    assert "minted by" in str(e.value)
    assert not marker.exists()


def test_described_falls_through_to_later_source(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTKNIT_TEST_LATER", "later")
    entry = {"id": "w", "key": [{"source": "described", "description": "words"},
                                {"source": "env", "var": "AGENTKNIT_TEST_LATER"}]}
    assert inference_db.resolve_key(entry) == "later"


def test_unparsable_command_raises_naming_endpoint(tmp_path: Path) -> None:
    marker = tmp_path / "ran"
    entry = {"id": "broken-ep", "key": [{"source": "env", "var": "AGENTKNIT_TEST_UNSET"},
                                        {"source": "command",
                                         "command": f"touch {marker} (JWT minting section"}]}
    with pytest.raises(AgentSpecInvalidError, match="broken-ep") as e:
        inference_db.resolve_key(entry)
    assert "/bin/sh" in str(e.value)
    assert not marker.exists()


def test_unparsable_command_fails_at_load(db: Path) -> None:
    db.write_text(db.read_text() + '\n[[endpoints.free.key]]\nsource = "command"\ncommand = "x ("\n')
    with pytest.raises(AgentSpecInvalidError, match="'free'"):
        load_specification("m", inference_db="free")


def test_unknown_source_kind_raises_naming_endpoint() -> None:
    entry = {"id": "odd-ep", "key": [{"source": "carrier-pigeon"}]}
    with pytest.raises(AgentSpecInvalidError, match="odd-ep.*carrier-pigeon"):
        inference_db.resolve_key(entry)


def test_failing_command_reports_reason() -> None:
    entry = {"id": "f", "key": [{"source": "command", "command": "echo nope >&2; exit 3"}]}
    with pytest.raises(AuthenticationError, match="exit 3: nope"):
        inference_db.resolve_key(entry)


def test_unreadable_key_file_falls_through_to_the_next_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sandbox shows the file but refuses to open it: the next source still counts."""
    creds = tmp_path / "creds.json"
    creds.write_text("{}")
    real = Path.read_text

    def refuse(self: Path, *args: object, **kwargs: object) -> str:
        if self == creds:
            raise PermissionError(13, "Permission denied")
        return real(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "read_text", refuse)
    file_source = {"source": "file", "path": str(creds), "field": "token"}
    monkeypatch.setenv("AGENTKNIT_TEST_NEXT_KEY", "from-env")
    entry = {"id": "x", "key": [file_source, {"source": "env", "var": "AGENTKNIT_TEST_NEXT_KEY"}]}
    assert inference_db.resolve_key(entry) == "from-env"
    with pytest.raises(AuthenticationError, match="Permission denied"):
        inference_db.resolve_key({"id": "x", "key": [file_source]})
