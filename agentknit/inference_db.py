"""Read endpoint, key and request quirks from an inference-db entry.

inference-db (https://github.com/monperrus/inference-db) keeps one TOML table
per inference endpoint in ``~/.config/inference-db/endpoints.toml`` (or
``$INFERENCE_DB``): base URL, API type, where the key lives, and declarative
quirks (auth header style, extra headers, query parameters, forced body
params, per-model params).  This module reads it with the standard library
only, so agentknit gains no dependency.

A schema opts in with ``"inference_db": "<entry id>"`` (or ``--inference-db``
on the CLI); :func:`apply_entry` then fills ``endpoint``, ``auth_header``,
``extra_headers`` and ``request_params``, merges the entry's ``options``,
and :func:`resolve_key` walks the entry's key sources.  Key sources follow
inference-db's semantics: a ``command`` is always run (one ``/bin/sh -n``
cannot parse is rejected when the entry is loaded), a ``described`` source is
words only and never run, and an unknown source kind is an error naming the
entry.
"""

from __future__ import annotations

import json
import os
import subprocess
import tomllib
import urllib.parse
from pathlib import Path
from typing import Any

from .exceptions import AuthenticationError, AgentSpecInvalidError

# inference-db `auth` value -> header name for the OpenAI-compatible client.
AUTH_HEADERS = {"bearer": "Authorization", "x-api-key": "x-api-key", "api-key": "api-key", "none": "Authorization"}


def db_path() -> Path:
    env = os.environ.get("INFERENCE_DB")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".config" / "inference-db" / "endpoints.toml"


def load_entry(entry_id: str, path: Path | None = None) -> dict[str, Any]:
    """Return the raw ``[endpoints.<entry_id>]`` table."""
    path = path or db_path()
    try:
        with open(path, "rb") as f:
            endpoints = tomllib.load(f).get("endpoints", {})
    except FileNotFoundError:
        raise AgentSpecInvalidError(f"inference-db not found at {path}") from None
    if entry_id not in endpoints:
        raise AgentSpecInvalidError(f"inference-db {path} has no entry {entry_id!r}")
    entry = dict(endpoints[entry_id])
    entry["id"] = entry_id
    check_key_sources(entry)
    return entry


def entry_url(entry: dict[str, Any], model: str = "") -> str:
    """Base URL with ``{model}`` filled and the entry's query quirks appended."""
    url = str(entry["url"]).replace("{model}", model).rstrip("/")
    query = entry.get("query") or {}
    if query:
        url += ("&" if "?" in url else "?") + urllib.parse.urlencode(query)
    return url


def request_params(entry: dict[str, Any], model: str = "") -> dict[str, Any]:
    """Body fields the entry forces: ``params`` then ``model_params[model]``."""
    return {**(entry.get("params") or {}), **((entry.get("model_params") or {}).get(model) or {})}


def tool_loading(entry: dict[str, Any], model: str = "") -> str:
    """Deferred tool loading mechanism: ``model_tool_loading[model]``, else ``tool_loading``, else ``none``."""
    return str((entry.get("model_tool_loading") or {}).get(model) or entry.get("tool_loading") or "none")


def apply_entry(schema: dict[str, Any], entry: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a copy of *schema* with the entry's endpoint and quirks applied.

    The entry always decides the endpoint; explicit key settings already in
    the schema (``keyring_*``/``key_env``) are left alone and keep precedence
    over the entry's key sources (see ``_get_key_for_schema``).
    """
    entry = entry or load_entry(str(schema["inference_db"]))
    model = str(schema.get("model") or "")
    out = dict(schema)
    out["inference_db"] = entry["id"]
    # Marks the entry as applied, so create_client does not re-apply it over
    # a caller's later, deliberate override (e.g. an ad-hoc gateway endpoint).
    out["_inference_db_applied"] = entry["id"]
    out["endpoint"] = entry_url(entry, model)
    out["auth_header"] = AUTH_HEADERS.get(str(entry.get("auth", "bearer")), "Authorization")
    if entry.get("headers"):
        out["extra_headers"] = {**(schema.get("extra_headers") or {}), **entry["headers"]}
    params = request_params(entry, model)
    if params:
        out["request_params"] = {**(schema.get("request_params") or {}), **params}
    # The endpoint's native deferred tool loading; an explicit spec value wins.
    mode = tool_loading(entry, model)
    if mode != "none":
        out.setdefault("tool_loading", mode)
    # Behaviour flags the endpoint requires (e.g. "exclude-prompt_cache_key"
    # for a provider that rejects unknown body fields).  Request quirks belong
    # with the endpoint, so they are declared there; the spec's own flags are
    # kept, the entry's are appended.
    entry_options = entry.get("options") or []
    if entry_options:
        merged = list(schema.get("options") or [])
        out["options"] = merged + [o for o in entry_options if o not in merged]
    return out


def _json_field(data: Any, dotted: str) -> Any:
    for part in dotted.split("."):
        if part == "*":
            data = next(iter(data.values()), None) if isinstance(data, dict) else None
        else:
            data = data.get(part) if isinstance(data, dict) else None
    return data


# Key source kinds as inference-db defines them.  ``oauth`` (a refreshable
# token file) is one agentknit does not fetch itself: like ``described``,
# ``unknown`` and ``none`` it yields no key here.  Any other kind, including
# inference-db's rejected plaintext kinds, is a broken entry.
KEY_SOURCES = {"keyring", "env", "file", "oauth", "command", "described", "none", "unknown"}
COMMAND_TIMEOUT = 60.0


def _shell_syntax_error(cmd: str) -> str | None:
    """Why ``/bin/sh -n`` cannot parse *cmd*, or None when it can (nothing is run)."""
    r = subprocess.run(["/bin/sh", "-n", "-c", cmd], capture_output=True, text=True,
                       check=False, timeout=10)
    if r.returncode == 0:
        return None
    return _last_line(r.stderr) or f"exit {r.returncode}"


def _last_line(text: str | bytes | None) -> str:
    if isinstance(text, bytes):
        text = text.decode(errors="replace")
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def check_key_sources(entry: dict[str, Any]) -> None:
    """Raise :class:`AgentSpecInvalidError` naming the entry if a key source is broken.

    Broken means an unknown source kind, or a ``command`` that ``/bin/sh -n``
    cannot parse (e.g. prose such as ``~/bin/x (JWT minting section)``, which
    belongs in a ``described`` source).  Same rule as inference-db's validate.
    """
    for i, source in enumerate(entry.get("key") or []):
        kind = source.get("source")
        if kind not in KEY_SOURCES:
            raise AgentSpecInvalidError(
                f"inference-db entry {entry['id']!r}: key[{i}] has unknown source {kind!r}")
        if kind == "command":
            cmd = source.get("command")
            if not (isinstance(cmd, str) and cmd.strip()):
                raise AgentSpecInvalidError(
                    f"inference-db entry {entry['id']!r}: key[{i}] (command) needs a non-empty command")
            why = _shell_syntax_error(cmd)
            if why:
                raise AgentSpecInvalidError(
                    f"inference-db entry {entry['id']!r}: key[{i}] (command) is not valid /bin/sh, "
                    f"so it can never run ({why}); a key described in words is "
                    'source = "described" with description = "..."')


def _run_key_command(cmd: str) -> str:
    """Run *cmd* for the key on stdout; raise RuntimeError with the failure reason.

    The reason holds the exit code (or the timeout) and the last stderr line,
    never stdout, which may hold a key.
    """
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, check=False,
                           timeout=COMMAND_TIMEOUT)
    except subprocess.TimeoutExpired as e:
        reason, err = f"timeout after {COMMAND_TIMEOUT:g} s", _last_line(e.stderr)
    else:
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
        reason = f"exit {r.returncode}" if r.returncode else "empty stdout"
        err = _last_line(r.stderr)
    raise RuntimeError(f"{reason}: {err}" if err else reason)


def _resolve_source(source: dict[str, Any]) -> str | None:
    """Return the key from one (already checked) source, None when it has none.

    A source that fails for a reason worth reporting raises RuntimeError.
    """
    kind = source.get("source")
    if kind == "env":
        return os.environ.get(str(source["var"])) or None
    if kind == "keyring":
        try:
            import keyring as kr
        except Exception:  # noqa: BLE001 - optional dependency
            return None
        from ._core import _keyring_get_password_with_timeout
        return _keyring_get_password_with_timeout(kr, str(source["service"]), str(source["username"]))
    if kind == "file":
        p = Path(str(source["path"])).expanduser()
        if not p.exists():
            return None
        try:
            text = p.read_text()
        except OSError as e:  # a sandbox can show a file and refuse to open it
            raise RuntimeError(f"{p}: {e.strerror or e}") from e
        val = _json_field(json.loads(text), str(source["field"]))
        return val if isinstance(val, str) and val else None
    if kind == "command":
        return _run_key_command(str(source["command"]))
    if kind == "described":
        raise RuntimeError(f"not fetchable by agentknit: {source.get('description', '')}")
    if kind == "oauth":
        raise RuntimeError("not fetchable by agentknit (use inference-db)")
    return None  # unknown


def resolve_key(entry: dict[str, Any]) -> str:
    """Return the first key found among the entry's sources, in order.

    A ``command`` is always run.  ``described`` (words, never executed) and
    ``oauth`` give no key; their description or reason, like a failing
    command's exit code and last stderr line, appears in the "no key found"
    message.  A broken source raises :class:`AgentSpecInvalidError` first (see
    :func:`check_key_sources`).
    """
    check_key_sources(entry)
    sources = entry.get("key") or []
    errors: list[str] = []
    for source in sources:
        if source.get("source") == "none":
            return ""
        try:
            val = _resolve_source(source)
        except RuntimeError as e:
            val = None
            errors.append(f"{source.get('source')}: {e}")
        if val:
            return val
    tried = ", ".join(str(s.get("source")) for s in sources) or "none declared"
    detail = f"; {'; '.join(errors)}" if errors else ""
    raise AuthenticationError(f"inference-db entry {entry['id']!r}: no key found ({tried}){detail}")
