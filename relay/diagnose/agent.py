"""One investigation by the coding model through the local ``claude`` CLI (the signed-in account, no API key).

The call is isolated from the user's Claude Code setup (no settings files, CLAUDE.md, auto-memory, hooks, MCP servers or
slash commands) and limited to read-only tools plus explicitly allowed shell prefixes.  The full stream-json transcript
is written next to the output, so every diagnosis can be audited and replayed.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ISOLATION = {"claudeMdExcludes": ["**"], "autoMemoryEnabled": False, "disableAllHooks": True}
JSON_BLOCK = re.compile(r"```json\s*(.*?)```", re.S)


@dataclass
class AgentResult:
    text: str
    data: Optional[Dict[str, Any]]
    ok: bool
    error: str = ""
    usage: Dict[str, Any] = field(default_factory=dict)
    cost_usd: Optional[float] = None
    turns: Optional[int] = None
    elapsed_s: float = 0.0
    models: List[str] = field(default_factory=list)


def claude_bin() -> str:
    path = os.environ.get("RELAY_CLAUDE_BIN") or shutil.which("claude")
    if not path:
        raise RuntimeError("claude CLI not found (set RELAY_CLAUDE_BIN)")
    return path


def cli_version() -> str:
    try:
        return subprocess.run([claude_bin(), "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as exc:                                  # noqa: BLE001
        return f"unknown ({exc!r})"


def last_json_block(text: str, required: Sequence[str] = ()) -> Optional[Dict[str, Any]]:
    """The last ```json block that parses and has every ``required`` top-level key.

    Models sometimes append a small "correction" block after the real answer; requiring the answer's top-level keys
    keeps such fragments from replacing it.
    """
    blocks = JSON_BLOCK.findall(text or "")
    for raw in reversed(blocks):
        data = None
        for candidate in (raw, re.sub(r"//[^\n]*", "", raw)):     # tolerate // comments copied from the schema
            try:
                data = json.loads(candidate)
                break
            except ValueError:
                continue
        if isinstance(data, dict) and all(k in data for k in required):
            return data
    return None


def run(prompt: str, *, system: str, model: str, effort: str, cwd: Path, transcript: Path,
        tools: Sequence[str] = (), allowed: Sequence[str] = (), add_dirs: Sequence[Path] = (),
        timeout_s: float = 1800.0, required: Sequence[str] = ()) -> AgentResult:
    cmd = [claude_bin(), "-p", "--model", model, "--effort", effort, "--output-format", "stream-json", "--verbose",
           "--setting-sources", "", "--settings", json.dumps(ISOLATION), "--strict-mcp-config",
           "--disable-slash-commands", "--no-session-persistence", "--system-prompt", system,
           "--tools", ",".join(tools)]
    if allowed:
        cmd += ["--allowedTools", *allowed]
    for d in add_dirs:
        cmd += ["--add-dir", str(d)]
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "CLAUDECODE")}
    env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    transcript.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    result_event: Optional[Dict[str, Any]] = None
    with open(transcript, "w") as log:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, cwd=str(cwd), env=env)
        assert proc.stdin and proc.stdout
        proc.stdin.write(prompt)
        proc.stdin.close()
        deadline = started + timeout_s
        for line in proc.stdout:
            log.write(line)
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("type") == "result":
                result_event = event
            if time.monotonic() > deadline:
                proc.kill()
                break
        proc.wait(timeout=60)
    elapsed = time.monotonic() - started
    if result_event is None:
        return AgentResult("", None, False, f"no result event (rc={proc.returncode}); see {transcript}", elapsed_s=elapsed)
    text = str(result_event.get("result") or "")
    data = last_json_block(text, required)
    err = ""
    if result_event.get("is_error"):
        err = text[:300]
    elif data is None:
        err = "final message has no parsable ```json block"
    return AgentResult(text, data, not err, err, usage=result_event.get("usage") or {},
                       cost_usd=result_event.get("total_cost_usd"), turns=result_event.get("num_turns"),
                       elapsed_s=elapsed, models=list((result_event.get("modelUsage") or {}).keys()))
