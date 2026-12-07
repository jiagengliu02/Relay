"""A stand-in for ``anthropic.Anthropic()`` that answers ``messages.create`` through the local ``claude`` CLI.

The proposer M (:mod:`relay.structure.claude`) runs a tool-use conversation whose tools live in this process (the
diagnostic tools Q act on simulator state held here, ``propose`` checks candidates against the library).  The CLI
cannot call those functions, so each ``messages.create`` is one ``claude -p`` call without tools: the system prompt
carries the tool definitions and a protocol, the conversation so far is rendered as text, and the model calls tools
by writing fenced ``tool_call`` blocks, which are parsed back into ``tool_use`` content blocks.  The response has the
shape of the Messages API (``content``, ``stop_reason``, ``usage``, ``model``), so the proposer's loop, its candidate
checks and its request cache work unchanged.

The call is isolated like every other Relay use of the CLI (relay.diagnose.agent): signed-in account, no API key, no
settings files, CLAUDE.md, auto-memory, hooks, MCP servers, slash commands or built-in tools.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence

from relay.diagnose.agent import ISOLATION, claude_bin

FENCE = "```tool_call"
PROTOCOL = """# Calling tools
You cannot call tools natively in this session. To call a tool, end your message with one or more blocks of exactly
this form (one JSON object per block, nothing after the last block):

```tool_call
{"name": "<tool name>", "input": {<arguments as JSON>}}
```

The results come back in the next message as <tool_result> elements. Several calls in one message are answered
together. A message without a tool_call block ends your turn. Write valid JSON (escape newlines and quotes inside
strings, e.g. in source code)."""


class CliError(RuntimeError):
    pass


def render_tools(tools: Sequence[Mapping[str, Any]]) -> str:
    out = ["# Tools"]
    for t in tools:
        out.append(f"## {t['name']}\n{t.get('description', '')}\ninput schema:\n"
                   + json.dumps(t.get("input_schema", {}), indent=1))
    return "\n\n".join(out)


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    parts = []
    for b in content or []:
        if isinstance(b, str):
            parts.append(b)
        elif b.get("type") == "text":
            parts.append(b.get("text", ""))
    return "\n".join(parts)


def render_messages(messages: Sequence[Mapping[str, Any]]) -> str:
    """The conversation as text the model continues (assistant tool calls re-rendered as tool_call blocks)."""
    out: List[str] = []
    for m in messages:
        content = m.get("content")
        if m["role"] == "assistant":
            body = []
            for b in content if isinstance(content, list) else [{"type": "text", "text": content}]:
                if b.get("type") == "text" and b.get("text"):
                    body.append(b["text"])
                elif b.get("type") == "tool_use":
                    body.append(f"{FENCE}\n" + json.dumps({"name": b["name"], "input": b.get("input") or {}}) + "\n```")
            out.append("<assistant>\n" + "\n".join(body) + "\n</assistant>")
            continue
        if isinstance(content, list) and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
            for b in content:
                if b.get("type") != "tool_result":
                    continue
                err = ' error="true"' if b.get("is_error") else ""
                out.append(f"<tool_result id=\"{b.get('tool_use_id')}\"{err}>\n{_text_of(b.get('content'))}\n</tool_result>")
            continue
        out.append("<user>\n" + _text_of(content) + "\n</user>")
    out.append("Continue as the assistant: write your next message.")
    return "\n\n".join(out)


def parse_tool_calls(text: str, turn: int) -> List[Dict[str, Any]]:
    """Content blocks from the model's text: the prose, then one ``tool_use`` per well-formed tool_call block."""
    blocks: List[Dict[str, Any]] = []
    decoder = json.JSONDecoder()
    first = text.find(FENCE)
    prose = (text if first < 0 else text[:first]).strip()
    if prose:
        blocks.append({"type": "text", "text": prose})
    pos, k = first, 0
    while pos >= 0:
        start = text.find("{", pos + len(FENCE))
        if start < 0:
            break
        try:
            call, end = decoder.raw_decode(text, start)
        except ValueError as exc:
            blocks.append({"type": "text", "text": f"[unparsable tool_call block: {exc}]"})
            break
        if isinstance(call, dict) and "name" in call:
            blocks.append({"type": "tool_use", "id": f"toolu_cli_{turn:02d}_{k:02d}", "name": str(call["name"]),
                           "input": dict(call.get("input") or {})})
            k += 1
        pos = text.find(FENCE, end)
    return blocks


class _Response:
    def __init__(self, data: Dict[str, Any]) -> None:
        self._data = data

    def to_dict(self) -> Dict[str, Any]:
        return self._data


class _Messages:
    def __init__(self, client: "CliClient") -> None:
        self._client = client

    def create(self, *, model: str, system: Any, tools: Sequence[Mapping[str, Any]],
               messages: Sequence[Mapping[str, Any]], output_config: Optional[Mapping[str, Any]] = None,
               **_ignored: Any) -> _Response:
        return _Response(self._client.create(model, system, tools, messages, (output_config or {}).get("effort")))


class CliClient:
    """``client.messages.create(...)`` -> Messages-API-shaped response, served by ``claude -p``."""

    def __init__(self, effort: str = "medium", timeout_s: float = 900.0, log_dir: Optional[str] = None) -> None:
        self.effort = effort
        self.timeout_s = timeout_s
        self.log_dir = log_dir
        self.messages = _Messages(self)
        self.beta = self                       # proposer's fallback path calls client.beta.messages.create
        self._turn = 0
        self._cwd = tempfile.mkdtemp(prefix="relay_proposer_cli_")

    def create(self, model: str, system: Any, tools: Sequence[Mapping[str, Any]],
               messages: Sequence[Mapping[str, Any]], effort: Optional[str]) -> Dict[str, Any]:
        sys_text = _text_of(system) if not isinstance(system, str) else system
        system_prompt = "\n\n".join([sys_text, render_tools(tools), PROTOCOL]) if tools else sys_text
        prompt = render_messages(messages)
        cmd = [claude_bin(), "-p", "--model", model, "--effort", effort or self.effort, "--output-format", "json",
               "--setting-sources", "", "--settings", json.dumps(ISOLATION), "--strict-mcp-config",
               "--disable-slash-commands", "--no-session-persistence", "--tools", "",
               "--system-prompt", system_prompt]
        env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "CLAUDECODE")}
        env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
        started = time.monotonic()
        try:
            proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, cwd=self._cwd, env=env,
                                  timeout=self.timeout_s)
        except subprocess.TimeoutExpired:
            raise CliError(f"claude CLI timed out after {self.timeout_s:.0f} s") from None
        try:
            result = json.loads(proc.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            raise CliError(f"claude CLI gave no JSON result (rc={proc.returncode}): {proc.stderr[-300:]}") from None
        if result.get("is_error"):
            raise CliError(f"claude CLI error: {str(result.get('result'))[:300]}")
        self._turn += 1
        text = str(result.get("result") or "")
        content = parse_tool_calls(text, self._turn)
        usage = result.get("usage") or {}
        data = {"content": content,
                "stop_reason": "tool_use" if any(b["type"] == "tool_use" for b in content) else "end_turn",
                "model": ",".join((result.get("modelUsage") or {}).keys()) or model,
                "usage": {k: int(usage.get(k) or 0) for k in ("input_tokens", "output_tokens",
                                                               "cache_read_input_tokens",
                                                               "cache_creation_input_tokens")},
                "backend": "claude_cli", "elapsed_s": round(time.monotonic() - started, 1),
                "cost_usd": result.get("total_cost_usd")}
        if self.log_dir:
            os.makedirs(self.log_dir, exist_ok=True)
            with open(os.path.join(self.log_dir, "proposer_calls.jsonl"), "a") as fh:
                fh.write(json.dumps({"turn": self._turn, "model": data["model"], "elapsed_s": data["elapsed_s"],
                                     "cost_usd": data["cost_usd"], "usage": data["usage"], "raw": text}) + "\n")
        return data
