"""The proposer M through the local Claude Code CLI (``claude -p``): no API key, the user's own login.

:class:`ClaudeCLIProposer` is :class:`relay.structure.claude.ClaudeProposer`
with one part replaced: the tool-use conversation.  Prompts, tools, the
handling of every tool call (candidate checks, plays, ranges) and the
fixed-model rule are the same; only the transport differs.  The CLI runs
headless with all built-in tools disabled; the tools of one investigation step
are served to it by :mod:`relay.structure.cli_mcp`, which forwards each call
back to this process, where the same ``handle`` answers it.

Caching: the CLI does not expose single model turns, so a conversation is
cached as a whole: the sequence of tool calls the model made, keyed by the
model, effort, system prompt, tools and first message.  A cached conversation
is replayed through ``handle`` call by call; if the replay does not end with
the final tool accepted (``handle`` answered differently this time), the
conversation is run live again.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from relay.ledger.record import digest
from relay.paths import RELAY_ROOT
from relay.structure.claude import ClaudeConfig, ClaudeProposer
from relay.structure.proposer import ProposerError

_SESSION_ENV_PREFIXES = ("CLAUDECODE", "CLAUDE_CODE_", "CLAUDE_PID", "CLAUDE_EFFORT", "CLAUDE_AGENT_SDK_")
Handle = Callable[[str, Mapping[str, Any]], Tuple[str, bool, bool]]


def _child_env() -> Dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(_SESSION_ENV_PREFIXES)}
    env.pop("ANTHROPIC_API_KEY", None)           # the account login, never a stray key
    return env


@dataclass(frozen=True)
class CLIConfig:
    cli: str = ""                                # default: `claude` on PATH
    timeout_s: float = 1800.0                    # one conversation
    grace_s: float = 90.0                        # after the final tool is accepted, before the CLI is stopped


class ClaudeCLIProposer(ClaudeProposer):
    def __init__(self, config: ClaudeConfig = ClaudeConfig(), cli: CLIConfig = CLIConfig()) -> None:
        super().__init__(replace(config, fallbacks=None))
        self.cli_cfg = cli
        self.cli = cli.cli or os.environ.get("CLAUDE_CLI_PATH") or shutil.which("claude") or str(
            Path.home() / ".local/bin/claude")
        if not Path(self.cli).exists():
            raise ProposerError(f"Claude Code CLI not found: {self.cli}")
        self.name = f"claude-cli:{config.model}"
        self.usage.update({"conversations": 0, "tool_calls": 0, "cost_usd_reported": 0.0})

    # -- the conversation ----------------------------------------------------------------
    def _loop(self, system: str, tools: List[Dict[str, Any]], first: str, handle: Handle, final_tool: str) -> None:
        cfg = self.cfg
        key = digest({"transport": "claude-cli", "model": cfg.model, "effort": cfg.effort, "system": system,
                      "tools": tools, "first": first})
        file = self.cache / f"cli-{key}.json"
        if file.exists():
            if self._replay(json.loads(file.read_text()), handle):
                self.usage["cached"] += 1
                return
        calls, done = self._live(system, tools, first, handle, final_tool)
        self.cache.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps({"model": cfg.model, "effort": cfg.effort, "final_tool": final_tool,
                                    "calls": calls, "done": done}))
        if not done:
            raise ProposerError(f"the model ended without an accepted {final_tool}")

    @staticmethod
    def _replay(cached: Mapping[str, Any], handle: Handle) -> bool:
        if not cached.get("done"):
            return False
        for call in cached.get("calls") or []:
            try:
                _, _, finished = handle(call["name"], call.get("args") or {})
            except Exception:
                return False
            if finished:
                return True
        return False

    def _live(self, system: str, tools: List[Dict[str, Any]], first: str, handle: Handle,
              final_tool: str) -> Tuple[List[Dict[str, Any]], bool]:
        cfg = self.cfg
        work = Path(tempfile.mkdtemp(prefix="relay-cli-"))
        calls: List[Dict[str, Any]] = []
        state = {"done": False}
        lock = threading.Lock()
        sock_path = str(work / "relay.sock")
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(sock_path)
        server.listen(8)
        server.settimeout(0.5)
        stop = threading.Event()

        def serve_one(conn: socket.socket) -> None:
            with conn:
                buf = b""
                while not buf.endswith(b"\n"):
                    chunk = conn.recv(65536)
                    if not chunk:
                        return
                    buf += chunk
                req = json.loads(buf.decode())
                name, args = str(req.get("name")), dict(req.get("args") or {})
                with lock:
                    if state["done"]:
                        text, is_error, finished = f"{final_tool} was already accepted; stop now.", False, False
                    else:
                        try:
                            text, is_error, finished = handle(name, args)
                        except Exception as exc:
                            text, is_error, finished = f"{type(exc).__name__}: {exc}", True, False
                        calls.append({"name": name, "args": args})
                        self.usage["tool_calls"] += 1
                        if finished:
                            state["done"] = True
                            text = text + f"\n{final_tool} accepted. You are done; end your turn now."
                conn.sendall((json.dumps({"text": text, "is_error": is_error}) + "\n").encode())

        def accept_loop() -> None:
            while not stop.is_set():
                try:
                    conn, _ = server.accept()
                except socket.timeout:
                    continue
                except OSError:
                    return
                threading.Thread(target=serve_one, args=(conn,), daemon=True).start()

        threading.Thread(target=accept_loop, daemon=True).start()
        (work / "tools.json").write_text(json.dumps(tools))
        (work / "mcp.json").write_text(json.dumps({"mcpServers": {"relay": {
            "command": sys.executable, "args": ["-m", "relay.structure.cli_mcp"],
            "env": {"RELAY_MCP_TOOLS": str(work / "tools.json"), "RELAY_MCP_SOCKET": sock_path,
                    "PYTHONPATH": str(RELAY_ROOT)}}}}))
        prompt_system = (system + "\n\n# How to work here\nYour tools are those of the `relay` MCP server (named "
                         "mcp__relay__<tool>). Call them as needed, then finish by calling "
                         f"mcp__relay__{final_tool}. If it answers with errors, correct them and call it again.")
        cmd = [self.cli, "-p", "--model", cfg.model, "--effort", cfg.effort, "--output-format", "json",
               "--system-prompt", prompt_system, "--tools", "", "--mcp-config", str(work / "mcp.json"),
               "--strict-mcp-config", "--allowedTools", "mcp__relay", "--no-session-persistence",
               "--disable-slash-commands"]
        out_path = work / "out.json"
        try:
            with open(out_path, "w") as out, open(work / "err.txt", "w") as err:
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=out, stderr=err, text=True,
                                        cwd=str(work), env=_child_env(), start_new_session=True)
                proc.stdin.write(first)
                proc.stdin.close()
                started, done_at = time.monotonic(), None
                while proc.poll() is None:
                    now = time.monotonic()
                    if state["done"] and done_at is None:
                        done_at = now
                    if now - started > self.cli_cfg.timeout_s or (done_at and now - done_at > self.cli_cfg.grace_s):
                        proc.terminate()
                        try:
                            proc.wait(10)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                        break
                    time.sleep(0.5)
            self.usage["conversations"] += 1
            self.usage["requests"] += 1
            try:
                result = json.loads(out_path.read_text() or "{}")
            except ValueError:
                result = {}
            for model, u in (result.get("modelUsage") or {}).items():
                self.usage["input_tokens"] += int(u.get("inputTokens", 0) or 0)
                self.usage["output_tokens"] += int(u.get("outputTokens", 0) or 0)
                self.usage["cache_read_input_tokens"] += int(u.get("cacheReadInputTokens", 0) or 0)
                self.usage["cache_creation_input_tokens"] += int(u.get("cacheCreationInputTokens", 0) or 0)
            self.usage["cost_usd_reported"] += float(result.get("total_cost_usd", 0.0) or 0.0)
            if not state["done"] and result.get("is_error"):
                raise ProposerError(f"Claude CLI error: {str(result.get('result'))[:300]}")
            if not state["done"] and not result:
                raise ProposerError("Claude CLI failed: " + (work / "err.txt").read_text()[-300:])
        finally:
            stop.set()
            server.close()
            shutil.rmtree(work, ignore_errors=True)
        return calls, state["done"]
