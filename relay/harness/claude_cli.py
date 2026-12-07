"""System 2 through the local ``claude`` CLI (the signed-in Claude account) instead of an API key.

AgenticDriving's recovery VLM (``RecoveryReasonExplainer``) only knows the
``anthropic`` backend, which needs ``ANTHROPIC_API_KEY``.  This module adds a
``claude_cli`` backend with the same ``infer_prompt`` contract as
``agenticdriving.vlm.claude.ClaudeTrajectorySelector``:

* every call is one ``claude -p`` process, images and prompt sent as one
  stream-json user message, the harness's system prompt replacing Claude
  Code's own;
* the call is isolated from the user's Claude Code setup: no tools, skills,
  MCP servers, hooks, settings files, CLAUDE.md or auto-memory, run from an
  empty directory with no session saved;
* model and effort come from the harness config (``model_id``,
  ``claude_effort``); thinking follows the CLI's default for that effort.

:func:`install` patches ``RecoveryReasonExplainer._ensure_selector`` when
``agenticdriving.vlm.recovery_reason`` is imported; other backends are
untouched.  It is called by the overlay ``sitecustomize`` that
:func:`relay.library.bridge.write_overlay` writes.
"""
from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, Optional, Sequence

BACKEND = "claude_cli"
TARGET = "agenticdriving.vlm.recovery_reason"
_ISOLATION = {"claudeMdExcludes": ["**"], "autoMemoryEnabled": False, "disableAllHooks": True}
_MEDIA = {"JPEG": "image/jpeg", "PNG": "image/png", "GIF": "image/gif", "WEBP": "image/webp"}


def _media_type(path: Path) -> str:
    from PIL import Image

    with Image.open(path) as img:
        media = _MEDIA.get(str(img.format))
    if media is None:
        raise ValueError(f"unsupported image format for Claude: {path}")
    return media


def _parse_json(raw: str):
    try:
        from agenticdriving.vlm.parsing import try_parse_json
    except ImportError:                                    # outside the harness (tests)
        def try_parse_json(text):
            try:
                return json.loads(text)
            except ValueError:
                return None
    return try_parse_json(raw)


class ClaudeCliSelector:
    """One ``claude -p`` call per ``infer_prompt``; retries are owned by the caller."""

    def __init__(self, *, model_id: str, effort: str = "medium", max_new_tokens: int = 800,
                 claude_bin: Optional[str] = None) -> None:
        if effort not in {"low", "medium", "high", "xhigh", "max"}:
            raise ValueError(f"unsupported Claude effort: {effort}")
        self.model_id = model_id
        self.effort = effort
        self.max_new_tokens = max_new_tokens          # recorded only: the CLI has no output cap
        self.claude_bin = claude_bin or os.environ.get("RELAY_CLAUDE_BIN") or shutil.which("claude")
        if not self.claude_bin:
            raise RuntimeError("claude CLI not found (set RELAY_CLAUDE_BIN)")
        self.device = "claude_cli"
        self._cwd = tempfile.mkdtemp(prefix="relay_claude_cli_")

    def command(self, system_prompt: Optional[str]) -> list:
        cmd = [self.claude_bin, "-p", "--model", self.model_id, "--effort", self.effort,
               "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
               "--tools", "", "--disable-slash-commands", "--strict-mcp-config",
               "--setting-sources", "", "--settings", json.dumps(_ISOLATION),
               "--no-session-persistence"]
        # An empty system prompt would fall back to Claude Code's own; always pass one.
        cmd += ["--system-prompt", system_prompt or "You are a careful assistant. Follow the user's instructions."]
        return cmd

    def infer_prompt(self, image_paths: Sequence[Path], prompt: str, *,
                     system_prompt: Optional[str] = None, max_new_tokens: Optional[int] = None,
                     timeout_sec: Optional[float] = None) -> Dict[str, object]:
        content = [{"type": "image", "source": {"type": "base64", "media_type": _media_type(Path(p)),
                                                 "data": base64.b64encode(Path(p).read_bytes()).decode("ascii")}}
                   for p in image_paths]
        content.append({"type": "text", "text": prompt})
        message = {"type": "user", "message": {"role": "user", "content": content}}
        env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "CLAUDECODE")}
        env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"    # no side requests (e.g. a Haiku title call)
        started = time.monotonic()
        try:
            proc = subprocess.run(self.command(system_prompt), input=json.dumps(message) + "\n",
                                  capture_output=True, text=True, cwd=self._cwd, env=env,
                                  timeout=timeout_sec if timeout_sec is not None else 120.0)
        except subprocess.TimeoutExpired:
            raise RuntimeError("claude CLI timed out (no automatic retry)") from None
        result = None
        for line in proc.stdout.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("type") == "result":
                result = event
        if result is None or result.get("is_error"):
            detail = (result or {}).get("result") or proc.stderr[-300:]
            raise RuntimeError(f"claude CLI failed (rc={proc.returncode}): {str(detail)[:300]}")
        raw = str(result.get("result") or "")
        usage = result.get("usage") or {}
        prompt_tokens = sum(int(usage.get(k, 0) or 0) for k in
                            ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
        completion_tokens = int(usage.get("output_tokens", 0) or 0)
        return {
            "raw_output": raw, "parsed_output": _parse_json(raw),
            "elapsed_sec": time.monotonic() - started,
            "prompt": prompt, "system_prompt": system_prompt,
            "token_usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens},
            "provider_usage": usage, "stop_reason": result.get("stop_reason"),
            "backend": BACKEND, "model_usage": list((result.get("modelUsage") or {}).keys()),
            "cost_usd": result.get("total_cost_usd"),
        }


def patch_module(module) -> bool:
    """Give ``RecoveryReasonExplainer`` the ``claude_cli`` backend; returns whether it patched."""
    cls = getattr(module, "RecoveryReasonExplainer", None)
    if cls is None or getattr(cls._ensure_selector, "_relay_claude_cli", False):
        return False
    original = cls._ensure_selector

    def _ensure_selector(self):
        if str(getattr(self.cfg, "backend", "") or "").strip() != BACKEND:
            return original(self)
        if self._selector is not None:
            return self._selector
        if self._disabled_reason is not None:
            return None
        try:
            self._selector = ClaudeCliSelector(model_id=self.cfg.model_id, effort=self.cfg.claude_effort,
                                               max_new_tokens=self.cfg.max_new_tokens)
            module.LOG.info("Initialized recovery-reason VLM backend=%s model=%s effort=%s",
                            BACKEND, self.cfg.model_id, self.cfg.claude_effort)
            return self._selector
        except Exception as exc:
            self._disabled_reason = str(exc)
            module.LOG.exception("Failed to initialize recovery-reason VLM backend")
            return None

    _ensure_selector._relay_claude_cli = True
    cls._ensure_selector = _ensure_selector
    return True


def install() -> None:
    """Patch the recovery VLM now if it is imported, and as soon as it is otherwise."""
    import importlib.abc
    import importlib.util
    import sys

    if TARGET in sys.modules:
        patch_module(sys.modules[TARGET])
        return

    class _Loader(importlib.abc.Loader):
        def __init__(self, inner):
            self.inner = inner

        def create_module(self, spec):
            return self.inner.create_module(spec)

        def exec_module(self, module):
            self.inner.exec_module(module)
            patch_module(module)

        def __getattr__(self, name):
            return getattr(self.inner, name)

    class _Finder(importlib.abc.MetaPathFinder):
        busy = False

        def find_spec(self, name, path=None, target=None):
            if name != TARGET or _Finder.busy:
                return None
            _Finder.busy = True
            try:
                spec = importlib.util.find_spec(name)
            finally:
                _Finder.busy = False
            if spec is None or spec.loader is None:
                return None
            spec.loader = _Loader(spec.loader)
            return spec

    sys.meta_path.insert(0, _Finder())
