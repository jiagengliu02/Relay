"""A minimal MCP stdio server that forwards tool calls to the Relay process that started the CLI.

``relay.structure.claude_cli`` runs the coding model through the local Claude
Code CLI (``claude -p``).  The CLI calls tools through MCP; this server lists
the tools of one investigation step and forwards every call over a Unix socket
to the Relay process, where the proposer's own ``handle`` answers it (the same
function the Messages-API loop uses).  Nothing is answered here.

Environment: ``RELAY_MCP_TOOLS`` (JSON file with the Messages-API tool list)
and ``RELAY_MCP_SOCKET`` (the socket the Relay process listens on).

Protocol: newline-delimited JSON-RPC 2.0 on stdin/stdout.  Only the methods the
CLI needs are implemented: ``initialize``, ``tools/list``, ``tools/call`` and
``ping``; notifications are ignored.
"""
from __future__ import annotations

import json
import os
import socket
import sys
from typing import Any, Dict


def _forward(path: str, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.connect(path)
        s.sendall((json.dumps({"name": name, "args": args}) + "\n").encode())
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = s.recv(65536)
            if not chunk:
                break
            buf += chunk
    return json.loads(buf.decode() or "{}")


def main() -> None:
    tools = json.loads(open(os.environ["RELAY_MCP_TOOLS"]).read())
    listed = [{"name": t["name"], "description": t.get("description", ""), "inputSchema": t["input_schema"]}
              for t in tools]
    sock = os.environ["RELAY_MCP_SOCKET"]
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if "id" not in msg:                      # a notification
            continue
        method, mid = msg.get("method"), msg["id"]
        if method == "initialize":
            version = (msg.get("params") or {}).get("protocolVersion") or "2025-06-18"
            result: Dict[str, Any] = {"protocolVersion": version, "capabilities": {"tools": {}},
                                      "serverInfo": {"name": "relay", "version": "1"}}
        elif method == "tools/list":
            result = {"tools": listed}
        elif method == "tools/call":
            params = msg.get("params") or {}
            try:
                answer = _forward(sock, str(params.get("name")), dict(params.get("arguments") or {}))
                result = {"content": [{"type": "text", "text": str(answer.get("text", ""))}],
                          "isError": bool(answer.get("is_error"))}
            except OSError as exc:
                result = {"content": [{"type": "text", "text": f"relay is not reachable: {exc}"}], "isError": True}
        elif method == "ping":
            result = {}
        else:
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid,
                                         "error": {"code": -32601, "message": f"no method {method}"}}) + "\n")
            sys.stdout.flush()
            continue
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": result}) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
