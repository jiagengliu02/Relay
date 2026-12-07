"""The CLI stand-in for the Messages API used by the proposer (no model call)."""
import json

from relay.structure import claude_cli
from relay.structure.claude import ClaudeConfig, ClaudeProposer, tool_list


def test_tool_calls_are_parsed_back_into_tool_use_blocks_even_with_backticks_in_strings():
    text = ('The return leg is too early.\n```tool_call\n{"name": "measure", "input": {"quantity": "min_clearance_m"}}\n```\n'
            '```tool_call\n{"name": "propose", "input": {"diagnosis": "x", "candidates": [{"primitive": "lane_bypass", '
            '"operation": "set_param", "change": {"code": "a = 1  # ``` not a fence"}, "rationale": "r"}]}}\n```')
    blocks = claude_cli.parse_tool_calls(text, 3)
    assert blocks[0] == {"type": "text", "text": "The return leg is too early."}
    assert [b["name"] for b in blocks[1:]] == ["measure", "propose"] and blocks[1]["id"] == "toolu_cli_03_00"
    assert blocks[2]["input"]["candidates"][0]["change"]["code"].endswith("not a fence")
    assert claude_cli.parse_tool_calls("no calls here", 1) == [{"type": "text", "text": "no calls here"}]


def test_the_conversation_round_trips_through_the_text_rendering():
    messages = [{"role": "user", "content": "brief"},
                {"role": "assistant", "content": [{"type": "text", "text": "looking"},
                                                  {"type": "tool_use", "id": "t1", "name": "measure", "input": {"q": 1}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "0.3", "is_error": True}]}]
    text = claude_cli.render_messages(messages)
    assert "<user>\nbrief\n</user>" in text and '<tool_result id="t1" error="true">\n0.3\n</tool_result>' in text
    rendered = text.split("<assistant>\n")[1].split("\n</assistant>")[0]
    assert claude_cli.parse_tool_calls(rendered, 1)[1]["input"] == {"q": 1}


def test_the_proposer_runs_its_loop_on_the_cli_client(monkeypatch, tmp_path):
    """A scripted CLI: first a tool call, then the final propose; the proposer sees Messages-API responses."""
    replies = iter(['```tool_call\n{"name": "list_primitives", "input": {}}\n```',
                    'done\n```tool_call\n{"name": "submit_plays", "input": {"plays": []}}\n```'])
    calls = []

    def fake_run(cmd, input, **kw):
        calls.append((cmd, input))
        out = {"type": "result", "is_error": False, "result": next(replies), "usage": {"input_tokens": 10},
               "modelUsage": {"claude-opus-5-5": {}}, "total_cost_usd": 0.01}

        class P:
            returncode, stdout, stderr = 0, json.dumps(out), ""
        return P()

    monkeypatch.setattr(claude_cli.subprocess, "run", fake_run)
    monkeypatch.setattr(claude_cli, "claude_bin", lambda: "claude")
    client = claude_cli.CliClient(effort="medium", log_dir=str(tmp_path))
    proposer = ClaudeProposer(ClaudeConfig(cache=tmp_path / "cache", effort="medium"), client=client)
    seen = []

    def handle(name, args):
        seen.append(name)
        return ("accepted", False, True) if name == "submit_plays" else ("creep: crawl", False, False)

    proposer._loop("system", tool_list()[:1], "first", handle, "submit_plays")
    assert seen == ["list_primitives", "submit_plays"]
    cmd, prompt = calls[1]
    assert "--effort" in cmd and cmd[cmd.index("--effort") + 1] == "medium" and "--tools" in cmd
    assert "# Tools" in cmd[cmd.index("--system-prompt") + 1] and '<tool_result id="toolu_cli_01_00">' in prompt
    assert len((tmp_path / "proposer_calls.jsonl").read_text().splitlines()) == 2
