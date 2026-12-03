"""Unit tests for the parts of the Gate 2 runner that need no GPU: the stream parser, the code extraction,
the legend rule and the sandbox protocol (one short-lived child process).

    uv run pytest scripts/gates/test_gate2_runner.py -q -p no:cacheprovider
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gate2_chart_tools as g2  # noqa: E402
import gate2_colab_a100 as runner  # noqa: E402
from test_gate2_chart_tools import make_chart  # noqa: E402


class FakeResponse:
    status_code = 200

    def __init__(self, chunks):
        self.chunks = chunks
        self.closed_early = False
        self.sent = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed_early = self.sent < len(self.chunks)

    def iter_lines(self):
        for c in self.chunks:
            self.sent += 1
            yield "data: " + (c if isinstance(c, str) else json.dumps(c))


class FakeClient:
    def __init__(self, chunks):
        self.response = FakeResponse(chunks)
        self.body = None

    def stream(self, method, url, json):  # noqa: A002 - httpx's argument name
        self.body = json
        return self.response


def delta(**kw):
    return {"choices": [{"delta": kw, "finish_reason": None}]}


def chat_with(chunks) -> runner.Chat:
    chat = runner.Chat.__new__(runner.Chat)
    chat.client = FakeClient(chunks)
    chat.effort_style = "both"
    return chat


def test_stream_assembles_reasoning_content_and_tool_call():
    args = json.dumps({"code": "axes()[0]['id']"})
    chunks = [
        delta(reasoning_content="I need the axis. "),
        delta(tool_calls=[{"index": 0, "id": "call_1", "function": {"name": "python", "arguments": args[:9]}}]),
        delta(tool_calls=[{"index": 0, "function": {"arguments": args[9:]}}]),
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        {"choices": [], "usage": {"prompt_tokens": 900, "completion_tokens": 40}},
        "[DONE]",
    ]
    chat = chat_with(chunks)
    turn = chat.stream({"messages": [], **chat.effort()}, g2.LoopStopper())
    assert turn["reasoning"] == "I need the axis. " and turn["finish_reason"] == "tool_calls"
    assert turn["usage"]["completion_tokens"] == 40 and turn["stopped"] is None
    assert runner.extract_code(turn) == ("axes()[0]['id']", "call_1", None)
    body = chat.client.body
    assert body["stream"] and body["reasoning_effort"] == "low"
    assert body["chat_template_kwargs"] == {"reasoning_effort": "low"}


def test_stream_stops_a_loop_and_closes_the_connection():
    chunks = [delta(reasoning_content="Let me re-check the tick positions again. ") for _ in range(200)]
    chat = chat_with(chunks)
    turn = chat.stream({"messages": []}, g2.LoopStopper())
    assert turn["stopped"] == "repeat"
    assert chat.client.response.closed_early and chat.client.response.sent < 30


def test_extract_code_fallbacks():
    fenced = {"tool_calls": [], "content": "Here:\n```python\nprint(1)\n```\n"}
    assert runner.extract_code(fenced) == ("print(1)\n", "", None)
    assert runner.extract_code({"tool_calls": [], "content": "DONE"}) == (None, "", None)
    bad = {"tool_calls": [{"id": "c", "name": "python", "arguments": "{not json"}], "content": ""}
    assert runner.extract_code(bad)[2] == "the tool arguments were not valid JSON"
    empty = {"tool_calls": [{"id": "c", "name": "python", "arguments": "{}"}], "content": ""}
    assert runner.extract_code(empty)[0] is None and runner.extract_code(empty)[2]


def test_legend_bound_and_tool_result_text():
    legend = [{"label": "Alpha"}, {"label": "Beta (rhs)"}]
    tables = [{"series": [{"name": "alpha"}, {"name": "Beta"}]}]
    assert runner.legend_bound(legend, tables)
    assert not runner.legend_bound(legend, [{"series": [{"name": "Alpha"}]}])
    assert runner.legend_bound([], tables)  # no legend found: nothing to bind
    res = {"stdout": "3\n", "error": None, "images": ["view_001.png"], "verify": {"pass": False}, "submitted": {}}
    text = runner.tool_result_text(res, 2)
    assert "3" in text and "submit ->" in text and "1 image(s)" in text and text.endswith("[tool calls left: 2]")


def test_prompts_and_flags_are_consistent():
    system = runner.SYSTEM.replace("{turns}", str(runner.MAX_TURNS))
    assert "{turns}" not in system and "at most 6 tool calls" in system
    tools = g2.ChartTools(make_chart()[0])
    for name in ("axes", "legend", "words", "paths", "path_points", "color_at", "color_mask", "profile",
                 "trace_line_columns", "fit_axis", "crop", "overlay_markers", "submit", "give_up"):  # fmt: skip
        assert name in system and name in tools.namespace()
    assert "{series}" not in runner.CHECK_PROMPT.format(series="1 = Alpha")
    json.dumps([runner.TOOL, runner.CHECK_SCHEMA, runner.READ_SCHEMA])
    for flags in runner.SERVE_FLAGS:
        assert "--tool-call-parser" in flags and "--enable-auto-tool-choice" in flags
    assert all(cmd[:4] == ["uv", "pip", "install", "--system"] for alt in runner.INSTALLS for cmd in alt)


def test_sandbox_round_trip(tmp_path):
    chart, _ = make_chart()
    chart.save(tmp_path)
    runner.Sandbox.unshare = False  # the test machine keeps its network namespace
    box = runner.Sandbox(tmp_path, Path(g2.__file__))
    try:
        first = box.run("n = len(paths())\nn")
        assert first["error"] is None and first["stdout"].strip() == "4"
        second = box.run("crop([0, 0, 300, 300])\nn + 1")  # the session keeps its variables
        assert second["stdout"].strip() == "5" and second["images"] == ["view_001.png"]
        net = box.run("import socket\nsocket.socket()")
        assert "no network" in net["error"]
        gone = box.run("import os\nos._exit(1)")
        assert "restarted" in gone["error"] and box.restarts == 1
        assert box.run("1 + 1")["stdout"].strip() == "2"  # a fresh session after the crash
    finally:
        box.close()
