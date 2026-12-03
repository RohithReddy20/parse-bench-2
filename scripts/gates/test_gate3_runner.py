"""Tests for the pure parts of the Gate 3 runner and launcher: the ranker's vote, the header checker (words,
column positions, frozen body, splits) and the boot file. Nothing here talks to a model or to Colab."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gate3_colab_a100 as g3  # noqa: E402
import gate3_launcher as launcher  # noqa: E402
import gate3_render_table as rt  # noqa: E402

BODY = (
    "<tr><td>North</td><td><b>1,201</b></td><td>$4.51</td><td>1,312</td><td>$5.13</td></tr>"
    "<tr><td>South</td><td>641</td><td>$2.24</td><td>705</td><td>$2.66</td></tr>"
    "<tr><td>West</td><td>87</td><td>$0.38</td><td>99</td><td>$0.47</td></tr>"
)
FLAT = (
    "<table><thead><tr><th>Region</th><th>2023 Units</th><th>2023 Revenue</th><th>2024 Units</th>"
    f"<th>2024 Revenue</th></tr></thead><tbody>{BODY}</tbody></table>"
)
COLS = [(20, 120), (160, 240), (280, 360), (400, 480), (520, 600)]  # x-range of each column on the "page"
TREE = {
    "header_row_count": 1,
    "header": [
        [
            {"text": "Region", "colspan": 1, "rowspan": 2},
            {"text": "2023", "colspan": 2, "rowspan": 1},
            {"text": "2024", "colspan": 2, "rowspan": 1},
        ],
        [
            {"text": "Units", "colspan": 1, "rowspan": 1},
            {"text": "Revenue", "colspan": 1, "rowspan": 1},
            {"text": "Units", "colspan": 1, "rowspan": 1},
            {"text": "Revenue", "colspan": 1, "rowspan": 1},
        ],
    ],
    "split_before_rows": [],
}


def word(text: str, x0: float, x1: float, y: float) -> dict:
    return {"text": text, "bbox": [x0, y, x1, y + 10]}


def page_words() -> list[dict]:
    """The text layer of the table as printed: a two-level header over five columns, then three body rows."""
    words = [word("Region", 30, 90, 20), word("2023", 240, 280, 10), word("2024", 480, 520, 10)]
    for c, name in ((1, "Units"), (2, "Revenue"), (3, "Units"), (4, "Revenue")):
        words.append(word(name, COLS[c][0], COLS[c][1], 30))
    rows = [("North", "1,201", "$4.51", "1,312", "$5.13"), ("South", "641", "$2.24", "705", "$2.66"),
            ("West", "87", "$0.38", "99", "$0.47")]  # fmt: skip
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            words.append(word(text, COLS[c][1] - 8 * len(text), COLS[c][1], 60 + 20 * r))
    return words


def tree(**changes) -> dict:
    t = json.loads(json.dumps(TREE))
    t.update(changes)
    return t


def test_rank_decision_needs_both_orders():
    assert g3.rank_decision("2", "1") == {"choice": "b", "agree": True, "ab": "b", "ba": "b"}
    assert g3.rank_decision("1", "2")["choice"] == "a"
    assert g3.rank_decision("1", "1")["choice"] == "none"  # the first position won twice: a position bias
    assert g3.rank_decision("2", "same")["choice"] == "none"
    assert g3.rank_decision(None, "1")["choice"] == "none"
    assert g3.rank_decision("same", "same") == {"choice": "none", "agree": False, "ab": "none", "ba": "none"}


def test_rank_content_shows_the_crop_then_both_candidates():
    parts = g3.rank_content(b"crop", b"first", b"second", "table", lambda b: {"type": "image", "data": b})
    assert [p["data"] for p in parts if p["type"] == "image"] == [b"crop", b"first", b"second"]
    texts = [p["text"] for p in parts if p["type"] == "text"]
    assert texts[:3] == ["The original:", "Candidate 1:", "Candidate 2:"]
    assert '"better"' in texts[-1] and "a table cropped" in texts[-1]
    page = g3.rank_content(b"c", b"1", b"2", "page", lambda b: {"type": "image", "data": b})
    assert "one or more tables" in page[-1]["text"]
    assert set(g3.RANK_SCHEMA["properties"]["better"]["enum"]) == {"1", "2", "same"}


def test_outline_lists_header_and_a_few_body_rows():
    rows = "".join(f"<tr><td>r{i}</td><td>{i}</td></tr>" for i in range(30))
    (grid,) = rt.parse_tables(f'<table><tr><th colspan="2">Both<br>lines</th></tr>{rows}</table>')
    text = g3.table_outline(grid)
    assert text.splitlines()[0] == "row 0: [Both / lines]{colspan=2}"
    assert "row 6: [r5] | [5]" in text and "row 7" not in text
    assert "(rows 7 to 30: more body rows, not listed)" in text
    prompt = g3.TREE_PROMPT.format(cols=grid.n_cols, rows=grid.n_rows, outline=text)
    assert "exactly 2 columns" in prompt and "{colspan=..}" in prompt


def test_header_rewrite_is_accepted_and_the_body_is_untouched():
    res = g3.check_header_tree(FLAT, tree(), page_words(), 620)
    assert res["ok"] and res["changed"], res["reasons"]
    assert res["x_checked"] >= 5 and not res["x_violations"]
    (new,) = res["tables"]
    assert BODY in new  # byte for byte, inline markup included
    (grid,) = rt.parse_tables(new)
    assert (grid.n_rows, grid.n_cols, grid.header_rows) == (5, 5, 2) and not grid.ragged
    assert grid.slots[(0, 1)] is grid.slots[(0, 2)] and grid.slots[(0, 1)].text == "2023"
    assert grid.slots[(1, 0)] is grid.slots[(0, 0)]


def test_same_header_is_ok_but_not_a_change():
    same = {
        "header_row_count": 1,
        "header": [[{"text": t, "colspan": 1, "rowspan": 1} for t in
                    ("Region", "2023 Units", "2023 Revenue", "2024 Units", "2024 Revenue")]],
        "split_before_rows": [],
    }  # fmt: skip
    res = g3.check_header_tree(FLAT, same, page_words(), 620)
    assert res["ok"] and not res["changed"]


def test_label_over_the_wrong_columns_is_rejected():
    swapped = tree()
    swapped["header"][0][1]["text"], swapped["header"][0][2]["text"] = "2024", "2023"
    res = g3.check_header_tree(FLAT, swapped, page_words(), 620)
    assert not res["ok"] and len(res["x_violations"]) == 2
    assert "not over their columns" in res["reasons"][0]


def test_invented_and_dropped_words_are_rejected():
    invented = tree()
    invented["header"][0][1]["text"] = "FY 2023 (audited)"
    res = g3.check_header_tree(FLAT, invented, page_words(), 620)
    assert not res["ok"] and "audited" in res["reasons"][0]
    dropped = tree()
    dropped["header"][0][0]["text"] = ""
    res = g3.check_header_tree(FLAT, dropped, page_words(), 620)
    assert not res["ok"] and any("region" in r for r in res["reasons"])


def test_wrong_width_and_bad_shapes_are_rejected():
    narrow = tree()
    narrow["header"][1] = narrow["header"][1][:3]
    assert not g3.check_header_tree(FLAT, narrow, page_words(), 620)["ok"]
    deep = tree()
    deep["header"][1][0]["rowspan"] = 3
    assert not g3.check_header_tree(FLAT, deep, page_words(), 620)["ok"]
    assert not g3.check_header_tree(FLAT, tree(header_row_count=9), page_words(), 620)["ok"]
    assert not g3.check_header_tree(FLAT, {"header": "x"}, page_words(), 620)["ok"]
    assert not g3.check_header_tree(FLAT, tree(header=[]), page_words(), 620)["ok"]
    nested = FLAT.replace("<td>West</td>", "<td><table><tr><td>West</td></tr></table></td>")
    assert not g3.check_header_tree(nested, tree(), page_words(), 620)["ok"]


def test_uneven_body_is_not_a_header_problem():
    uneven = FLAT.replace("<td>99</td><td>$0.47</td>", "<td>99 $0.47</td>")
    res = g3.check_header_tree(uneven, tree(), page_words(), 620)
    assert not res["ok"] and any("uneven" in r for r in res["reasons"])


def test_no_text_layer_position_no_acceptance():
    far = [w for w in page_words() if w["bbox"][1] < 50]  # header words only: no body column can be located
    res = g3.check_header_tree(FLAT, tree(), far, 620)
    assert not res["ok"] and "could be checked" in res["reasons"][0]


def test_split_only_where_the_header_is_printed_again():
    repeat = "<tr><td>Region</td><td>Units</td><td>Revenue</td><td>Units</td><td>Revenue</td></tr>"
    more = "<tr><td>East</td><td>311</td><td>$1.19</td><td>344</td><td>$1.27</td></tr>"
    stacked = FLAT.replace("</tbody>", repeat + more + "</tbody>")
    words = [*page_words(), word("East", 80, 120, 140)]
    res = g3.check_header_tree(stacked, tree(split_before_rows=[4]), words, 620)
    assert res["ok"] and len(res["tables"]) == 2, res["reasons"]
    first, second = (rt.parse_tables(t)[0] for t in res["tables"])
    assert (first.n_rows, second.n_rows) == (5, 3)
    assert "East" in res["tables"][1] and "Region</td>" not in "".join(res["tables"])  # the repeated row is gone
    bad = g3.check_header_tree(stacked, tree(split_before_rows=[2]), words, 620)
    assert not bad["ok"] and "not the header printed again" in bad["reasons"][0]


def test_parse_json_and_raw_rows():
    assert g3.parse_json('{"better": "1"}') == {"better": "1"}
    assert g3.parse_json('Sure: {"better": "2"} done') == {"better": "2"}
    assert g3.parse_json("nothing") is None and g3.parse_json("[1]") is None
    assert len(g3.raw_rows(FLAT)) == 4
    assert g3.raw_rows("<table><tr><td><table><tr><td>x</td></tr></table></td></tr></table>") is None


def test_boot_file_compiles_and_carries_no_score(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "OUT", tmp_path)
    payload = {
        "dataset": {"repo": "r", "revision": "0" * 40, "repo_type": "dataset"},
        "model": {"repo": "m", "revision": "1" * 40, "size_gb": 1},
        "rank_units": [{"key": "A|x|0", "id": "x", "pdf": "x.pdf", "page": 0, "mode": "table", "box": None,
                        "a": [FLAT], "b": [FLAT]}],
        "header_tables": [{"key": "B|y|0", "id": "y", "pdf": "y.pdf", "page": 0, "table": 0, "box": None,
                           "html": FLAT}],
    }  # fmt: skip
    boot = launcher.build_boot(payload, 40, 60, ["--limit", "2"])
    text = boot.read_text(encoding="utf-8")
    compile(text, "boot", "exec")
    assert "gate3_colab_a100.py" in text and "GATE3-RUNNER-EXIT" in text and "/content/gate3" in text
    assert "gate2" not in text.split("FILES = ")[0] and "GATE2" not in text.replace("gate2_c", "")
    for name in launcher.VM_FILES:
        assert f'"{name}"' in text
    assert "baseline" not in json.dumps(payload) and "header_events" not in json.dumps(payload)


def test_launch_is_locked_without_the_audit_flag(monkeypatch, capsys):
    monkeypatch.setattr(launcher, "build_boot", lambda *a, **k: Path(__file__))
    import gate3_build_manifest

    monkeypatch.setattr(gate3_build_manifest, "vm_payload", lambda m: {"rank_units": [], "header_tables": []})
    monkeypatch.setattr(launcher, "usage", lambda: (_ for _ in ()).throw(AssertionError("Colab was contacted")))
    assert launcher.main([]) == 0
    assert "Dry run" in capsys.readouterr().out
    assert launcher.main(["--launch"]) == 2
    assert "Refusing to launch" in capsys.readouterr().out
