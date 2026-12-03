"""Unit tests for the Gate 2 scorer's merge logic (no scorer run, no data cache).

uv run pytest scripts/gates/test_gate2_score.py -q -p no:cacheprovider
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gate2_score_local as sc  # noqa: E402

MEASURED = {
    "title": "Growth",
    "x_label": "Year",
    "unit": "%",
    "axis": "A1",
    "series": [
        {"name": "GDP", "color": [1, 2, 3], "points": [{"x": "2019", "value": 4.123456, "px": [1, 2]},
                                                       {"x": "2020", "value": -1.7, "px": [3, 4]}]},
        {"name": "Mergers (%)", "color": None, "points": [{"x": "2020", "value": 12345.678, "px": [5, 6]}]},
    ],
}  # fmt: skip
READ = {"title": "Growth", "categories": ["2019", "2020"], "series": [{"name": "GDP", "values": [4.0, None]}]}
PAGE_MD = "**Figure 1**\n\n<table><tr><th>Year</th><th>A</th></tr><tr><th>2019</th><td>1</td></tr></table>\n\nNote.\n"


def test_fmt_value():
    assert [sc.fmt_value(v) for v in (0, 4.123456, -1.7, 12345.678, 0.00012345, 100.0, 1e9)] == [
        "0", "4.123", "-1.7", "12350", "0.0001234", "100", "1000000000"]  # fmt: skip
    assert [sc.fmt_value(v) for v in (None, True, float("nan"), float("inf"), "3")] == [""] * 5


def test_grid_of_measured_and_read_tables():
    g = sc.grid_of(MEASURED)
    assert g["corner"] == "Year" and g["columns"] == ["GDP (%)", "Mergers (%)"]
    assert g["rows"] == [["2019", "4.123", ""], ["2020", "-1.7", "12350"]]
    r = sc.grid_of(READ)
    assert r["corner"] == "Category" and r["rows"] == [["2019", "4"], ["2020", ""]]
    assert sc.grid_of({"series": []}) is None
    assert sc.grid_of({"categories": ["a"], "series": [{"name": "s", "values": [None]}]}) is None
    html = sc.html_table(g)
    assert html.startswith("<table><caption>Growth</caption><tr><th>Year</th><th>GDP (%)</th>")
    assert "<tr><th>2020</th><td>-1.7</td><td>12350</td></tr>" in html
    assert "&amp;" in sc.html_table({"title": "", "corner": "A&B", "columns": ["x"], "rows": [["1", "2"]]})


def test_merge_same_count_different_count_and_no_table():
    one = sc.merge(PAGE_MD, ["<table>NEW</table>"])
    assert one == "**Figure 1**\n\n<table>NEW</table>\n\nNote.\n"
    two_old = PAGE_MD + "\n**Figure 2**\n\n<table><tr><td>x</td></tr></table>\n\nEnd.\n"
    two = sc.merge(two_old, ["<table>1</table>", "<table>2</table>"])
    assert two.count("<table>") == 2 and two.index("<table>2") > two.index("Figure 2")  # one for one, in place
    three = sc.merge(two_old, ["<table>1</table>", "<table>2</table>", "<table>3</table>"])
    assert three.count("<table>") == 3 and three.index("<table>3") < three.index("Figure 2")  # all at the first
    assert "<td>x</td>" not in three and "End." in three and "\n\n\n" not in three
    assert sc.merge("Text only.", ["<table>1</table>"]) == "Text only.\n\n<table>1</table>\n"
    assert sc.merge(PAGE_MD, []) == PAGE_MD


def test_round_trip_parse():
    g = sc.parse_simple_table(
        "<table><tr><th>Year</th><th>A &amp; B</th></tr><tr><th>2019</th><td>1.50</td></tr></table>"
    )
    assert g["columns"] == ["A & B"] and g["rows"] == [["2019", "1.50"]]
    assert (
        sc.html_table(g) == "<table><tr><th>Year</th><th>A &amp; B</th></tr><tr><th>2019</th><td>1.50</td></tr></table>"
    )
    assert sc.parse_simple_table('<table><tr><th colspan="2">x</th></tr><tr><td>1</td><td>2</td></tr></table>') is None
    assert sc.parse_simple_table("<table><tr><th>a</th><th>b</th></tr><tr><td>1</td></tr></table>") is None
    assert (
        sc.parse_simple_table("<table><tr><th>a</th><th><b>b</b></th></tr><tr><td>1</td><td>2</td></tr></table>")
        is None
    )


def test_variants_per_crop_and_per_page():
    page = {"id": "charts/a b", "charts": [{"index": 0}, {"index": 1}]}
    k0, k1 = sc.crop_key("charts/a b", 0), sc.crop_key("charts/a b", 1)
    assert k0 == "charts_a_b__0"
    eps = {k0: {"status": "accepted", "tables": [MEASURED]}, k1: {"status": "rejected", "tables": [MEASURED]}}
    reads = {k0: {"ok": True, "tables": [READ]}, k1: {"ok": True, "tables": [READ]}}
    assert sc.crop_tables("hybrid", eps[k0], reads[k0])[1] == "measured"
    assert sc.crop_tables("hybrid", eps[k1], reads[k1])[1] == "fallback"
    assert sc.crop_tables("fallback_only", eps[k0], reads[k0])[1] == "fallback"
    assert sc.crop_tables("measured_only", eps[k1], reads[k1]) == (None, "none")
    md, info = sc.page_markdown("hybrid", page, PAGE_MD, eps, reads)
    assert info == {"kept": False, "measured": 1, "fallback": 1, "crops": 2} and md.count("<table>") == 2
    md, info = sc.page_markdown("measured_only", page, PAGE_MD, eps, reads)
    assert info["kept"] and md == PAGE_MD  # one crop was not accepted: the page is left alone
    md, info = sc.page_markdown("hybrid", page, PAGE_MD, eps, {k0: reads[k0], k1: {"ok": False}})
    assert info["kept"] and md == PAGE_MD  # one crop has neither table
    assert sc.page_markdown("baseline", page, PAGE_MD, {}, {})[0] == PAGE_MD
    md, info = sc.page_markdown("roundtrip", page, PAGE_MD, {}, {})
    assert md == PAGE_MD and info["rewritten"] == 1


def test_stratum_rows_and_verdict():
    strata = [("3d", 0.5), ("raster", 0.8), ("vector_line", 0.9), ("control", 1.0)]
    pages = [
        {"id": f"charts/p{i}", "stratum": s, "baseline": b, "charts": [{"index": 0}]} for i, (s, b) in enumerate(strata)
    ]
    scores = {"charts/p0": 0.5, "charts/p1": 0.95, "charts/p2": 0.85, "charts/p3": 0.995}
    rows = sc.stratum_rows(pages, scores)
    assert rows["raster"]["delta"] == 15.0 and rows["vector_line"]["pages_down"] == 1
    assert rows["targeted"]["pages"] == 3 and rows["targeted"]["delta"] == round(100 * (0.15 - 0.05) / 3, 2)
    assert rows["control"]["delta"] == -0.5 and rows["multi_chart"]["scored"] == 0
    summary = {"strata": rows}
    assert sc.verdict(summary, {"targeted_2d": {"rate": 0.6}}) == "BETWEEN"  # +3.33: above kill, below go
    rows["targeted"]["delta"] = 5.0
    assert sc.verdict(summary, {"targeted_2d": {"rate": 0.6}}) == "GO"
    assert sc.verdict(summary, {"targeted_2d": {"rate": 0.4}}) == "BETWEEN"
    rows["targeted"]["delta"] = 1.0
    assert sc.verdict(summary, {"targeted_2d": {"rate": 0.9}}) == "KILL"
