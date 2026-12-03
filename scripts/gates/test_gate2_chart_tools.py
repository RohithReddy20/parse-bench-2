"""Unit tests for gate2_chart_tools on synthetic charts (no PDF, no model, a few MB of memory).

uv run pytest scripts/gates/test_gate2_chart_tools.py -q -p no:cacheprovider
"""

from __future__ import annotations

import io
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gate2_chart_tools as g2  # noqa: E402

W, H = 800, 600
X0, X1, Y_TOP, Y_BOTTOM = 100, 760, 60, 500  # the plot area
RED, BLUE = [220, 30, 30], [30, 60, 220]


def y_of(value: float) -> float:
    """Linear value axis: 0 at Y_BOTTOM, 100 at Y_TOP."""
    return Y_BOTTOM - (Y_BOTTOM - Y_TOP) * value / 100.0


def word(i: int, text: str, x0: float, cy: float, w: float = 30, h: float = 12) -> dict:
    return {"i": i, "text": text, "bbox": [x0, cy - h / 2, x0 + w, cy + h / 2], "value": g2.tick_value(text)}


def make_chart(source: str = "vector") -> tuple[g2.Chart, dict]:
    """Two crossing lines (red rising, blue falling) over six x positions, a y axis 0..100, a legend."""
    xs = [X0 + 40 + 120 * k for k in range(6)]
    red = [10, 30, 45, 60, 80, 95]
    blue = [90, 70, 55, 40, 20, 5]
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.line([(X0, Y_TOP), (X0, Y_BOTTOM), (X1, Y_BOTTOM)], fill=(0, 0, 0), width=1)
    for vals, colour in ((red, RED), (blue, BLUE)):
        d.line([(x, y_of(v)) for x, v in zip(xs, vals, strict=True)], fill=tuple(colour), width=3)
    d.rectangle([600, 20, 616, 30], fill=tuple(RED))
    d.rectangle([680, 20, 696, 30], fill=tuple(BLUE))
    words = [word(k, str(v), 60, y_of(v)) for k, v in enumerate((0, 20, 40, 60, 80, 100))]
    words += [word(6, "Alpha", 620, 25, 40), word(7, "Beta", 700, 25, 34)]
    words += [word(8 + k, str(2018 + k), xs[k] - 15, 520) for k in range(6)]
    paths = []
    if source == "vector":
        guide = {"kind": "line", "fill": None, "stroke": [0, 0, 0], "width": 1.0, "closed": [False]}
        paths.append({**guide, "bbox": [X0, Y_BOTTOM, X1, Y_BOTTOM], "subpaths": [[[X0, Y_BOTTOM], [X1, Y_BOTTOM]]]})
        paths.append({**guide, "bbox": [X0, Y_TOP, X0, Y_BOTTOM], "subpaths": [[[X0, Y_TOP], [X0, Y_BOTTOM]]]})
        for vals, colour in ((red, RED), (blue, BLUE)):
            pts = [[float(x), y_of(v)] for x, v in zip(xs, vals, strict=True)]
            paths.append({"kind": "line", "fill": None, "stroke": colour, "width": 3.0, "closed": [False],
                          "bbox": [xs[0], min(p[1] for p in pts), xs[-1], max(p[1] for p in pts)],
                          "subpaths": [pts]})  # fmt: skip
        for x, colour in ((600, RED), (680, BLUE)):
            paths.append({"kind": "rect", "fill": colour, "stroke": None, "width": 0.0, "closed": [True],
                          "bbox": [x, 20, x + 16, 30],
                          "subpaths": [[[x, 20], [x + 16, 20], [x + 16, 30], [x, 30]]]})  # fmt: skip
        for i, p in enumerate(paths):
            p["i"] = i
    truth = {"xs": xs, "red": red, "blue": blue}
    return g2.Chart(im, 1.0, words, paths, source), truth


def table_from(truth: dict, shift: float = 0.0) -> dict:
    def series(name, colour, vals):
        return {"name": name, "color": colour,
                "points": [{"x": str(2018 + k), "value": v, "px": [x, y_of(v) + shift]}
                           for k, (x, v) in enumerate(zip(truth["xs"], vals, strict=True))]}  # fmt: skip

    return {
        "title": "t",
        "axis": "A1",
        "series": [series("Alpha", RED, truth["red"]), series("Beta", BLUE, truth["blue"])],
    }


def test_tick_value():
    assert g2.tick_value("1,000") == 1000
    assert g2.tick_value("−20%") == -20
    assert g2.tick_value("(3.5)") == -3.5
    assert g2.tick_value("50k") == 50000
    assert g2.tick_value("$5") == 5
    assert g2.tick_value("Q1") is None


def test_fit_axis_linear_and_outlier():
    fit = g2.fit_axis([500, 412, 324, 236, 148, 60], [0, 20, 40, 60, 80, 100])
    assert fit.scale == "linear" and fit.ok and len(fit.inliers) == 6
    assert fit.to_value(280) == pytest.approx(50.0, abs=1e-6)
    assert fit.to_pixel(50) == pytest.approx(280.0, abs=1e-6)
    noisy = g2.fit_axis([500, 412, 324, 236, 148, 300], [0, 20, 40, 60, 80, 2023])  # a stray year in the column
    assert len(noisy.inliers) == 5 and noisy.to_value(60) == pytest.approx(100.0, abs=1e-6)


def test_fit_axis_log_and_errors():
    fit = g2.fit_axis([500, 400, 300, 200, 100], [1, 10, 100, 1000, 10000])
    assert fit.scale == "log" and fit.ok
    assert fit.to_value(350) == pytest.approx(10**1.5, rel=1e-9)
    two = g2.fit_axis([500, 100], [0, 50])
    assert not two.ok  # two ticks cannot falsify a scale
    with pytest.raises(ValueError):
        g2.fit_axis([1], [1])
    with pytest.raises(ValueError):
        g2.fit_axis([10, 20, 30], [5, 5, 5])


def test_find_axes_and_legend():
    chart, _ = make_chart()
    axes = g2.find_axes(chart.words, chart.px_per_pt)
    assert axes[0]["id"] == "A1" and axes[0]["orient"] == "y" and axes[0]["fit"].ok
    assert sorted(axes[0]["values"]) == [0, 20, 40, 60, 80, 100]
    years = [a for a in axes if a["orient"] == "x"]
    assert years and years[0]["year_like"]
    legend = g2.find_legend(chart)
    assert [(s["id"], s["label"], s["rgb"]) for s in legend] == [("L1", "Alpha", RED), ("L2", "Beta", BLUE)]


def test_paths_words_crop_colour():
    chart, _ = make_chart()
    t = g2.ChartTools(chart)
    assert {p["kind"] for p in t.paths()} == {"line", "rect"}  # guides are left out
    assert len(t.paths(guides=True)) == len(t.paths()) + 2
    assert [p["i"] for p in t.paths(color=RED, kind="line")] == [2]
    assert t.path_points(2).shape == (6, 2)
    assert [w["text"] for w in t.words(numeric=True, box=[0, 0, 95, H])] == ["0", "20", "40", "60", "80", "100"]
    assert t.crop([100, 60, 300, 260], zoom=2).startswith("image 1")
    assert t.images[0].size == (400, 400)
    assert t.color_at(608, 25) == RED
    mask = t.color_mask(RED, tol=30, box=[X0, Y_TOP, X1, Y_BOTTOM])
    assert mask.dtype == bool and mask.sum() > 500 and not mask[:, :X0].any()
    assert t.profile(mask, "x").shape == (W,)


def test_trace_keeps_its_line_through_a_crossing():
    chart, truth = make_chart("raster")
    t = g2.ChartTools(chart)
    both = t.color_mask(RED, 30) | t.color_mask(BLUE, 30)  # one colour: the two curves cannot be told apart
    both[:, :X0] = False
    both[:Y_TOP, :] = False
    xs = list(range(truth["xs"][0], truth["xs"][-1] + 1, 4))
    rising = t.trace_line_columns(both, xs, y_hint=y_of(10))
    falling = t.trace_line_columns(both, xs, y_hint=y_of(90))
    assert rising[-1] == pytest.approx(y_of(95), abs=3)
    assert falling[-1] == pytest.approx(y_of(5), abs=3)
    assert t.trace_line_columns(both, [5])[0] is None  # an empty column
    one = t.trace_line_columns(t.color_mask(RED, 30, box=[X0 + 5, Y_TOP, X1, Y_BOTTOM]), truth["xs"][1:-1])
    for y, v in zip(one, truth["red"][1:-1], strict=True):
        assert y == pytest.approx(y_of(v), abs=2.5)


@pytest.mark.parametrize("source", ["vector", "raster"])
def test_verifier_accepts_true_points_and_rejects_shifted(source):
    chart, truth = make_chart(source)
    axes = g2.find_axes(chart.words, chart.px_per_pt)
    good = g2.verify_marks(chart, table_from(truth), axes)
    assert good["pass"] and good["hit_rate"] == 1.0 and good["value_consistent"] == good["value_checked"] == 12
    off = g2.verify_marks(chart, table_from(truth, shift=14.0), axes)
    assert not off["pass"] and off["hit_rate"] < 0.5 and off["misses"]


def test_verifier_catches_wrong_values_swapped_series_and_missing_parts():
    chart, truth = make_chart()
    axes = g2.find_axes(chart.words, chart.px_per_pt)
    wrong = table_from(truth)
    wrong["series"][0]["points"][2]["value"] = 54  # the pixel still sits on the mark; the number does not
    res = g2.verify_marks(chart, wrong, axes)
    assert res["hit_rate"] == 1.0 and res["value_consistent"] == 11 and not res["pass"]
    swapped = table_from(truth)
    swapped["series"][0]["color"], swapped["series"][1]["color"] = BLUE, RED
    assert not g2.verify_marks(chart, swapped, axes)["pass"]
    unbound = table_from(truth)
    unbound["series"].append({"name": "Gamma", "color": None, "points": []})
    assert g2.verify_marks(chart, unbound, axes)["unbound_series"] == ["Gamma"]
    no_axis = table_from(truth)
    del no_axis["axis"]
    assert not g2.verify_marks(chart, no_axis, axes)["pass"]


def test_primed_and_overlay_images_draw_something():
    chart, truth = make_chart()
    primed = g2.primed_image(chart)
    assert primed.size == chart.size
    diff = np.abs(np.asarray(primed, dtype=int) - np.asarray(chart.image, dtype=int)).sum(axis=2)
    assert (diff[int(y_of(60)), 300:500] > 0).mean() > 0.8  # a ruler line at the 60 tick, across the plot
    assert diff[:, :X0].sum() > 0  # tags on the tick labels
    over = g2.overlay_markers(chart, table_from(truth))
    x, y = truth["xs"][3], int(y_of(truth["red"][3]))
    assert tuple(over.getpixel((x + 6, y))) != tuple(chart.image.getpixel((x + 6, y)))
    assert chart.image.getpixel((5, 5)) == (255, 255, 255)  # the chart's own image is not drawn on


def test_run_code_session_submit_and_errors():
    chart, truth = make_chart()
    t = g2.ChartTools(chart)
    ns = t.namespace()
    first = g2.run_code(t, ns, "ax = axes()[0]\nline = paths(color=legend()[0]['rgb'], kind='line')[0]\nline['n']")
    assert first["error"] is None and first["stdout"].strip() == "6"
    code = (
        "pts = path_points(line['i'])\n"
        "table = {'title': 't', 'axis': ax['id'], 'series': [{'name': 'Alpha', 'color': legend()[0]['rgb'],\n"
        "  'points': [{'x': str(2018 + k), 'value': round(ax['fit'].to_value(y), 1), 'px': [x, y]}\n"
        "             for k, (x, y) in enumerate(pts.tolist())]}]}\n"
        "overlay_markers(table)\n"
        "submit(table)"
    )
    res = g2.run_code(t, ns, code)  # variables of the first block are still there
    assert res["error"] is None and len(res["images"]) == 1
    points = res["submitted"]["tables"][0]["series"][0]["points"]
    assert res["verify"]["pass"] and [p["value"] for p in points] == truth["red"]
    two = g2.run_code(t, ns, "bad = {'title': 'u', 'series': table['series']}\nsubmit([table, bad])")
    assert len(two["submitted"]["tables"]) == 2 and not two["verify"]["pass"]  # the second names no axis
    assert [r["pass"] for r in two["verify"]["tables"]] == [True, False]
    bad = g2.run_code(t, ns, "1 / 0")
    assert "ZeroDivisionError" in bad["error"] and bad["submitted"] is None
    assert "ValueError" in g2.run_code(t, ns, "submit({'series': []})")["error"]
    long = g2.run_code(t, ns, "print('x' * 50000)")
    assert len(long["stdout"]) < g2.STDOUT_LIMIT + 200 and "cut" in long["stdout"]
    slow = g2.run_code(t, ns, "while True: pass", timeout=1)
    assert "TimeoutError" in slow["error"]
    assert g2.run_code(t, ns, "import sys\nsys.exit(3)")["error"].startswith("SystemExit")


def test_serve_protocol_and_chart_round_trip(tmp_path, monkeypatch):
    chart, _ = make_chart()
    chart.save(tmp_path)
    again = g2.Chart.load(tmp_path)
    assert again.size == chart.size and again.paths == chart.paths and again.source == "vector"
    monkeypatch.setattr(g2, "_no_network", lambda: None)  # keep this test process's sockets
    stdin = io.StringIO(json.dumps({"code": "crop([0, 0, 200, 200])\nlen(words())"}) + "\n")
    stdout = io.StringIO()
    g2.serve(tmp_path, stdin, stdout)
    reply = json.loads(stdout.getvalue())
    assert reply["stdout"].strip() == "14" and reply["images"] == ["view_001.png"]
    assert (tmp_path / "view_001.png").exists()


def test_loop_stopper():
    ok = g2.LoopStopper()
    text = "The y axis runs from 0 to 100. " + " ".join(f"Point {k} is at {k * 7.5:.1f}." for k in range(60))
    assert all(ok.feed(text[i : i + 40]) is None for i in range(0, len(text), 40))
    rep = g2.LoopStopper()
    assert rep.feed("Let me check the axis again. " * 12) == "repeat"
    lines = g2.LoopStopper()
    body = "".join(f"step {k}\nI should re-verify the tick positions once more.\n" for k in range(8))
    assert lines.feed(body) == "line-repeat"
    assert g2.LoopStopper(max_chars=100).feed("".join(chr(65 + k % 26) + str(k) for k in range(200))) == "length"
    assert math.isfinite(len(rep.text))


def test_load_chart_on_a_dev_page_if_the_cache_is_here():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    manifest = Path(__file__).resolve().parent / "gate2_manifest.json"
    if not manifest.exists():
        pytest.skip("no Gate 2 manifest")
    from common import pdf_path

    page = next(p for p in json.loads(manifest.read_text())["pages"] if p["stratum"] == "vector_line")
    try:
        path = pdf_path(page["id"])
    except Exception:
        pytest.skip("no local data cache")
    if not path.exists():
        pytest.skip("no local data cache")
    chart = g2.load_chart(path, 0, page["charts"][0]["box"])
    assert max(chart.size) >= 2000 and chart.source == "vector" and chart.words and chart.paths
    assert g2.find_axes(chart.words, chart.px_per_pt)


def test_hints_and_give_up():
    chart, _ = make_chart()
    t = g2.ChartTools(chart)
    h = t.hints()
    assert h["source"] == "vector" and h["axes"][0]["id"] == "A1" and h["axes"][0]["ok"]
    assert [sw["label"] for sw in h["legend"]] == ["Alpha", "Beta"]
    assert {tuple(c["rgb"]) for c in h["mark_colours"]} == {tuple(RED), tuple(BLUE)}
    json.dumps(h)  # goes into the first message as JSON
    res = g2.run_code(t, t.namespace(), "give_up('3D perspective')")
    assert res["gave_up"] == "3D perspective" and res["submitted"] is None


def test_mad_median_and_ensemble():
    assert g2.mad_median([10, 10.2, 9.9, 10.1, 55]) == pytest.approx(10.05)
    assert g2.mad_median([3, 3, 3, 9]) == 3
    assert g2.mad_median([1, 2]) == 1.5

    def read(a, b, cats=("2019", "2020"), name="Sales"):
        return [{"title": "T", "categories": list(cats), "series": [{"name": name, "values": [a, b]}]}]

    samples = [read(10, 20), read(10.4, 20.2), read(9.8, 91), read(10.1, 19.9), read(1, 2, cats=("a", "b", "c"))]
    samples.append([{"title": "broken"}])
    tables, used = g2.ensemble_tables(samples)
    assert used == 4 and tables[0]["categories"] == ["2019", "2020"]
    assert tables[0]["series"][0]["values"] == [pytest.approx(10.05), pytest.approx(20.0)]
    assert g2.ensemble_tables([[{"nope": 1}]]) == ([], 0)
    sparse, _ = g2.ensemble_tables([read(None, 5), read(None, 5.2), read(4, 5.1)])
    assert sparse[0]["series"][0]["values"][0] is None  # most reads have no value for the cell
