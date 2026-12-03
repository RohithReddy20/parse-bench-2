"""Tests for the Gate 3 table renderer: the grid, the merges and the text are checked on the pixels."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gate3_render_table as rt  # noqa: E402

SPANS = """
<table>
 <caption>Sales by region</caption>
 <thead>
  <tr><th rowspan="2">Region</th><th colspan="2">2023</th><th colspan="2">2024</th></tr>
  <tr><th>Units</th><th>Revenue</th><th>Units</th><th>Revenue</th></tr>
 </thead>
 <tbody>
  <tr><td rowspan="2">North &amp; East</td><td>1,200</td><td>$4.5</td><td>1,310</td><td>$5.1</td></tr>
  <tr><td>80</td><td>$0.3</td><td>95</td><td>$0.4</td></tr>
  <tr><td>South</td><td>640</td><td>$2.2</td><td>700</td><td>$2.6</td></tr>
 </tbody>
</table>
"""


def px(r: rt.Rendered, x: int, y: int) -> tuple[int, int, int]:
    return r.image.getpixel((x, y))


def is_line(colour) -> bool:
    return max(colour) < 120


def dark(r: rt.Rendered, box) -> np.ndarray:
    """Boolean mask of text-dark pixels inside a box (grid lines excluded by the caller's inset)."""
    return np.asarray(r.image.crop(box).convert("L")) < 110


def test_parse_spans_headers_and_text():
    (g,) = rt.parse_tables(SPANS)
    assert (g.n_rows, g.n_cols) == (5, 5)
    assert g.caption == "Sales by region"
    assert g.header_rows == 2 and not g.ragged
    region = g.slots[(0, 0)]
    assert (region.text, region.rowspan, region.colspan, region.header) == ("Region", 2, 1, True)
    assert g.slots[(1, 0)] is region
    assert g.slots[(0, 1)] is g.slots[(0, 2)] and g.slots[(0, 1)].text == "2023"
    assert g.slots[(2, 0)].text == "North & East" and g.slots[(3, 0)] is g.slots[(2, 0)]
    assert g.slots[(3, 1)].text == "80" and not g.slots[(3, 1)].header


def test_parse_breaks_nested_tables_and_bad_spans():
    html = (
        '<table><tr><td colspan="x">a<br>b</td><td rowspan="99"><p>p1</p><p>p2</p></td></tr>'
        "<tr><td>outer <table><tr><td>inner</td></tr></table> tail</td></tr></table><table></table>"
    )
    (g,) = rt.parse_tables(html)  # the empty table is dropped, the nested one is text
    assert g.rows[0][0].text == "a\nb" and g.rows[0][0].colspan == 1
    assert g.rows[0][1].text == "p1\np2" and g.rows[0][1].rowspan == 2  # cut to the rows that exist
    assert "inner" in g.rows[1][0].text and "tail" in g.rows[1][0].text
    assert rt.parse_tables("no table here") == []


def test_grid_lines_and_open_merges():
    r = rt.draw_table(SPANS)
    xs, ys = r.xs, r.ys
    assert len(xs) == 6 and len(ys) == 6

    def mid(a: int, b: int) -> int:
        return (a + b) // 2

    # a line between two body columns, white inside a body cell
    assert is_line(px(r, xs[2], ys[5] - 4))
    assert px(r, xs[1] + 4, ys[5] - 4) == (255, 255, 255)
    # colspan: no vertical line inside "2023" (columns 1-2); the line is there one row down
    assert not is_line(px(r, xs[2], ys[1] - 5))
    assert px(r, xs[2], ys[1] - 5) == rt.HEAD_FILL
    assert is_line(px(r, xs[2], ys[2] - 5))
    # rowspan: no horizontal line inside "Region" (rows 0-1) or inside "North & East" (rows 2-3)
    assert not is_line(px(r, xs[1] - 5, ys[1]))
    assert is_line(px(r, mid(xs[1], xs[2]), ys[1]))
    assert not is_line(px(r, xs[1] - 5, ys[3]))
    assert is_line(px(r, xs[2] - 5, ys[3]))
    # the outer frame
    assert is_line(px(r, xs[0], mid(ys[2], ys[3]))) and is_line(px(r, xs[5], mid(ys[2], ys[3])))


def test_header_is_filled_and_bold():
    html = "<table><tr><th>Total amount</th></tr><tr><td>Total amount</td></tr></table>"
    r = rt.draw_table(html)
    xs, ys = r.xs, r.ys
    assert px(r, xs[0] + 5, ys[1] - 5) == rt.HEAD_FILL
    assert px(r, xs[0] + 5, ys[2] - 5) == (255, 255, 255)
    head = dark(r, (xs[0] + 3, ys[0] + 3, xs[1] - 3, ys[1] - 3)).sum()
    body = dark(r, (xs[0] + 3, ys[1] + 3, xs[1] - 3, ys[2] - 3)).sum()
    assert body > 50 and head > 1.15 * body


def test_long_text_wraps_inside_the_width():
    cell = "This sentence is long enough that it has to wrap over several lines inside its column. " * 3
    one = rt.draw_table("<table><tr><td>short</td><td>x</td></tr></table>")
    r = rt.draw_table(f"<table><tr><td>{cell}</td><td>x</td></tr></table>", max_width=500)
    assert r.image.width <= 500 + 20
    assert r.image.height > 3 * one.image.height
    # a word wider than its column is cut, not drawn over the next cell
    r2 = rt.draw_table(f"<table><tr><td>{'W' * 200}</td><td>x</td></tr></table>", max_width=400)
    assert r2.image.width <= 400 + 20 and r2.image.height > 2 * one.image.height


def test_numbers_right_text_left():
    html = (
        "<table><tr><td>"
        + "wide column " * 4
        + "</td><td>"
        + "wide column " * 4
        + "</td></tr><tr><td>ab</td><td>1,234.5</td></tr></table>"
    )
    r = rt.draw_table(html)
    xs, ys = r.xs, r.ys

    def centre_of_ink(c: int) -> float:
        mask = dark(r, (xs[c] + 3, ys[1] + 3, xs[c + 1] - 3, ys[2] - 3))
        cols = np.nonzero(mask.any(axis=0))[0]
        return float(cols.mean()) / mask.shape[1]

    assert centre_of_ink(0) < 0.3
    assert centre_of_ink(1) > 0.7


def test_wide_table_gets_a_smaller_font():
    row = "".join(f"<td>column{i} value{i} text{i}</td>" for i in range(14))
    small = rt.draw_table(f"<table><tr>{row}</tr><tr>{row}</tr></table>", max_width=900, font_size=20)
    assert small.font_size < 20
    assert small.image.width <= 900 + 20
    roomy = rt.draw_table("<table><tr><td>a</td><td>b</td></tr></table>", max_width=900, font_size=20)
    assert roomy.font_size == 20


def test_tall_table_is_cut_and_says_so():
    rows = "".join(f"<tr><td>row {i}</td><td>{i}</td></tr>" for i in range(400))
    r = rt.draw_table(f"<table>{rows}</table>", max_height=600)
    assert r.rows_not_shown > 300
    assert len(r.ys) - 1 + r.rows_not_shown == 400
    assert r.image.height <= 600 + 40


def test_uneven_rows_are_hatched():
    r = rt.draw_table("<table><tr><td>a</td><td>b</td><td>c</td></tr><tr><td>only one</td></tr></table>")
    assert r.ragged
    xs, ys = r.xs, r.ys
    hole = np.asarray(r.image.crop((xs[1] + 2, ys[1] + 2, xs[3] - 2, ys[2] - 2)))
    assert (hole.reshape(-1, 3) == np.array(rt.HATCH)).all(axis=1).any()
    even = rt.draw_table("<table><tr><td>a</td><td>b</td></tr><tr><td>c</td><td>d</td></tr></table>")
    assert not even.ragged
    assert not (np.asarray(even.image).reshape(-1, 3) == np.array(rt.HATCH)).all(axis=1).any()


def test_same_input_same_bytes_and_fast():
    rows = "".join("<tr>" + "".join(f"<td>cell {r}.{c}</td>" for c in range(10)) + "</tr>" for r in range(60))
    html = f"<table><thead><tr>{'<th>head</th>' * 10}</tr></thead>{rows}</table>"
    t0 = time.perf_counter()
    a = rt.png_bytes(rt.render_table(html))
    seconds = time.perf_counter() - t0
    assert a == rt.png_bytes(rt.render_table(html))
    assert a[:8] == b"\x89PNG\r\n\x1a\n"
    assert seconds < 3.0


def test_stack_label_and_empty():
    two = SPANS + "<table><tr><td>second</td></tr></table>"
    one = rt.render_tables([SPANS], label="Candidate 1")
    both = rt.render_tables([two], label="Candidate 1")
    assert both.height > one.height
    strip = np.asarray(one.crop((0, 0, one.width, 40))).reshape(-1, 3)
    assert (strip == np.array(rt.LABEL_FILL)).all(axis=1).sum() > 200
    empty = rt.render_tables([], label="Candidate 2")
    assert empty.width > 50 and empty.height > 30


def test_other_scripts_and_empty_cells_do_not_fail():
    html = "<table><tr><th>名称</th><th>मूल्य</th><th></th></tr><tr><td>東京</td><td>١٢٣</td><td>—</td></tr></table>"
    r = rt.draw_table(html)
    assert len(r.xs) == 4 and r.image.width > 60


def test_cli(tmp_path):
    src, out = tmp_path / "t.html", tmp_path / "t.png"
    src.write_text(SPANS, encoding="utf-8")
    assert rt.main([str(src), str(out)]) == 0
    assert out.stat().st_size > 1000
    assert rt.main([]) == 2
