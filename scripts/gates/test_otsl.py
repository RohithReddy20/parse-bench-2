"""Unit tests for `otsl.py`. Run: `uv run pytest scripts/gates/test_otsl.py -q` (pure Python, a few MB)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import otsl  # noqa: E402

# the example of the granite-vision-5.0 `<tables_otsl>` prompt
CARD = (
    "[\n<otsl><ched>first table header1<ched>first table header2<nl><fcel>data1<fcel>data2<nl>"
    "<fcel>data with horizontal span<lcel><nl><fcel>data with vertical span<ecel><nl><ucel><fcel>data3<nl></otsl>,\n"
    "<otsl><ched>second table header1<ched>second table header2<nl><fcel>data1<fcel>data2<nl></otsl>\n]"
)


def test_card_example_gives_two_rectangular_tables():
    tables = otsl.otsl_to_html(CARD)
    assert len(tables) == 2
    assert all(otsl.is_rectangular(t) for t in tables)
    first = tables[0]
    assert "<thead>\n<tr><th>first table header1</th><th>first table header2</th></tr>\n</thead>" in first
    assert '<td colspan="2">data with horizontal span</td>' in first
    assert '<td rowspan="2">data with vertical span</td><td></td>' in first
    assert "<tr><td>data3</td></tr>" in first  # the slot under the vertical span is taken


def test_two_level_header_with_2d_span():
    text = (
        "<otsl><ched>Region<ched>2023<lcel><ched>2024<lcel><nl>"
        "<ucel><ched>Q1<ched>Q2<ched>Q1<ched>Q2<nl>"
        "<rhed>North<fcel>1<fcel>2<fcel>3<fcel>4<nl></otsl>"
    )
    (table,) = otsl.otsl_to_html(text)
    assert otsl.is_rectangular(table)
    assert '<th rowspan="2">Region</th><th colspan="2">2023</th><th colspan="2">2024</th>' in table
    assert table.count("<thead>") == 1 and "<tr><th>Q1</th><th>Q2</th><th>Q1</th><th>Q2</th></tr>\n</thead>" in table
    assert "<tbody>\n<tr><th>North</th><td>1</td><td>2</td><td>3</td><td>4</td></tr>" in table


def test_block_span_uses_xcel():
    text = "<otsl><fcel>A<lcel><fcel>B<nl><ucel><xcel><fcel>C<nl><fcel>D<fcel>E<fcel>F<nl></otsl>"
    (table,) = otsl.otsl_to_html(text)
    assert otsl.is_rectangular(table)
    assert '<td rowspan="2" colspan="2">A</td><td>B</td>' in table
    assert "<tr><td>C</td></tr>" in table


def test_ragged_and_orphan_tokens_still_give_a_rectangle():
    # a short row, a merge token with nothing to its left, one with nothing above, and a cut-off table
    text = "<otsl><lcel><fcel>a<fcel>b<nl><ucel><fcel>c<nl><fcel>d<ucel><xcel><nl><fcel>e"
    (table,) = otsl.otsl_to_html(text)
    assert otsl.is_rectangular(table)
    assert table.count("<tr>") == 4
    assert "<td>e</td><td></td><td></td>" in table


def test_vertical_span_stops_where_the_block_is_not_merge_tokens():
    # "A" spans two columns; the row below has `ucel` under its first column only, so no row span is taken
    text = "<otsl><fcel>A<lcel><nl><ucel><fcel>x<nl></otsl>"
    (table,) = otsl.otsl_to_html(text)
    assert otsl.is_rectangular(table)
    assert '<td colspan="2">A</td>' in table and "rowspan" not in table


def test_doclang_dialect_self_closing_tokens_and_locations():
    text = (
        "<doclang><table><loc_10><loc_20><loc_400><loc_300><otsl>"
        "<ched/>Name<ched/>Total<nl/><fcel/>Rent &amp; rates<fcel/>1,200<nl/><ecel/><fcel/>300<nl/>"
        "</otsl></table></doclang>"
    )
    (table,) = otsl.otsl_to_html(text)
    assert otsl.is_rectangular(table)
    assert "<th>Name</th><th>Total</th>" in table
    assert "<td>Rent &amp;amp; rates</td><td>1,200</td>" in table  # text is escaped as it was written
    assert "loc_" not in table


def test_bare_tokens_without_wrapper_and_text_without_tables():
    assert len(otsl.otsl_to_html("<fcel>1<fcel>2<nl><fcel>3<fcel>4<nl>")) == 1
    assert otsl.otsl_to_html("No table on this page.") == []
    assert otsl.otsl_to_html("<otsl></otsl>") == []


def test_cell_text_is_escaped_and_inner_tags_dropped():
    (table,) = otsl.otsl_to_html("<otsl><fcel>a < b<fcel><b>bold</b> x<nl></otsl>")
    assert "<td>a &lt; b</td><td>bold x</td>" in table


def test_tables_markdown_joins_crops_in_order():
    md = otsl.tables_markdown(["<otsl><fcel>1<nl></otsl>", "nothing", "<otsl><fcel>2<nl></otsl>"])
    assert md.count("<table>") == 2 and md.index("<td>1</td>") < md.index("<td>2</td>")


def test_is_rectangular_rejects_uneven_html():
    assert not otsl.is_rectangular("<table><tr><td>a</td><td>b</td></tr><tr><td>c</td></tr></table>")
    assert otsl.is_rectangular('<table><tr><td rowspan="2">a</td><td>b</td></tr><tr><td>c</td></tr></table>')
