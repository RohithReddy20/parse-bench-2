import re

from docparse.base.ocria_parse import parse_page
from docparse.fixes.charts_dense import densify_raw, densify_tables, page_lines
from docparse.fixes.charts_geometry import tick_value
from docparse.fixes.layout_refine import words_in_points
from docparse.pdf.graphics import load_shapes
from docparse.pdf.render import render_pages
from tests.pdfgen import make_pdf

# a yearly line 2000..2010: 30 points per year from x=100, 5 points per unit from the zero line at y=100
YEARLY = [10, 12, 15, 14, 18, 20, 22, 21, 25, 28, 30]


def _line_pdf(values=YEARLY, step=30.0, extra_texts=()):
    draw = ["0.8 0.8 0.8 RG 0.5 w"]
    draw += [f"90 {y} m 420 {y} l S" for y in (100, 150, 200, 250, 300)]  # gridlines at 0, 10, .. 40
    pts = [(100 + step * i, 100 + 5 * v) for i, v in enumerate(values)]
    draw.append(
        "0.1 0.3 0.8 RG 1.5 w " + " ".join(f"{x} {y} {'m' if i == 0 else 'l'}" for i, (x, y) in enumerate(pts)) + " S"
    )
    texts = [(70, y - 2.5, 8, str(v)) for v, y in zip((0, 10, 20, 30, 40), (100, 150, 200, 250, 300), strict=True)]
    texts += [(100 + 150 * i - 9, 86, 8, str(2000 + 5 * i)) for i in range(3)]  # year labels every fifth year
    return make_pdf([{"draw": draw, "texts": [*texts, *extra_texts]}])


def _table(rows):
    body = "".join(f"<tr><td>{y}</td><td>{v}</td></tr>" for y, v in rows)
    return f"<table><tr><th>Year</th><th>Index</th></tr>{body}</table>"


def _context(pdf):
    rendered = render_pages(pdf)[0]
    words = words_in_points(rendered)
    return words, load_shapes(pdf, 0), rendered


def test_wide_tick_labels_are_opt_in():
    assert [tick_value(t) for t in (".2", "-.4", "$100B", "50k")] == [None, None, None, None]
    assert [tick_value(t, wide=True) for t in (".2", "-.4", "$100B", "50k", "1.5 tn", "1,000", "B", "1.2.3")] == [
        0.2, -0.4, 100, 50, 1.5, 1000, None, None,
    ]  # fmt: skip


def test_a_yearly_line_fills_the_years_between_the_labelled_ones():
    words, shapes, rendered = _context(_line_pdf())
    lines, printed = page_lines(words, shapes, rendered.width_pt, rendered.height_pt, {})
    assert len(lines) == 1 and sorted(lines[0].values) == list(range(2000, 2011))
    assert abs(lines[0].values[2003] - 14) < 0.2
    raw = _table([(2000, 10), (2005, 20), (2010, 30)])
    out = densify_raw(raw, lines, printed, {})
    assert out is not None
    assert out.count("<tr>") == 12 and out.startswith(raw[: raw.index("<tr><td>2000")])
    years = [int(y) for y in re.findall(r"<tr><td>(\d{4})</td>", out)]
    assert years == list(range(2000, 2011))
    assert "<tr><td>2000</td><td>10</td></tr>" in out and "<tr><td>2003</td><td>14</td></tr>" in out


def test_tables_it_cannot_bind_or_should_not_extend_are_kept():
    words, shapes, rendered = _context(_line_pdf())
    lines, printed = page_lines(words, shapes, rendered.width_pt, rendered.height_pt, {})
    assert densify_raw(_table([(2000, 40), (2005, 2), (2010, 33)]), lines, printed, {}) is None  # values disagree
    assert (
        densify_raw(_table([(y, v) for y, v in zip(range(2000, 2011), YEARLY, strict=True)]), lines, printed, {})
        is None
    )
    assert densify_raw(_table([(1990, 10), (1995, 20), (2000, 30)]), lines, printed, {}) is None  # years not drawn
    two_cols = (
        "<table><tr><th>Year</th><th>A</th><th>B</th></tr>"
        + "".join(
            f"<tr><td>{y}</td><td>{a}</td><td>{b}</td></tr>"
            for y, a, b in ((2000, 10, 5), (2005, 20, 9), (2010, 30, 1))
        )
        + "</table>"
    )
    assert densify_raw(two_cols, lines, printed, {}) is None  # a column no drawn line stands for


def test_numbers_printed_on_the_page_are_left_alone():
    labels = [(100 + 150 * i, 100 + 5 * v + 6, 7, str(v)) for i, v in enumerate((10, 20, 30))]
    words, shapes, rendered = _context(_line_pdf(extra_texts=labels))
    lines, printed = page_lines(words, shapes, rendered.width_pt, rendered.height_pt, {})
    assert lines and {10.0, 20.0, 30.0} <= printed
    assert densify_raw(_table([(2000, 10), (2005, 20), (2010, 30)]), lines, printed, {}) is None


def test_lines_not_drawn_one_vertex_a_year_are_not_yearly():
    monthly = [10 + (i % 7) for i in range(121)]  # 12 vertices a year
    words, shapes, rendered = _context(_line_pdf(monthly, step=2.5))
    assert page_lines(words, shapes, rendered.width_pt, rendered.height_pt, {})[0] == []


def test_page_candidate_and_option():
    pdf = _line_pdf()
    words, shapes, rendered = _context(pdf)
    page = parse_page(_table([(2000, 10), (2005, 20), (2010, 30)]))
    page.width, page.height = rendered.width_pt, rendered.height_pt
    assert densify_tables(page, words, shapes, {}) == 8
    region = next(r for r in page.regions if r.kind == "table")
    assert region.chosen().reader == "fix.charts.dense" and region.candidates[0].raw.count("<tr>") == 4


def test_the_pipeline_step_is_opt_in_and_a_failure_keeps_the_reading(monkeypatch):
    from docparse import pipeline
    from docparse.fixes import charts_dense

    pdf = _line_pdf()
    rendered = render_pages(pdf)[0]
    page = parse_page(_table([(2000, 10), (2005, 20), (2010, 30)]))
    page.width, page.height = rendered.width_pt, rendered.height_pt
    region = next(r for r in page.regions if r.kind == "table")
    reading = region.selected
    pipeline._densify_charts(page, rendered, pdf, 0, {})
    assert len(region.candidates) == 1 and region.selected == reading

    def broken(page, words, shapes, opts):
        densify_tables(page, words, shapes, opts)
        raise ValueError("odd geometry")

    monkeypatch.setattr(charts_dense, "densify_tables", broken)
    pipeline._densify_charts(page, rendered, pdf, 0, {"densify": True})
    assert region.selected == reading and page.findings[-1].check == "charts.dense"
