"""Round-four table options: stacked (header cells the page prints over several lines)."""

from docparse.base.ocria_parse import parse_page
from docparse.fixes.tables import fix_tables
from docparse.pdf.render import render_pages
from docparse.write.markdown import write_page
from tests.pdfgen import make_pdf


def _page(texts):
    return render_pages(make_pdf([{"texts": [(x, y, 10, t) for x, y, t in texts]}]))[0]


def _fixed(md, rendered, options):
    page = parse_page(md)
    fix_tables(page, rendered, {"regrid": True, "regrid_wide": True, **options})
    return write_page(page)


def _row(*cells, tag="td"):
    return "<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>"


# --- stacked: a header printed over two lines, written one column short ------------------------------------------

XS = (72, 170, 200, 260, 320, 380)
BODY = [
    ("Zinc metal", "kt", "31.7", "29.0", "35.3", "96.0"),
    ("Lead metal", "kt", "7.5", "6.5", "14.8", "28.8"),
    ("Gold", "koz", "145", "144", "156", "445"),
]
QUARTERS = ("Q2", "Q3", "Q4", "H1")
YEARS = ("2024", "2024", "2024", "2025")


def _texts(title=True):
    texts = [(72, 760, "Production Q2 2024 to H1 2025")] if title else []
    texts += [(x, 715, t) for x, t in zip(XS[2:], QUARTERS, strict=True)]
    texts += [(x, 703, t) for x, t in zip(XS[2:], YEARS, strict=True)]
    for i, row in enumerate(BODY):
        texts += [(x, 680 - 15 * i, t) for x, t in zip(XS, row, strict=True)]
    return texts


HEAD = tuple(f"{q} {y}" for q, y in zip(QUARTERS, YEARS, strict=True))
SHORT = "<table>" + _row("", *HEAD, tag="th") + "".join(_row(*r) for r in BODY) + "</table>"
PLACED = "<table>" + _row("", "", *HEAD, tag="th") + "".join(_row(*r) for r in BODY) + "</table>"


def test_a_header_printed_over_two_lines_is_put_over_its_columns():
    rendered = _page(_texts(title=False))
    assert _fixed(SHORT, rendered, {"stacked": True}) == PLACED
    assert _fixed(SHORT, rendered, {}) == SHORT  # off by default


def test_a_title_saying_a_header_again_does_not_move_it():
    # "Q2 2024" also stands in the title line: the header's own cell is the one in line with the other cells
    rendered = _page(_texts(title=True))
    out = _fixed(SHORT, rendered, {"stacked": True})
    assert out == PLACED


def test_a_header_whose_cells_are_not_on_the_page_stays():
    md = (
        "<table>"
        + _row("", "Spring", "Summer", "Autumn", "Winter", tag="th")
        + "".join(_row(*r) for r in BODY)
        + "</table>"
    )
    assert _fixed(md, _page(_texts()), {"stacked": True}) == md


def test_a_full_width_header_is_left_alone():
    assert _fixed(PLACED, _page(_texts()), {"stacked": True}) == PLACED
