"""Every point of a born-digital line chart, where its table lists only the labelled years.

A line drawn from yearly data is a polyline with one vertex per year. A reader that writes the chart as a table
often samples it at the labelled ticks (every fifth year, say) and drops the years between them. On a born-digital
page the polyline is a path object and the year axis is printed as numeric labels, so every vertex can be read:

1. Year axes are horizontal numeric tick-label axes (`charts_geometry.find_axes`) under a plot with a vertical
   value axis (`charts.zones`). A drawn line is a yearly series when its vertices are evenly spaced one year
   apart on that axis (within `dense_tol` of a year), and each vertex is then given the whole year it sits
   closest to as a run (`y0 + i`, `y0` fitted over all the vertices, so labels printed a little off their
   points do not shift the run).
2. A table qualifies when it has one label column of whole, strictly ordered years with gaps between them, and
   value cells that are plain numbers. Each of its value columns must bind to a different drawn yearly line by
   its values at the table's own years (`charts.bind`: agreement and correlation with the reading); a table
   with any value column left unbound is left as it is.
3. A row is added for every year all the bound lines draw that the table lacks, with each line's value at that
   vertex, printed like the column's own numbers. The table's rows stay byte for byte (the reader's values are
   kept; measured values only fill the years it left out).

A table whose numbers are printed on the page (a text table beside the chart, or a chart with data labels at its
points) is not touched: rows the page does not print would be invented text there.

Options (`chart_options`): densify (off), dense_tol (0.15), wide_ticks (off: tick labels such as ".2" and "$100B"
are read too), plus `agree` / `agree_tol` / `coverage` of the binding and `lost` / `zero_reach` (`charts.py`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from docparse.core.ir import Candidate, Page, Provenance
from docparse.fixes.charts import Measured, Unit, _decimals, _vertices, bind, printed_words, zones
from docparse.fixes.charts_geometry import Axis, find_axes, find_marks, snap_axis
from docparse.fixes.charts_table import Cell, Number, format_number, number_of, parse_cells
from docparse.pdf.graphics import Shape

READER = "fix.charts.dense"

_ROW = re.compile(r"<tr\b[^>]*>.*?</tr\s*>", re.IGNORECASE | re.DOTALL)
_YEAR = re.compile(r"(1[89]\d\d|20\d\d|2100)")
_MIN_VERTICES = 4


@dataclass
class YearLine:
    """A drawn line read as a yearly series: value per whole year, on its value axis."""

    key: tuple
    axis: Axis
    values: dict[int, float]


def yearly_lines(zs: list, tol: float = 0.15) -> list[YearLine]:
    """The drawn lines of the zones whose vertices fall one year apart on the year axis under the plot."""
    out: list[YearLine] = []
    seen: set[tuple[tuple, int]] = set()
    for z in zs:
        cat: Axis | None = z.cat_axis
        if cat is None or z.axis.orient != "v" or cat.log:
            continue
        for ln in z.lines:
            pts = sorted(_vertices(ln.points))
            if len(pts) < _MIN_VERTICES:
                continue
            years = [cat.value(x) for x, _ in pts]
            n = len(years)
            mid = (n - 1) / 2
            slope = sum((i - mid) * y for i, y in enumerate(years)) / sum((i - mid) ** 2 for i in range(n))
            centre = sum(years) / n
            if abs(slope - 1.0) > tol:
                continue  # not one vertex per year (monthly data, a smoothed curve, a step line)
            if any(abs(y - (centre + slope * (i - mid))) > 0.35 * slope for i, y in enumerate(years)):
                continue  # unevenly spaced vertices (gaps, a curve with extra points)
            y0 = round(centre - mid)  # the whole years the run covers, anchored at its middle
            key = ("line", ln.color, round(pts[0][0], 1), round(pts[0][1], 1))  # the drawn line: it binds once
            if (key, id(z.axis)) in seen:  # one reading per value axis (a line may be read on a left or right axis)
                continue
            seen.add((key, id(z.axis)))
            out.append(YearLine(key, z.axis, {y0 + i: z.axis.value(y) for i, (_, y) in enumerate(pts)}))
    return out


@dataclass
class _Table:
    rows: list[tuple[int, int]]  # spans of the body rows in the raw table, in order
    years: list[int]
    label_cells: list[Cell]
    columns: list[list[tuple[Cell, Number]]]  # per value column, per body row


def _year_table(raw: str) -> _Table | None:
    """A table with header rows, then body rows of one year label and plain numbers (no spans)."""
    cells = parse_cells(raw)
    if not cells:
        return None
    rows = list(_ROW.finditer(raw))
    by_row: dict[int, list[Cell]] = {}
    for c in cells:
        by_row.setdefault(c.row, []).append(c)
    if len(by_row) != len(rows):
        return None
    hdr = 0
    while hdr < len(rows) and all(c.th for c in by_row.get(hdr, [])):
        hdr += 1
    body = list(range(hdr, len(rows)))
    if len(body) < 3:
        return None
    width = len(by_row[body[0]])
    if width < 2 or any(len(by_row[r]) != width for r in body):
        return None
    years: list[int] = []
    labels: list[Cell] = []
    columns: list[list[tuple[Cell, Number]]] = [[] for _ in range(width - 1)]
    for r in body:
        row = sorted(by_row[r], key=lambda c: c.col)
        if any(c.rowspan > 1 or c.colspan > 1 for c in row):
            return None
        m = _YEAR.fullmatch(row[0].text)
        if not m:
            return None
        years.append(int(m.group(1)))
        labels.append(row[0])
        for j, c in enumerate(row[1:]):
            num = None if c.th else number_of(raw, c)
            if num is None:
                return None
            columns[j].append((c, num))
    steps = [b - a for a, b in zip(years, years[1:], strict=False)]
    if not (all(s > 0 for s in steps) or all(s < 0 for s in steps)) or all(abs(s) == 1 for s in steps):
        return None  # not ordered, or already every year
    return _Table([(rows[r].start(), rows[r].end()) for r in body], years, labels, columns)


def _printed(t: _Table, printed: set[float]) -> bool:
    """Most of the table's numbers are printed on the page outside the tick labels (a text table, data labels)."""
    nums = [n.value for col in t.columns for _, n in col]
    return bool(nums) and sum(v in printed for v in nums) >= 0.5 * len(nums)


def _row_html(raw: str, span: tuple[int, int], label: Cell, cells: list[tuple[Cell, Number]], year: int,
              values: list[str]) -> str:  # fmt: skip
    """A template row of the table with its year and numbers replaced."""
    start = span[0]
    edits = [((label.start - start, label.end - start), str(year))]
    for (_c, num), text in zip(cells, values, strict=True):
        edits.append(((num.span[0] - start, num.span[1] - start), text))
    row = raw[span[0] : span[1]]
    for (a, b), text in sorted(edits, key=lambda e: e[0][0], reverse=True):
        row = row[:a] + text + row[b:]
    return row


def densify_raw(raw: str, lines: list[YearLine], printed: set[float], opts: dict) -> str | None:
    """The table with a row for every year its bound yearly lines draw and it lacks; None when nothing changes.
    `printed`: the numbers the page prints outside its tick labels."""
    t = _year_table(raw)
    if t is None or not lines or _printed(t, printed):
        return None
    cats = [str(y) for y in t.years]
    units = [Unit(f"c{j}", cats, [c for c, _ in col], [n for _, n in col]) for j, col in enumerate(t.columns)]
    cands = [Measured(ln.key, ln.axis, [ln.values.get(y) for y in t.years]) for ln in lines]
    pairs = bind([(u, cands) for u in units], opts)
    if len(pairs) != len(units):
        return None
    by_reading = {id(m): ln for m, ln in zip(cands, lines, strict=True)}
    bound = {u.name: by_reading[id(m)] for u, m in pairs}
    order = [bound[u.name] for u in units]
    common = set.intersection(*(set(ln.values) for ln in order))
    if not set(t.years) <= common:
        return None
    new = sorted(common - set(t.years), reverse=t.years[0] > t.years[-1])
    if not new:
        return None
    gaps = [raw[a[1] : b[0]] for a, b in zip(t.rows, t.rows[1:], strict=False)]
    if any(g.strip() for g in gaps):
        return None  # markup between the body rows (several bodies): left as it is
    rows = {y: raw[a:b] for y, (a, b) in zip(t.years, t.rows, strict=True)}
    for year in new:
        values = []
        for u, ln in zip(units, order, strict=True):
            like = next(n for n in u.nums if n is not None)
            values.append(format_number(ln.values[year], _decimals(ln.axis, u), like))
        rows[year] = _row_html(raw, t.rows[0], t.label_cells[0], [col[0] for col in t.columns], year, values)
    body = (gaps[0] if gaps else "").join(rows[y] for y in sorted(rows, reverse=t.years[0] > t.years[-1]))
    return raw[: t.rows[0][0]] + body + raw[t.rows[-1][1] :]


def page_lines(
    words: list, shapes: list[Shape], width: float, height: float, opts: dict
) -> tuple[list[YearLine], set[float]]:
    """The page's drawn yearly lines (empty without shapes or a year axis), and the numbers it prints outside
    its tick labels."""
    if not shapes:
        return [], set()
    marks = find_marks(shapes, width, height)
    if not marks.lines:
        return [], set()
    found = find_axes(words, years=True, lost=bool(opts.get("lost", False)), wide=bool(opts.get("wide_ticks", False)))
    axes = [snap_axis(a, marks) for a in found]
    if not any(a.orient == "h" for a in axes) or not any(a.orient == "v" for a in axes):
        return [], set()
    zs = zones(axes, marks, words, width, height, float(opts.get("zero_reach", 1.0)))
    lines = yearly_lines(zs, float(opts.get("dense_tol", 0.15)))
    return lines, {v for v, _, _, _ in printed_words(words, axes)} if lines else set()


def densify_tables(page: Page, words: list, shapes: list[Shape], opts: dict) -> int:
    """Add the dense candidate to every year table its drawn lines fill in; returns the number of rows added."""
    tables = [r for r in page.regions if r.kind == "table"]
    if not tables:
        return 0
    lines, printed = page_lines(words, shapes, page.width, page.height, opts)
    if not lines:
        return 0
    added = 0
    for region in tables:
        base = region.chosen()
        raw = densify_raw(base.raw, lines, printed, opts)
        if raw is None:
            continue
        n = len(_ROW.findall(raw)) - len(_ROW.findall(base.raw))
        cand = Candidate(
            id=f"{region.id}c{len(region.candidates)}",
            reader=READER,
            raw=raw,
            prov=[Provenance(source="pdf_drawing", ref="vector", detail=f"{n} rows")],
        )
        region.candidates.append(cand)
        region.selected = cand.id
        added += n
    return added
