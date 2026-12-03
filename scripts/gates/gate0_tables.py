"""Gate 0B: a deterministic structural failure detector for parsed tables (`VC-Gate`).

Inputs are the page's own parse (the HTML tables in its Markdown) and, on born-digital pages, the PDF text
layer. No reference, no score and no benchmark-specific rule or pattern is used: every check is a statement
about table geometry that holds for any document.

    R1 uneven_rows        rows of unequal width once rowspan / colspan are expanded
    R2 column_band        cells whose PDF words sit inside another column's x-band (born-digital only)
    R3 side_by_side       one table whose header repeats left and right of a wide vertical gutter
    R4 repeated_header    the header row appears again further down the table (stacked sub-tables merged)
    R5 flat_header        a multi-level header written without colspan: header cells joined with <br>, or
                          PDF header phrases that span several body columns
    R6 truncated          cut-off or looping output, or row / word counts far from the PDF's

A cell is located on the page through its "anchor" tokens: tokens that occur exactly once in the PDF text
layer and exactly once in the page's tables.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from html.parser import HTMLParser

from common import PtWord

MIN_COL_ANCHORS = 3  # a column needs this many located cells before it has a band
BAND_PAD = 3.0  # points


@dataclass
class Cell:
    text: str
    rowspan: int
    colspan: int
    header: bool  # <th>, or inside <thead>
    breaks: int  # <br> inside the cell
    row: int = 0
    col: int = 0


@dataclass
class Table:
    rows: list[list[Cell]] = field(default_factory=list)
    closed: bool = False
    grid: dict[tuple[int, int], Cell] = field(default_factory=dict)
    n_rows: int = 0
    n_cols: int = 0
    widths: list[int] = field(default_factory=list)


class _Tables(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[Table] = []
        self.stack: list[Table] = []
        self.cell: Cell | None = None
        self.in_head = 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "table":
            t = Table()
            self.tables.append(t)
            self.stack.append(t)
            self.cell = None
        elif not self.stack:
            return
        elif tag == "thead":
            self.in_head += 1
        elif tag == "tr":
            self.stack[-1].rows.append([])
            self.cell = None
        elif tag in ("td", "th"):
            if not self.stack[-1].rows:
                self.stack[-1].rows.append([])

            def span(name: str) -> int:
                try:
                    return max(1, min(int(a.get(name) or 1), 200))
                except ValueError:
                    return 1

            self.cell = Cell("", span("rowspan"), span("colspan"), tag == "th" or self.in_head > 0, 0)
            self.stack[-1].rows[-1].append(self.cell)
        elif tag == "br" and self.cell is not None:
            self.cell.breaks += 1
            self.cell.text += "\n"

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag):
        if tag == "table" and self.stack:
            self.stack.pop().closed = True
            self.cell = None
        elif tag == "thead":
            self.in_head = max(0, self.in_head - 1)
        elif tag in ("td", "th", "tr"):
            self.cell = None

    def handle_data(self, data):
        if self.cell is not None and self.stack:
            self.cell.text += data


def parse_tables(markdown: str) -> list[Table]:
    p = _Tables()
    p.feed(markdown)
    p.close()
    out = []
    for t in p.tables:
        t.rows = [r for r in t.rows if r]
        if t.rows:
            _layout(t)
            out.append(t)
    return out


def _layout(t: Table) -> None:
    """Place every cell on the grid, expanding spans; `widths` is the number of occupied slots per grid row."""
    occ: dict[tuple[int, int], Cell] = {}
    for r, row in enumerate(t.rows):
        c = 0
        for cell in row:
            while (r, c) in occ:
                c += 1
            cell.row, cell.col = r, c
            for dr in range(cell.rowspan):
                for dc in range(cell.colspan):
                    occ.setdefault((r + dr, c + dc), cell)
            c += cell.colspan
    t.grid = occ
    t.n_rows = max((r for r, _ in occ), default=-1) + 1
    t.n_cols = max((c for _, c in occ), default=-1) + 1
    per_row = Counter(r for r, _ in occ)
    t.widths = [per_row.get(r, 0) for r in range(t.n_rows)]


# --------------------------------------------------------------------------- text and anchors

_TOKEN = re.compile(r"[^\W_]+(?:[.,'’/:\-][^\W_]+)*", re.UNICODE)


def tokens(text: str) -> list[str]:
    return [m.group(0).casefold() for m in _TOKEN.finditer(text)]


def _norm(text: str) -> str:
    return " ".join(tokens(text))


def _numeric(text: str) -> bool:
    t = re.sub(r"[\s$€£¥%.,()\-−–+]", "", text)
    return t.isdigit() if t else True


@dataclass
class Located:
    """What the text layer says about where one table's cells are."""

    cell_box: dict[int, tuple[float, float, float, float]]  # id(cell) -> union box of its anchor words
    bands: dict[int, tuple[float, float]]  # column -> (x0, x1)
    n_located: int


def locate(table: Table, table_tokens: Counter, word_index: dict[str, list[PtWord]]) -> Located:
    boxes: dict[int, tuple[float, float, float, float]] = {}
    for row in table.rows:
        for cell in row:
            hits = [
                word_index[tok][0]
                for tok in tokens(cell.text)
                if table_tokens[tok] == 1 and len(word_index.get(tok, ())) == 1 and len(tok) >= 2
            ]
            if hits:
                boxes[id(cell)] = (
                    min(w.x0 for w in hits),
                    min(w.y0 for w in hits),
                    max(w.x1 for w in hits),
                    max(w.y1 for w in hits),
                )
    by_col: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for row in table.rows:
        for cell in row:
            if cell.colspan == 1 and id(cell) in boxes:
                b = boxes[id(cell)]
                by_col[cell.col].append((b[0], b[2]))
    bands = {}
    for col, spans in by_col.items():
        if len(spans) >= MIN_COL_ANCHORS:
            x0s = sorted(s[0] for s in spans)
            x1s = sorted(s[1] for s in spans)
            k = len(spans) // 10
            bands[col] = (x0s[k], x1s[-1 - k])
    return Located(boxes, bands, len(boxes))


# --------------------------------------------------------------------------- the rules


def r1_uneven_rows(tables: list[Table]) -> bool:
    return any(len(set(t.widths)) > 1 for t in tables)


def r2_column_band(table: Table, loc: Located) -> bool:
    """Located cells lying inside another column's band and outside their own; or bands out of order."""
    bands = loc.bands
    if len(bands) < 2:
        return False
    cols = sorted(bands)
    order_breaks = sum(
        1
        for a, b in zip(cols, cols[1:], strict=False)
        if (bands[a][0] + bands[a][1]) / 2 >= (bands[b][0] + bands[b][1]) / 2
    )
    wrong = checked = 0
    for row in table.rows:
        for cell in row:
            box = loc.cell_box.get(id(cell))
            if box is None or cell.colspan != 1 or cell.col not in bands:
                continue
            checked += 1
            cx = (box[0] + box[2]) / 2
            own = bands[cell.col]
            if own[0] - BAND_PAD <= cx <= own[1] + BAND_PAD:
                continue
            if any(bands[c][0] <= cx <= bands[c][1] for c in cols if c != cell.col):
                wrong += 1
    return order_breaks > 0 or (wrong >= 2 and wrong >= 0.03 * checked)


def _header_rows(table: Table) -> int:
    """Leading rows made only of header cells (at least 1, at most half the table)."""
    n = 0
    for row in table.rows:
        if all(c.header for c in row):
            n += 1
        else:
            break
    return max(1, min(n, max(1, len(table.rows) // 2)))


def _row_key(table: Table, r: int) -> tuple[str, ...]:
    return tuple(_norm(table.grid[(r, c)].text) if (r, c) in table.grid else "" for c in range(table.n_cols))


def r3_side_by_side(table: Table, loc: Located | None) -> bool:
    """The header row is the same sequence twice (A B C | A B C). With a text layer, the two halves must also
    be separated by a gutter wider than the other column gaps."""
    n = table.n_cols
    if n < 4 or n % 2:
        return False
    key = _row_key(table, 0)
    half = n // 2
    left, right = key[:half], key[half:]
    if left != right or sum(1 for k in left if k and not _numeric(k)) < 2:
        return False
    if loc is None or len(loc.bands) < n - 1:
        return True
    cols = sorted(loc.bands)
    gaps = {b: loc.bands[b][0] - loc.bands[a][1] for a, b in zip(cols, cols[1:], strict=False) if b == a + 1}
    if half not in gaps or len(gaps) < 3:
        return True
    others = [g for c, g in gaps.items() if c != half]
    return gaps[half] > 1.5 * max(statistics.median(others), 1.0)


def r4_repeated_header(table: Table) -> bool:
    """A header row's text appears again as a later row."""
    h = _header_rows(table)
    heads = set()
    for r in range(h):
        key = _row_key(table, r)
        named = [k for k in key if k and not _numeric(k)]
        if len(named) >= 2 and len(set(named)) >= 2:
            heads.add(key)
    if not heads:
        return False
    return any(_row_key(table, r) in heads for r in range(h + 1, table.n_rows))


def r5_flat_header_output(table: Table) -> bool:
    """No header cell spans columns, yet neighbouring header cells start (or end) with the same <br> segment:
    a spanning header copied into each of its columns."""
    h = _header_rows(table)
    head = [c for row in table.rows[:h] for c in row]
    if table.n_cols < 3 or any(c.colspan > 1 for c in head):
        return False
    first = table.rows[0]
    split = [[_norm(s) for s in c.text.split("\n")] for c in first]
    pairs = 0
    for a, b in zip(split, split[1:], strict=False):
        if len(a) >= 2 and len(b) >= 2 and a != b:
            if (a[0] and a[0] == b[0] and not _numeric(a[0])) or (a[-1] and a[-1] == b[-1] and not _numeric(a[-1])):
                pairs += 1
    return pairs >= 1


def _phrases(words: list[PtWord]) -> list[tuple[float, float, float, float]]:
    """Words joined into phrases along one line while the gap is under one line height."""
    out: list[list[float]] = []
    for w in sorted(words, key=lambda w: (round(w.cy / 3), w.x0)):
        if out and abs(w.cy - (out[-1][1] + out[-1][3]) / 2) <= 0.5 * w.h and w.x0 - out[-1][2] <= 1.0 * w.h:
            last = out[-1]
            last[1], last[2], last[3] = min(last[1], w.y0), max(last[2], w.x1), max(last[3], w.y1)
        else:
            out.append([w.x0, w.y0, w.x1, w.y1])
    return [tuple(p) for p in out]


def r5_flat_header_pdf(table: Table, loc: Located, words: list[PtWord]) -> bool:
    """No header cell spans columns in the parse, but the page prints a phrase above the body that covers two
    or more of the table's columns without covering the whole table."""
    h = _header_rows(table)
    if table.n_cols < 3 or len(loc.bands) < 3:
        return False
    if any(c.colspan > 1 for row in table.rows[:h] for c in row):
        return False
    body = [loc.cell_box[id(c)] for row in table.rows[h:] for c in row if id(c) in loc.cell_box]
    head = [loc.cell_box[id(c)] for row in table.rows[:h] for c in row if id(c) in loc.cell_box]
    if len(body) < 4 or not head:
        return False
    body_top = min(b[1] for b in body)
    head_top = min(b[1] for b in head)
    line = statistics.median(b[3] - b[1] for b in body)
    cols = sorted(loc.bands)
    left, right = loc.bands[cols[0]][0], loc.bands[cols[-1]][1]
    zone = [w for w in words if head_top - 2.5 * line <= w.cy < body_top - 0.2 * line and left - 5 <= w.cx <= right + 5]
    for x0, _y0, x1, _y1 in _phrases(zone):
        covered = [c for c in cols if x0 <= (loc.bands[c][0] + loc.bands[c][1]) / 2 <= x1]
        between = [
            (a, b)
            for a, b in zip(cols, cols[1:], strict=False)
            if loc.bands[a][1] < (x0 + x1) / 2 < loc.bands[b][0] and x1 - x0 < loc.bands[b][1] - loc.bands[a][0]
        ]
        if (2 <= len(covered) < len(cols)) or (between and len(covered) == 0 and x0 > left and x1 < right):
            return True
    return False


def _loops(table: Table) -> bool:
    run = best = 1
    prev = None
    for r in range(table.n_rows):
        key = _row_key(table, r)
        if key == prev and any(key):
            run += 1
            best = max(best, run)
        else:
            run = 1
        prev = key
    return best >= 6


def r6_truncated_output(markdown: str, tables: list[Table]) -> bool:
    opened = len(re.findall(r"<table\b", markdown, flags=re.I))
    closed = len(re.findall(r"</table>", markdown, flags=re.I))
    return opened != closed or any(not t.closed for t in tables) or any(_loops(t) for t in tables)


def r6_counts_vs_pdf(markdown: str, tables: list[Table], located: list[Located], words: list[PtWord]) -> dict:
    """Word coverage both ways, and table rows against the PDF's text lines inside each located table."""
    pdf = Counter(t for w in words for t in tokens(w.text) if len(t) >= 2)
    out = Counter(t for t in tokens(re.sub(r"<[^>]+>", " ", markdown)) if len(t) >= 2)
    n_pdf, n_out = sum(pdf.values()), sum(out.values())
    missing = sum((pdf - out).values()) / n_pdf if n_pdf else 0.0
    extra = sum((out - pdf).values()) / n_out if n_out else 0.0
    row_ratio = None
    rows = lines = 0
    for t, loc in zip(tables, located, strict=True):
        if loc.n_located < 6:
            continue
        boxes = list(loc.cell_box.values())
        x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
        x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
        inside = sorted(w.cy for w in words if x0 - 2 <= w.cx <= x1 + 2 and y0 - 2 <= w.cy <= y1 + 2)
        if not inside:
            continue
        h = statistics.median(w.h for w in words) or 8.0
        n = 1 + sum(1 for a, b in zip(inside, inside[1:], strict=False) if b - a > 0.6 * h)
        rows += t.n_rows
        lines += n
    if lines:
        row_ratio = rows / lines
    return {"missing": missing, "extra": extra, "row_ratio": row_ratio}


RULES = (
    "R1_uneven_rows",
    "R2_column_band",
    "R3_side_by_side",
    "R4_repeated_header",
    "R5a_flat_header_output",
    "R5b_flat_header_pdf",
    "R6a_truncated_output",
    "R6b_counts_vs_pdf",
)
# the six checks of the gate, each the union of its parts
GROUPS = {
    "R1": ("R1_uneven_rows",),
    "R2": ("R2_column_band",),
    "R3": ("R3_side_by_side",),
    "R4": ("R4_repeated_header",),
    "R5": ("R5a_flat_header_output", "R5b_flat_header_pdf"),
    "R6": ("R6a_truncated_output", "R6b_counts_vs_pdf"),
}


def check_page(markdown: str, words: list[PtWord] | None) -> dict:
    """Run every rule on one page. `words` is None when the page has no usable text layer."""
    tables = parse_tables(markdown)
    flags = dict.fromkeys(RULES, False)
    detail: dict = {"tables": len(tables), "text_layer": words is not None}
    if not tables:
        flags["R6a_truncated_output"] = True  # a table page whose parse holds no table at all
        detail["no_table"] = True
        return {"flags": flags, "detail": detail}
    flags["R1_uneven_rows"] = r1_uneven_rows(tables)
    flags["R4_repeated_header"] = any(r4_repeated_header(t) for t in tables)
    flags["R5a_flat_header_output"] = any(r5_flat_header_output(t) for t in tables)
    flags["R6a_truncated_output"] = r6_truncated_output(markdown, tables)
    located: list[Located] = []
    if words is not None:
        index: dict[str, list[PtWord]] = defaultdict(list)
        for w in words:
            for tok in tokens(w.text):
                index[tok].append(w)
        table_tokens = Counter(tok for t in tables for row in t.rows for c in row for tok in tokens(c.text))
        located = [locate(t, table_tokens, index) for t in tables]
        pairs = list(zip(tables, located, strict=True))
        flags["R2_column_band"] = any(r2_column_band(t, loc) for t, loc in pairs)
        flags["R5b_flat_header_pdf"] = any(r5_flat_header_pdf(t, loc, words) for t, loc in pairs)
        counts = r6_counts_vs_pdf(markdown, tables, located, words)
        detail.update(counts)
        ratio = counts["row_ratio"]
        flags["R6b_counts_vs_pdf"] = (
            counts["missing"] > 0.25 or counts["extra"] > 0.35 or (ratio is not None and ratio > 1.6)
        )
    flags["R3_side_by_side"] = any(r3_side_by_side(t, located[i] if located else None) for i, t in enumerate(tables))
    return {"flags": flags, "detail": detail}
