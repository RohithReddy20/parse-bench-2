"""OTSL table markup to HTML. Pure Python, no dependencies: it runs on the Mac and on the Colab VM.

OTSL writes a table as a rectangular grid of tokens, one per grid slot, rows ended by `<nl>`:

    <fcel>  a cell with content         <ched>  a column header cell
    <ecel>  an empty cell               <rhed>  a row header cell
    <lcel>  merged into the cell left   <srow>  a section row cell
    <ucel>  merged into the cell above  <xcel>  merged into the cell above and left (inside a 2-D span)

Two dialects are read:

    granite-vision-5.0 `<tables_otsl>`   [<otsl><ched>a<ched>b<nl><fcel>1<fcel>2<nl></otsl>, <otsl>...</otsl>]
    DocLang / DocTags tables             the same tokens, also written self-closing (`<fcel/>`), with location
                                         tokens (`<loc_12>`) that are dropped

The HTML is always rectangular: short rows are padded with empty cells, and a merge token with nothing to
merge into becomes an empty cell.
"""

from __future__ import annotations

import html
import re

CONTENT = ("fcel", "ched", "rhed", "srow", "ecel")
MERGE = ("lcel", "ucel", "xcel")
_TOKEN = re.compile(r"<\s*(fcel|ecel|lcel|ucel|xcel|ched|rhed|srow|nl)\s*/?\s*>", re.I)
_TABLE = re.compile(r"<\s*otsl\s*>(.*?)(?:<\s*/\s*otsl\s*>|\Z)", re.I | re.S)
_LOC = re.compile(r"<\s*loc_\d+\s*/?\s*>", re.I)
_OTHER_TAG = re.compile(r"</?\s*[a-z_][a-z0-9_]*\s*/?>", re.I)

Grid = list[list[tuple[str, str]]]


def split_tables(text: str) -> list[str]:
    """The body of every `<otsl>...</otsl>` block; the whole text when it holds bare cell tokens only. A block
    cut off before its closing tag is kept."""
    bodies = [m.group(1) for m in _TABLE.finditer(text)]
    if not bodies and _TOKEN.search(text):
        bodies = [text]
    return [b for b in bodies if _TOKEN.search(b)]


def parse_grid(body: str) -> Grid:
    """Rows of (token, text). Text is what follows a cell token up to the next token."""
    body = _LOC.sub("", body)
    rows: Grid = [[]]
    pos, tag = 0, None
    for m in _TOKEN.finditer(body):
        if tag is not None:
            rows[-1][-1] = (tag, _clean(body[pos : m.start()]))
        tag = m.group(1).lower()
        pos = m.end()
        if tag == "nl":
            rows.append([])
            tag = None
        else:
            rows[-1].append((tag, ""))
    if tag is not None:
        rows[-1][-1] = (tag, _clean(body[pos:]))
    rows = [r for r in rows if r]
    width = max((len(r) for r in rows), default=0)
    return [r + [("ecel", "")] * (width - len(r)) for r in rows]


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", _OTHER_TAG.sub(" ", text)).strip()


def _spans(grid: Grid) -> dict[tuple[int, int], tuple[int, int]]:
    """(row, col) of every real cell -> (rowspan, colspan). A span grows right over `lcel` and down over `ucel`,
    and is kept only as far as the whole rectangle is made of merge tokens."""
    n_rows, n_cols = len(grid), len(grid[0]) if grid else 0
    spans: dict[tuple[int, int], tuple[int, int]] = {}
    taken: set[tuple[int, int]] = set()
    for r in range(n_rows):
        for c in range(n_cols):
            if grid[r][c][0] not in CONTENT:
                continue
            cs = 1
            while c + cs < n_cols and grid[r][c + cs][0] == "lcel" and (r, c + cs) not in taken:
                cs += 1
            rs = 1
            while r + rs < n_rows and grid[r + rs][c][0] == "ucel" and (r + rs, c) not in taken:
                inner = [(r + rs, c + k) for k in range(1, cs)]
                if any(grid[i][j][0] not in ("xcel", "ucel", "lcel") or (i, j) in taken for i, j in inner):
                    break
                rs += 1
            spans[(r, c)] = (rs, cs)
            taken.update((r + i, c + j) for i in range(rs) for j in range(cs))
    for r in range(n_rows):  # merge tokens nothing claimed: empty cells
        for c in range(n_cols):
            if (r, c) not in taken:
                spans[(r, c)] = (1, 1)
                taken.add((r, c))
    return spans


def grid_to_html(grid: Grid) -> str:
    if not grid:
        return ""
    spans = _spans(grid)
    head_rows = 0
    for row in grid:
        if all(tag in ("ched", "lcel", "ucel", "xcel") for tag, _ in row) and any(tag == "ched" for tag, _ in row):
            head_rows += 1
        else:
            break
    # a header cell must not span out of the header block
    for (r, _c), (rs, _cs) in spans.items():
        if r < head_rows:
            head_rows = max(head_rows, r + rs)
    head_rows = min(head_rows, len(grid))

    def row_html(r: int) -> str:
        cells = []
        for c in range(len(grid[r])):
            if (r, c) not in spans:
                continue
            tag, text = grid[r][c]
            if tag in MERGE:
                tag, text = "ecel", ""
            rs, cs = spans[(r, c)]
            name = "th" if tag in ("ched", "rhed") or r < head_rows else "td"
            attrs = (f' rowspan="{rs}"' if rs > 1 else "") + (f' colspan="{cs}"' if cs > 1 else "")
            cells.append(f"<{name}{attrs}>{html.escape(text, quote=False)}</{name}>")
        return "<tr>" + "".join(cells) + "</tr>"

    out = ["<table>"]
    if head_rows:
        out += ["<thead>", *(row_html(r) for r in range(head_rows)), "</thead>"]
    if head_rows < len(grid):
        out += ["<tbody>", *(row_html(r) for r in range(head_rows, len(grid))), "</tbody>"]
    out.append("</table>")
    return "\n".join(out)


def otsl_to_html(text: str) -> list[str]:
    """One HTML table per OTSL table in a model output."""
    return [h for body in split_tables(text) if (h := grid_to_html(parse_grid(body)))]


def is_rectangular(table_html: str) -> bool:
    """Do all rows of an HTML table have the same width once spans are expanded? (A check for the tests and
    for the bake-off report.)"""
    rows = re.findall(r"<tr>(.*?)</tr>", table_html, flags=re.S)
    occupied: dict[tuple[int, int], bool] = {}
    for r, row in enumerate(rows):
        c = 0
        for m in re.finditer(r"<t[hd]([^>]*)>", row):
            rs = int((re.search(r'rowspan="(\d+)"', m.group(1)) or [0, 1])[1])
            cs = int((re.search(r'colspan="(\d+)"', m.group(1)) or [0, 1])[1])
            while (r, c) in occupied:
                c += 1
            for i in range(rs):
                for j in range(cs):
                    if (r + i, c + j) in occupied:
                        return False
                    occupied[(r + i, c + j)] = True
            c += cs
    if not occupied:
        return False
    n_rows = max(r for r, _ in occupied) + 1
    widths = {sum(1 for (r, _c) in occupied if r == i) for i in range(n_rows)}
    return len(widths) == 1 and n_rows == len(rows)


def tables_markdown(outputs: list[str]) -> str:
    """Page Markdown for a table page read crop by crop: every table of every crop, in order."""
    tables = [t for out in outputs for t in otsl_to_html(out)]
    return "\n\n".join(tables)
