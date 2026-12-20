"""An arbiter for readings that disagree: a model that looks at the page and picks between the candidate readings,
shown to it in every order.

Two places in the pipeline end with two or three readings of the same thing and a rule that cannot see the page:

- tables: Chandra-OCR-2 and OCRia-1 read every page; on a page with tables the text layer often cannot say which
  reading's structure is right (a value one column off, a missing row, a header merged differently);
- charts: three independent reads of a chart by the larger model (Qwen) are voted cell by cell, but only when they
  agree on the table's structure; when they do not, the first read stands as it is.

Here the page (and a zoomed crop) and the candidates go to Qwen3.8-27B (`models.adapters.qwen_arbiter`). It is asked
once per cyclic order of the candidates (A/B and B/A for two), and a reading is switched only when every order names
the same candidate. A tie, SAME, a split vote, a missing answer or anything unparseable keeps what the pipeline
would have kept without the arbiter.

The triggers look only at the readings: the arbiter runs when they disagree on structure (table count, rows,
columns, merged cells) or on enough cells, never on near-identical readings. Nothing here looks at a file name, a
document type or a benchmark's wording.
"""

from __future__ import annotations

import difflib
import html
import io
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from docparse.fixes.chart_vote import _aligned, _cells, _value, fuse_reads
from docparse.fixes.charts_table import parse_cells
from docparse.models import calls as _calls
from docparse.models.adapters import qwen_arbiter
from docparse.models.adapters.qwen_tier2 import resolve_tier2_model

_TABLE = re.compile(r"<table\b.*?</table\s*>", re.DOTALL | re.IGNORECASE)
_TAG = re.compile(r"<[^>]+>")
_DASH = str.maketrans({"−": "-", "–": "-", "—": "-", " ": " "})
_EMPH = re.compile(r"(\*\*|__|\*|`)")
_DIGIT = re.compile(r"\d")
_BBOX_DIV = re.compile(
    r"""<div\b[^>]*?data-bbox\s*=\s*["'](\d+)\s+(\d+)\s+(\d+)\s+(\d+)["'][^>]*?data-label\s*=\s*["']Table["']""",
    re.IGNORECASE,
)
_BBOX_DIV_REV = re.compile(
    r"""<div\b[^>]*?data-label\s*=\s*["']Table["'][^>]*?data-bbox\s*=\s*["'](\d+)\s+(\d+)\s+(\d+)\s+(\d+)["']""",
    re.IGNORECASE,
)

MAX_DIFFERENCES = 12  # lines of precomputed differences shown to the model
MAX_CELL_CHARS = 40  # characters of a cell quoted in a difference line
MIN_SHARE = 0.25  # tables fire when this share of their grid positions differ ...
MIN_CELL_DIFFS = 3  # ... and at least this many
CROP_PAD = 0.02  # share of the page added around the union of the table boxes
CROP_MAX_SHARE = 0.6  # a crop covering more of the page than this adds nothing to the page image


# ---------------------------------------------------------------------------------------------------- tables


def norm_cell(text: str) -> str:
    """A cell's text for comparison: no tags, entities, emphasis marks, dash variants or whitespace; casefolded."""
    text = html.unescape(_TAG.sub(" ", text)).translate(_DASH)
    return "".join(_EMPH.sub("", text).split()).casefold()


@dataclass(frozen=True)
class Grid:
    """One HTML table on the grid its rowspan / colspan give."""

    cells: tuple[tuple[int, int, int, int, bool, str], ...]  # (row, col, rowspan, colspan, th, text) as written
    n_rows: int
    n_cols: int

    def spans(self) -> frozenset[tuple[int, int, int, int]]:
        return frozenset((r, c, rs, cs) for r, c, rs, cs, _, _ in self.cells if rs > 1 or cs > 1)

    def expanded(self) -> list[list[str]]:
        """Normalised text at every grid position (a merged cell repeats in every position it covers)."""
        out = [["" for _ in range(self.n_cols)] for _ in range(self.n_rows)]
        for r, c, rs, cs, _, text in self.cells:
            key = norm_cell(text)
            for dr in range(rs):
                for dc in range(cs):
                    if r + dr < self.n_rows and c + dc < self.n_cols:
                        out[r + dr][c + dc] = key
        return out

    def row_texts(self) -> list[list[str]]:
        """The cells of each row as written (origin cells only), for quoting."""
        rows: list[list[str]] = [[] for _ in range(self.n_rows)]
        for r, _, _, _, _, text in self.cells:
            rows[r].append(text)
        return rows

    def compact(self) -> str:
        """The table as minimal HTML, one row per line: only rowspan / colspan kept, cell text without styling."""
        lines, current = ["<table>"], -1
        parts: list[str] = []
        for r, _, rs, cs, th, text in self.cells:
            if r != current:
                if parts:
                    lines.append("<tr>" + "".join(parts) + "</tr>")
                parts, current = [], r
            tag = "th" if th else "td"
            attrs = (f' rowspan="{rs}"' if rs > 1 else "") + (f' colspan="{cs}"' if cs > 1 else "")
            parts.append(f"<{tag}{attrs}>{html.escape(text, quote=False)}</{tag}>")
        if parts:
            lines.append("<tr>" + "".join(parts) + "</tr>")
        lines.append("</table>")
        return "\n".join(lines)


def parse_grid(raw: str) -> Grid | None:
    cells = parse_cells(raw)
    if not cells:
        return None
    n_rows = max(c.row + c.rowspan for c in cells)
    n_rows = min(n_rows, max(c.row for c in cells) + 1)  # a rowspan running past the last row adds no row
    n_cols = max(c.col + c.colspan for c in cells)
    return Grid(tuple((c.row, c.col, c.rowspan, c.colspan, c.th, c.text) for c in cells), n_rows, n_cols)


def data_tables(markdown: str) -> list[Grid]:
    """The reading's HTML tables with at least two rows and two columns, in order."""
    out = []
    for m in _TABLE.finditer(markdown or ""):
        grid = parse_grid(m.group())
        if grid is not None and grid.n_rows >= 2 and grid.n_cols >= 2:
            out.append(grid)
    return out


@dataclass(frozen=True)
class TableDisagreement:
    fired: bool
    reasons: tuple[str, ...]  # what differs: "tables", "rows", "cols", "spans", "cells"
    n_tables: tuple[int, int]
    share: float  # share of grid positions that differ once rows are matched by content
    cell_diffs: int  # differing grid positions
    numeric_diffs: int  # of those, positions where either reading holds a digit


def _row_matched_diffs(a: Grid, b: Grid) -> tuple[int, int, int]:
    """(differing positions, positions compared, of the differing ones those with a digit) of two tables whose
    rows are matched by content first: a row one reading lost counts once, not as a shift of every row below it."""
    ea, eb = a.expanded(), b.expanded()
    ka, kb = ["\x1f".join(r) for r in ea], ["\x1f".join(r) for r in eb]
    diff = num = 0
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ka, kb, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        for k in range(max(i2 - i1, j2 - j1)):
            ra = ea[i1 + k] if i1 + k < i2 else []
            rb = eb[j1 + k] if j1 + k < j2 else []
            for c in range(max(len(ra), len(rb))):
                x = ra[c] if c < len(ra) else None
                y = rb[c] if c < len(rb) else None
                if x != y:
                    diff += 1
                    num += bool(_DIGIT.search(x or "") or _DIGIT.search(y or ""))
    return diff, max(a.n_rows * a.n_cols, b.n_rows * b.n_cols), num


def table_disagreement(
    chandra_md: str,
    ocria_md: str,
    *,
    min_share: float = MIN_SHARE,
    min_cells: int = MIN_CELL_DIFFS,
) -> TableDisagreement:
    """Whether two readings of a page genuinely disagree on its tables. It fires when a share of at least
    `min_share` of the tables' grid positions differ (rows matched by content first; a table only one reading has
    counts in full), and at least `min_cells` positions differ. A different number of tables, rows or columns, or
    differently merged cells, are reported in `reasons` but fire only through that share: two readings that agree
    on nearly every cell are near-identical, however they mark up a header. Pages without tables never fire."""
    ta, tb = data_tables(chandra_md), data_tables(ocria_md)
    reasons: list[str] = []
    if len(ta) != len(tb):
        reasons.append("tables")
    diff = total = numeric = 0
    for a, b in zip(ta, tb, strict=False):
        if a.n_rows != b.n_rows:
            reasons.append("rows")
        if a.n_cols != b.n_cols:
            reasons.append("cols")
        if a.spans() != b.spans():
            reasons.append("spans")
        d, t, n = _row_matched_diffs(a, b)
        diff, total, numeric = diff + d, total + t, numeric + n
    for extra in ta[len(tb) :] + tb[len(ta) :]:
        size = extra.n_rows * extra.n_cols
        diff, total = diff + size, total + size
        numeric += sum(1 for row in extra.expanded() for x in row if _DIGIT.search(x))
    if diff:
        reasons.append("cells")
    share = diff / total if total else 0.0
    fired = bool(ta or tb) and share >= min_share and diff >= min_cells
    return TableDisagreement(fired, tuple(dict.fromkeys(reasons)), (len(ta), len(tb)), share, diff, numeric)


def _quote(cells: Sequence[str]) -> str:
    def one(t: str) -> str:
        t = " ".join(t.split())
        return t if len(t) <= MAX_CELL_CHARS else t[: MAX_CELL_CHARS - 1] + "…"

    return " | ".join(one(c) for c in cells) or "(empty row)"


def _shape(g: Grid) -> str:
    return f"{g.n_rows} rows x {g.n_cols} columns"


def _span_words(g: Grid) -> list[str]:
    out = []
    for r, _, rs, cs, _, text in g.cells:
        if rs > 1 or cs > 1:
            what = " and ".join(x for x in (f"{rs} rows" if rs > 1 else "", f"{cs} columns" if cs > 1 else "") if x)
            out.append(f'"{_quote([text])}" (row {r + 1}) spans {what}')
    return out


def table_differences(first_md: str, second_md: str, labels: str = "AB") -> list[str]:
    """Where two readings' tables differ, as short lines naming the readings by `labels`: table counts, shapes,
    merged cells, and the rows that differ (rows matched by content, so a missing or extra row shows as one)."""
    la, lb = labels[0], labels[1]
    ta, tb = data_tables(first_md), data_tables(second_md)
    out: list[str] = []
    if len(ta) != len(tb):
        out.append(f"number of tables: {la} has {len(ta)}, {lb} has {len(tb)}")
    multi = max(len(ta), len(tb)) > 1
    for i, (a, b) in enumerate(zip(ta, tb, strict=False)):
        where = f"table {i + 1}: " if multi else ""
        if (a.n_rows, a.n_cols) != (b.n_rows, b.n_cols):
            out.append(f"{where}{la} has {_shape(a)}, {lb} has {_shape(b)}")
        if a.spans() != b.spans():
            sa, sb = _span_words(a), _span_words(b)
            only_a = [s for s in sa if s not in sb][:2]
            only_b = [s for s in sb if s not in sa][:2]
            for lab, items in ((la, only_a), (lb, only_b)):
                if items:
                    out.append(f"{where}merged cells only in {lab}: " + "; ".join(items))
            if not only_a and not only_b:
                out.append(f"{where}merged cells are placed differently")
        ea, eb = a.expanded(), b.expanded()
        qa, qb = a.row_texts(), b.row_texts()
        keys_a, keys_b = ["\x1f".join(r) for r in ea], ["\x1f".join(r) for r in eb]
        sm = difflib.SequenceMatcher(None, keys_a, keys_b, autojunk=False)
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            if op == "equal":
                continue
            if op == "replace":
                for k in range(max(i2 - i1, j2 - j1)):
                    ia, jb = i1 + k, j1 + k
                    if ia < i2 and jb < j2:
                        out.append(f"{where}row {ia + 1} of {la}: {_quote(qa[ia])}  /  {lb}: {_quote(qb[jb])}")
                    elif ia < i2:
                        out.append(f"{where}row only in {la} (row {ia + 1}): {_quote(qa[ia])}")
                    else:
                        out.append(f"{where}row only in {lb} (row {jb + 1}): {_quote(qb[jb])}")
            elif op == "delete":
                out.extend(f"{where}row only in {la} (row {k + 1}): {_quote(qa[k])}" for k in range(i1, i2))
            else:
                out.extend(f"{where}row only in {lb} (row {k + 1}): {_quote(qb[k])}" for k in range(j1, j2))
    for extras, lab in ((ta[len(tb) :], la), (tb[len(ta) :], lb)):
        for extra in extras:
            out.append(f"a table only in {lab} ({_shape(extra)}), first row: {_quote(extra.row_texts()[0])}")
    if len(out) > MAX_DIFFERENCES:
        more = len(out) - (MAX_DIFFERENCES - 1)
        out = [*out[: MAX_DIFFERENCES - 1], f"... and {more} more differences"]
    return out


def tables_shown(markdown: str) -> str:
    """What the model sees of a reading: its data tables as compact HTML, or a note that it has none."""
    tables = data_tables(markdown)
    if not tables:
        return "(this reading has no table)"
    return "\n\n".join(t.compact() for t in tables)


def table_crop(page: Image.Image, chandra_raw: str) -> Image.Image | None:
    """A crop of the page around the tables Chandra's layout blocks place (`data-label="Table"`, 0-1000 boxes),
    padded; None when there is no such block or the crop would cover most of the page anyway."""
    boxes = [tuple(int(v) for v in m.groups()) for m in _BBOX_DIV.finditer(chandra_raw or "")]
    boxes += [tuple(int(v) for v in m.groups()) for m in _BBOX_DIV_REV.finditer(chandra_raw or "")]
    boxes = [b for b in boxes if b[2] > b[0] and b[3] > b[1]]
    if not boxes:
        return None
    w, h = page.size
    x0 = max(0.0, min(b[0] for b in boxes) / 1000 - CROP_PAD)
    y0 = max(0.0, min(b[1] for b in boxes) / 1000 - CROP_PAD)
    x1 = min(1.0, max(b[2] for b in boxes) / 1000 + CROP_PAD)
    y1 = min(1.0, max(b[3] for b in boxes) / 1000 + CROP_PAD)
    if (x1 - x0) * (y1 - y0) > CROP_MAX_SHARE:
        return None
    return page.crop((round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h)))


def call_images(call: _calls.ModelCall, blobs: dict[str, bytes]) -> list[Image.Image]:
    """The images of an existing image call (its first `n_images` inputs), e.g. a larger-model chart read's page and
    zoomed crop, so the arbiter sees exactly what the readers saw."""
    n = int(call.params.get("n_images", 1))
    return [Image.open(io.BytesIO(blobs[h])).convert("RGB") for h in call.inputs[:n]]


# ---------------------------------------------------------------------------------------------------- calls


@dataclass
class Arbitration:
    """What the arbiter decided. `choice` is the index of the candidate every order picked, or None (keep the
    pipeline's own choice). `pending` lists call keys the cache lacks (planning); the decision then waits."""

    choice: int | None = None
    picks: list[str | None] = field(default_factory=list)  # per order, mapped back to candidate letters
    pending: list[str] = field(default_factory=list)
    used: list[_calls.ModelResult] = field(default_factory=list)
    n_candidates: int = 0


def _ask(
    build,
    images: Sequence[Image.Image],
    shown: Sequence[str],
    differences: Sequence[str],
    client: Any,
    opts: dict,
    meta: dict | None,
) -> tuple[str | None, list[str], list[_calls.ModelResult]]:
    """One order: the thinking call, then (when it has no answer line) the plain retry. (pick, pending, used)."""
    model = resolve_tier2_model(opts.get("model", "q38"))
    seed = int(opts.get("seed", 0))
    call, blobs = build(
        images, shown, differences, model=model, max_tokens=opts.get("max_tokens"), seed=seed, enable_thinking=True
    )
    res = client.get(call, blobs, meta)
    if isinstance(res, _calls.Pending):
        return None, [res.key], []
    ans = qwen_arbiter.read_answer(res, len(shown))
    used = [res]
    if not ans.complete and opts.get("plain_retry", True):
        call2, blobs2 = build(images, shown, differences, model=model, seed=seed, enable_thinking=False)
        res2 = client.get(call2, blobs2, meta)
        if isinstance(res2, _calls.Pending):
            return None, [res2.key], used
        ans = qwen_arbiter.read_answer(res2, len(shown))
        used.append(res2)
    return ans.pick, [], used


def _unanimous(picks: Sequence[str | None], n: int) -> int | None:
    """The candidate every order picked (picks already mapped back to the candidates' own letters)."""
    if not picks or any(p is None or p == "SAME" for p in picks):
        return None
    first = picks[0]
    if any(p != first for p in picks) or first is None:
        return None
    idx = qwen_arbiter.LETTERS.index(first)
    return idx if idx < n else None


def _rotations(n: int) -> list[list[int]]:
    """Every cyclic order of n candidates: each candidate is shown once in each position."""
    return [[(k + i) % n for i in range(n)] for k in range(n)]


def _arbitrate(
    build,
    describe,
    images: Sequence[Image.Image],
    candidates: Sequence[str],
    client: Any,
    opts: dict,
    meta: dict | None,
) -> Arbitration:
    out = Arbitration(n_candidates=len(candidates))
    letters = qwen_arbiter.LETTERS
    for order in _rotations(len(candidates)):
        shown = [candidates[i] for i in order]
        diffs = describe(shown)
        pick, pending, used = _ask(build, images, shown, diffs, client, opts, meta)
        out.pending += pending
        out.used += used
        if pick is None or pick == "SAME":
            out.picks.append(pick)
        else:
            out.picks.append(letters[order[letters.index(pick)]])  # back to the candidate's own letter
    if not out.pending:
        out.choice = _unanimous(out.picks, len(candidates))
    return out


def arbitrate_tables(
    page_img: Image.Image,
    chandra_md: str,
    ocria_md: str,
    client: Any,
    opts: dict | None = None,
    *,
    crop: Image.Image | None = None,
    meta: dict | None = None,
) -> Arbitration:
    """Which reading's tables the page supports: `choice` 0 = Chandra, 1 = OCRia, None = keep the pipeline's
    choice (no disagreement, identical tables, SAME, a split vote, or no answer). Asked as A/B and B/A."""
    opts = opts or {}
    dis = table_disagreement(
        chandra_md,
        ocria_md,
        min_share=float(opts.get("min_share", MIN_SHARE)),
        min_cells=int(opts.get("min_cells", MIN_CELL_DIFFS)),
    )
    if not dis.fired:
        return Arbitration()
    shown = [tables_shown(chandra_md), tables_shown(ocria_md)]
    if shown[0] == shown[1]:
        return Arbitration()
    images = [page_img] if crop is None else [page_img, crop]

    def describe(order_shown: Sequence[str]) -> list[str]:
        md_of = {shown[0]: chandra_md, shown[1]: ocria_md}
        return table_differences(md_of[order_shown[0]], md_of[order_shown[1]])

    return _arbitrate(qwen_arbiter.build_table_call, describe, images, shown, client, opts, meta)


# ---------------------------------------------------------------------------------------------------- charts


def _usable(read: str | None) -> bool:
    return bool(read) and bool(_TABLE.search(read or ""))


def _same_structure(a: list[tuple[int, int, str]], b: list[tuple[int, int, str]]) -> bool:
    return _aligned(a, b) and _aligned(b, a)


def chart_clusters(reads: Sequence[str | None]) -> list[list[int]]:
    """Indexes of the usable reads grouped by table structure (same cells, same labels), in read order; the
    cluster holding the first usable read comes first."""
    clusters: list[list[int]] = []
    cells: dict[int, list[tuple[int, int, str]]] = {}
    for i, read in enumerate(reads):
        if not _usable(read):
            continue
        cells[i] = _cells(read or "")
        for cl in clusters:
            if _same_structure(cells[cl[0]], cells[i]):
                cl.append(i)
                break
        else:
            clusters.append([i])
    return clusters


def _value_spread(reads: Sequence[str]) -> float:
    """Share of numeric cells whose aligned reads spread over more than 2% of the table's value range."""
    cells = [_cells(r) for r in reads]
    cols: list[list[float]] = []
    for i in range(min(len(c) for c in cells)):
        values = [_value(c[i][2]) for c in cells]
        if all(v is not None for v in values):
            cols.append([v for v in values if v is not None])
    if not cols:
        return 0.0
    flat = [x for v in cols for x in v]
    rng = (max(flat) - min(min(flat), 0.0)) or 1.0
    return sum((max(v) - min(v)) > 0.02 * rng for v in cols) / len(cols)


@dataclass(frozen=True)
class ChartDisagreement:
    fired: bool
    kind: str | None  # "structure" or "values"
    clusters: tuple[tuple[int, ...], ...]


def chart_disagreement(reads: Sequence[str | None], *, value_spread: float | None = None) -> ChartDisagreement:
    """Whether the reads of one chart disagree: on structure (two or more structure clusters among the usable
    reads), or, when `value_spread` is set, on values (all aligned, but more than that share of the numeric cells
    spread over 2% of the value range). Fewer than two usable reads never fire."""
    clusters = chart_clusters(reads)
    frozen = tuple(tuple(c) for c in clusters)
    if len(clusters) >= 2:
        return ChartDisagreement(True, "structure", frozen)
    if value_spread is not None and clusters and len(clusters[0]) >= 3:
        if _value_spread([reads[i] or "" for i in clusters[0]]) > value_spread:
            return ChartDisagreement(True, "values", frozen)
    return ChartDisagreement(False, None, frozen)


def chart_shown(read: str) -> str:
    """A chart read as the model sees it: its text lines with every table in compact HTML."""
    out, pos = [], 0
    for m in _TABLE.finditer(read):
        out.append(read[pos : m.start()])
        grid = parse_grid(m.group())
        out.append(grid.compact() if grid is not None else m.group())
        pos = m.end()
    out.append(read[pos:])
    lines = [ln.strip() for ln in "".join(out).splitlines()]
    return "\n".join(ln for ln in lines if ln)


def _chart_labels(read: str) -> tuple[list[str], list[str], list[str]]:
    """(table shapes, row labels, column labels) of a chart read; labels as printed, in order, without repeats."""
    shapes, rows, cols = [], [], []
    for m in _TABLE.finditer(read):
        g = parse_grid(m.group())
        if g is None:
            continue
        shapes.append(f"{g.n_rows}x{g.n_cols}")
        for r, c, _, _, th, text in g.cells:
            t = " ".join(text.split())
            if not t or _value(t) is not None:
                continue
            if r == 0 or (th and c > 0):
                cols.append(t)
            elif c == 0:
                rows.append(t)
    return shapes, list(dict.fromkeys(rows)), list(dict.fromkeys(cols))


def chart_differences(shown_reads: Sequence[str], labels: str = qwen_arbiter.LETTERS) -> list[str]:
    """How chart reads differ in structure: tables and their shapes, then the row and column labels that only some
    of the reads have (compared without case and spacing)."""
    info = [_chart_labels(r) for r in shown_reads]
    out = []
    shapes = [i[0] for i in info]
    if len({tuple(s) for s in shapes}) > 1:
        out.append(
            "tables (rows x columns): "
            + "; ".join(f"{labels[k]} {', '.join(s) or 'none'}" for k, s in enumerate(shapes))
        )
    for what, idx in (("row label", 1), ("column label", 2)):
        seen: dict[str, tuple[str, set[int]]] = {}
        for k, i in enumerate(info):
            for lab in i[idx]:
                key = norm_cell(lab)
                seen.setdefault(key, (lab, set()))[1].add(k)
        for lab, who in seen.values():
            if len(who) < len(shown_reads):
                names = ", ".join(labels[k] for k in sorted(who))
                out.append(f'{what} "{_quote([lab])}" only in {names}')
    if len(out) > MAX_DIFFERENCES:
        more = len(out) - (MAX_DIFFERENCES - 1)
        out = [*out[: MAX_DIFFERENCES - 1], f"... and {more} more labels found in some readings only"]
    return out


@dataclass
class ChartArbitration(Arbitration):
    markdown: str = ""  # the slot's result: the vote around the chosen read (the plain vote when none is chosen)
    chosen_read: int | None = None  # index into the reads, None when the first read's vote stands


def arbitrate_charts(
    images: Sequence[Image.Image],
    reads: Sequence[str | None],
    client: Any,
    opts: dict | None = None,
    *,
    meta: dict | None = None,
) -> ChartArbitration:
    """One chart slot's reads (the first read, then the extra samples). Without a disagreement, or when the arbiter
    does not pick unanimously, the result is exactly `fuse_reads(reads)`, today's vote. When every order picks a
    read of another structure, the vote is taken around that read instead (`fuse_reads` with it first)."""
    opts = opts or {}
    usable = [r for r in reads if _usable(r)]
    base = fuse_reads([r for r in reads if r])
    vs = opts.get("value_spread")
    dis = chart_disagreement(reads, value_spread=float(vs) if vs is not None else None)
    if not dis.fired or len(usable) < 2:
        return ChartArbitration(markdown=base)
    if dis.kind == "structure":
        reps = [c[0] for c in dis.clusters][: len(qwen_arbiter.LETTERS)]
    else:  # values: every distinct read of the one structure
        reps = list(dis.clusters[0])
    shown: list[str] = []
    distinct: list[int] = []
    for i in reps:  # identical candidates are shown once
        s = chart_shown(reads[i] or "")
        if s not in shown:
            shown.append(s)
            distinct.append(i)
    reps, shown = distinct[: len(qwen_arbiter.LETTERS)], shown[: len(qwen_arbiter.LETTERS)]
    if len(reps) < 2:
        return ChartArbitration(markdown=base)
    arb = _arbitrate(qwen_arbiter.build_chart_call, chart_differences, images, shown, client, opts, meta)
    out = ChartArbitration(
        choice=arb.choice, picks=arb.picks, pending=arb.pending, used=arb.used, n_candidates=arb.n_candidates
    )
    out.markdown = base
    if arb.choice is None or arb.pending:
        return out
    chosen = reps[arb.choice]
    first_usable = next(i for i, r in enumerate(reads) if _usable(r))
    if chosen == first_usable:
        return out
    out.chosen_read = chosen
    if dis.kind == "values":
        out.markdown = reads[chosen] or base
    else:
        out.markdown = fuse_reads([reads[chosen] or "", *(r for i, r in enumerate(reads) if i != chosen and r)])
    return out
