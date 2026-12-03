"""Gate 3: draw an HTML table as a PNG with Pillow only (no browser, no Chromium, no WeasyPrint).

    uv run python scripts/gates/gate3_render_table.py table.html table.png

The picture is for a vision model that compares candidate tables with the original table crop, so it shows
structure before style:

    - one rectangle per cell, with grid lines of one thickness; a merged cell (colspan / rowspan) is one
      rectangle with no line inside it;
    - header cells (`<th>`, or anything inside `<thead>`) are bold on a grey fill, with a heavier line under the
      leading header rows;
    - cell text is wrapped inside its column; numbers are right-aligned;
    - a grid position that no cell covers (a row shorter than the table) is hatched, so uneven rows are visible;
    - a table too wide or too tall for the limits gets a smaller font first; below the smallest font, rows that
      do not fit are left out and counted in a footer line.

Standalone: the standard library and Pillow. Fonts are looked up on the machine (DejaVu, Liberation or Arial);
a cell the first font cannot draw is drawn with a wide-coverage font if one is installed.
"""

from __future__ import annotations

import importlib.util
import io
import re
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REGULAR = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
    "C:/Windows/Fonts/arial.ttf",
]
BOLD = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
]
WIDE = [  # for cells the first font has no glyphs for (CJK, Indic, Arabic ...); none is required
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
    "/usr/share/fonts/truetype/unifont/unifont.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
]

TEXT = (20, 20, 20)
LINE = (70, 70, 70)
HEAD_FILL = (226, 231, 238)
HATCH = (205, 170, 170)
LABEL_FILL = (40, 40, 40)
MAX_SPAN = 200


# --------------------------------------------------------------------------- the table


@dataclass
class Cell:
    text: str
    rowspan: int = 1
    colspan: int = 1
    header: bool = False
    row: int = 0
    col: int = 0


@dataclass
class Grid:
    rows: list[list[Cell]] = field(default_factory=list)
    caption: str = ""
    slots: dict[tuple[int, int], Cell] = field(default_factory=dict)
    n_rows: int = 0
    n_cols: int = 0

    @property
    def cells(self) -> list[Cell]:
        return [c for row in self.rows for c in row]

    @property
    def ragged(self) -> bool:
        return len(self.slots) != self.n_rows * self.n_cols

    @property
    def header_rows(self) -> int:
        """Leading rows whose every cell is a header cell (0 when the first row holds a body cell)."""
        n = 0
        for row in self.rows:
            if row and all(c.header for c in row):
                n += 1
            else:
                break
        return n if n < len(self.rows) else 0


def _clean(text: str) -> str:
    lines = [re.sub(r"[ \t\r\f\v\u00a0]+", " ", ln).strip() for ln in text.split("\n")]
    return "\n".join(ln for ln in lines if ln)


class _Parser(HTMLParser):
    """Top-level tables only: a table nested in a cell contributes its text to that cell."""

    BREAKS = ("br", "p", "div", "li")

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.grids: list[Grid] = []
        self.depth = 0
        self.head = 0
        self.cell: Cell | None = None
        self.in_caption = False

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.depth += 1
            if self.depth == 1:
                self.grids.append(Grid())
                self.cell, self.head = None, 0
            return
        if self.depth != 1:
            if self.depth > 1 and self.cell is not None and tag in (*self.BREAKS, "tr"):
                self.cell.text += "\n"
            return
        grid = self.grids[-1]
        if tag == "thead":
            self.head += 1
        elif tag == "caption":
            self.in_caption = True
        elif tag == "tr":
            grid.rows.append([])
            self.cell = None
        elif tag in ("td", "th"):
            a = dict(attrs)

            def span(name: str) -> int:
                try:
                    return max(1, min(int(str(a.get(name) or 1).strip()), MAX_SPAN))
                except ValueError:
                    return 1

            if not grid.rows:
                grid.rows.append([])
            self.cell = Cell("", span("rowspan"), span("colspan"), tag == "th" or self.head > 0)
            grid.rows[-1].append(self.cell)
        elif tag in self.BREAKS and self.cell is not None:
            self.cell.text += "\n"

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag):
        if tag == "table":
            if self.depth:
                self.depth -= 1
            if self.depth == 0:
                self.cell = None
            return
        if self.depth != 1:
            return
        if tag == "thead":
            self.head = max(0, self.head - 1)
        elif tag == "caption":
            self.in_caption = False
        elif tag in ("td", "th", "tr"):
            self.cell = None
        elif tag in ("p", "div", "li") and self.cell is not None:
            self.cell.text += "\n"

    def handle_data(self, data):
        if self.depth == 0:
            return
        if self.in_caption and self.depth == 1:
            self.grids[-1].caption += data
        elif self.cell is not None:
            self.cell.text += data


def _place(grid: Grid) -> Grid:
    """Put every cell on the grid. A rowspan that runs past the last row is cut to the rows that exist."""
    grid.rows = [r for r in grid.rows if r]
    n_rows = len(grid.rows)
    occ: dict[tuple[int, int], Cell] = {}
    for r, row in enumerate(grid.rows):
        c = 0
        for cell in row:
            while (r, c) in occ:
                c += 1
            cell.text = _clean(cell.text)
            cell.row, cell.col = r, c
            cell.rowspan = min(cell.rowspan, n_rows - r)
            for dr in range(cell.rowspan):
                for dc in range(cell.colspan):
                    occ.setdefault((r + dr, c + dc), cell)
            c += cell.colspan
    grid.slots = occ
    grid.n_rows = n_rows
    grid.n_cols = max((c for _, c in occ), default=-1) + 1
    grid.caption = _clean(grid.caption).replace("\n", " ")
    return grid


def parse_tables(html: str) -> list[Grid]:
    """Every top-level `<table>` of a string, laid out on its grid. Tables without a cell are dropped."""
    p = _Parser()
    p.feed(html)
    p.close()
    return [g for g in (_place(g) for g in p.grids) if g.rows]


# --------------------------------------------------------------------------- fonts


def _existing(paths: list[str]) -> list[str]:
    return [p for p in paths if Path(p).exists()]


@lru_cache(maxsize=1)
def _font_files() -> tuple[str | None, str | None, tuple[str, ...]]:
    regular, bold = _existing(REGULAR), _existing(BOLD)
    if not regular:  # matplotlib ships DejaVu; find the files without importing it
        spec = importlib.util.find_spec("matplotlib")
        if spec and spec.origin:
            ttf = Path(spec.origin).parent / "mpl-data" / "fonts" / "ttf"
            regular = _existing([str(ttf / "DejaVuSans.ttf")])
            bold = _existing([str(ttf / "DejaVuSans-Bold.ttf")])
    reg = regular[0] if regular else None
    # the bold file of the same family, or none (bold is then drawn with a stroke)
    fam = Path(reg).name.split("-")[0].split(".")[0].split(" ")[0].lower() if reg else ""
    bld = next((b for b in bold if Path(b).name.lower().startswith(fam)), None) if reg else None
    return reg, bld, tuple(_existing(WIDE))


@lru_cache(maxsize=256)
def _load(path: str | None, size: int) -> ImageFont.FreeTypeFont:
    if path is None:
        return ImageFont.load_default(size)  # Pillow's built-in font (Latin only)
    return ImageFont.truetype(path, size)


@lru_cache(maxsize=20000)
def _has_glyph(path: str | None, ch: str) -> bool:
    """Does the font draw this character? A missing glyph draws as the font's 'not defined' box, or nothing."""
    font = _load(path, 16)
    mask = font.getmask(ch)
    if mask.size[0] == 0 or mask.size[1] == 0:
        return False
    missing = font.getmask("\U0010ffff")
    return not (mask.size == missing.size and bytes(mask) == bytes(missing))


@dataclass(frozen=True)
class Face:
    font: ImageFont.FreeTypeFont
    stroke: int = 0  # 1: bold drawn by stroking a regular font


@lru_cache(maxsize=60000)
def _pick(text: str, bold: bool, size: int) -> Face:
    reg, bld, wide = _font_files()
    first = Face(_load(bld, size)) if bold and bld else Face(_load(reg, size), 1 if bold else 0)
    odd = {ch for ch in text if ord(ch) > 0x24F and not ch.isspace()}
    if not odd or all(_has_glyph(reg, ch) for ch in odd):
        return first
    best, best_n = first, sum(_has_glyph(reg, ch) for ch in odd)
    for path in wide:
        n = sum(_has_glyph(path, ch) for ch in odd)
        if n > best_n:
            best, best_n = Face(_load(path, size), 1 if bold else 0), n
        if n == len(odd):
            break
    return best


@lru_cache(maxsize=200000)
def _len(face: Face, text: str) -> float:
    return face.font.getlength(text) + 2 * face.stroke


# --------------------------------------------------------------------------- layout

_NUMERIC = re.compile(r"[\s$€£¥%.,()\-−–+]*\d[\d\s$€£¥%.,()\-−–+]*")


def _wrap(text: str, face: Face, width: float) -> list[str]:
    out: list[str] = []
    for para in text.split("\n"):
        line = ""
        for word in para.split():
            trial = word if not line else f"{line} {word}"
            if _len(face, trial) <= width:
                line = trial
                continue
            if line:
                out.append(line)
            while len(word) > 1 and _len(face, word) > width:  # a word wider than the column: cut it
                k = 1
                while k < len(word) and _len(face, word[: k + 1]) <= width:
                    k += 1
                out.append(word[:k])
                word = word[k:]
            line = word
        if line:
            out.append(line)
    return out or [""]


def _spread(widths: list[float], c0: int, c1: int, need: float) -> None:
    have = sum(widths[c0:c1])
    if need > have:
        add = (need - have) / (c1 - c0)
        for c in range(c0, c1):
            widths[c] += add


@dataclass
class Layout:
    font_size: int
    xs: list[int]  # column edges, n_cols + 1 values
    ys: list[int]  # row edges, n_rows + 1 values
    lines: dict[int, tuple[Face, list[str]]]  # id(cell) -> its face and wrapped lines
    pad_x: int
    pad_y: int
    line_h: int

    @property
    def width(self) -> int:
        return self.xs[-1]

    @property
    def height(self) -> int:
        return self.ys[-1]


def _layout(grid: Grid, size: int, max_width: int) -> Layout:
    pad_x, pad_y, line_h = max(4, round(size * 0.4)), max(3, round(size * 0.28)), round(size * 1.25)
    n = grid.n_cols
    hard = float(2 * pad_x + 2 * size)  # room for about three characters
    nat, soft = [hard] * n, [hard] * n
    faces: dict[int, Face] = {}
    spans: list[tuple[Cell, float, float]] = []
    for cell in grid.cells:
        face = faces[id(cell)] = _pick(cell.text, cell.header, size)
        w_nat = max((_len(face, ln) for ln in cell.text.split("\n")), default=0.0) + 2 * pad_x
        w_soft = max((_len(face, w) for w in cell.text.split()), default=0.0) + 2 * pad_x
        if cell.colspan == 1:
            nat[cell.col] = max(nat[cell.col], w_nat)
            soft[cell.col] = max(soft[cell.col], w_soft)
        else:
            spans.append((cell, w_nat, w_soft))
    for cell, w_nat, w_soft in spans:
        c1 = min(n, cell.col + cell.colspan)
        _spread(nat, cell.col, c1, w_nat)
        _spread(soft, cell.col, c1, w_soft)
    soft = [min(s, w) for s, w in zip(soft, nat, strict=True)]
    budget = float(max_width)
    if sum(nat) <= budget:
        widths = nat
    elif sum(soft) <= budget:
        t = (budget - sum(soft)) / (sum(nat) - sum(soft))
        widths = [s + (w - s) * t for s, w in zip(soft, nat, strict=True)]
    elif n * hard <= budget:
        t = (budget - n * hard) / (sum(soft) - n * hard)
        widths = [hard + (s - hard) * t for s in soft]
    else:
        widths = [hard] * n
    xs = [0]
    for w in widths:
        xs.append(xs[-1] + max(1, round(w)))
    lines: dict[int, tuple[Face, list[str]]] = {}
    row_h = [line_h + 2 * pad_y] * grid.n_rows
    tall: list[tuple[Cell, int]] = []
    for cell in grid.cells:
        c1 = min(n, cell.col + cell.colspan)
        wrapped = _wrap(cell.text, faces[id(cell)], xs[c1] - xs[cell.col] - 2 * pad_x)
        lines[id(cell)] = (faces[id(cell)], wrapped)
        need = len(wrapped) * line_h + 2 * pad_y
        if cell.rowspan == 1:
            row_h[cell.row] = max(row_h[cell.row], need)
        else:
            tall.append((cell, need))
    for cell, need in tall:
        r1 = cell.row + cell.rowspan
        have = sum(row_h[cell.row : r1])
        if need > have:
            row_h[r1 - 1] += need - have
    ys = [0]
    for h in row_h:
        ys.append(ys[-1] + h)
    return Layout(size, xs, ys, lines, pad_x, pad_y, line_h)


# --------------------------------------------------------------------------- drawing


@dataclass
class Rendered:
    image: Image.Image
    font_size: int
    xs: list[int]  # column edges in image pixels
    ys: list[int]  # row edges in image pixels (rows that were drawn)
    rows_not_shown: int
    ragged: bool


def draw_table(
    table: str | Grid,
    *,
    max_width: int = 1400,
    max_height: int = 1800,
    font_size: int = 20,
    min_font_size: int = 12,
    label: str | None = None,
) -> Rendered:
    """Draw one table. `table` is HTML (its first table is drawn) or a parsed Grid. `label` is written on a dark
    strip above the table. Width may pass `max_width` only when every column is already at its narrowest."""
    if isinstance(table, str):
        grids = parse_tables(table)
        if not grids:
            raise ValueError("no table in the HTML")
        grid = grids[0]
    else:
        grid = table
    size = max(font_size, min_font_size)
    while True:
        lay = _layout(grid, size, max_width)
        if (lay.width <= max_width and lay.height <= max_height) or size <= min_font_size:
            break
        size = max(min_font_size, min(size - 1, round(size * 0.88)))

    shown = grid.n_rows
    foot = _pick("", False, size)
    foot_h = lay.line_h + lay.pad_y
    if lay.height > max_height:  # rows that do not fit are left out and counted
        shown = max(1, sum(1 for y in lay.ys[1:] if y <= max_height - foot_h))
    hidden = grid.n_rows - shown
    ys = lay.ys[: shown + 1]
    lw = max(1, size // 12)
    m = 2 * lw + 4  # margin
    head = _pick(label or "", True, size)
    label_h = (lay.line_h + 2 * lay.pad_y) if label else 0
    cap_face = _pick(grid.caption, True, size)
    cap_lines = _wrap(grid.caption, cap_face, max(lay.width, 8 * size)) if grid.caption else []
    cap_h = len(cap_lines) * lay.line_h + (lay.pad_y if cap_lines else 0)
    top = m + label_h + (lay.pad_y if label else 0) + cap_h
    width = max(lay.width, round(_len(head, label)) + 2 * lay.pad_x if label else 0) + 2 * m
    height = top + ys[-1] + m + (foot_h if hidden else 0)
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    if label:
        draw.rectangle((m, m, width - m, m + label_h), fill=LABEL_FILL)
        draw.text((m + lay.pad_x, m + lay.pad_y), label, font=head.font, fill="white", stroke_width=head.stroke,
                  stroke_fill="white")  # fmt: skip
    for i, ln in enumerate(cap_lines):
        draw.text((m, top - cap_h + i * lay.line_h), ln, font=cap_face.font, fill=TEXT, stroke_width=cap_face.stroke,
                  stroke_fill=TEXT)  # fmt: skip

    xs = [m + x for x in lay.xs]
    ys = [top + y for y in ys]
    for r in range(shown):  # positions no cell covers
        for c in range(grid.n_cols):
            if (r, c) not in grid.slots:
                x0, y0, x1, y1 = xs[c], ys[r], xs[c + 1], ys[r + 1]
                for k in range(-(y1 - y0), x1 - x0, 8):
                    a, b = max(0, k), min(x1 - x0, k + (y1 - y0))
                    draw.line((x0 + a, y0 + (a - k), x0 + b, y0 + (b - k)), fill=HATCH, width=1)
    boxes = []
    for cell in grid.cells:
        if cell.row >= shown:
            continue
        r1, c1 = min(shown, cell.row + cell.rowspan), min(grid.n_cols, cell.col + cell.colspan)
        box = (xs[cell.col], ys[cell.row], xs[c1], ys[r1])
        boxes.append((cell, box))
        if cell.header:
            draw.rectangle(box, fill=HEAD_FILL)
    for cell, (x0, y0, x1, y1) in boxes:
        face, wrapped = lay.lines[id(cell)]
        room = max(1, (y1 - y0 - 2 * lay.pad_y) // lay.line_h)
        if len(wrapped) > room:  # a merged cell cut by the row limit
            wrapped = wrapped[:room]
        y = y0 + ((y1 - y0) - len(wrapped) * lay.line_h) / 2
        numeric = bool(_NUMERIC.fullmatch(cell.text)) if cell.text else False
        for ln in wrapped:
            w = _len(face, ln)
            if cell.header:
                x = x0 + ((x1 - x0) - w) / 2
            elif numeric:
                x = x1 - lay.pad_x - w
            else:
                x = x0 + lay.pad_x
            draw.text((max(x, x0 + 1) + face.stroke, y + (lay.line_h - size) / 2 - size * 0.1), ln, font=face.font,
                      fill=TEXT, stroke_width=face.stroke, stroke_fill=TEXT)  # fmt: skip
            y += lay.line_h
    for _cell, (x0, y0, x1, y1) in boxes:  # one line per cell edge: shared edges coincide, merges stay open
        for seg in ((x0, y0, x1, y0), (x0, y1, x1, y1), (x0, y0, x0, y1), (x1, y0, x1, y1)):
            draw.line(seg, fill=LINE, width=lw)
    h = grid.header_rows
    if 0 < h < shown:
        draw.line((xs[0], ys[h], xs[-1], ys[h]), fill=LINE, width=3 * lw)
    draw.rectangle((xs[0] - lw, ys[0] - lw, xs[-1] + lw, ys[-1] + lw), outline=LINE, width=2 * lw)
    if hidden:
        draw.text((xs[0], ys[-1] + lay.pad_y), f"... {hidden} more rows not shown", font=foot.font, fill=TEXT)
    return Rendered(image, size, xs, ys, hidden, grid.ragged)


def render_table(table: str | Grid, **kwargs) -> Image.Image:
    return draw_table(table, **kwargs).image


def render_tables(
    tables: list[str | Grid], *, label: str | None = None, max_height: int = 1800, **kwargs
) -> Image.Image:
    """Several tables one under another (one candidate reading of a region). Every `<table>` of an HTML string
    is drawn. With no table at all the picture says so."""
    grids: list[Grid] = []
    for t in tables:
        grids.extend(parse_tables(t) if isinstance(t, str) else [t])
    if not grids:
        grids = parse_tables("<table><tr><td>(no table)</td></tr></table>")
    each = max(500, max_height // len(grids))
    parts = [
        draw_table(g, label=label if i == 0 else None, max_height=each, **kwargs).image for i, g in enumerate(grids)
    ]
    gap = 18
    out = Image.new(
        "RGB", (max(p.width for p in parts), sum(p.height for p in parts) + gap * (len(parts) - 1)), "white"
    )
    y = 0
    for p in parts:
        out.paste(p, (0, y))
        y += p.height + gap
    return out


def png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print(__doc__)
        return 2
    image = render_tables([Path(args[0]).read_text(encoding="utf-8")])
    image.save(args[1])
    print(f"{args[1]}: {image.width} x {image.height}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
