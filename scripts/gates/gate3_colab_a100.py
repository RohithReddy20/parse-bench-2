"""Gate 3 runner (Colab A100 VM only): the render-back ranker and the frozen-body header rewrite.

Same serving stack as Gate 2 (`gate2_colab_a100.py` is imported for the installs, the weights, `vllm serve`, the
chat client and the GPU teardown): Inkling-2-Mini, reasoning effort low, one server. No tool calls here.

Slice A, one unit = one table crop (or one page) with two existing readings "a" (ours) and "b":

    the model sees [crop, drawing of the first candidate, drawing of the second] and says which is the more
    faithful reading. It is asked twice, with the candidates in both orders. The unit's choice is a candidate
    only when both answers name it; otherwise there is no choice (the baseline stays).

Slice B, one episode = one of our tables on a born-digital page:

    1. the model sees the crop and our table as rows of text, and writes the header again as a tree of header
       rows (text, colspan, rowspan) plus the number of our leading rows it replaces;
    2. `check_header_tree` (no model) accepts the answer only if the new header covers exactly the body's
       columns, uses no word that is not in our header or in the crop's text layer, drops no word of our header,
       and every header label sits over the columns it is assigned to (x-ranges from the text layer);
    3. the new table is our body rows, byte for byte, under the new header;
    4. the ranker of slice A compares the old and the new table against the crop in both orders. The new table
       is kept only if both answers prefer it (otherwise: rolled back).

Results: `rank.jsonl`, `header.jsonl`, `DONE.json`, `gpu_util.csv` in `gate3_results.tar.gz`.

The functions above `# ---- VM` are pure and are tested on the Mac; nothing below them runs there.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import shutil
import sys
import tarfile
import threading
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gate3_render_table as rt  # noqa: E402

IN_FLIGHT = 32
RANK_MAX_TOKENS = 1500
TREE_MAX_TOKENS = 4096
CROP_SIDE = 1600  # the crop is shrunk to this before it is sent
RENDER_WIDTH = 1400
RENDER_HEIGHT = 1800
MAX_HEADER_ROWS = 6
OUTLINE_BODY_ROWS = 6  # body rows shown to the model as text; all rows are in the image
APT_FONTS = ["apt-get", "install", "-y", "-qq", "fonts-dejavu-core", "fonts-noto-cjk"]  # optional

RANK_PROMPT = """The first image is {what} from a document page. The next two images are two candidate \
transcriptions of it, drawn as tables: Candidate 1, then Candidate 2. In the drawings a header cell is grey, a \
merged cell is one box, and a hatched area means that row has fewer cells than the table.

Which candidate is the more faithful transcription of the first image? Check in this order:
1. the header: how many header rows there are, which header cells are merged over which columns, and whether \
each column sits under the right header;
2. the number of columns and the number of rows;
3. merged cells and row labels in the body;
4. the cell values: sample several rows.
Ignore fonts, colours, column widths and line wrapping. The drawings never copy the style of the original.

Answer with JSON only: {{"problems_1": "...", "problems_2": "...", "better": "1" or "2" or "same"}}. Each \
problems text is at most 40 words. Answer "same" when the two are equally good or you cannot tell."""

RANK_SCHEMA = {
    "type": "object",
    "properties": {
        "problems_1": {"type": "string"},
        "problems_2": {"type": "string"},
        "better": {"type": "string", "enum": ["1", "2", "same"]},
    },
    "required": ["problems_1", "problems_2", "better"],
    "additionalProperties": False,
}

TREE_PROMPT = """The image is a table cropped from a document page. Under this text is our transcription of \
it, row by row. Its body values were checked against the document and stay exactly as they are. Only the header \
may be wrong: header levels flattened into one row, a merged header cell missing or cut into several cells, a \
header row left out, or a header row written as a body row.

Write the header again from the image, as header rows from top to bottom.
- "header_row_count": how many leading rows of our transcription are header rows that your header replaces \
(0 if our transcription starts with a body row).
- "header": the header rows. A row is a list of cells from left to right; a cell has "text", "colspan" and \
"rowspan". A cell over several columns is written once with its colspan. A cell over several header rows is \
written once, in its first row, with its rowspan. Every header row covers exactly {cols} columns, the width of \
the body.
- Use only words printed in the header of the table in the image. Do not add, translate, shorten or reword. Do \
not move or change a body value.
- "split_before_rows": the numbers of the rows of our transcription where the same header is printed again \
inside the table (a second table under the first). Otherwise an empty list.
- If our header is already right, return it as it is.

Our transcription ({cols} columns, {rows} rows; {{colspan=..}} and {{rowspan=..}} mark merged cells):
{outline}

Answer with JSON only."""

TREE_SCHEMA = {
    "type": "object",
    "properties": {
        "header_row_count": {"type": "integer", "minimum": 0, "maximum": 8},
        "header": {
            "type": "array",
            "maxItems": MAX_HEADER_ROWS,
            "items": {
                "type": "array",
                "maxItems": 80,
                "items": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "colspan": {"type": "integer", "minimum": 1, "maximum": 80},
                        "rowspan": {"type": "integer", "minimum": 1, "maximum": MAX_HEADER_ROWS},
                    },
                    "required": ["text", "colspan", "rowspan"],
                    "additionalProperties": False,
                },
            },
        },
        "split_before_rows": {"type": "array", "maxItems": 10, "items": {"type": "integer", "minimum": 1}},
    },
    "required": ["header_row_count", "header", "split_before_rows"],
    "additionalProperties": False,
}


# --------------------------------------------------------------------------- the ranker (pure parts)


def rank_content(crop_png: bytes, first_png: bytes, second_png: bytes, mode: str, image_part) -> list[dict]:
    what = "a table cropped" if mode == "table" else "a region with one or more tables, cropped"
    return [
        {"type": "text", "text": "The original:"},
        image_part(crop_png),
        {"type": "text", "text": "Candidate 1:"},
        image_part(first_png),
        {"type": "text", "text": "Candidate 2:"},
        image_part(second_png),
        {"type": "text", "text": RANK_PROMPT.format(what=what)},
    ]


def rank_decision(vote_ab: str | None, vote_ba: str | None) -> dict:
    """`vote_ab` is the answer with the candidates shown as (a, b), `vote_ba` with them shown as (b, a). A
    candidate is chosen only when both answers name it."""
    first = {"1": "a", "2": "b"}.get(vote_ab or "", "none")
    second = {"1": "b", "2": "a"}.get(vote_ba or "", "none")
    agree = first == second and first != "none"
    return {"choice": first if agree else "none", "agree": agree, "ab": first, "ba": second}


# --------------------------------------------------------------------------- the header rewrite (pure parts)

_TOKEN = re.compile(r"[^\W_]+(?:[.,'’/:\-][^\W_]+)*", re.UNICODE)
_TR = re.compile(r"<tr\b[^>]*>.*?</tr\s*>", re.S | re.I)


def tokens(text: str) -> list[str]:
    return [m.group(0).casefold() for m in _TOKEN.finditer(text)]


_ALNUM = re.compile(r"[^\W_]+", re.UNICODE)


def loose_tokens(text: str) -> list[str]:
    """Words with compatibility forms folded (a superscript 2 is a 2) and every punctuation mark a break."""
    return [m.group(0) for m in _ALNUM.finditer(unicodedata.normalize("NFKC", text).casefold())]


def _recut(cells: list[list[str]], leftover: set[str]) -> dict[str, tuple[str, ...]]:
    """Every string made by joining 2 to 4 neighbouring leftover words of one cell, with the words it uses."""
    out: dict[str, tuple[str, ...]] = {}
    for toks in cells:
        for i in range(len(toks)):
            for n in range(2, 5):
                part = tuple(toks[i : i + n])
                if len(part) == n and all(t in leftover for t in part):
                    out.setdefault("".join(part), part)
    return out


def same_words_recut(old_cells: list[list[str]], new_cells: list[list[str]], dropped: list[str],
                     invented: list[str]) -> tuple[list[str], list[str]]:  # fmt: skip
    """`dropped` and `invented` without the words that are the same letters cut at another place
    ("uwcategory" against "uw category")."""
    gone, fresh = set(dropped), set(invented)
    for word, parts in _recut(new_cells, fresh).items():
        if word in gone:
            gone.discard(word)
            fresh -= set(parts)
    for word, parts in _recut(old_cells, set(dropped)).items():
        if word in fresh:
            fresh.discard(word)
            gone -= set(parts)
    return sorted(gone), sorted(fresh)


def _cell_mark(c: rt.Cell) -> str:
    mark = "".join(f"{{{k}={v}}}" for k, v in (("colspan", c.colspan), ("rowspan", c.rowspan)) if v > 1)
    return "[" + c.text.replace("\n", " / ") + "]" + mark


def table_outline(grid: rt.Grid, body_rows: int = OUTLINE_BODY_ROWS) -> str:
    """Our table as text: every leading header row, a few body rows, and how many rows follow."""
    show = min(grid.n_rows, max(grid.header_rows, 1) + body_rows)
    lines = [f"row {r}: " + " | ".join(_cell_mark(c) for c in grid.rows[r]) for r in range(show)]
    if show < grid.n_rows:
        lines.append(f"(rows {show} to {grid.n_rows - 1}: more body rows, not listed)")
    return "\n".join(lines)


def raw_rows(table_html: str) -> list[str] | None:
    """The table's `<tr>` elements as they are written. None when a table is nested inside it."""
    if len(re.findall(r"<table\b", table_html, flags=re.I)) != 1:
        return None
    return [r for r in _TR.findall(table_html) if re.search(r"<t[dh]\b", r, flags=re.I)]


def _place_header(header: list[list[dict]]) -> tuple[dict[tuple[int, int], dict], list[str]]:
    occ: dict[tuple[int, int], dict] = {}
    problems: list[str] = []
    for r, row in enumerate(header):
        c = 0
        for cell in row:
            while (r, c) in occ:
                c += 1
            if r + cell["rowspan"] > len(header):
                problems.append(f"a header cell in row {r} spans below the header")
            for dr in range(min(cell["rowspan"], len(header) - r)):
                for dc in range(cell["colspan"]):
                    if (r + dr, c + dc) in occ:
                        problems.append(f"header cells overlap at row {r + dr}")
                    occ[(r + dr, c + dc)] = cell
            cell["_col"] = c
            c += cell["colspan"]
    return occ, problems


def column_bands(grid: rt.Grid, first_body_row: int, words: list[dict]) -> tuple[dict[int, tuple[float, float]], float]:
    """x-range of every body column that has enough words located in the text layer, and the top of the body.
    A cell is located by tokens that occur once in the table and once among the crop's words."""
    index: dict[str, list[dict]] = defaultdict(list)
    for w in words:
        for tok in tokens(w["text"]):
            index[tok].append(w)
    in_table = Counter(tok for c in grid.cells for tok in tokens(c.text))
    spans: dict[int, list[tuple[float, float]]] = defaultdict(list)
    top = float("inf")
    for cell in grid.cells:
        if cell.row < first_body_row:
            continue
        hits = [
            index[t][0] for t in tokens(cell.text) if len(t) >= 2 and in_table[t] == 1 and len(index.get(t, ())) == 1
        ]
        if not hits:
            continue
        top = min(top, min(w["bbox"][1] for w in hits))
        if cell.colspan == 1:
            spans[cell.col].append((min(w["bbox"][0] for w in hits), max(w["bbox"][2] for w in hits)))
    need = min(3, max(1, grid.n_rows - first_body_row))
    bands = {c: (min(s[0] for s in v), max(s[1] for s in v)) for c, v in spans.items() if len(v) >= need}
    return bands, top


def _territory(bands: dict[int, tuple[float, float]], c0: int, c1: int, width: float) -> tuple[float, float] | None:
    """The x-range that belongs to columns c0..c1-1: from halfway to the nearest located column on the left to
    halfway to the nearest one on the right. None when an end column is not located."""
    if c0 not in bands or (c1 - 1) not in bands:
        return None
    left = max((c for c in bands if c < c0), default=None)
    right = min((c for c in bands if c > c1 - 1), default=None)
    x0 = 0.0 if left is None else (bands[left][1] + bands[c0][0]) / 2
    x1 = width if right is None else (bands[c1 - 1][1] + bands[right][0]) / 2
    return (x0, x1)


def header_html(header: list[list[dict]]) -> str:
    rows = []
    for row in header:
        cells = []
        for cell in row:
            attrs = "".join(f' {k}="{cell[k]}"' for k in ("colspan", "rowspan") if cell[k] > 1)
            cells.append(f"<th{attrs}>{html.escape(cell['text'].strip()).replace(chr(10), '<br>')}</th>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return "<thead>" + "".join(rows) + "</thead>"


def check_header_tree(table_html: str, answer: dict, words: list[dict], crop_width: float = 0.0,
                      relax: frozenset[str] = frozenset()) -> dict:  # fmt: skip
    """Is the model's header an allowed rewrite of our table? `words` are the crop's text-layer words,
    {"text", "bbox": [x0, y0, x1, y1]}. Returns ok, the reasons when not ok, whether anything changed, and the
    new table(s) with our body rows byte for byte.

    `relax` is empty in the GPU run. `gate3_replay.py` passes "loose_words" (words are compared with
    `loose_tokens`, and a word cut at another place is the same word) and "unlocated_ok" (a header none of
    whose labels can be located in the text layer is not rejected for that)."""
    cut = loose_tokens if "loose_words" in relax else tokens
    out: dict[str, Any] = {"ok": False, "reasons": [], "changed": False, "tables": [], "x_checked": 0,
                           "x_violations": []}  # fmt: skip
    reasons: list[str] = out["reasons"]
    grids = rt.parse_tables(table_html)
    rows = raw_rows(table_html)
    if len(grids) != 1 or rows is None or len(rows) != grids[0].n_rows:
        reasons.append("our table cannot be cut into rows")
        return out
    grid = grids[0]
    try:
        k = int(answer["header_row_count"])
        header = [
            [{"text": str(c["text"]), "colspan": int(c["colspan"]), "rowspan": int(c["rowspan"])} for c in row]
            for row in answer["header"]
        ]
        splits = sorted({int(s) for s in answer.get("split_before_rows") or []})
    except (KeyError, TypeError, ValueError):
        reasons.append("the answer does not have the asked shape")
        return out
    header = [row for row in header if row]
    if any(c["colspan"] < 1 or c["rowspan"] < 1 for row in header for c in row):
        reasons.append("a span is smaller than 1")
        return out
    if not 0 <= k < grid.n_rows or k > 8:
        reasons.append(f"header_row_count {k} is outside the table")
        return out
    if not 1 <= len(header) <= MAX_HEADER_ROWS:
        reasons.append(f"{len(header)} header rows")
        return out
    if any(c.row < k and c.row + c.rowspan > k for c in grid.cells):
        reasons.append("one of our header cells reaches into the body")
    body_cols = max((c.col + c.colspan for c in grid.cells if c.row >= k), default=0)
    if any((r, c) not in grid.slots for r in range(k, grid.n_rows) for c in range(body_cols)):
        reasons.append("the body rows are uneven: a new header cannot repair that")
    occ, problems = _place_header(header)
    reasons.extend(problems)
    for r in range(len(header)):
        width = sum(1 for (rr, _c) in occ if rr == r)
        if width != body_cols or any((r, c) not in occ for c in range(body_cols)):
            reasons.append(f"header row {r} covers {width} columns, the body has {body_cols}")

    # words: none invented, none dropped
    old_cells = [cut(c.text) for c in grid.cells if c.row < k]
    new_cells = [cut(c["text"]) for row in header for c in row]
    old = Counter(t for cell in old_cells for t in cell)
    new = Counter(t for cell in new_cells for t in cell)
    in_crop = {t for w in words for t in cut(w["text"])}
    invented = sorted(t for t in new if t not in old and t not in in_crop)
    dropped = sorted(t for t in old if t not in new)
    if "loose_words" in relax and dropped:
        dropped, fresh = same_words_recut(old_cells, new_cells, dropped, sorted(t for t in new if t not in old))
        invented = [t for t in invented if t in fresh]
    if invented:
        reasons.append(f"words that are neither in our header nor in the text layer: {invented[:6]}")
    if dropped:
        reasons.append(f"words of our header that are gone: {dropped[:6]}")

    # every label over its columns
    if words and not reasons:
        bands, body_top = column_bands(grid, k, words)
        width = crop_width or max(w["bbox"][2] for w in words)
        index: dict[str, list[dict]] = defaultdict(list)
        for w in words:
            if (w["bbox"][1] + w["bbox"][3]) / 2 < body_top:
                for tok in tokens(w["text"]):
                    index[tok].append(w)
        for row in header:
            for cell in row:
                span = _territory(bands, cell["_col"], cell["_col"] + cell["colspan"], width)
                toks = [t for t in tokens(cell["text"]) if t in index]
                if span is None or not toks:
                    continue
                mid = (span[0] + span[1]) / 2
                xs = []
                for t in toks:  # a word printed several times in the header: the copy nearest to these columns
                    w = min(index[t], key=lambda w: abs((w["bbox"][0] + w["bbox"][2]) / 2 - mid))
                    xs.append((w["bbox"][0] + w["bbox"][2]) / 2)
                centre = sum(xs) / len(xs)
                tol = max(6.0, 0.1 * (span[1] - span[0]))
                out["x_checked"] += 1
                if not span[0] - tol <= centre <= span[1] + tol:
                    out["x_violations"].append(
                        {"text": cell["text"][:40], "col": cell["_col"], "centre": round(centre, 1),
                         "span": [round(v, 1) for v in span]}
                    )  # fmt: skip
        if out["x_violations"]:
            reasons.append(f"{len(out['x_violations'])} header labels are not over their columns")
        elif out["x_checked"] == 0 and "unlocated_ok" not in relax:
            reasons.append("no header label could be checked against the text layer")

    # splits: only where the header is printed again
    leaf = tuple(" ".join(cut(occ[(len(header) - 1, c)]["text"])) for c in range(body_cols)) if not reasons else ()
    drop: set[int] = set()
    for s in splits:
        if not k < s < grid.n_rows:
            reasons.append(f"split row {s} is outside the body")
            continue
        key = tuple(" ".join(cut(grid.slots[(s, c)].text)) if (s, c) in grid.slots else "" for c in range(body_cols))
        if key != leaf:
            reasons.append(f"row {s} is not the header printed again")
        drop.add(s)
    if reasons:
        return out

    for row in header:
        for cell in row:
            cell.pop("_col", None)
    old_header = [[(" ".join(tokens(c.text)), c.colspan, c.rowspan) for c in grid.rows[r]] for r in range(k)]
    new_header = [[(" ".join(tokens(c["text"])), c["colspan"], c["rowspan"]) for c in row] for row in header]
    was_header = grid.header_rows == k
    out["changed"] = old_header != new_header or bool(splits) or not was_header
    caption = re.search(r"<caption\b.*?</caption\s*>", table_html, flags=re.S | re.I)
    head = header_html(header)
    starts = [k, *[s + 1 for s in splits]]
    ends = [*splits, grid.n_rows]
    for i, (a, b) in enumerate(zip(starts, ends, strict=True)):
        body = "".join(rows[r] for r in range(a, b) if r not in drop)
        if body:
            out["tables"].append(
                "<table>" + (caption.group(0) if caption and i == 0 else "") + head + f"<tbody>{body}</tbody></table>"
            )
    out["ok"] = bool(out["tables"])
    return out


def parse_json(text: str) -> dict | None:
    try:
        v = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        m = re.search(r"\{.*\}", text or "", flags=re.S)
        try:
            v = json.loads(m.group(0)) if m else None
        except json.JSONDecodeError:
            v = None
    return v if isinstance(v, dict) else None


# ---- VM ------------------------------------------------------------------------------------------------------

_render_lock = threading.Lock()  # FreeType faces are shared and are not thread-safe


def render(tables: list[str], label: str) -> bytes:
    with _render_lock:
        image = rt.render_tables(tables, label=label, max_width=RENDER_WIDTH, max_height=RENDER_HEIGHT)
        return rt.png_bytes(image)


def crop_path(state, key: str) -> Path:
    import gate2_colab_a100 as g2

    return state.work / "crops" / (g2.safe(key) + ".png")


def monitor(state) -> None:
    """Every 5 s: GPU utilisation and memory to gpu_util.csv. Every 30 s: one status line."""
    import gate2_colab_a100 as g2

    with (state.work / "results" / "gpu_util.csv").open("a", encoding="utf-8") as fh:
        fh.write("unix,phase,util_pct,mem_used_mib\n")
        n = 0
        while not state.stop.wait(5):
            q = g2.gpu_query("utilization.gpu,memory.used")
            if len(q) == 2:
                fh.write(f"{time.time():.0f},{state.phase},{q[0]},{q[1]}\n")
                fh.flush()
            n += 1
            if n % 6 == 0:
                c = state.counts
                weights = "ok" if state.weights and "ERROR" not in state.weights else state.weights[:10] or "-"
                g2.log(
                    f"status phase={state.phase} gpu={q[0] if q else '?'}% vram={q[1] if len(q) > 1 else '?'}MiB "
                    f"env={state.env[:10] or '-'} weights={weights} crops={state.charts[:10] or '-'} "
                    f"rank={c['rank_done']}/{c['rank']} chosen_b={c['chosen_b']} "
                    f"header={c['header_done']}/{c['header']} accepted={c['accepted']} "
                    f"out_tokens={state.tokens_out} left={state.left() / 60:.0f}min"
                )


def prepare_crops(state) -> None:
    """PDFs from the dataset repository, then one crop per rank unit and per header table (and the crop's
    text-layer words for the header tables). One thread: PDFium is not thread-safe."""
    import gate2_chart_tools as tools
    import gate2_colab_a100 as g2
    from huggingface_hub import snapshot_download

    try:
        if g2.sh(APT_FONTS, state.work / "logs" / "apt.log", timeout=300) != 0:
            g2.log("the font packages did not install: text outside the built-in fonts is drawn as boxes")
        ds = state.manifest["dataset"]
        jobs = [*state.manifest["rank_units"], *state.manifest["header_tables"]]
        files = sorted({j["pdf"] for j in jobs})
        root = Path(snapshot_download(ds["repo"], repo_type="dataset", revision=ds["revision"], allow_patterns=files))
        missing = [f for f in files if not (root / f).exists()]
        if missing:
            raise RuntimeError(f"{len(missing)} PDFs missing from the dataset snapshot, e.g. {missing[:3]}")
        n = 0
        for j in jobs:
            path = crop_path(state, j["key"])
            if path.exists():
                continue
            chart = tools.load_chart(root / j["pdf"], int(j.get("page", 0)), j["box"])
            chart.image.save(path)
            words = [{"text": w["text"], "bbox": w["bbox"]} for w in chart.words]
            path.with_suffix(".json").write_text(json.dumps({"size": chart.size, "words": words}), encoding="utf-8")
            n += 1
        g2.log(f"crops ready: {n} prepared for {len(jobs)} jobs")
        state.charts = "ok"
    except Exception as exc:
        state.charts = f"ERROR: {type(exc).__name__}: {str(exc)[:200]}"
        g2.log(f"crops FAILED: {state.charts}")


def ask_rank(state, chat, crop_png: bytes, first: list[str], second: list[str], mode: str) -> dict:
    """One ranking question. Returns the parsed answer, or {"better": None, "error": ...}."""
    import gate2_colab_a100 as g2

    content = rank_content(crop_png, render(first, "Candidate 1"), render(second, "Candidate 2"), mode, g2.data_url)
    r = chat.client.post("/chat/completions", json={
        "model": g2.SERVED, "messages": [{"role": "user", "content": content}],
        "max_tokens": RANK_MAX_TOKENS, "temperature": 0.0, **chat.effort(),
        "response_format": {"type": "json_schema", "json_schema": {"name": "rank", "schema": RANK_SCHEMA}},
    })  # fmt: skip
    if r.status_code != 200:
        return {"better": None, "error": f"HTTP {r.status_code}: {r.text[:200]}"}
    data = r.json()
    used = int((data.get("usage") or {}).get("completion_tokens") or 0)
    with state.lock:
        state.tokens_out += used
    answer = parse_json(data["choices"][0]["message"].get("content") or "")
    if not answer or answer.get("better") not in ("1", "2", "same"):
        return {"better": None, "error": "no JSON answer", "tokens_out": used}
    return {**answer, "tokens_out": used}


def rank_pair(state, chat, crop_png: bytes, a: list[str], b: list[str], mode: str) -> dict:
    ab = ask_rank(state, chat, crop_png, a, b, mode)
    ba = ask_rank(state, chat, crop_png, b, a, mode)
    return {**rank_decision(ab.get("better"), ba.get("better")), "votes": {"ab": ab, "ba": ba}}


def run_rank_unit(state, chat, unit: dict) -> dict:
    import gate2_colab_a100 as g2

    row: dict[str, Any] = {"key": unit["key"], "id": unit["id"], "mode": unit["mode"]}
    t0 = time.monotonic()
    try:
        crop = g2.png_bytes(crop_path(state, unit["key"]), CROP_SIDE)
        row.update(rank_pair(state, chat, crop, unit["a"], unit["b"], unit["mode"]))
        row["ok"] = all(v.get("better") for v in row["votes"].values())
    except Exception as exc:
        row.update(ok=False, choice="none", error=f"{type(exc).__name__}: {str(exc)[:300]}")
    row["seconds"] = round(time.monotonic() - t0, 1)
    with state.lock:
        state.counts["rank_done"] += 1
        state.counts["chosen_b"] += row.get("choice") == "b"
    return row


def run_header_table(state, chat, job: dict) -> dict:
    import gate2_chart_tools as tools
    import gate2_colab_a100 as g2

    row: dict[str, Any] = {"key": job["key"], "id": job["id"], "table": job["table"]}
    t0 = time.monotonic()
    try:
        path = crop_path(state, job["key"])
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        crop = g2.png_bytes(path, CROP_SIDE)
        grids = rt.parse_tables(job["html"])
        if len(grids) != 1:
            row.update(ok=True, status="unparsed")
            return row
        grid = grids[0]
        prompt = TREE_PROMPT.format(cols=grid.n_cols, rows=grid.n_rows, outline=table_outline(grid))
        turn = chat.stream({
            "messages": [{"role": "user", "content": [g2.data_url(crop), {"type": "text", "text": prompt}]}],
            "max_tokens": TREE_MAX_TOKENS, "temperature": 0.0, **chat.effort(),
            "response_format": {"type": "json_schema", "json_schema": {"name": "header", "schema": TREE_SCHEMA}},
        }, tools.LoopStopper(max_chars=16000))  # fmt: skip
        used = int((turn["usage"] or {}).get("completion_tokens") or 0)
        with state.lock:
            state.tokens_out += used
        row["tokens_out"] = used
        answer = parse_json(turn["content"])
        if turn["stopped"] or answer is None:
            row.update(ok=True, status="looped" if turn["stopped"] else "no_answer", raw=turn["content"][:300])
            return row
        row["answer"] = answer
        check = check_header_tree(job["html"], answer, meta["words"], float(meta["size"][0]))
        row["check"] = {k: check[k] for k in ("ok", "reasons", "changed", "x_checked", "x_violations")}
        if not check["ok"]:
            row.update(ok=True, status="rejected_check")
        elif not check["changed"]:
            row.update(ok=True, status="unchanged")
        else:
            row["new_tables"] = check["tables"]
            ranked = rank_pair(state, chat, crop, [job["html"]], check["tables"], "table")
            row["rank"] = ranked
            row.update(ok=all(v.get("better") for v in ranked["votes"].values()),
                       status="accepted" if ranked["choice"] == "b" else "rolled_back")  # fmt: skip
    except Exception as exc:
        row.update(ok=False, status="error", error=f"{type(exc).__name__}: {str(exc)[:300]}")
    finally:
        row["seconds"] = round(time.monotonic() - t0, 1)
        with state.lock:
            state.counts["header_done"] += 1
            state.counts["accepted"] += row.get("status") == "accepted"
    return row


def run_all(state, chat) -> dict:
    import gate2_colab_a100 as g2

    results = state.work / "results"
    paths = {"rank": results / "rank.jsonl", "header": results / "header.jsonl"}
    done = {name: g2.done_keys(p) for name, p in paths.items()}
    units, tables = state.manifest["rank_units"], state.manifest["header_tables"]
    state.counts.update(rank=len(units), header=len(tables), rank_done=len(done["rank"]),
                        header_done=len(done["header"]))  # fmt: skip
    write = threading.Lock()
    with paths["rank"].open("a", encoding="utf-8") as rank_fh, paths["header"].open("a", encoding="utf-8") as head_fh, \
            ThreadPoolExecutor(max_workers=IN_FLIGHT) as pool:  # fmt: skip
        futures = {}
        for u in units:
            if u["key"] not in done["rank"]:
                futures[pool.submit(run_rank_unit, state, chat, u)] = rank_fh
        for t in tables:
            if t["key"] not in done["header"]:
                futures[pool.submit(run_header_table, state, chat, t)] = head_fh
        for fut in as_completed(futures):
            with write:
                futures[fut].write(json.dumps(fut.result(), ensure_ascii=False, default=str) + "\n")
                futures[fut].flush()
            if state.left() < 30:
                for f in futures:
                    f.cancel()
                g2.log("deadline reached: leaving the remaining jobs unanswered")
                break

    def rows(path: Path) -> list[dict]:
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]

    rank_rows, head_rows = rows(paths["rank"]), rows(paths["header"])
    return {
        "rank_units": len(units),
        "rank_rows": len(rank_rows),
        "rank_choice": dict(Counter(r.get("choice", "?") for r in rank_rows)),
        "header_tables": len(tables),
        "header_rows": len(head_rows),
        "header_status": dict(Counter(r.get("status", "?") for r in head_rows)),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True, help="the VM payload written by the launcher")
    ap.add_argument("--work-dir", type=Path, default=Path("/content/gate3"))
    ap.add_argument("--deadline-min", type=float, default=45.0, help="stop starting work after this many minutes")
    ap.add_argument("--limit", type=int, default=0, help="only the first N rank units and N header tables")
    args = ap.parse_args(argv)

    if sys.platform != "linux" or shutil.which("nvidia-smi") is None:
        print("This runner is for the Colab GPU VM. It does nothing on a machine without an NVIDIA GPU.")
        return 2

    import subprocess

    import gate2_colab_a100 as g2

    work = args.work_dir
    for sub in ("results", "logs", "crops"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if args.limit:
        manifest["rank_units"] = manifest["rank_units"][: args.limit]
        manifest["header_tables"] = manifest["header_tables"][: args.limit]
    state = g2.State(work, manifest, time.monotonic() + 60 * args.deadline_min)
    state.counts = {"rank": 0, "rank_done": 0, "chosen_b": 0, "header": 0, "header_done": 0, "accepted": 0}
    gpu = g2.gpu_query("name,memory.total")
    g2.log(f"GPU: {gpu}")
    summary: dict[str, Any] = {"gpu": gpu, "model": manifest["model"]}
    server = None
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        threading.Thread(target=monitor, args=(state,), daemon=True).start()
        state.phase = "prepare"
        if g2.sh(g2.INSTALLS[0][0], work / "logs" / "env.log") != 0:
            raise RuntimeError("could not install the runner's libraries")
        # Load what the preparation thread uses before the vLLM install starts replacing libraries on disk.
        import gate2_chart_tools  # noqa: F401
        import pypdfium2.raw  # noqa: F401
        from huggingface_hub import snapshot_download  # noqa: F401
        from PIL import Image

        Image.init()
        threads = [threading.Thread(target=fn, args=(state,), daemon=True)
                   for fn in (g2.build_env, g2.download_weights, prepare_crops)]  # fmt: skip
        for t in threads:
            t.start()
        while not (state.env and state.weights and state.charts) and state.left() > 120:
            time.sleep(2)
        problems = [v for v in (state.env, state.weights, state.charts) if v.startswith("ERROR") or not v]
        if problems:
            raise RuntimeError(f"preparation failed: {problems[0] or 'not ready before the deadline'}")
        state.phase = "load"
        t0 = time.monotonic()
        for i, flags in enumerate(g2.SERVE_FLAGS):
            g2.free_gpu(None)
            server = g2.start_server(state, flags, work / "logs" / "serve.log")
            if server is not None:
                summary["serve_flags"] = i
                break
        if server is None:
            raise RuntimeError("vllm did not start with any flag set (see serve.log.tail.txt)")
        summary["load_seconds"] = round(time.monotonic() - t0, 1)
        summary["vram_after_load_mib"] = g2.gpu_query("memory.used")
        chat = g2.Chat()
        summary["probe"] = chat.probe()
        g2.log(f"probe: {json.dumps(summary['probe'])[:400]}")
        state.phase = "inference"
        t1 = time.monotonic()
        summary["run"] = run_all(state, chat)
        summary["inference_seconds"] = round(time.monotonic() - t1, 1)
        summary["tokens_out"] = state.tokens_out
        summary["status"] = "ok"
    except Exception as exc:
        summary["status"] = f"failed: {type(exc).__name__}: {str(exc)[:400]}"
        g2.log(f"GATE3 FAILED: {summary['status']}")
    finally:
        state.phase = "wrap-up"
        g2.free_gpu(server)
        state.stop.set()
        results = work / "results"
        for name in sorted(p.name for p in (work / "logs").glob("*.log")):
            (results / f"{name}.tail.txt").write_text(g2.tail(work / "logs" / name, 150), encoding="utf-8")
        summary["finished_unix"] = time.time()
        (results / "DONE.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
        out_tar = work / "gate3_results.tar.gz"
        with tarfile.open(out_tar, "w:gz") as tf:
            tf.add(results, arcname="gate3")
        g2.log(f"results: {out_tar} ({out_tar.stat().st_size / 1e6:.1f} MB)")
        g2.log(
            "GATE3-SUMMARY " + json.dumps({k: summary.get(k) for k in ("status", "run", "serve_flags")}, default=str)
        )
        g2.log("GATE3-FINISHED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
