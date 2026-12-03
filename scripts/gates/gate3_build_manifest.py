"""Gate 3 manifest: table pages for the render-back ranker and the frozen-body header rewrite. Dev fold only.

    uv run python scripts/gates/gate3_build_manifest.py        # writes scripts/gates/gate3_manifest.json

Slice A (ranker, scanned complex headers): the 82 scanned dev `complex_table_headers` pages of Gate 1. Each page
has two readings that already exist: the `open90_v6` tables (candidate "a") and the `granite-vision-5.0-4b`
tables of the Gate 1 run (candidate "b"). A page is ranked table by table when our table count, the number of
table crops and the number of answered crops agree; otherwise it is ranked once as a whole page.

Slice B (header rewrite, born-digital): 40 target pages and 40 control pages.

    targets   dev table pages with a text layer whose loss is mostly a header loss. A page's header loss is
              (1 - score) x the share of its scorer events that are header events (weighted critical 3, major 2,
              minor 1). The 40 largest are taken, among pages whose body values are in the text layer (at
              least 90% of the body tokens of our tables), because the rewrite keeps the body as it is.
    controls  40 other dev table pages with a text layer and a score of 0.95 or more (seed 42).

The page score and the scorer's event labels of our own baseline run are used to choose pages, and stay in this
file. They are not sent to the VM: `vm_payload` holds ids, crop boxes and our own HTML tables only. No reference
text is read. Table crops on born-digital pages come from where the table's own words sit in the text layer,
joined with the cached Heron table box they overlap. One process, one PDF open at a time.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gate0_tables  # noqa: E402
import otsl  # noqa: E402
from common import (  # noqa: E402
    DATA,
    GATES_OUT,
    GT_REVISION,
    HAS_TEXT_LAYER,
    RUN_DEV,
    TABLE_SUBSETS,
    Pacer,
    assert_dev,
    dev_scores,
    folds,
    load_json,
    open_page,
    output_markdown,
    page_size,
    pdf_path,
    rss_mb,
    text_layer_chars,
    words_pt,
)
from gate1_build_manifest import TABLE_SCORE, _drop_nested, _norm, heron, reading_order  # noqa: E402
from gate2_build_manifest import MODEL  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "gate3_manifest.json"
GATE1_MANIFEST = HERE / "gate1_manifest.json"
GATE1_ROWS = GATES_OUT / "gate1" / "gate1" / "granite_vision.jsonl"
SEED = 42
N_TARGET = 40
N_CONTROL = 40
CONTROL_MIN = 0.95
BODY_MATCH_MIN = 0.90
RSS_CAP_MB = 300.0
PAD = 0.012
# Scorer events a new header (or a split) can remove without touching a body cell.
HEADER_EVENTS = (
    "header rows differ",
    "label reworded",
    "row-label header differs",
    "values under another label",
    "tables merged",
)
WEIGHT = {"critical": 3, "major": 2, "minor": 1}
TRIGGERS = ("R1_uneven_rows", "R3_side_by_side", "R4_repeated_header", "R5a_flat_header_output", "R5b_flat_header_pdf")


def html_tables(markdown: str) -> list[str]:
    return re.findall(r"<table\b.*?</table>", markdown, flags=re.S | re.I)


def sha(tables: list[str]) -> str:
    return hashlib.sha1("\n".join(tables).encode("utf-8")).hexdigest()[:16]


def _shape(table_html: str) -> list[list[tuple[str, int, int]]]:
    return [
        [(" ".join(c.text.split()), c.rowspan, c.colspan) for c in row]
        for t in gate0_tables.parse_tables(table_html)
        for row in t.rows
    ]


def same_tables(a: list[str], b: list[str]) -> bool:
    return [_shape(t) for t in a] == [_shape(t) for t in b]


# --------------------------------------------------------------------------- slice A


def granite_rows() -> dict[str, list[list[str]]]:
    """page id -> the HTML tables of every answered crop, in crop order (Gate 1, granite-vision)."""
    if not GATE1_ROWS.exists():
        raise SystemExit(f"{GATE1_ROWS} is missing: Gate 1 has to be downloaded first")
    by_id: dict[str, list[tuple[int, list[str]]]] = defaultdict(list)
    for line in GATE1_ROWS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("ok"):
                by_id[r["id"]].append((int(r["part"]), otsl.otsl_to_html(r["output"])))
    return {e: [t for _, t in sorted(parts, key=lambda x: x[0])] for e, parts in by_id.items()}


def union(boxes: list[list[float]]) -> list[float] | None:
    if not boxes:
        return None
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def slice_a_units(example_id: str, boxes: list[list[float]], gv: list[list[str]]) -> list[dict]:
    """The ranking units of one page, each with its two candidates' tables under "a" (ours) and "b"."""
    ours = html_tables(output_markdown(assert_dev(example_id)))
    if boxes and len(ours) == len(boxes) == len(gv):
        units = [{"mode": "table", "box": boxes[k], "a": [ours[k]], "b": gv[k]} for k in range(len(boxes))]
    else:
        units = [{"mode": "page", "box": union(boxes), "a": ours, "b": [t for part in gv for t in part]}]
    for k, u in enumerate(units):
        u["unit"] = k
        u["skip"] = (
            "no_a" if not u["a"] else "no_b" if not u["b"] else "identical" if same_tables(u["a"], u["b"]) else ""
        )
    return units


def slice_a() -> list[dict]:
    g1 = load_json(GATE1_MANIFEST)
    by_id = {p["id"]: p for p in g1["pages"]}
    gv = granite_rows()
    pages = []
    for e in g1["slices"]["scanned_complex_headers"]["ids"]:
        p = by_id[assert_dev(e)]
        units = slice_a_units(e, p["table_boxes"], gv.get(e, []))
        pages.append(
            {
                "id": e,
                "pdf": p["pdf"],
                "page": 0,
                "slice": "A",
                "baseline": p["baseline"],
                "units": [
                    {
                        "unit": u["unit"],
                        "mode": u["mode"],
                        "box": u["box"],
                        "tables_a": len(u["a"]),
                        "tables_b": len(u["b"]),
                        "sha_a": sha(u["a"]),
                        "sha_b": sha(u["b"]),
                        "skip": u["skip"],
                    }
                    for u in units
                ],
            }
        )
    return pages


# --------------------------------------------------------------------------- slice B


def scorer_events() -> dict[str, list[dict]]:
    """dev table page -> the event list the scorer recorded for our baseline output (labels and counts)."""
    out: dict[str, list[dict]] = {}
    for subset in TABLE_SUBSETS:
        report = load_json(RUN_DEV / "out" / subset / "v6-final-dev" / "_evaluation_report.json")
        for ex in report["per_example_results"]:
            if folds().get(ex["example_id"]) != "dev":
                continue
            m = next((m for m in ex["metrics"] if m["metric_name"] == "table_next"), None)
            if m is not None:
                out[ex["example_id"]] = (m.get("metadata") or {}).get("policy_inputs") or []
    return out


def header_share(events: list[dict]) -> tuple[float, list[str]]:
    head = other = 0
    kinds: set[str] = set()
    for ev in events:
        kind = re.split(r"[:(]", ev["label"])[0].strip()
        w = WEIGHT.get(ev.get("severity", ""), 0) * int(ev.get("count", 1))
        if kind in HEADER_EVENTS:
            head += w
            kinds.add(kind)
        else:
            other += w
    return (head / (head + other) if head else 0.0), sorted(kinds)


def table_geometry(example_id: str, db: sqlite3.Connection) -> dict:
    """Where each of our tables is on the page, and how much of the body is in the text layer."""
    markdown = output_markdown(assert_dev(example_id))
    raw = html_tables(markdown)
    tables = gate0_tables.parse_tables("\n".join(raw))
    with open_page(pdf_path(example_id)) as page:
        pw, ph = page_size(page)
        words = words_pt(page)
    index: dict[str, list] = defaultdict(list)
    for w in words:
        for tok in gate0_tables.tokens(w.text):
            index[tok].append(w)
    det = heron(example_id, db)
    heron_boxes: list[list[float]] = []
    if det is not None:
        hw, hh = float(det["width"]), float(det["height"])
        heron_boxes = reading_order(
            _drop_nested(
                [
                    _norm(d["box"], hw, hh, PAD)
                    for d in det.get("detections") or []
                    if d["label"] == "table" and d["score"] >= TABLE_SCORE
                ]
            )
        )
    table_tokens = Counter(tok for t in tables for row in t.rows for c in row for tok in gate0_tables.tokens(c.text))
    body = found = 0
    out = []
    aligned = len(raw) == len(tables)  # false when a table is nested or empty: boxes are then by order only
    for k, t in enumerate(tables):
        head_rows = gate0_tables._header_rows(t)
        for row in t.rows[head_rows:]:
            for c in row:
                toks = gate0_tables.tokens(c.text)
                body += len(toks)
                found += sum(1 for tok in toks if tok in index)
        loc = gate0_tables.locate(t, table_tokens, index)
        cells = sum(len(r) for r in t.rows)
        box, source = None, "page"
        if loc.n_located >= max(4, cells // 5):
            bs = list(loc.cell_box.values())
            box = union([list(b) for b in bs])
            box = [box[0] / pw, box[1] / ph, box[2] / pw, box[3] / ph]
            source = "text_layer"
            for hb in heron_boxes:  # the detector's box holds the header words that are not anchors
                ix = max(0.0, min(box[2], hb[2]) - max(box[0], hb[0]))
                iy = max(0.0, min(box[3], hb[3]) - max(box[1], hb[1]))
                if ix * iy >= 0.5 * (box[2] - box[0]) * (box[3] - box[1]):
                    box = union([box, hb])
                    source = "text_layer+heron"
            box = [round(max(0.0, box[0] - PAD), 4), round(max(0.0, box[1] - PAD), 4),
                   round(min(1.0, box[2] + PAD), 4), round(min(1.0, box[3] + PAD), 4)]  # fmt: skip
        elif len(heron_boxes) == len(tables):
            box, source = [round(v, 4) for v in heron_boxes[k]], "heron"
        out.append(
            {
                "index": k,
                "box": box,
                "box_source": source,
                "rows": t.n_rows,
                "cols": t.n_cols,
                "header_rows": head_rows,
                "uneven": len(set(t.widths)) > 1,
                "sha": sha([raw[k]]) if aligned else "",
            }
        )
    return {"tables": out, "aligned": aligned, "body_match": round(found / body, 4) if body else 0.0}


def slice_b(exclude: set[str]) -> tuple[list[dict], dict]:
    scores, chars = dev_scores(), text_layer_chars()
    events = scorer_events()
    gate0 = load_json(GATES_OUT / "gate0" / "gate0b.json")["pages"]
    born = sorted(e for e in events if chars[e] >= HAS_TEXT_LAYER and e not in exclude)
    ranked = []
    for e in born:
        share, kinds = header_share(events[e])
        if share > 0 and scores[e] < CONTROL_MIN:
            ranked.append((round((1 - scores[e]) * share, 6), e, round(share, 4), kinds))
    ranked.sort(key=lambda r: (-r[0], r[1]))

    db = sqlite3.connect(f"file:{DATA / 'cache' / 'index.sqlite'}?mode=ro", uri=True)
    pacer = Pacer(cap_mb=RSS_CAP_MB, every=10)
    pages: list[dict] = []
    dropped: Counter = Counter()

    def entry(e: str, role: str, extra: dict) -> dict | None:
        geo = table_geometry(e, db)
        pacer.tick()
        if not geo["tables"] or not geo["aligned"]:
            dropped["no usable table"] += 1
            return None
        if role == "target" and geo["body_match"] < BODY_MATCH_MIN:
            dropped["body not in the text layer"] += 1
            return None
        flags = (gate0.get(e) or {}).get("flags") or {}
        return {
            "id": assert_dev(e),
            "pdf": f"{e}.pdf",
            "page": 0,
            "slice": "B",
            "role": role,
            "baseline": round(scores[e], 6),
            "body_match": geo["body_match"],
            "triggers": [t for t in TRIGGERS if flags.get(t)],
            **extra,
            "tables": geo["tables"],
        }

    try:
        for loss, e, share, kinds in ranked:
            if sum(1 for p in pages if p["role"] == "target") == N_TARGET:
                break
            p = entry(e, "target", {"header_loss": loss, "header_share": share, "header_events": kinds})
            if p:
                pages.append(p)
        targets = {p["id"] for p in pages}
        pool = [e for e in born if scores[e] >= CONTROL_MIN and e not in targets]
        order = random.Random(SEED).sample(pool, len(pool))
        for e in order:
            if sum(1 for p in pages if p["role"] == "control") == N_CONTROL:
                break
            p = entry(e, "control", {})
            if p:
                pages.append(p)
    finally:
        db.close()
    n_tables = len(events)
    head_pages = [r for r in ranked]
    info = {
        "dev_table_pages": n_tables,
        "born_digital": len(born),
        "pages_with_a_header_event_under_0.95": len(head_pages),
        "their_header_loss_in_points_of_all_dev_table_pages": round(100 * sum(r[0] for r in head_pages) / n_tables, 3),
        "control_pool": len(pool),
        "dropped": dict(dropped),
    }
    return sorted(pages, key=lambda p: (p["role"] != "target", p["id"])), info


# --------------------------------------------------------------------------- what the VM gets


def vm_payload(manifest: dict) -> dict:
    """Ids, crop boxes and our own candidate tables. Checked against the hashes in the manifest, so the payload
    is the one the manifest was built from. Nothing derived from the reference goes in."""
    gv = granite_rows()
    g1 = {p["id"]: p for p in load_json(GATE1_MANIFEST)["pages"]}
    units, tables = [], []
    for p in manifest["pages"]:
        e = assert_dev(p["id"])
        if p["slice"] == "A":
            fresh = slice_a_units(e, g1[e]["table_boxes"], gv.get(e, []))
            if len(fresh) != len(p["units"]):
                raise SystemExit(f"{e}: the candidates changed since the manifest was built; rebuild it")
            for u, m in zip(fresh, p["units"], strict=True):
                if (sha(u["a"]), sha(u["b"])) != (m["sha_a"], m["sha_b"]):
                    raise SystemExit(f"{e}: the candidates changed since the manifest was built; rebuild it")
                if not m["skip"]:
                    units.append({"key": f"A|{e}|{m['unit']}", "id": e, "pdf": p["pdf"], "page": p["page"],
                                  "mode": m["mode"], "box": m["box"], "a": u["a"], "b": u["b"]})  # fmt: skip
        else:
            raw = html_tables(output_markdown(e))
            for t in p["tables"]:
                if sha([raw[t["index"]]]) != t["sha"]:
                    raise SystemExit(f"{e}: our tables changed since the manifest was built; rebuild it")
                tables.append({"key": f"B|{e}|{t['index']}", "id": e, "pdf": p["pdf"], "page": p["page"],
                               "table": t["index"], "box": t["box"], "html": raw[t["index"]]})  # fmt: skip
    return {"dataset": manifest["dataset"], "model": manifest["model"], "rank_units": units, "header_tables": tables}


def main() -> int:
    a_pages = slice_a()
    b_pages, b_info = slice_b({p["id"] for p in a_pages})
    units = [u for p in a_pages for u in p["units"]]
    targets = [p for p in b_pages if p["role"] == "target"]
    controls = [p for p in b_pages if p["role"] == "control"]

    def mean(rows: list[dict]) -> float:
        return round(sum(p["baseline"] for p in rows) / len(rows), 4) if rows else 0.0

    manifest = {
        "task": "G3 tables: render-back ranker and frozen-body header rewrite (dev fold only)",
        "dataset": {"repo": "llamaindex/ParseBench-2", "revision": GT_REVISION, "repo_type": "dataset"},
        "baseline_run": "open90_v6 (runs/fable90/v6-final-dev)",
        "seed": SEED,
        "model": MODEL,
        "slice_a": {
            "pages": len(a_pages),
            "baseline_mean": mean(a_pages),
            "units": len(units),
            "units_to_rank": sum(1 for u in units if not u["skip"]),
            "modes": dict(Counter(u["mode"] for u in units)),
            "skipped": dict(Counter(u["skip"] for u in units if u["skip"])),
            "candidate_b": "granite-vision-5.0-4b, Gate 1 run (76.79 on these pages; 88.57 with a perfect choice)",
        },
        "slice_b": {
            "targets": {
                "pages": len(targets),
                "tables": sum(len(p["tables"]) for p in targets),
                "baseline_mean": mean(targets),
                "with_a_trigger": sum(1 for p in targets if p["triggers"]),
                "header_events": dict(Counter(k for p in targets for k in p["header_events"]).most_common()),
            },
            "controls": {
                "pages": len(controls),
                "tables": sum(len(p["tables"]) for p in controls),
                "baseline_mean": mean(controls),
            },
            "box_sources": dict(Counter(t["box_source"] for p in b_pages for t in p["tables"])),
            "pool": b_info,
        },
        "pages": a_pages + b_pages,
    }
    OUT.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    payload = vm_payload(manifest)  # also proves the manifest and the caches agree
    a, b = manifest["slice_a"], manifest["slice_b"]
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} KB); peak RSS {rss_mb():.0f} MB")
    print(f"  slice A  {a['pages']} pages, baseline mean {100 * a['baseline_mean']:.2f}; {a['units']} units "
          f"({a['modes']}), {a['units_to_rank']} to rank, skipped {a['skipped']}")  # fmt: skip
    t, c = b["targets"], b["controls"]
    print(f"  slice B  targets  {t['pages']} pages, {t['tables']} tables, mean {100 * t['baseline_mean']:.2f}, "
          f"{t['with_a_trigger']} with a no-reference trigger; events {t['header_events']}")  # fmt: skip
    print(f"           controls {c['pages']} pages, {c['tables']} tables, baseline mean {100 * c['baseline_mean']:.2f}")
    print(f"           boxes {b['box_sources']}; pool {b['pool']}")
    size = len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    print(f"  VM payload: {len(payload['rank_units'])} rank units, {len(payload['header_tables'])} header tables, "
          f"{size / 1e3:.0f} KB")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
