"""Gate 2 manifest: 48 unlabelled dev chart pages in four strata plus 20 control pages. Dev fold only.

    uv run python scripts/gates/gate2_build_manifest.py        # writes scripts/gates/gate2_manifest.json

Pool: dev chart pages with the dataset tag `need_estimate` (values not printed on the chart). Strata, each page
in the first one it fits:

    3d             10   dataset tag `3d_chart`
    multi_chart    10   four or more charts on the page
    raster         12   fewer than 8 painted vector marks inside the page's chart boxes
    vector_line    16   8 or more such marks and every chart on the page a line chart

Marks are counted inside the chart boxes, not on the page: Gate 0A's page-level count of 60 paths also counts
table rules and page furniture around a chart that is itself an image.

Controls: 20 other pool pages whose baseline `chart_next` is 0.95 or more. Both draws use seed 42.

The reference file is used for three things only: the tags, how many charts the page has and their type (to
place a page in a stratum). No reference value is read and none goes into the manifest. Chart boxes are the
`picture` boxes of the cached Heron layout. One process, one PDF open at a time.
"""

from __future__ import annotations

import json
import random
import sqlite3
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    DATA,
    GT_REVISION,
    Pacer,
    assert_dev,
    dev_ids,
    dev_scores,
    gt_json,
    open_page,
    page_size,
    pdf_path,
    rss_mb,
)
from gate1_build_manifest import _drop_nested, _norm, heron, reading_order  # noqa: E402

OUT = Path(__file__).resolve().parent / "gate2_manifest.json"
SEED = 42
STRATA = {"3d": 10, "multi_chart": 10, "raster": 12, "vector_line": 16}
N_CONTROL = 20
CONTROL_MIN = 0.95
PICTURE_SCORE = 0.5
MIN_SIDE = 0.10  # a chart box is at least this share of the page on each side
VECTOR_MIN_MARKS = 8  # as `gate2_chart_tools.load_chart` decides between "vector" and "raster"
MODEL = {
    "key": "inkling2_mini",
    "repo": "thinkingmachines/Inkling-2-Mini",
    "revision": "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
    "size_gb": 20.2,
}


def chart_boxes(example_id: str, db: sqlite3.Connection) -> list[list[float]]:
    det = heron(example_id, db)
    if det is None:
        return []
    w, h = float(det["width"]), float(det["height"])
    boxes = [
        _norm(d["box"], w, h, 0.01)
        for d in det.get("detections") or []
        if d["label"] == "picture" and d["score"] >= PICTURE_SCORE
    ]
    boxes = [b for b in boxes if b[2] - b[0] >= MIN_SIDE and b[3] - b[1] >= MIN_SIDE]
    return reading_order(_drop_nested(boxes))


def marks_in_boxes(example_id: str, boxes: list[list[float]]) -> int:
    """Painted, non-white paths whose centre lies in a chart box and that are smaller than half of it."""
    from docparse.pdf.graphics import page_shapes

    with open_page(pdf_path(example_id)) as page:
        pw, ph = page_size(page)
        shapes = page_shapes(page)
    n = 0
    for s in shapes:
        colour = s.fill if s.fill is not None else s.stroke
        pts = [q for sub in s.subpaths for q in sub]
        if colour is None or min(colour) >= 246 or not pts:
            continue
        x0, x1 = min(q[0] for q in pts) / pw, max(q[0] for q in pts) / pw
        y0, y1 = min(q[1] for q in pts) / ph, max(q[1] for q in pts) / ph
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        for b in boxes:
            if (
                b[0] <= cx <= b[2]
                and b[1] <= cy <= b[3]
                and (x1 - x0) * (y1 - y0) < 0.5 * (b[2] - b[0]) * (b[3] - b[1])
            ):
                n += 1
                break
    return n


def main() -> int:
    scores = dev_scores()
    pool = []
    pacer = Pacer()
    db = sqlite3.connect(f"file:{DATA / 'cache' / 'index.sqlite'}?mode=ro", uri=True)
    for e in dev_ids(("charts",)):
        meta = gt_json(e)  # tags, chart count and chart type only
        tags = meta.get("tags") or []
        if "need_estimate" not in tags:
            continue
        tables = (meta.get("metadata") or {}).get("chart_tables") or []
        types = sorted({str(t.get("chart_type") or "") for t in tables})
        boxes = chart_boxes(e, db)
        pool.append({"id": assert_dev(e), "tag_3d": "3d_chart" in tags, "n_charts": len(tables), "types": types,
                     "boxes": boxes, "marks": marks_in_boxes(e, boxes or [[0.0, 0.0, 1.0, 1.0]])})  # fmt: skip
        pacer.tick()
    db.close()

    def stratum(p: dict) -> str | None:
        if p["tag_3d"]:
            return "3d"
        if p["n_charts"] >= 4:
            return "multi_chart"
        if p["marks"] < VECTOR_MIN_MARKS:
            return "raster"
        if p["types"] == ["line"]:
            return "vector_line"
        return None

    rng = random.Random(SEED)
    by_stratum: dict[str, list[dict]] = {name: [] for name in STRATA}
    for p in pool:
        s = stratum(p)
        if s:
            by_stratum[s].append(p)
    picked: dict[str, str] = {}
    for name, n in STRATA.items():
        ids = sorted(p["id"] for p in by_stratum[name])
        if len(ids) < n:
            raise SystemExit(f"stratum {name}: only {len(ids)} pages, {n} wanted")
        for e in rng.sample(ids, n):
            picked[e] = name
    controls = sorted(p["id"] for p in pool if p["id"] not in picked and scores[p["id"]] >= CONTROL_MIN)
    for e in rng.sample(controls, N_CONTROL):
        picked[e] = "control"

    info = {p["id"]: p for p in pool}
    pages = []
    for e in sorted(picked):
        boxes = info[e]["boxes"]
        pages.append(
            {
                "id": e,
                "pdf": f"{e}.pdf",
                "page": 0,
                "stratum": picked[e],
                "baseline": round(scores[e], 6),
                "marks_in_charts": info[e]["marks"],
                "charts_in_reference": info[e]["n_charts"],
                "charts": [{"index": k, "box": b} for k, b in enumerate(boxes or [[0.0, 0.0, 1.0, 1.0]])],
                "whole_page": not boxes,  # no chart box in the cached layout: the page is one crop
            }
        )

    def summary(name: str) -> dict:
        rows = [p for p in pages if p["stratum"] == name]
        return {
            "pages": len(rows),
            "pool": len(controls) if name == "control" else len(by_stratum[name]),
            "charts": sum(len(p["charts"]) for p in rows),
            "baseline_mean": round(sum(p["baseline"] for p in rows) / len(rows), 4),
        }

    target = [p for p in pages if p["stratum"] != "control"]
    manifest = {
        "task": "G2 hybrid chart measurement on unlabelled dev chart pages (dev fold only)",
        "dataset": {"repo": "llamaindex/ParseBench-2", "revision": GT_REVISION, "repo_type": "dataset"},
        "baseline_run": "open90_v6 (runs/fable90/v6-final-dev)",
        "seed": SEED,
        "model": MODEL,
        "pool": {"need_estimate_dev_pages": len(pool), "unplaced": sum(1 for p in pool if stratum(p) is None)},
        "strata": {name: summary(name) for name in [*STRATA, "control"]},
        "targeted": {
            "pages": len(target),
            "charts": sum(len(p["charts"]) for p in target),
            "baseline_mean": round(sum(p["baseline"] for p in target) / len(target), 4),
        },
        "episodes": sum(len(p["charts"]) for p in pages),
        "notes": {
            "chart_count_mismatch": sum(1 for p in pages if len(p["charts"]) != p["charts_in_reference"]),
            "whole_page_crops": sum(1 for p in pages if p["whole_page"]),
            "reference_types_seen": dict(Counter(t for p in pool for t in p["types"]).most_common()),
        },
        "pages": pages,
    }
    OUT.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} KB); pool {len(pool)} pages; peak RSS {rss_mb():.0f} MB")
    for name, s in manifest["strata"].items():
        print(f"  {name:12s} {s['pages']:3d} pages of {s['pool']:3d}, {s['charts']:3d} chart crops, "
              f"baseline mean {100 * s['baseline_mean']:.1f}")  # fmt: skip
    t = manifest["targeted"]
    print(
        f"  targeted     {t['pages']:3d} pages, {t['charts']} chart crops, baseline mean {100 * t['baseline_mean']:.1f}"
    )
    print(f"  episodes {manifest['episodes']}; notes {manifest['notes']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
