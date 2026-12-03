"""Build `scripts/gates/gate1_manifest.json`: the dev pages, slices and models of the Gate 1 bake-off.

    uv run python scripts/gates/gate1_build_manifest.py

Dev fold only (`common.assert_dev` on every id). Single process; reads scores, parses, page statistics and
cached layout detections already on disk. No PDF is rendered and no model is run.

Slices
    uneven_tables             60 pages drawn with seed 42 from the dev table pages whose parsed HTML has rows of
                              unequal width (rule R1 of `gate0_tables`)
    scanned_complex_headers   every dev `complex_table_headers` page without a text layer
    scanned_text              every dev `text` page without a text layer
    indic_hw_text             every dev `text_multilang__*` page (non-Latin) and `text_handwritting__*` page

A page that sits in two slices is listed once, with both tags, and is run once per model.

Crop boxes (normalised to the page, x0 y0 x1 y1 from the top left) come from the cached
`docling-layout-heron` detections of the page: table boxes for the table-crop model, text blocks in reading
order for the block OCR models. The VM cuts them from its own render of the page.
"""

from __future__ import annotations

import hashlib
import json
import random
import sqlite3
import sys
import unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gate0_tables  # noqa: E402
from common import (  # noqa: E402
    DATA,
    GT_REVISION,
    HAS_TEXT_LAYER,
    METRIC,
    TABLE_SUBSETS,
    dev_ids,
    dev_scores,
    gt_json,
    output_markdown,
    pdf_path,
    text_layer_chars,
)

OUT = Path(__file__).resolve().parent / "gate1_manifest.json"
SEED = 42
N_UNEVEN = 60
TEXT_BLOCKS = ("text", "list_item", "section_header", "title", "caption", "footnote", "page_header", "page_footer")
TABLE_SCORE = 0.5
BLOCK_SCORE = 0.3

# Every model of the bake-off. `revision` pins the weights; `env` names the Python environment the VM builds.
MODELS = [
    {
        "key": "granite_vision",
        "repo": "ibm-granite/granite-vision-5.0-4b",
        "revision": "3f336654d2c97e104c69039dbaa86aad50754069",
        "env": "main",
        "slices": ["uneven_tables", "scanned_complex_headers"],
        "input": "table_crops",
        "params_b": 4.0,
    },
    {
        "key": "granite_docling",
        "repo": "ibm-granite/granite-docling-v2-2b",
        "revision": "1a542535d21bf6cc423f9b0fa96e94641b65217a",
        "env": "docling",
        "slices": ["uneven_tables", "scanned_complex_headers", "scanned_text"],
        "input": "page",
        "params_b": 2.7,
    },
    {
        "key": "mineru25_pro",
        "repo": "opendatalab/MinerU2.5-Pro-2605-1.2B",
        "revision": "08aaea840498d49ce16247b6263196cf02814885",
        "env": "mineru",
        "slices": ["uneven_tables", "scanned_complex_headers", "scanned_text"],
        "input": "page",
        "params_b": 1.2,
    },
    {
        "key": "firered_ocr",
        "repo": "FireRedTeam/FireRed-OCR",
        "revision": "7bf5e9d91d3bb6bf91a3b6bc66d163096b696e50",
        "env": "main",
        "slices": ["scanned_text", "scanned_complex_headers"],
        "input": "page",
        "params_b": 2.1,
    },
    {
        "key": "glm_ocr",
        "repo": "zai-org/GLM-OCR",
        "revision": "2e85a62840ccac27daa451df36c736c4636b8628",
        "env": "main",
        "slices": ["scanned_text", "scanned_complex_headers"],
        "input": "page",
        "params_b": 1.3,
        "optional": True,  # run only with --also glm_ocr: FireRed-OCR is the default reader of this slot
    },
    {
        "key": "indic_altslate",
        "repo": "altslate/indic-ocr-0.9b",
        "revision": "a163620cbcf9e97a8cbc07f84e4b8ee50c82b401",
        "env": "main",
        "slices": ["indic_hw_text"],
        "input": "text_blocks",
        "params_b": 0.96,
    },
    {
        "key": "indic_bodhan",
        "repo": "bodhan-ai/indic-ocr",
        "revision": "cd50d301d0e17e8ecb32fc49c8ccbd7914dcfc25",
        "env": "main",
        "slices": ["indic_hw_text"],
        "input": "text_blocks",
        "params_b": 0.8,
        "gated": True,  # licence click-through plus an HF token; skipped (and reported) without one
    },
]


def heron(example_id: str, db: sqlite3.Connection) -> dict | None:
    import zstandard

    digest = hashlib.sha256(pdf_path(example_id).read_bytes()).hexdigest()
    row = db.execute(
        "select key from calls where model = 'docling-project/docling-layout-heron' and meta like ? limit 1",
        (f'%"doc": "{digest}"%"page": 0%',),
    ).fetchone()
    if row is None:
        return None
    blob = (DATA / "cache" / "calls" / row[0][:2] / f"{row[0]}.json.zst").read_bytes()
    return json.loads(zstandard.ZstdDecompressor().decompress(blob))["output"]


def _norm(box: list[float], w: float, h: float, pad: float = 0.0) -> list[float]:
    x0, y0, x1, y1 = box
    return [
        round(max(0.0, x0 / w - pad), 4),
        round(max(0.0, y0 / h - pad), 4),
        round(min(1.0, x1 / w + pad), 4),
        round(min(1.0, y1 / h + pad), 4),
    ]


def _area(b: list[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _drop_nested(boxes: list[list[float]]) -> list[list[float]]:
    """Keep a box unless most of it lies inside a bigger kept one."""
    out: list[list[float]] = []
    for b in sorted(boxes, key=_area, reverse=True):
        nested = False
        for o in out:
            inter = _area([max(b[0], o[0]), max(b[1], o[1]), min(b[2], o[2]), min(b[3], o[3])])
            if _area(b) > 0 and inter / _area(b) > 0.7:
                nested = True
                break
        if not nested:
            out.append(b)
    return out


def reading_order(boxes: list[list[float]]) -> list[list[float]]:
    """Recursive XY cut: split at the widest clear horizontal band, else the widest clear vertical one."""
    if len(boxes) <= 1:
        return list(boxes)

    def cut(axis: int) -> tuple[float, float] | None:
        lo, hi = axis, axis + 2
        spans = sorted((b[lo], b[hi]) for b in boxes)
        best, reach = None, spans[0][1]
        for a, b in spans[1:]:
            if a > reach and (best is None or a - reach > best[1] - best[0]):
                best = (reach, a)
            reach = max(reach, b)
        return best

    for axis in (1, 0):  # rows first, then columns
        gap = cut(axis)
        if gap is not None and gap[1] - gap[0] > 0.004:
            mid = (gap[0] + gap[1]) / 2
            first = [b for b in boxes if (b[axis] + b[axis + 2]) / 2 < mid]
            rest = [b for b in boxes if (b[axis] + b[axis + 2]) / 2 >= mid]
            if first and rest:
                return reading_order(first) + reading_order(rest)
    return sorted(boxes, key=lambda b: (b[1], b[0]))


def dominant_script(example_id: str) -> str:
    """The script most of the reference text is written in. Used only to group scores afterwards: it is kept
    out of the copy of the manifest that goes to the VM."""
    counts: Counter = Counter()
    for rule in gt_json(example_id).get("test_rules") or []:
        texts = list((rule.get("bag_of_sentence") or {}).keys())
        texts += [v for k in ("text", "before", "after", "first", "last") if isinstance(v := rule.get(k), str)]
        for ch in "".join(texts):
            if ch.isalpha():
                counts[unicodedata.name(ch, "UNKNOWN").split(" ")[0]] += 1
    return counts.most_common(1)[0][0] if counts else "NONE"


INDIC = {"BENGALI", "DEVANAGARI", "GUJARATI", "GURMUKHI", "KANNADA", "MALAYALAM", "ORIYA", "TAMIL", "TELUGU"}


def main() -> int:
    scores, chars = dev_scores(), text_layer_chars()
    tables = dev_ids(TABLE_SUBSETS)
    uneven = [e for e in tables if gate0_tables.r1_uneven_rows(gate0_tables.parse_tables(output_markdown(e)))]
    slices = {
        "uneven_tables": sorted(random.Random(SEED).sample(sorted(uneven), N_UNEVEN)),
        "scanned_complex_headers": [e for e in dev_ids(("complex_table_headers",)) if chars[e] < HAS_TEXT_LAYER],
        "scanned_text": [e for e in dev_ids(("text",)) if chars[e] < HAS_TEXT_LAYER],
        "indic_hw_text": [
            e for e in dev_ids(("text",)) if e.split("/")[1].startswith(("text_multilang__", "text_handwritting__"))
        ],
    }
    tags: dict[str, list[str]] = {}
    for name, ids in slices.items():
        for e in ids:
            tags.setdefault(e, []).append(name)

    db = sqlite3.connect(f"file:{DATA / 'cache' / 'index.sqlite'}?mode=ro", uri=True)
    pages = []
    no_layout = []
    try:
        for e in sorted(tags):
            det = heron(e, db)
            table_boxes: list[list[float]] = []
            text_blocks: list[list[float]] = []
            if det is None:
                no_layout.append(e)
            else:
                w, h = float(det["width"]), float(det["height"])
                found = det.get("detections") or []
                table_boxes = reading_order(
                    _drop_nested(
                        [
                            _norm(d["box"], w, h, 0.012)
                            for d in found
                            if d["label"] == "table" and d["score"] >= TABLE_SCORE
                        ]
                    )
                )
                text_blocks = reading_order(
                    _drop_nested(
                        [
                            _norm(d["box"], w, h, 0.004)
                            for d in found
                            if d["label"] in TEXT_BLOCKS and d["score"] >= BLOCK_SCORE
                        ]
                    )
                )
            subset, stem = e.split("/", 1)
            group = stem.split("__", 1)[0] if subset == "text" else subset
            script = dominant_script(e) if subset == "text" else ""
            pages.append(
                {
                    "id": e,
                    "pdf": f"{e}.pdf",
                    "page": 0,
                    "slices": tags[e],
                    "metric": METRIC[subset],
                    "baseline": round(scores[e], 6),
                    "text_layer_chars": chars[e],
                    "group": group,
                    "script": script,
                    "indic": script in INDIC,
                    "table_boxes": table_boxes,
                    "text_blocks": text_blocks,
                }
            )
    finally:
        db.close()

    by_id = {p["id"]: p for p in pages}
    models = []
    for m in MODELS:
        ids = sorted({e for s in m["slices"] for e in slices[s]})
        if m["input"] == "table_crops":
            requests = sum(max(1, len(by_id[e]["table_boxes"])) for e in ids)
        elif m["input"] == "text_blocks":
            requests = sum(max(1, len(by_id[e]["text_blocks"])) for e in ids)
        elif m["key"] == "granite_docling":  # every page once, table pages a second time with the table-only prompt
            requests = len(ids) + sum(1 for e in ids if {"uneven_tables", "scanned_complex_headers"} & set(tags[e]))
        else:
            requests = len(ids)
        models.append({**m, "unique_pages": len(ids), "requests": requests})

    def mean(ids: list[str]) -> float:
        return round(sum(scores[e] for e in ids) / len(ids), 4) if ids else 0.0

    manifest = {
        "task": "G1 table and scan small-model bake-off (dev fold only)",
        "dataset": {"repo": "llamaindex/ParseBench-2", "revision": GT_REVISION, "repo_type": "dataset"},
        "baseline_run": "open90_v6 (runs/fable90/v6-final-dev)",
        "seed": SEED,
        "slices": {name: {"pages": len(ids), "baseline_mean": mean(ids), "ids": ids} for name, ids in slices.items()},
        "notes": {
            "uneven_pool": f"{len(uneven)} dev table pages have uneven rows by rule R1 (the loss analysis counted 166)",
            "indic_hw": "39 text_multilang pages + 13 text_handwritting pages; "
            f"{sum(1 for e in slices['indic_hw_text'] if by_id[e]['indic'])} of them are in an Indic script",
            "overlap": {
                "indic_hw_text & scanned_text": len(set(slices["indic_hw_text"]) & set(slices["scanned_text"])),
                "uneven_tables & scanned_complex_headers": len(
                    set(slices["uneven_tables"]) & set(slices["scanned_complex_headers"])
                ),
            },
            "pages_without_cached_layout": no_layout,
        },
        "unique_pages": len(pages),
        "models": models,
        "pages": pages,
    }
    OUT.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} KB), {len(pages)} unique pages")
    for name, ids in slices.items():
        print(f"  slice {name:26s} {len(ids):3d} pages, baseline mean {100 * mean(ids):.1f}")
    for k, v in manifest["notes"].items():
        print(f"  note  {k}: {v}")
    for m in models:
        extra = " (optional)" if m.get("optional") else " (gated)" if m.get("gated") else ""
        print(f"  model {m['key']:16s} {m['unique_pages']:3d} unique pages, {m['requests']:4d} requests{extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
