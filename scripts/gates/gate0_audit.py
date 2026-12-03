"""Gate 0 readiness audit (CPU only, one process, dev fold only).

    uv run python scripts/gates/gate0_audit.py            # all three gates, then the results document
    uv run python scripts/gates/gate0_audit.py --only b   # one gate; the document is rebuilt from saved JSON

Reads only what is already on disk: the `v6-final-dev` scores and parses, the dev split, the text-layer page
statistics, the dev PDFs (one at a time through pypdfium2) and cached layout detections. It never runs a
scorer or a model, and never opens a check-fold page (`common.assert_dev`).

Per-page results go to `<data>/runs/gates/gate0/gate0{a,b,c}.json`; the summary is written to
`docs/results/2026-12-03-gate0-readiness.md`.
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gate0_charts  # noqa: E402
import gate0_forms  # noqa: E402
import gate0_tables  # noqa: E402
from common import (  # noqa: E402
    GATES_OUT,
    HAS_TEXT_LAYER,
    REPO,
    TABLE_SUBSETS,
    Pacer,
    dev_ids,
    dev_scores,
    gt_json,
    open_page,
    output_markdown,
    pdf_path,
    rss_mb,
    text_layer_chars,
    words_pt,
)

OUT = GATES_OUT / "gate0"
DOC = REPO / "docs" / "results" / "2026-12-03-gate0-readiness.md"


def run_a() -> dict:
    ids = [e for e in dev_ids(("charts",)) if "need_estimate" in (gt_json(e).get("tags") or [])]
    pacer = Pacer()
    paths = {}
    for e in ids:
        paths[e] = gate0_charts.count_paths(e)
        pacer.tick()
    vector = [e for e in ids if paths[e] >= gate0_charts.VECTOR_MIN_PATHS]
    rows = []
    for e in vector:
        rows.append(gate0_charts.audit_page(e))
        pacer.tick()
    return {"need_estimate": len(ids), "pages": rows, "peak_rss_mb": rss_mb()}


def run_b() -> dict:
    scores, chars = dev_scores(), text_layer_chars()
    pacer = Pacer()
    pages = {}
    for e in dev_ids(TABLE_SUBSETS):
        words = None
        if chars[e] >= HAS_TEXT_LAYER:
            with open_page(pdf_path(e)) as page:
                words = words_pt(page)
        res = gate0_tables.check_page(output_markdown(e), words)
        pages[e] = {"score": scores[e], "flags": res["flags"], "text_layer": words is not None}
        pacer.tick()
    return {"pages": pages, "peak_rss_mb": rss_mb()}


def run_c() -> dict:
    pacer = Pacer(every=5)
    rows = []
    for e in gate0_forms.sample_ids():
        rows.append(gate0_forms.audit_page(e))
        pacer.tick()
    return {"pages": rows, "peak_rss_mb": rss_mb()}


# --------------------------------------------------------------------------- the document


def _pct(a: int, b: int) -> str:
    return f"{100 * a / b:.1f}%" if b else "n/a"


def section_a(a: dict) -> tuple[list[str], dict]:
    rows = a["pages"]
    n = len(rows)
    p3 = sum(r["pass_3"] for r in rows)
    p2 = sum(r["pass_2"] for r in rows)
    col = sum(r["colours_ok"] for r in rows)
    both = sum(r["pass_3"] and r["colours_ok"] for r in rows)
    every = sum(r["value_axes_3"] >= max(1, r["gt_charts"]) for r in rows)
    logs = sum(r["log_axes"] > 0 for r in rows)
    go = p3 / n >= 0.55
    lines = [
        "## Gate 0A: chart vector calibration",
        "",
        f"**Verdict: {'GO' if go else 'KILL'}.** {p3} of {n} pages ({_pct(p3, n)}) calibrate; the bar is 55%.",
        "",
        f"- **Pages.** {a['need_estimate']} dev chart pages carry the dataset tag `need_estimate`. {n} of them are",
        f"  drawn with {gate0_charts.VECTOR_MIN_PATHS} or more painted vector paths. That threshold gives the 156",
        "  pages (5.29 points lost) of the loss analysis.",
        "- **Method.** Numeric text-layer words aligned in a column or a row; RANSAC over the label boxes for",
        "  position = a * value + b, and the same on log10(value); a tick is an inlier within 1.5 pt. Runs of",
        "  calendar years are counted as a time axis, not a value axis.",
        "",
        "| Measure | Pages | Share |",
        "|---|---:|---:|",
        f"| Value axis with 3 or more ticks, R² > 0.999 (the pass used for the verdict) | {p3} | {_pct(p3, n)} |",
        f"| Value axis with 2 or more ticks, R² > 0.999 (2-tick fits cannot fail) | {p2} | {_pct(p2, n)} |",
        f"| 12 or fewer colour clusters among the marks | {col} | {_pct(col, n)} |",
        f"| Both: 3-tick calibration and 12 or fewer clusters | {both} | {_pct(both, n)} |",
        f"| At least one calibrated value axis per reference chart on the page | {every} | {_pct(every, n)} |",
        f"| Pages where a calibrated axis is logarithmic | {logs} | {_pct(logs, n)} |",
        "",
        "**Pages that do not calibrate:**",
        "",
        "| Reason | Pages |",
        "|---|---:|",
    ]
    reasons = Counter(r["reason"] for r in rows if not r["pass_3"])
    lines += [f"| {k} | {v} |" for k, v in reasons.most_common()]
    fail = [r for r in rows if not r["pass_3"]]
    d3 = sum(r["tag_3d"] for r in fail)
    types = Counter(t for r in fail for t in r["gt_types"])
    lines += [
        "",
        f"- {d3} of the {len(fail)} failures are tagged `3d_chart` ({sum(r['tag_3d'] for r in rows)} of all {n} are).",
        "- Reference chart types on the failing pages: " + ", ".join(f"{k} {v}" for k, v in types.most_common()) + ".",
        f"- Colour clusters per page: median {statistics.median(r['clusters'] for r in rows):.0f},",
        f"  largest {max(r['clusters'] for r in rows)}.",
        "- **Limit of this gate.** It shows the axis can be calibrated. It does not show that marks bind to",
        "  series and categories, which is the step that lost before (2026-12-02 results, section 4).",
        "",
    ]
    return lines, {"pass_3": p3, "n": n, "go": go, "pass_2": p2, "colours": col}


def section_b(b: dict) -> tuple[list[str], dict]:
    pages = b["pages"]
    ids = list(pages)
    lo = [e for e in ids if pages[e]["score"] < 0.50]
    mid = [e for e in ids if pages[e]["score"] < 0.80]
    hi = [e for e in ids if pages[e]["score"] >= 0.95]

    def hit(group: list[str], rules) -> int:
        return sum(1 for e in group if any(pages[e]["flags"][r] for r in rules))

    every = gate0_tables.RULES
    best: tuple[int, float, tuple[str, ...]] | None = None
    for k in range(1, len(every) + 1):
        for combo in itertools.combinations(every, k):
            fp = hit(hi, combo) / len(hi)
            if fp <= 0.10:
                cand = (hit(lo, combo), -fp, combo)
                if best is None or cand[:2] > (best[0], -best[1]):
                    best = (cand[0], fp, combo)
    assert best is not None
    all_lo, all_hi = hit(lo, every), hit(hi, every)
    go = all_lo >= 60 and all_hi / len(hi) <= 0.10
    go_best = best[0] >= 60
    scanned_lo = [e for e in lo if not pages[e]["text_layer"]]
    lines = [
        "## Gate 0B: table structural failure detector (`VC-Gate`)",
        "",
        f"**Verdict: {'GO' if go or go_best else 'KILL'} as specified.** All six rules together flag {all_lo} of the",
        f"{len(lo)} failed pages but also {all_hi} of the {len(hi)} good ones ({_pct(all_hi, len(hi))}). The best",
        f"rule set that stays within 10% false positives flags {best[0]} of {len(lo)} ({_pct(best[0], len(lo))});",
        "the bar is 60.",
        "",
        f"- **Pages.** All {len(ids)} dev table pages (`tables`, `complex_table_headers`, `dense_tables`,",
        f"  `financial_tables`, `insurance_filing_tables`). {len(lo)} score under 0.50, {len(mid)} under 0.80,",
        f"  {len(hi)} score 0.95 or more. {sum(1 for e in ids if not pages[e]['text_layer'])} have no text layer.",
        "- **Method.** `scripts/gates/gate0_tables.py`: geometry only, no reference, no benchmark-specific",
        "  pattern. Cells are located on the page through tokens that occur once in the text layer and once in",
        "  the parse.",
        "",
        f"| Rule | Flags of {len(lo)} under 0.50 | Flags of {len(mid)} under 0.80 | Flags of {len(hi)} at 0.95+ "
        "| False-positive rate |",
        "|---|---:|---:|---:|---:|",
    ]
    names = {
        "R1_uneven_rows": "R1 uneven row widths after span expansion",
        "R2_column_band": "R2 words inside another column's x-band (text layer)",
        "R3_side_by_side": "R3 header repeated across a vertical gutter",
        "R4_repeated_header": "R4 header row repeated mid-table",
        "R5a_flat_header_output": "R5a flattened header: `<br>`-joined cells, no colspan",
        "R5b_flat_header_pdf": "R5b flattened header: PDF phrase spans columns, parse has no colspan",
        "R6a_truncated_output": "R6a no table, unclosed table, or a looping row",
        "R6b_counts_vs_pdf": "R6b word or row counts far from the PDF's",
    }
    for r in every:
        lines.append(
            f"| {names[r]} | {hit(lo, [r])} | {hit(mid, [r])} | {hit(hi, [r])} | {_pct(hit(hi, [r]), len(hi))} |"
        )
    lines.append(
        f"| **All rules** | **{all_lo}** | **{hit(mid, every)}** | **{all_hi}** | **{_pct(all_hi, len(hi))}** |"
    )
    label = " + ".join(r.split("_")[0] for r in best[2])
    lines.append(
        f"| **Best set within 10% ({label})** | **{best[0]}** | **{hit(mid, best[2])}** | "
        f"**{hit(hi, best[2])}** | **{100 * best[1]:.1f}%** |"
    )
    core = ("R1_uneven_rows", "R6a_truncated_output")
    missed = [e for e in lo if not any(pages[e]["flags"][r] for r in every)]
    lines += [
        "",
        f"- **The two cheap rules carry it.** R1 + R6a alone flag {hit(lo, core)} of {len(lo)} at",
        f"  {_pct(hit(hi, core), len(hi))} false positives.",
        "- **The best set was chosen on these same pages**, so its recall is an upper bound for new data.",
        f"- **What no rule sees** ({len(missed)} of {len(lo)} failed pages, by subset: "
        + ", ".join(f"{k} {v}" for k, v in Counter(e.split("/")[0] for e in missed).most_common())
        + "):",
        "  - a rectangular grid with the wrong number of columns (two columns merged, or one split);",
        "  - one table where the reference has several, or the reverse;",
        "  - the right grid shape with wrong header spans or cells in the wrong place;",
        f"  - scanned pages: {len(scanned_lo)} of the {len(lo)} failures have no text layer, and R2, R5b and R6b",
        "    cannot run on them.",
        "- **Tried and dropped:** counting columns from whitespace gutters in the text layer. It fired on 11% to",
        "  33% of the good pages (a currency sign set apart from its number reads as a column).",
        "- **What this means for Module 2.** A deterministic gate can route about half of the failed pages",
        "  at under 10% false positives. The other half needs a second opinion (a render-back check or a second",
        "  reader's grid), not more geometry rules.",
        "",
    ]
    return lines, {
        "all_lo": all_lo,
        "all_fp": all_hi / len(hi),
        "best_lo": best[0],
        "best_fp": best[1],
        "go": go or go_best,
    }


def section_c(c: dict) -> tuple[list[str], dict]:
    rows = c["pages"]
    total = sum(r["fields"] for r in rows)
    types: Counter = Counter()
    for r in rows:
        types.update(r["types"])
    lines = [
        "## Gate 0C: form field inventory from geometry",
        "",
    ]
    table = [
        "| Candidate sources | Fields found | Recall | Candidates | Unmatched candidates | Unmatched share |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    stats = {}
    for tier in rows[0]["tiers"]:
        m = sum(r["tiers"][tier]["matched"] for r in rows)
        cand = sum(r["tiers"][tier]["candidates"] for r in rows)
        sp = sum(r["tiers"][tier]["spurious"] for r in rows)
        stats[tier] = (m, cand, sp)
        table.append(f"| {tier} | {m} / {total} | {_pct(m, total)} | {cand} | {sp} | {_pct(sp, cand)} |")
    full = "geometry+leaders+heron"
    m, cand, sp = stats[full]
    go = m / total >= 0.85 and sp / cand <= 0.15
    per_page = sorted(r["tiers"]["geometry"]["candidates"] / max(1, r["fields"]) for r in rows)
    by_type: Counter = Counter()
    for r in rows:
        by_type.update(r["tiers"][full]["matched_by_type"])
    lines += [
        f"**Verdict: {'GO' if go else 'KILL'} as specified.** Recall is {_pct(m, total)} with cached Heron boxes",
        f"({_pct(stats['geometry'][0], total)} from geometry alone) against a bar of 85%; {_pct(sp, cand)} of the",
        "candidates match no reference field against a bar of 15%.",
        "",
        f"- **Pages.** {len(rows)} dev `forms` pages drawn with `random.Random(42).sample` from the sorted dev ids;",
        f"  {total} reference fields with a box ({', '.join(f'{k} {v}' for k, v in types.most_common())}).",
        "- **Method.** `scripts/gates/gate0_forms.py`. Candidates: drawn rectangles, cells of ruled grids, small",
        "  squares and circles, comb runs, underline rules, AcroForm widgets; then text-layer leader runs; then",
        "  cached `docling-layout-heron` checkbox boxes. Matching is one to one (IoU 0.2 or more, or one centre",
        "  inside the other box with areas within 8x).",
        f"- **Heron cache.** All {sum(r['heron_cached'] for r in rows)} pages have cached detections. Classes present:",
        "  `checkbox_selected`, `checkbox_unselected`, `form`, `key_value_region` (plus the usual layout classes).",
        "  No model was run.",
        "",
        *table,
        "",
        "- **Recall by field type (all sources):** "
        + ", ".join(f"{k} {by_type[k]} / {types[k]} ({_pct(by_type[k], types[k])})" for k in types)
        + ".",
        f"- **AcroForm widgets:** {sum(r['tiers'][full]['kinds'].get('widget', 0) for r in rows)} on these pages (the",
        "  forms are flattened).",
        "- **The unmatched share overstates the spurious rate.** The references are `mapped_fields_only`: a real",
        "  field the dataset did not map counts as unmatched. Candidates per reference field: median",
        f"  {statistics.median(per_page):.2f} per page, but {per_page[-1]:.1f} on the densest ruled page.",
        "- **The strict filters lose.** Dropping boxes filled with print, underlined text and page-wide rules",
        f"  removes {stats['geometry'][1] - stats['geometry (strict filters)'][1]} of {stats['geometry'][1]} candidates"
        " and",
        f"  {stats['geometry'][0] - stats['geometry (strict filters)'][0]} matched fields: on typed forms the value is",
        "  text in the same place as a label would be.",
        "",
        "**Fields no source found:**",
        "",
        "| Field type | What is on the page there | Fields |",
        "|---|---|---:|",
    ]
    miss: Counter = Counter()
    for r in rows:
        for t, why, n in r["missed"]:
            miss[(t, why)] += n
    lines += [f"| {t} | {why} | {n} |" for (t, why), n in miss.most_common()]
    raster = [r for r in rows if r["n_paths"] < 10]
    lines += [
        "",
        f"- Pages with under 10 vector paths (raster or near-raster): {len(raster)} of {len(rows)}, holding",
        f"  {sum(r['fields'] for r in raster)} fields. Geometry matches",
        f"  {sum(r['tiers']['geometry']['matched'] for r in raster)} of them.",
        "- **What closes the gap.**",
        "  - Recall: split a ruled box that holds several fields (one field per label inside it), and take blank",
        "    space after a label inside a Heron `form` / `key_value_region` as a field. Those two classes are",
        "    most of the misses.",
        "  - Spurious boxes: geometry cannot tell a field from a ruled table cell or a label cell. The inventory",
        "    needs a label-association step (a candidate is a field only if a label binds to it) before it is",
        "    shown to a model as numbered boxes.",
        "",
    ]
    return lines, {
        "recall": m / total,
        "spurious": sp / cand,
        "go": go,
        "geometry_recall": stats["geometry"][0] / total,
    }


def write_doc(a: dict, b: dict, c: dict) -> dict:
    la, sa = section_a(a)
    lb, sb = section_b(b)
    lc, sc = section_c(c)
    head = [
        "# Gate 0 readiness audit (open91-gates, 2026-12-03)",
        "",
        "CPU only, one process, dev fold only, no scorer and no model run. Produced by",
        "`uv run python scripts/gates/gate0_audit.py`; per-page results are in",
        "`~/.cache/docparse-v2/runs/gates/gate0/`.",
        "",
        "| Gate | Result | Bar | Verdict |",
        "|---|---|---|---|",
        f"| 0A charts: vector calibration | {sa['pass_3']} / {sa['n']} pages ({_pct(sa['pass_3'], sa['n'])}) "
        "| 55% or more | "
        f"**{'GO' if sa['go'] else 'KILL'}** |",
        f"| 0B tables: failure detector | {sb['best_lo']} / 89 failed pages at {100 * sb['best_fp']:.1f}% "
        "false positives "
        f"(all rules: {sb['all_lo']} / 89 at {100 * sb['all_fp']:.1f}%) | 60 / 89 at 10% or less | "
        f"**{'GO' if sb['go'] else 'KILL'}** |",
        f"| 0C forms: field inventory | recall {100 * sc['recall']:.1f}%, "
        f"unmatched candidates {100 * sc['spurious']:.1f}% | "
        f"85% or more, 15% or less | **{'GO' if sc['go'] else 'KILL'}** |",
        "",
        f"Peak memory: {max(a['peak_rss_mb'], b['peak_rss_mb'], c['peak_rss_mb']):.0f} MB.",
        "",
        "**Found on the way:** `v6-final-dev` scores one check-fold page, `text/text_simple__1colmit.test`. Its",
        "files matched the glob of the dev page `text_simple__1colmit` when the dev view was built",
        "(`fold_eval._gt_view`). Dev text is 395 pages, not 396. The gate scripts drop that id and never open it.",
        "",
    ]
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text("\n".join(head + la + lb + lc), encoding="utf-8")
    return {"a": sa, "b": sb, "c": sc}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=("a", "b", "c"), help="rerun one gate; the others are read from saved JSON")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    data = {}
    for name, fn in (("a", run_a), ("b", run_b), ("c", run_c)):
        path = OUT / f"gate0{name}.json"
        if args.only in (None, name) or not path.exists():
            t0 = time.monotonic()
            data[name] = fn()
            path.write_text(json.dumps(data[name]), encoding="utf-8")
            print(f"gate 0{name.upper()}: {time.monotonic() - t0:.1f}s, peak RSS {rss_mb():.0f} MB", flush=True)
        else:
            data[name] = json.loads(path.read_text(encoding="utf-8"))
    summary = write_doc(data["a"], data["b"], data["c"])
    print(json.dumps(summary, indent=2, default=list))
    print(f"wrote {DOC}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
