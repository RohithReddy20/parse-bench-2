"""Score ONE Gate 2 variant on the Mac with ONE scorer worker, against the dev baseline of the same 68 pages.

    uv run python scripts/gates/gate2_score_local.py --variant baseline        # sanity: must reproduce the baseline
    uv run python scripts/gates/gate2_score_local.py --variant roundtrip       # sanity: the table writer and merge
    uv run python scripts/gates/gate2_score_local.py --variant hybrid
    uv run python scripts/gates/gate2_score_local.py --variant fallback_only
    uv run python scripts/gates/gate2_score_local.py --report                  # the per-stratum table, no scoring

Variants (each replaces the chart tables of the baseline page Markdown; the rest of the page is kept)

    baseline        the baseline Markdown unchanged
    roundtrip       every baseline chart table parsed and written back by this script's writer
    hybrid          per chart crop: the measured table when the episode was accepted, else the fallback read
    fallback_only   per chart crop: the fallback read (five ruler-primed reads, per-cell MAD-filtered median)
    measured_only   pages where every crop was accepted take the measured tables; every other page is unchanged

A page takes new tables only when every one of its chart crops has one; otherwise it keeps the baseline
Markdown (counted as "kept"). When the page gets as many new tables as it had, each replaces one in order;
otherwise they all go where the first one was.

The Mac is protected as in `gate1_score_local.py`, whose harness wrapper this script uses: one variant per
invocation, a lock file, `--max_workers 1`, `os.cpu_count` patched to 1, single-threaded BLAS, nice 15, and a
watchdog that kills the scorer if one process passes `--rss-cap-mb` (default 400). Dev fold only: every id is
checked against `splits_data/v1.json` and the reference view is built from exact file names.
"""

from __future__ import annotations

import argparse
import fcntl
import html
import json
import math
import re
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import DATA, GT_DIR, RUN_DEV, assert_dev  # noqa: E402
from gate1_score_local import harness_command, run_harness  # noqa: E402

GATE2 = DATA / "runs" / "gates" / "gate2"
MANIFEST = Path(__file__).resolve().parent / "gate2_manifest.json"
VARIANTS = ("baseline", "roundtrip", "hybrid", "fallback_only", "measured_only")
GT_SUFFIXES = (".pdf", ".test.json", ".md")
STRATA = ("3d", "multi_chart", "raster", "vector_line")
REGRESSION = 0.02  # a page counts as down when it loses more than this
# Go / kill lines of the blueprint for the hybrid variant.
GO_POINTS, KILL_POINTS, MAX_DOWN, MAX_CONTROL_DROP, MIN_ACCEPT = 4.5, 2.0, 4, 1.0, 0.5
_TABLE = re.compile(r"<table\b.*?</table>", flags=re.S | re.I)


# --------------------------------------------------------------------------- tables


def fmt_value(v) -> str:
    """A number as a chart table prints it: four significant digits, no exponent, no trailing zeros."""
    if v is None or isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return ""
    if v == 0:
        return "0"
    digits = 3 - math.floor(math.log10(abs(v)))
    r = round(float(v), digits)
    text = f"{r:.{max(0, digits)}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def grid_of(table: dict) -> dict | None:
    """A measured table (series of points) or a read table (categories and values) as one grid:
    {"title", "corner", "columns": [...], "rows": [[category, value, ...], ...]}; None when it holds no value."""
    series = [s for s in table.get("series") or [] if isinstance(s, dict)]
    if not series:
        return None
    if "categories" in table:
        cats = [str(c) for c in table["categories"]]
        cols = [[(s.get("values") or [None] * len(cats))[i] if i < len(s.get("values") or []) else None
                 for i in range(len(cats))] for s in series]  # fmt: skip
    else:
        cats = []
        for s in series:
            for p in s.get("points") or []:
                if str(p.get("x")) not in cats:
                    cats.append(str(p.get("x")))
        cols = []
        for s in series:
            by_x = {str(p.get("x")): p.get("value") for p in s.get("points") or []}
            cols.append([by_x.get(c) for c in cats])
    if not cats or not any(fmt_value(v) for col in cols for v in col):
        return None
    unit = str(table.get("unit") or "").strip()
    suffix = f" ({unit})" if 0 < len(unit) <= 12 else ""
    names = [str(s.get("name") or f"Series {i + 1}") for i, s in enumerate(series)]
    return {
        "title": str(table.get("title") or "").strip(),
        "corner": str(table.get("x_label") or "").strip() or "Category",
        "columns": [n if suffix and n.endswith(suffix) else n + suffix for n in names],
        "rows": [[c, *[fmt_value(col[i]) for col in cols]] for i, c in enumerate(cats)],
    }


def html_table(grid: dict, caption: bool = True) -> str:
    esc = html.escape
    out = ["<table>"]
    if caption and grid["title"]:
        out.append(f"<caption>{esc(grid['title'])}</caption>")
    out.append("<tr>" + "".join(f"<th>{esc(c)}</th>" for c in [grid["corner"], *grid["columns"]]) + "</tr>")
    for row in grid["rows"]:
        out.append(f"<tr><th>{esc(row[0])}</th>" + "".join(f"<td>{esc(v)}</td>" for v in row[1:]) + "</tr>")
    out.append("</table>")
    return "".join(out)


def parse_simple_table(block: str) -> dict | None:
    """A baseline chart table back into a grid, for the round-trip check. None for anything but a plain grid
    (spans, nested tables, ragged rows): such a table is left as it is."""
    if re.search(r"\b(?:col|row)span\s*=", block, flags=re.I) or len(re.findall(r"<table\b", block, flags=re.I)) != 1:
        return None
    cap = re.search(r"<caption[^>]*>(.*?)</caption>", block, flags=re.S | re.I)
    rows = []
    for tr in re.findall(r"<tr\b[^>]*>(.*?)</tr>", block, flags=re.S | re.I):
        cells = re.findall(r"<t[hd]\b[^>]*>(.*?)</t[hd]>", tr, flags=re.S | re.I)
        if any("<" in c for c in cells):
            return None
        rows.append([html.unescape(c).strip() for c in cells])
    if len(rows) < 2 or len({len(r) for r in rows}) != 1 or len(rows[0]) < 2:
        return None
    return {
        "title": html.unescape(cap.group(1)).strip() if cap else "",
        "corner": rows[0][0],
        "columns": rows[0][1:],
        "rows": rows[1:],
        "verbatim": True,  # cells are written back as they were read
    }


def merge(markdown: str, tables: list[str]) -> str:
    """The page Markdown with its chart tables replaced by `tables` (HTML). Same count: one for one, in
    order. Different count: all of them where the first one was. No table on the page: appended."""
    old = list(_TABLE.finditer(markdown))
    if not tables:
        return markdown
    if not old:
        return markdown.rstrip() + "\n\n" + "\n\n".join(tables) + "\n"
    if len(old) == len(tables):
        it = iter(tables)
        return _TABLE.sub(lambda _m: next(it), markdown)
    first = True

    def swap(_m: re.Match) -> str:
        nonlocal first
        if first:
            first = False
            return "\n\n".join(tables)
        return ""

    return re.sub(r"\n{3,}", "\n\n", _TABLE.sub(swap, markdown))


# --------------------------------------------------------------------------- variants


def load_results(folder: Path) -> tuple[dict, dict]:
    def rows(name: str) -> dict:
        out: dict[str, dict] = {}
        path = folder / name
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    if row.get("ok") or row["key"] not in out:
                        out[row["key"]] = row
        return out

    return rows("episodes.jsonl"), rows("fallback.jsonl")


def crop_key(page_id: str, index: int) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", page_id) + f"__{index}"


def crop_tables(variant: str, episode: dict | None, read: dict | None) -> tuple[list[str] | None, str]:
    """(HTML tables of one chart crop, where they came from); (None, reason) when the crop has none."""
    measured = None
    if episode and episode.get("status") == "accepted":
        grids = [g for g in map(grid_of, episode.get("tables") or []) if g]
        measured = [html_table(g) for g in grids] or None
    fallback = None
    if read and read.get("ok"):
        grids = [g for g in map(grid_of, read.get("tables") or []) if g]
        fallback = [html_table(g) for g in grids] or None
    if variant == "hybrid":
        return (measured, "measured") if measured else (fallback, "fallback") if fallback else (None, "none")
    if variant == "fallback_only":
        return (fallback, "fallback") if fallback else (None, "none")
    if variant == "measured_only":
        return (measured, "measured") if measured else (None, "none")
    raise ValueError(variant)


def page_markdown(variant: str, page: dict, baseline_md: str, episodes: dict, reads: dict) -> tuple[str, dict]:
    info = {"kept": False, "measured": 0, "fallback": 0, "crops": len(page["charts"])}
    if variant == "baseline":
        return baseline_md, {**info, "kept": True}
    if variant == "roundtrip":
        n = 0

        def back(m: re.Match) -> str:
            nonlocal n
            grid = parse_simple_table(m.group(0))
            if grid is None:
                return m.group(0)
            n += 1
            return html_table(grid)

        return _TABLE.sub(back, baseline_md), {**info, "rewritten": n}
    tables: list[str] = []
    for c in page["charts"]:
        key = crop_key(page["id"], c["index"])
        got, source = crop_tables(variant, episodes.get(key), reads.get(key))
        if got is None:
            return baseline_md, {**info, "kept": True}  # one crop without a table: the page is left alone
        info[source] += 1
        tables += got
    return merge(baseline_md, tables), info


def build_tree(variant: str, pages: list[dict], results: Path, base: Path) -> dict:
    episodes, reads = load_results(results)
    pipeline = f"gate2-{variant}"
    out, gt = base / "out" / "charts" / pipeline, base / "gt" / "charts"
    for d in (base / "out", base / "gt", base / "rep"):
        if d.exists():
            shutil.rmtree(d)
    for d in (out, gt, base / "rep"):
        d.mkdir(parents=True)
    infos: dict[str, dict] = {}
    for page in pages:
        eid = assert_dev(page["id"])
        subset, stem = eid.split("/", 1)
        if subset != "charts":
            raise SystemExit(f"not a chart page: {eid}")
        result = json.loads((RUN_DEV / "out" / subset / "v6-final-dev" / f"{stem}.result.json").read_text("utf-8"))
        md, infos[eid] = page_markdown(variant, page, result["output"]["markdown"], episodes, reads)
        result["pipeline_name"] = pipeline
        result["raw_output"] = {"gate2_variant": variant}
        result["output"].update(
            pipeline_name=pipeline,
            markdown=md,
            pages=[{"page_index": 0, "markdown": md, "line_numbers": []}],
            layout_pages=[],
            grounded_pages=[],
        )
        (out / f"{stem}.result.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        for suffix in GT_SUFFIXES:  # exact names only
            src = GT_DIR / subset / f"{stem}{suffix}"
            if src.exists():
                (gt / src.name).symlink_to(src)
    meta = {"pipeline": {"pipeline_name": pipeline, "provider_name": pipeline, "product_type": "parse", "config": {}},
            "source": "gate2"}  # fmt: skip
    (out / "_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    sources = {"charts": {"output_dir": str(out.resolve()), "test_cases_dir": str(gt.resolve())}}
    return {"sources": sources, "pages": infos, "episodes": len(episodes), "reads": len(reads)}


# --------------------------------------------------------------------------- results


def page_scores(tree: dict) -> dict[str, float]:
    report = json.loads((Path(tree["sources"]["charts"]["output_dir"]) / "_evaluation_report.json").read_text("utf-8"))
    scores: dict[str, float] = {}
    for r in report["per_example_results"]:
        for m in r.get("metrics") or []:
            if m["metric_name"] == "chart_next" and m["value"] is not None:
                scores[f"charts/{r['example_id'].split('/')[-1]}"] = float(m["value"])
    return scores


def stratum_rows(pages: list[dict], scores: dict[str, float]) -> dict[str, dict]:
    def row(ids: list[str]) -> dict:
        got = [e for e in ids if e in scores]
        base = {p["id"]: p["baseline"] for p in pages}
        new = 100 * sum(scores[e] for e in got) / len(got) if got else 0.0
        old = 100 * sum(base[e] for e in got) / len(got) if got else 0.0
        return {
            "pages": len(ids),
            "scored": len(got),
            "mean": round(new, 2),
            "baseline_mean": round(old, 2),
            "delta": round(new - old, 2),
            "pages_up": sum(1 for e in got if scores[e] > base[e] + REGRESSION),
            "pages_down": sum(1 for e in got if scores[e] < base[e] - REGRESSION),
            "max_abs_page_diff": round(max((abs(scores[e] - base[e]) for e in got), default=0.0), 6),
        }

    out = {name: row([p["id"] for p in pages if p["stratum"] == name]) for name in STRATA}
    out["targeted"] = row([p["id"] for p in pages if p["stratum"] != "control"])
    out["control"] = row([p["id"] for p in pages if p["stratum"] == "control"])
    return out


def acceptance(pages: list[dict], results: Path) -> dict:
    episodes, reads = load_results(results)
    out: dict[str, dict] = {}
    for name in (*STRATA, "control"):
        keys = [crop_key(p["id"], c["index"]) for p in pages if p["stratum"] == name for c in p["charts"]]
        rows = [episodes[k] for k in keys if k in episodes]
        out[name] = {
            "crops": len(keys),
            "episodes": len(rows),
            "accepted": sum(1 for r in rows if r.get("status") == "accepted"),
            "looped": sum(1 for r in rows if r.get("looped")),
            "fallback_ok": sum(1 for k in keys if reads.get(k, {}).get("ok")),
        }
    two_d = [out[n] for n in STRATA if n != "3d"]
    crops = sum(s["crops"] for s in two_d)
    out["targeted_2d"] = {"crops": crops, "accepted": sum(s["accepted"] for s in two_d),
                          "rate": round(sum(s["accepted"] for s in two_d) / crops, 4) if crops else 0.0}  # fmt: skip
    return out


def verdict(summary: dict, accept: dict) -> str:
    t, c = summary["strata"]["targeted"], summary["strata"]["control"]
    if t["delta"] < KILL_POINTS:
        return "KILL"
    ok = (t["delta"] >= GO_POINTS and t["pages_down"] <= MAX_DOWN and c["delta"] >= -MAX_CONTROL_DROP
          and accept["targeted_2d"]["rate"] >= MIN_ACCEPT)  # fmt: skip
    return "GO" if ok else "BETWEEN"


def report(pages: list[dict], results: Path) -> int:
    found = {}
    for v in VARIANTS:
        path = GATE2 / "score" / v / "summary.json"
        if path.exists():
            found[v] = json.loads(path.read_text(encoding="utf-8"))
    if not found:
        print("no variant has been scored yet")
        return 1
    names = [*STRATA, "targeted", "control"]
    print(f"{'stratum':12s} {'pages':>5s} {'baseline':>9s} " + " ".join(f"{v:>22s}" for v in found))
    for n in names:
        first = next(iter(found.values()))["strata"][n]
        cells = [f"{s['strata'][n]['mean']:7.2f} ({s['strata'][n]['delta']:+6.2f}) {s['strata'][n]['pages_up']:2d}^"
                 f"{s['strata'][n]['pages_down']:2d}v" for s in found.values()]  # fmt: skip
        print(f"{n:12s} {first['pages']:5d} {first['baseline_mean']:9.2f} " + " ".join(f"{c:>22s}" for c in cells))
    if (results / "episodes.jsonl").exists():
        accept = acceptance(pages, results)
        print("accepted crops: " + ", ".join(f"{k} {v['accepted']}/{v['crops']}" for k, v in accept.items()))
        if "hybrid" in found:
            print(f"hybrid verdict: {verdict(found['hybrid'], accept)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=VARIANTS, help="the one variant to score in this invocation")
    ap.add_argument("--report", action="store_true", help="print the per-stratum table of the scored variants")
    ap.add_argument("--results", type=Path, default=GATE2 / "gate2", help="folder with episodes.jsonl, fallback.jsonl")
    ap.add_argument("--workers", type=int, default=1, choices=(1,), help="always 1 on this machine")
    ap.add_argument("--rss-cap-mb", type=float, default=400.0)
    ap.add_argument("--dry-run", action="store_true", help="build the result tree and print the command; no scoring")
    args = ap.parse_args(argv)

    pages = json.loads(MANIFEST.read_text(encoding="utf-8"))["pages"]
    if args.report:
        return report(pages, args.results)
    if not args.variant:
        ap.error("--variant or --report")
    needs = args.variant not in ("baseline", "roundtrip")
    if needs and not (args.results / "episodes.jsonl").exists():
        raise SystemExit(f"no Gate 2 results in {args.results} (run the launcher first)")
    base = GATE2 / "score" / args.variant
    base.mkdir(parents=True, exist_ok=True)
    lock = (GATE2 / "score" / ".lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another gate2_score_local.py is running; one scorer at a time on this Mac")
        return 2

    tree = build_tree(args.variant, pages, args.results, base)
    infos = tree["pages"]
    kept = sum(1 for i in infos.values() if i["kept"])
    print(f"{args.variant}: {len(infos)} pages written ({kept} keep the baseline Markdown; "
          f"{sum(i['measured'] for i in infos.values())} measured and {sum(i['fallback'] for i in infos.values())} "
          f"fallback crops merged; {sum(i.get('rewritten', 0) for i in infos.values())} tables rewritten)")  # fmt: skip
    cmd = harness_command(base, tree["sources"])
    if args.dry_run:
        print("dry run; the scorer command would be:\n  " + " ".join(c if len(c) < 200 else "<...>" for c in cmd))
        return 0
    t0 = time.monotonic()
    rc, peak_one, peak_total = run_harness(cmd, base, args.rss_cap_mb)
    print(f"scorer exit {rc} in {time.monotonic() - t0:.0f}s; peak memory {peak_one:.0f} MB in one process, "
          f"{peak_total:.0f} MB over the scorer and its worker")  # fmt: skip
    if rc != 0:
        print((base / "rep" / "_stdout.log").read_text(encoding="utf-8")[-2000:])
        return 1
    scores = page_scores(tree)
    summary = {"variant": args.variant, "strata": stratum_rows(pages, scores), "pages": infos, "per_page": scores,
               "peak_rss_mb": round(peak_one)}  # fmt: skip
    (base / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"{'stratum':12s} {'pages':>5s} {'variant':>8s} {'baseline':>9s} {'delta':>7s} {'up':>3s} {'down':>4s}")
    for name, s in summary["strata"].items():
        print(f"{name:12s} {s['scored']:5d} {s['mean']:8.2f} {s['baseline_mean']:9.2f} {s['delta']:+7.2f} "
              f"{s['pages_up']:3d} {s['pages_down']:4d}")  # fmt: skip
    if args.variant == "baseline":
        worst = max(s["max_abs_page_diff"] for s in summary["strata"].values())
        print(f"sanity: largest page difference from the recorded baseline = {worst:.6f}"
              + ("  OK" if worst < 1e-6 else "  MISMATCH"))  # fmt: skip
    print(f"summary: {base / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
