"""Score ONE Gate 3 variant on the Mac with ONE scorer worker, against the dev baseline of the same pages.

    uv run python scripts/gates/gate3_score_local.py --variant baseline            # sanity: must reproduce the baseline
    uv run python scripts/gates/gate3_score_local.py --variant ranker              # slice A: the ranker's choices
    uv run python scripts/gates/gate3_score_local.py --variant always_b            # slice A: the other reading only
    uv run python scripts/gates/gate3_score_local.py --variant header              # slice B: accepted header rewrites
    uv run python scripts/gates/gate3_score_local.py --variant header_no_rollback  # slice B: without the ranker's veto
    uv run python scripts/gates/gate3_score_local.py --report                      # the table, no scoring

Variants (each changes `<table>` blocks of the baseline page Markdown; the rest of the page is kept)

    baseline            every Gate 3 page unchanged (162 pages)
    ranker              slice A: a unit takes the other reading ("b", granite-vision) only where both orders of
                        the ranker chose it; every other unit keeps our table
    always_b            slice A: every unit takes the other reading (what the ranker is choosing between)
    header              slice B: a table is replaced by its rewrite when the episode was accepted (checker passed,
                        something changed, both ranker orders preferred it)
    header_no_rollback  slice B: as `header`, plus the rewrites the ranker rolled back

A unit ranked table by table replaces the page's table of the same index. A unit ranked as a whole page replaces
all the page's tables. The candidate tables are rebuilt from the caches and checked against the manifest hashes.

The Mac is protected as in `gate1_score_local.py`, whose harness wrapper this script uses: one variant per
invocation, a lock file, `--max_workers 1`, `os.cpu_count` patched to 1, single-threaded BLAS, nice 15, and a
watchdog that kills the scorer if one process passes `--rss-cap-mb` (default 400). Dev fold only: every id is
checked against `splits_data/v1.json` and the reference view is built from exact file names.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import DATA, GT_DIR, RUN_DEV, assert_dev  # noqa: E402
from gate1_score_local import harness_command, run_harness  # noqa: E402

GATE3 = DATA / "runs" / "gates" / "gate3"
MANIFEST = Path(__file__).resolve().parent / "gate3_manifest.json"
VARIANTS = ("baseline", "ranker", "always_b", "header", "header_no_rollback")
SLICE_OF = {"ranker": "A", "always_b": "A", "header": "B", "header_no_rollback": "B"}
GROUPS = ("slice_a", "b_targets", "b_controls")
GT_SUFFIXES = (".pdf", ".test.json", ".md")
REGRESSION = 0.02  # a page counts as down when it loses more than this
# Slice A is Gate 1's scanned complex-header slice: the blueprint's lines for it. Slice B has no line set.
A_GO, A_KILL = 81.0, 78.0
MAX_CONTROL_DROP = 1.0
_TABLE = re.compile(r"<table\b.*?</table>", flags=re.S | re.I)


# --------------------------------------------------------------------------- page Markdown


def replace_tables(markdown: str, new: dict[int, list[str]]) -> str:
    """The Markdown with its k-th `<table>` block replaced by the tables of `new[k]` (blocks not in `new` stay)."""
    k = -1

    def swap(m: re.Match) -> str:
        nonlocal k
        k += 1
        return "\n\n".join(new[k]) if k in new else m.group(0)

    return _TABLE.sub(swap, markdown)


def replace_all_tables(markdown: str, tables: list[str]) -> str:
    """Every `<table>` block of the page replaced by `tables`, placed where the first one was (appended when the
    page has none)."""
    if not _TABLE.search(markdown):
        return (markdown.rstrip() + "\n\n" + "\n\n".join(tables) + "\n").lstrip()
    first = True

    def swap(_m: re.Match) -> str:
        nonlocal first
        if first:
            first = False
            return "\n\n".join(tables)
        return ""

    return re.sub(r"\n{3,}", "\n\n", _TABLE.sub(swap, markdown))


def load_rows(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("ok") or row["key"] not in out:
                    out[row["key"]] = row
    return out


def group_of(page: dict) -> str:
    return "slice_a" if page["slice"] == "A" else "b_targets" if page["role"] == "target" else "b_controls"


def page_markdown(
    variant: str, page: dict, baseline_md: str, units: dict, rank: dict, header: dict
) -> tuple[str, dict]:
    """(Markdown of one page under a variant, what was changed). `units` holds the slice A candidates by key."""
    info = {"changed": 0, "jobs": 0}
    if variant == "baseline" or SLICE_OF[variant] != page["slice"]:
        return baseline_md, info
    e = page["id"]
    if page["slice"] == "A":
        swaps: dict[int, list[str]] = {}
        for u in page["units"]:
            key = f"A|{e}|{u['unit']}"
            info["jobs"] += 1
            take = key in units and (variant == "always_b" or rank.get(key, {}).get("choice") == "b")
            if not take:
                continue
            info["changed"] += 1
            if u["mode"] == "page":
                return replace_all_tables(baseline_md, units[key]["b"]), info
            swaps[u["unit"]] = units[key]["b"]
        return replace_tables(baseline_md, swaps), info
    keep = ("accepted",) if variant == "header" else ("accepted", "rolled_back")
    swaps = {}
    for t in page["tables"]:
        row = header.get(f"B|{e}|{t['index']}") or {}
        info["jobs"] += 1
        if row.get("status") in keep and row.get("new_tables"):
            swaps[t["index"]] = row["new_tables"]
            info["changed"] += 1
    return replace_tables(baseline_md, swaps), info


def build_tree(variant: str, pages: list[dict], units: dict, rank: dict, header: dict, base: Path) -> dict:
    """`out/<subset>/<pipeline>/<stem>.result.json` and a reference view holding exactly these pages."""
    pipeline = f"gate3-{variant}"
    out, gt = base / "out", base / "gt"
    for d in (out, gt, base / "rep"):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    infos: dict[str, dict] = {}
    subsets: set[str] = set()
    for page in pages:
        eid = assert_dev(page["id"])
        subset, stem = eid.split("/", 1)
        subsets.add(subset)
        result = json.loads((RUN_DEV / "out" / subset / "v6-final-dev" / f"{stem}.result.json").read_text("utf-8"))
        md, infos[eid] = page_markdown(variant, page, result["output"]["markdown"], units, rank, header)
        result["pipeline_name"] = pipeline
        result["raw_output"] = {"gate3_variant": variant}
        result["output"].update(
            pipeline_name=pipeline,
            markdown=md,
            pages=[{"page_index": 0, "markdown": md, "line_numbers": []}],
            layout_pages=[],
            grounded_pages=[],
        )
        folder = out / subset / pipeline
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{stem}.result.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        (gt / subset).mkdir(parents=True, exist_ok=True)
        for suffix in GT_SUFFIXES:  # exact names only
            src = GT_DIR / subset / f"{stem}{suffix}"
            if src.exists():
                (gt / subset / src.name).symlink_to(src)
    for subset in subsets:
        meta = {"pipeline": {"pipeline_name": pipeline, "provider_name": pipeline, "product_type": "parse",
                             "config": {}},
                "source": "gate3"}  # fmt: skip
        (out / subset / pipeline / "_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    sources = {
        s: {"output_dir": str((out / s / pipeline).resolve()), "test_cases_dir": str((gt / s).resolve())}
        for s in sorted(subsets)
    }
    return {"sources": sources, "pages": infos}


# --------------------------------------------------------------------------- results


def page_scores(tree: dict) -> dict[str, float]:
    scores: dict[str, float] = {}
    for subset, src in tree["sources"].items():
        report = json.loads((Path(src["output_dir"]) / "_evaluation_report.json").read_text(encoding="utf-8"))
        for r in report["per_example_results"]:
            for m in r.get("metrics") or []:
                if m["metric_name"] == "table_next" and m["value"] is not None:
                    scores[f"{subset}/{r['example_id'].split('/')[-1]}"] = float(m["value"])
    return scores


def group_rows(pages: list[dict], scores: dict[str, float]) -> dict[str, dict]:
    base = {p["id"]: p["baseline"] for p in pages}

    def row(ids: list[str]) -> dict:
        got = [e for e in ids if e in scores]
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

    return {g: row([p["id"] for p in pages if group_of(p) == g]) for g in GROUPS}


def verdict_a(row: dict) -> str:
    return "GO" if row["mean"] >= A_GO else "KILL" if row["mean"] < A_KILL else "BETWEEN"


def choice_quality(pages: list[dict], rank: dict, ours: dict[str, float], other: dict[str, float]) -> dict:
    """Slice A pages with one unit: was the ranker's choice the better-scoring reading? `ours` and `other` are
    page scores of the baseline and of `always_b`."""
    out = Counter()
    for p in pages:
        if p["slice"] != "A" or len(p["units"]) != 1 or p["id"] not in ours or p["id"] not in other:
            continue
        choice = (rank.get(f"A|{p['id']}|0") or {}).get("choice", "none")
        gain = other[p["id"]] - ours[p["id"]]
        better = "b_better" if gain > REGRESSION else "a_better" if gain < -REGRESSION else "equal"
        out[f"{better}:{'took_b' if choice == 'b' else 'kept_a'}"] += 1
    return dict(sorted(out.items()))


def report(pages: list[dict], results: Path) -> int:
    found = {}
    for v in VARIANTS:
        path = GATE3 / "score" / v / "summary.json"
        if path.exists():
            found[v] = json.loads(path.read_text(encoding="utf-8"))
    if not found:
        print("no variant has been scored yet")
        return 1
    print(f"{'group':11s} {'pages':>5s} {'baseline':>9s} " + " ".join(f"{v:>24s}" for v in found))
    for g in GROUPS:
        cells = []
        for v, s in found.items():
            r = s["groups"][g]
            used = v == "baseline" or SLICE_OF[v] == ("A" if g == "slice_a" else "B")
            cells.append(
                f"{r['mean']:7.2f} ({r['delta']:+6.2f}) {r['pages_up']:2d}^{r['pages_down']:2d}v" if used else "-"
            )
        first = next(iter(found.values()))["groups"][g]
        print(f"{g:11s} {first['pages']:5d} {first['baseline_mean']:9.2f} " + " ".join(f"{c:>24s}" for c in cells))
    rank, header = load_rows(results / "rank.jsonl"), load_rows(results / "header.jsonl")
    if rank:
        print("ranker choices: " + json.dumps(dict(Counter(r.get("choice", "?") for r in rank.values()))))
    if header:
        print("header episodes: " + json.dumps(dict(Counter(r.get("status", "?") for r in header.values()))))
    if "ranker" in found:
        print(f"slice A verdict (go {A_GO:.0f}, kill {A_KILL:.0f}): {verdict_a(found['ranker']['groups']['slice_a'])}")
    if "always_b" in found and "baseline" in found:
        ours, other = found["baseline"]["per_page"], found["always_b"]["per_page"]
        ids = [p["id"] for p in pages if p["slice"] == "A" and p["id"] in ours and p["id"] in other]
        if ids:
            best = 100 * sum(max(ours[e], other[e]) for e in ids) / len(ids)
            print(f"slice A, the better reading on every page: {best:.2f}")
        if rank:
            print("ranker against the page scores: " + json.dumps(choice_quality(pages, rank, ours, other)))
    if "header" in found:
        t, c = found["header"]["groups"]["b_targets"], found["header"]["groups"]["b_controls"]
        safe = c["delta"] >= -MAX_CONTROL_DROP
        print(
            f"slice B: targets {t['delta']:+.2f} ({t['pages_up']} up, {t['pages_down']} down); controls "
            f"{c['delta']:+.2f} ({'within' if safe else 'OUTSIDE'} the {MAX_CONTROL_DROP:.1f}-point limit)"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=VARIANTS, help="the one variant to score in this invocation")
    ap.add_argument("--report", action="store_true", help="print the table of the scored variants")
    ap.add_argument("--results", type=Path, default=GATE3 / "gate3", help="folder with rank.jsonl and header.jsonl")
    ap.add_argument("--workers", type=int, default=1, choices=(1,), help="always 1 on this machine")
    ap.add_argument("--rss-cap-mb", type=float, default=400.0)
    ap.add_argument("--dry-run", action="store_true", help="build the result tree and print the command; no scoring")
    args = ap.parse_args(argv)

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    pages = manifest["pages"]
    if args.report:
        return report(pages, args.results)
    if not args.variant:
        ap.error("--variant or --report")
    want = {"ranker": "rank.jsonl", "header": "header.jsonl", "header_no_rollback": "header.jsonl"}.get(args.variant)
    if want and not (args.results / want).exists():
        raise SystemExit(f"no Gate 3 results in {args.results} ({want} is missing; run the launcher first)")
    if args.variant != "baseline":  # only the slice the variant changes is scored
        pages = [p for p in pages if p["slice"] == SLICE_OF[args.variant]]
    units: dict[str, dict] = {}
    if args.variant in ("ranker", "always_b"):
        from gate3_build_manifest import vm_payload  # rebuilds the candidates and checks them against the hashes

        units = {u["key"]: u for u in vm_payload(manifest)["rank_units"]}
    rank, header = load_rows(args.results / "rank.jsonl"), load_rows(args.results / "header.jsonl")

    base = GATE3 / "score" / args.variant
    base.mkdir(parents=True, exist_ok=True)
    lock = (GATE3 / "score" / ".lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another gate3_score_local.py is running; one scorer at a time on this Mac")
        return 2

    tree = build_tree(args.variant, pages, units, rank, header, base)
    infos = tree["pages"]
    print(f"{args.variant}: {len(infos)} pages written; {sum(i['changed'] for i in infos.values())} of "
          f"{sum(i['jobs'] for i in infos.values())} units or tables replaced on "
          f"{sum(1 for i in infos.values() if i['changed'])} pages")  # fmt: skip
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
    summary = {"variant": args.variant, "groups": group_rows(pages, scores), "pages": infos, "per_page": scores,
               "peak_rss_mb": round(peak_one)}  # fmt: skip
    (base / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"{'group':11s} {'pages':>5s} {'variant':>8s} {'baseline':>9s} {'delta':>7s} {'up':>3s} {'down':>4s}")
    for name, s in summary["groups"].items():
        if s["scored"]:
            print(f"{name:11s} {s['scored']:5d} {s['mean']:8.2f} {s['baseline_mean']:9.2f} {s['delta']:+7.2f} "
                  f"{s['pages_up']:3d} {s['pages_down']:4d}")  # fmt: skip
    if args.variant == "baseline":
        worst = max(s["max_abs_page_diff"] for s in summary["groups"].values())
        print(f"sanity: largest page difference from the recorded baseline = {worst:.6f}"
              + ("  OK" if worst < 1e-6 else "  MISMATCH"))  # fmt: skip
    print(f"summary: {base / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
