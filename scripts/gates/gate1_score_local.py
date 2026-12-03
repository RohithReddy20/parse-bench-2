"""Score ONE Gate 1 model on the Mac with ONE scorer worker, against the dev baseline of the same pages.

    uv run python scripts/gates/gate1_score_local.py --model granite_vision --dry-run   # build the tree, no scoring
    uv run python scripts/gates/gate1_score_local.py --model granite_vision

Why local and not on the Colab VM: the scorer is CPU work, so scoring on the VM would bill the L4 while it
sits idle, and the harness would have to be installed there untested. Here it is one worker for a few minutes.

How the Mac is protected
    - one model per invocation, and a lock file refuses a second scorer while one is running;
    - the harness is started with `--max_workers 1`, and `os.cpu_count` is patched to 1 in that process:
      otherwise the harness derives its per-document table fan-out from the core count (8 on this Mac) even
      with one worker;
    - BLAS / OpenMP thread pools are set to 1 and the process runs at low priority (nice 15);
    - a watchdog sums the resident memory of the scorer and its worker every 2 s and kills them if any one
      process passes `--rss-cap-mb` (default 400).

Inputs: `~/.cache/docparse-v2/runs/gates/gate1/gate1/<model>.jsonl` (downloaded by the launcher), the manifest,
and the dev reference files. Dev fold only: every id is checked against `splits_data/v1.json`, and the
reference view is built from exact file names (no glob, so no neighbour page can slip in).
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import otsl  # noqa: E402
from common import DATA, GT_DIR, RUN_DEV, assert_dev  # noqa: E402

GATE1 = DATA / "runs" / "gates" / "gate1"
MANIFEST = Path(__file__).resolve().parent / "gate1_manifest.json"
GT_SUFFIXES = (".pdf", ".test.json", ".md")
# Go / kill lines of the blueprint (section 5.2), on the slice mean in points.
BARS = {
    "uneven_tables": {"go": 80.0, "kill": 75.0, "max_regressions": 8},
    "scanned_complex_headers": {"go": 81.0, "kill": 78.0},
    "scanned_text": {"go": 84.5},
    "indic_hw_text": {},
}
REGRESSION = 0.02  # a page counts as down when it loses more than this

# Runs the harness CLI with the core count patched to 1 (see the module docstring).
SHIM = (
    "import os, runpy, sys\n"
    "os.cpu_count = lambda: 1\n"
    "sys.argv = ['parse_bench.cli', *sys.argv[1:]]\n"
    "runpy.run_module('parse_bench.cli', run_name='__main__')\n"
)


def _fenced(text: str) -> str:
    m = re.match(r"^\s*```(?:markdown|md|html)?\s*\n(.*?)\n?```\s*$", text, flags=re.S)
    return m.group(1) if m else text


def _html_tables(text: str) -> list[str]:
    return re.findall(r"<table\b.*?</table>", text, flags=re.S | re.I)


def assemble(model: str, rows: list[dict], page: dict, variant: str | None) -> str | None:
    """The page's Markdown from one model's answers (None when the model returned nothing for it)."""
    rows = sorted((r for r in rows if r.get("ok")), key=lambda r: r["part"])
    if not rows:
        return None
    is_table = bool({"uneven_tables", "scanned_complex_headers"} & set(page["slices"]))
    if model == "granite_vision":
        return otsl.tables_markdown([r["output"] for r in rows])
    if model in ("indic_altslate", "indic_bodhan"):
        return "\n\n".join(r["output"].strip() for r in rows if r["output"].strip())
    if model == "mineru25_pro":
        return rows[0].get("markdown") or ""
    if model == "granite_docling":
        want = variant or "doclang_full"
        row = next((r for r in rows if r["variant"] == want), None) or rows[0]
        if is_table:
            # tables as HTML with their spans: docling-core's HTML export first, else the OTSL inside DocLang
            tables = _html_tables(row.get("html") or "") or otsl.otsl_to_html(row["output"])
            if tables:
                return "\n\n".join(tables)
        return row.get("markdown") or re.sub(r"<[^>]+>", " ", row["output"])
    return _fenced(rows[0]["output"])  # firered_ocr, glm_ocr: Markdown with HTML tables


def load_rows(model: str, rows: Path | None = None) -> dict[str, list[dict]]:
    name = f"{model}.converted.jsonl" if model == "granite_docling" else f"{model}.jsonl"
    path = rows or GATE1 / "gate1" / name
    if not path.exists():
        path = GATE1 / "gate1" / f"{model}.jsonl"
    if not path.exists():
        raise SystemExit(f"no results for {model}: {path} is missing (run the launcher first)")
    by_id: dict[str, list[dict]] = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            by_id[row["id"]].append(row)
    return by_id


def build_tree(model: str, pages: list[dict], by_id: dict[str, list[dict]], variant: str | None, base: Path) -> dict:
    """`out/<subset>/<pipeline>/<stem>.result.json` and a reference view holding exactly these pages."""
    pipeline = f"gate1-{model}"
    out, gt = base / "out", base / "gt"
    for d in (out, gt, base / "rep"):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    written, empty = 0, []
    subsets: set[str] = set()
    for page in pages:
        eid = assert_dev(page["id"])
        subset, stem = eid.split("/", 1)
        md = assemble(model, by_id.get(eid, []), page, variant)
        if md is None:
            empty.append(eid)
            md = ""  # a page the model did not answer scores as an empty parse; it is not left out
        subsets.add(subset)
        folder = out / subset / pipeline
        folder.mkdir(parents=True, exist_ok=True)
        result = json.loads((RUN_DEV / "out" / subset / "v6-final-dev" / f"{stem}.result.json").read_text("utf-8"))
        result["pipeline_name"] = pipeline
        result["raw_output"] = {"gate1_model": model}
        result["output"].update(
            pipeline_name=pipeline,
            markdown=md,
            pages=[{"page_index": 0, "markdown": md, "line_numbers": []}],
            layout_pages=[],
            grounded_pages=[],
        )
        (folder / f"{stem}.result.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        (gt / subset).mkdir(parents=True, exist_ok=True)
        for suffix in GT_SUFFIXES:  # exact names only
            src = GT_DIR / subset / f"{stem}{suffix}"
            if src.exists():
                (gt / subset / src.name).symlink_to(src)
        written += 1
    for subset in subsets:
        meta = {"pipeline": {"pipeline_name": pipeline, "provider_name": pipeline, "product_type": "parse",
                             "config": {}},
                "source": "gate1"}  # fmt: skip
        (out / subset / pipeline / "_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    sources = {
        s: {"output_dir": str((out / s / pipeline).resolve()), "test_cases_dir": str((gt / s).resolve())}
        for s in sorted(subsets)
    }
    return {"pipeline": pipeline, "sources": sources, "written": written, "unanswered": empty}


def harness_command(base: Path, sources: dict) -> list[str]:
    flags: list[str] = []
    for name in ("--export_csv", "--export_rule_csv", "--export_markdown", "--export_html"):
        flags += [name, "False"]
    return [
        sys.executable, "-I", "-c", SHIM,
        "evaluation", "run", str((base / "out").resolve()),
        "--next", json.dumps(sources), "--next_only",
        "--report_dir", str((base / "rep").resolve()),
        "--force", "True", "--max_workers", "1", *flags,
    ]  # fmt: skip


def tree_rss_mb(root_pid: int) -> tuple[float, float]:
    """(largest single process, total) resident memory of a process and its descendants, MB."""
    ps = subprocess.run(["ps", "-axo", "pid=,ppid=,rss="], capture_output=True, text=True).stdout
    children: dict[int, list[int]] = defaultdict(list)
    rss: dict[int, float] = {}
    for line in ps.splitlines():
        parts = line.split()
        if len(parts) == 3:
            pid, ppid, kb = int(parts[0]), int(parts[1]), float(parts[2])
            children[ppid].append(pid)
            rss[pid] = kb / 1024
    todo, seen = [root_pid], []
    while todo:
        pid = todo.pop()
        seen.append(pid)
        todo += children.get(pid, [])
    sizes = [rss.get(p, 0.0) for p in seen]
    return max(sizes, default=0.0), sum(sizes)


def run_harness(cmd: list[str], base: Path, cap_mb: float) -> tuple[int, float, float]:
    env = {**os.environ, "BENCH_GRITS_PAIR_WORKERS": "1"}
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[name] = "1"
    peak_one = peak_total = 0.0
    with (base / "rep" / "_stdout.log").open("w", encoding="utf-8") as fh:
        proc = subprocess.Popen(
            cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=base / "rep",
            preexec_fn=lambda: os.nice(15), start_new_session=True,
        )  # fmt: skip
        while proc.poll() is None:
            one, total = tree_rss_mb(proc.pid)
            peak_one, peak_total = max(peak_one, one), max(peak_total, total)
            if one > cap_mb:
                os.killpg(proc.pid, 9)
                proc.wait()
                print(f"KILLED: a scorer process reached {one:.0f} MB (cap {cap_mb:.0f} MB)")
                return 137, peak_one, peak_total
            time.sleep(2)
    return proc.returncode, peak_one, peak_total


def summarise(model: str, tree: dict, pages: list[dict], base: Path) -> dict:
    scores: dict[str, float] = {}
    for subset, src in tree["sources"].items():
        report = json.loads((Path(src["output_dir"]) / "_evaluation_report.json").read_text(encoding="utf-8"))
        for r in report["per_example_results"]:
            eid = f"{subset}/{r['example_id'].split('/')[-1]}"
            for m in r.get("metrics") or []:
                if m["value"] is not None and m["metric_name"] in ("table_next", "text_next"):
                    scores[eid] = float(m["value"])
    by_id = {p["id"]: p for p in pages}
    slices: dict[str, dict] = {}
    for name in sorted({s for p in pages for s in p["slices"]}):
        ids = [p["id"] for p in pages if name in p["slices"]]
        got = [e for e in ids if e in scores]
        if not got:
            continue
        new = 100 * sum(scores[e] for e in got) / len(got)
        old = 100 * sum(by_id[e]["baseline"] for e in got) / len(got)
        oracle = 100 * sum(max(scores[e], by_id[e]["baseline"]) for e in got) / len(got)
        down = sum(1 for e in got if scores[e] < by_id[e]["baseline"] - REGRESSION)
        up = sum(1 for e in got if scores[e] > by_id[e]["baseline"] + REGRESSION)
        bar = BARS.get(name, {})
        verdict = ""
        if "go" in bar:
            verdict = "GO" if new >= bar["go"] else ("KILL" if new < bar.get("kill", bar["go"]) else "BETWEEN")
            if verdict == "GO" and down > bar.get("max_regressions", 10**9):
                verdict = "GO on the mean, too many regressions"
        slices[name] = {
            "pages": len(ids), "scored": len(got), "model_mean": round(new, 2), "baseline_mean": round(old, 2),
            "delta": round(new - old, 2), "page_oracle_mean": round(oracle, 2), "pages_up": up, "pages_down": down,
            "verdict": verdict,
        }  # fmt: skip
    indic = [e for e in scores if by_id[e].get("indic")]
    if indic:
        slices["indic_hw_text"]["indic_script_pages"] = {
            "pages": len(indic),
            "model_mean": round(100 * sum(scores[e] for e in indic) / len(indic), 2),
            "baseline_mean": round(100 * sum(by_id[e]["baseline"] for e in indic) / len(indic), 2),
        }
    summary = {"model": model, "slices": slices, "unanswered": tree["unanswered"], "per_page": scores}
    (base / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="one model key of the manifest")
    ap.add_argument("--variant", default=None, help="granite_docling only: doclang_full (default) or doclang_table")
    ap.add_argument("--rows", type=Path, default=None, help="answers file to score instead of the downloaded one")
    ap.add_argument("--tag", default=None, help="name of the score folder (default: the model key)")
    ap.add_argument("--workers", type=int, default=1, choices=(1,), help="always 1 on this machine")
    ap.add_argument("--rss-cap-mb", type=float, default=400.0)
    ap.add_argument("--dry-run", action="store_true", help="build the result tree and print the command; no scoring")
    args = ap.parse_args(argv)

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    models = {m["key"]: m for m in manifest["models"]}
    if args.model not in models:
        raise SystemExit(f"unknown model {args.model!r}; one of {sorted(models)}")
    want = set(models[args.model]["slices"])
    pages = [p for p in manifest["pages"] if want & set(p["slices"])]
    tag = args.tag or args.model + (f"-{args.variant}" if args.variant else "")
    base = GATE1 / "score" / tag
    base.mkdir(parents=True, exist_ok=True)

    lock = (GATE1 / "score" / ".lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another gate1_score_local.py is running; one scorer at a time on this Mac")
        return 2

    tree = build_tree(args.model, pages, load_rows(args.model, args.rows), args.variant, base)
    cmd = harness_command(base, tree["sources"])
    print(f"{tag}: {tree['written']} pages written, {len(tree['unanswered'])} without an answer, "
          f"subsets {sorted(tree['sources'])}")  # fmt: skip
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
    summary = summarise(args.model, tree, pages, base)
    print(
        f"{'slice':26s} {'pages':>5s} {'model':>7s} {'ours':>7s} {'delta':>7s} {'oracle':>7s} {'up':>4s} {'down':>5s}"
        "  verdict"
    )
    for name, s in summary["slices"].items():
        print(f"{name:26s} {s['scored']:5d} {s['model_mean']:7.2f} {s['baseline_mean']:7.2f} {s['delta']:+7.2f} "
              f"{s['page_oracle_mean']:7.2f} {s['pages_up']:4d} {s['pages_down']:5d}  {s['verdict']}")  # fmt: skip
    print(f"summary: {base / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
