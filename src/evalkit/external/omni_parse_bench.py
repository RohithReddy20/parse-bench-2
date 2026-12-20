"""Omni Parse Bench (Datalab's `datalab-to/omni_parse_bench`): run a config on it and grade it with OPB's own scorer.

    uv run python -m evalkit.external.omni_parse_bench fetch  [--sample N | --all]       # dataset files + scorer venvs
    uv run python -m evalkit.external.omni_parse_bench plan   --config C --name N [--sample N | --all] [--blobs]
    uv run python -m evalkit.external.omni_parse_bench write  --config C --name N [--sample N | --all]
    uv run python -m evalkit.external.omni_parse_bench grade  --name N [--sample N | --all] [--scorer 1.8.0]
    uv run python -m evalkit.external.omni_parse_bench smoke  --config C [--sample N]    # stub answers, format check

What it does, and what it does not:

- **Inputs.** A page is the dataset's file as it is: 2,149 one-page PDFs and 788 PNGs. `docparse.pipeline.parse`
  already reads an image file as one page (`pdf.render._render_image`, the viewer's upload path), so a PNG is
  never re-encoded or wrapped: the models see its pixels unchanged.
- **Outputs.** `write` stores each page's markdown and layout blocks (`outputs.json`). `grade` turns them into OPB's
  `predictions/<page_id>.json` with OPB's own code (`opb_side.py`, in the scorer's venv): the markdown through
  `markdown.to_html`, the converter OPB applies to every markdown-producing vendor, and each block as
  `{label, bbox, text}` checked by `views.blocks`. The label table is OPB's own for `ocria_grounding` items (its
  OCRia-1 adapter), plus `Chart`, which every OPB adapter maps to `figure`.
- **Which outputs a page is asked for.** OPB asks each page only for the outputs its tests read (`tests.wants`, the
  manifest's `outputs` column; docs/providers.md). The same is done here: a page whose tests read only html runs
  with `layout=none`, which changes no word of the markdown (tested) and skips the layout-only calls; a page with
  layout tests runs the config exactly as written. `--blocks-everywhere` runs layout on every page.
- **Nothing else changes.** No OPB-specific rule exists anywhere in the parser; the config file is used as written.
- **Machine rules (MacBook Air).** One worker by default, a worker process recycled every few pages, no pool in the
  scorer (`os.cpu_count` is 1 inside `opb_side.py` and the `opb grade` call), no model is run here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import resource
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from docparse.core.config import Config
from docparse.core.errors import ParseError
from docparse.core.ir import Document, Page
from docparse.models.cache import Cache
from docparse.models.calls import CacheMiss, ModelCall, ModelResult, Pending
from docparse.models.client import ReplayClient
from docparse.models.manifest import ManifestWriter, read_manifest
from evalkit import paths

DATASET = "datalab-to/omni_parse_bench"
REVISION = "c7afc687911ff903eb36ca2daa450008629679f1"  # 2026-11-26; gold and pages unchanged since d70182b
# The leaderboard (README and results.parquet) is graded with 1.7.0/1.8.0 (identical numbers); 1.10.0 is the current
# release and moves 1.22% of verdicts against 1.9.0. Both are installed in venvs of their own, never in this lock.
SCORERS = ("1.8.0", "1.10.0")
DEFAULT_SCORER = "1.8.0"
OPB_SIDE = Path(__file__).with_name("opb_side.py")
# Known sources: suites drawn from benchmarks this pipeline was built on (ParseBench 2) or checked against
# (olmOCR-bench, RealDocBench). Scores on them run high, like an exam you've already seen, so they are reported
# apart from the new sources (every other suite), which are the honest test.
SEEN_SUITES = ("parsebench_docs", "olmo_*", "realdoc_*")
# ocria_grounding's item types (its layout.py `TYPE`) onto OPB's block labels, as OPB's own OCRia-1 adapter maps
# them (omni_parse_bench/harness/providers/ocria_1.py, `LABELS`, v1.10.0), plus PP-DocLayoutV3's `Chart`, which
# every OPB adapter with a chart type maps to `figure`. An item type not listed here stops the run: a person
# decides its label (OPB's rule for adapters).
LABELS = {
    "Text": "text", "Document Index": "text",
    "Title": "heading", "Section-header": "heading",
    "Page-header": "page_furniture", "Page-footer": "page_furniture",
    "List-item": "list", "Caption": "caption", "Footnote": "footnote", "Formula": "equation", "Code": "code",
    "Table": "table", "Form": "form", "Key-Value Region": "form", "Picture": "figure", "Chart": "figure",
}  # fmt: skip
# Calls whose key depends only on the page image: a look-ahead with stub answers finds them exactly.
IMAGE_KEYED = ("chandra-ocr-2/ocr-layout", "ocria-1/page", "heron/detect", "pp-doclayout-v3/detect")


# ---------------------------------------------------------------------------------------------------- data


def dataset_dir() -> Path:
    return paths.data_root() / "opb" / "dataset" / REVISION[:12]


def run_dir(name: str) -> Path:
    return paths.runs_dir() / "opb" / name


def scorer_python(version: str) -> Path:
    return paths.data_root() / "opb" / f"venv-{version}" / "bin" / "python"


def ensure_scorer(version: str) -> Path:
    """The isolated venv holding `omni-parse-bench==version` (with the Hub client): created once with uv."""
    py = scorer_python(version)
    if not py.exists():
        venv = py.parent.parent
        subprocess.run(["uv", "venv", str(venv), "--python", "3.12", "-q"], check=True)
        subprocess.run(
            ["uv", "pip", "install", "--python", str(py), "-q", f"omni-parse-bench[benchmark]=={version}"], check=True
        )
    return py


def _single_thread_env() -> dict[str, str]:
    env = dict(os.environ)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
        env[k] = "1"
    return env


def opb_side(args: list[str], version: str = DEFAULT_SCORER) -> str:
    """Run `opb_side.py` under the scorer venv (isolated mode: nothing from this repo on its path)."""
    py = ensure_scorer(version)
    done = subprocess.run(
        [str(py), "-I", str(OPB_SIDE), *args], check=True, capture_output=True, text=True, env=_single_thread_env()
    )
    if done.stderr.strip():
        print(done.stderr.strip(), file=sys.stderr)
    return done.stdout


def fetch(ids: list[str] | None) -> Path:
    """The dataset's metadata, and the gold files and pages of `ids` (every page when None), at REVISION."""
    from concurrent.futures import ThreadPoolExecutor

    from huggingface_hub import hf_hub_download

    root = dataset_dir()

    def get(path: str) -> None:  # one file at a time: listing the 5,904-file repo is slower than asking by name
        if not (root / path).exists():
            hf_hub_download(DATASET, path, repo_type="dataset", revision=REVISION, local_dir=root)

    for path in ("manifest.parquet", "results.parquet", "llm_run_summaries.json", "README.md"):
        get(path)
    (root / "COMMIT").write_text(REVISION + "\n")  # how `opb grade` learns which commit a folder holds
    if not (root / "manifest.json").exists():
        opb_side(["manifest-json", str(root), str(root / "manifest.json")])
    rows = manifest()
    chosen = rows if ids is None else [r for r in rows if r["page_id"] in set(ids)]
    want = [p for r in chosen for p in (r["doc_path"], r["gt_path"]) if not (root / p).exists()]
    with ThreadPoolExecutor(max_workers=4) as pool:  # network waits only; no CPU work in these threads
        list(pool.map(get, want))
    return root


def manifest() -> list[dict]:
    """The manifest's rows in order: `page_id`, `document`, `suite`, `doc_path`, `gt_path`, `outputs`."""
    return json.loads((dataset_dir() / "manifest.json").read_text(encoding="utf-8"))


def select(rows: list[dict], sample: int = 0) -> list[dict]:
    """OPB's own row choice (`omni_bench_core.data.select`, `rows.sample`): `sample` rows evenly spaced over the
    manifest, so a sample here is the sample `opb run --set rows.sample=N` sends to any system."""
    if not sample or sample >= len(rows):
        return list(rows)
    return [rows[i * len(rows) // sample] for i in range(sample)]


def _selection(args: argparse.Namespace) -> list[dict]:
    rows = manifest()
    if getattr(args, "only", None):
        keep = set(args.only.split(","))
        return [r for r in rows if r["page_id"] in keep]
    return select(rows, 0 if args.all else args.sample)


# ---------------------------------------------------------------------------------------------------- outputs


def page_blocks(page: Page) -> list[dict]:
    """A page's layout items as OPB blocks before the text step: label, box as fractions of the page (origin top
    left, clamped to [0, 1]) and the item's own markdown. Items with no area are left out, as OPB's adapters do."""
    if not page.layout:
        return []
    w, h = page.width, page.height
    out = []
    for it in page.layout:
        if it.type not in LABELS:
            raise ValueError(f"layout item type {it.type!r} has no OPB label: decide one in LABELS")
        b = it.bbox
        box = [min(1.0, max(0.0, v / n)) for v, n in ((b.x0, w), (b.y0, h), (b.x1, w), (b.y1, h))]
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        out.append({"label": LABELS[it.type], "bbox": box, "md": it.md})
    return out


def document_outputs(document: Document, wants_blocks: bool) -> dict[str, Any]:
    """One OPB page: the page markdown, and its blocks when the page's tests read blocks (else None: not asked)."""
    from docparse.write.markdown import write_page

    if document.n_pages != 1:
        raise ValueError(f"an OPB page is one page, not {document.n_pages}")
    page = document.pages[0]
    return {"markdown": write_page(page), "blocks": page_blocks(page) if wants_blocks else None}


def page_config(config: Config, wants_blocks: bool, blocks_everywhere: bool = False) -> Config:
    if wants_blocks or blocks_everywhere or config.layout == "none":
        return config
    return config.model_copy(update={"layout": "none"})


# ---------------------------------------------------------------------------------------------------- clients


class PlanningClient:
    """Cache first; a miss is recorded (with its blobs when `blob_dir` is given) and stays pending."""

    def __init__(self, cache: Cache, blob_dir: Path | None = None):
        self.cache, self.blob_dir, self.misses = cache, blob_dir, []

    def get(self, call: ModelCall, blobs, meta=None):
        hit = self.cache.get(call.key())
        if hit is not None:
            return hit
        if self.blob_dir is not None:
            for name in call.inputs:
                path = self.blob_dir / name
                if not path.exists():
                    tmp = path.with_name(f".{name}.{os.getpid()}.tmp")
                    tmp.write_bytes(blobs[name])
                    tmp.replace(path)
        self.misses.append((call.model_dump(mode="json"), meta or {}))
        return Pending(key=call.key())


def stub_output(call: ModelCall) -> dict[str, Any]:
    """A neutral answer of the right shape for any call the pipeline makes: a short text block, no detections, no
    attention, an empty read by the larger model (Qwen). Used to look ahead past calls not yet run, and by `smoke`;
    never for a score."""
    p = call.prompt_id
    if p.startswith("chandra"):
        return {"answer": '<div data-label="Text" data-bbox="80 80 920 140"><p>stub</p></div>', "finish_reason": "stop"}
    if p in ("heron/detect", "pp-doclayout-v3/detect", "kdl-nano/layout"):
        return {"detections": [], "width": 1, "height": 1}
    if p.endswith("/attention"):
        return {"grid": [1, 1], "idx": [], "val": [], "has": []}
    return {"answer": "stub", "finish_reason": "stop"}


class StubClient:
    """Cache first (unless `use_cache` is off); a miss gets `stub_output` and is recorded."""

    def __init__(self, cache: Cache | None):
        self.cache, self.misses = cache, []

    def get(self, call: ModelCall, blobs, meta=None):
        hit = self.cache.get(call.key()) if self.cache is not None else None
        if hit is not None:
            return hit
        self.misses.append((call.model.repo, call.prompt_id, call.key()))
        return ModelResult(key=call.key(), output=stub_output(call))


# ---------------------------------------------------------------------------------------------------- jobs


def _rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1 << 20) if sys.platform == "darwin" else peak / 1024


def _page_job(job: dict) -> dict:
    """One page in a worker: `mode` plan (real pending calls, plus a stub look-ahead), write (cache replay) or smoke
    (stub answers only)."""
    from docparse.pipeline import parse
    from evalkit.guards import forbid_answer_keys

    data = Path(job["path"]).read_bytes()
    config = Config.model_validate_json(job["config"])
    out: dict[str, Any] = {"id": job["id"], "rss_mb": 0.0}
    try:
        with forbid_answer_keys():
            if job["mode"] == "plan":
                cache = Cache(Path(job["cache"]))
                client = PlanningClient(cache, Path(job["blobs"]) if job.get("blobs") else None)
                result = parse(data, config, client)
                out["pending"] = result.document is None
                out["misses"] = client.misses
                if job.get("lookahead"):
                    stub = StubClient(cache)
                    parse(data, config, stub)
                    out["lookahead"] = stub.misses
            elif job["mode"] == "write":
                doc = parse(data, config, ReplayClient(Cache(Path(job["cache"])))).document
                out["outputs"] = document_outputs(doc, job["wants_blocks"])
            else:  # smoke
                doc = parse(data, config, StubClient(None)).document
                out["outputs"] = document_outputs(doc, job["wants_blocks"])
    except (ParseError, CacheMiss, ValueError) as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    out["rss_mb"] = _rss_mb()
    return out


def _jobs(args: argparse.Namespace, mode: str, rows: list[dict], extra: dict | None = None) -> list[dict]:
    config = Config.load(args.config, args.set)
    root = dataset_dir()
    jobs = []
    for r in rows:
        wants = "blocks" in r["outputs"]
        cfg = page_config(config, wants, getattr(args, "blocks_everywhere", False))
        job = {"id": r["page_id"], "path": str(root / r["doc_path"]), "config": cfg.model_dump_json()}
        jobs.append({**job, "cache": str(paths.cache_dir()), "mode": mode, "wants_blocks": wants, **(extra or {})})
    missing = [j["path"] for j in jobs if not Path(j["path"]).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} pages are not downloaded (run `fetch` with the same selection first)")
    return jobs


def _run(jobs: list[dict], workers: int):
    """Each job in a worker process that is replaced every few pages, so one large page cannot keep memory up."""
    # multiprocessing.Pool, not ProcessPoolExecutor: the executor's max_tasks_per_child hangs when it replaces a
    # worker (seen here on the 9th page, CPython 3.12)
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(processes=max(1, workers), maxtasksperchild=8) as pool:
        yield from pool.imap(_page_job, jobs, chunksize=1)


# ---------------------------------------------------------------------------------------------------- commands


def cmd_fetch(args: argparse.Namespace) -> int:
    for v in SCORERS:
        print(f"scorer {v}: {ensure_scorer(v)}")
    fetch([])  # metadata first, so the selection can be made
    rows = _selection(args)
    root = fetch([r["page_id"] for r in rows])
    kinds = Counter(r["doc_path"].rsplit(".", 1)[-1] for r in rows)
    print(f"{len(rows)} pages ({dict(kinds)}) with their gold files in {root}")
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    """The calls the next GPU pass needs. The pipeline asks for a call only once the answers it depends on exist
    (Chandra first; then OCRia-1, the detectors; then attention and the larger model, Qwen; then its retries and
    samples), so a run is plan -> answer -> plan again until nothing is pending. `--blobs` writes the manifests
    a GPU session reads; without it nothing is written. The look-ahead parses each page again with stub answers in
    place of missing ones, to count the later passes' calls that depend only on the page image (exact) and the
    rest."""
    base = run_dir(args.name)
    rows = _selection(args)
    mdir = base / "manifest"
    extra: dict[str, Any] = {"lookahead": not args.no_lookahead}
    if args.blobs:
        if mdir.exists():
            shutil.rmtree(mdir)
        (mdir / "blobs").mkdir(parents=True)
        for stale in base.glob("manifest_*"):
            shutil.rmtree(stale)
        extra["blobs"] = str(mdir / "blobs")
    jobs = _jobs(args, "plan", rows, extra)
    writer = ManifestWriter(mdir) if args.blobs else None
    now: Counter = Counter()
    ahead: Counter = Counter()
    ready = pending = 0
    errors: list[str] = []
    peak = 0.0
    seen_now: set[str] = set()
    seen_ahead: set[str] = set()
    suite = {r["page_id"]: (r["suite"], r["doc_path"].rsplit(".", 1)[-1]) for r in rows}
    per_page: dict[str, dict] = {}
    for res in _run(jobs, args.workers):
        peak = max(peak, res["rss_mb"])
        if "error" in res:
            errors.append(f"{res['id']}: {res['error']}")
            continue
        per_page[res["id"]] = {"suite": suite[res["id"]][0], "input": suite[res["id"]][1], "pending": res["pending"],
                               "next": sorted({m[0]["prompt_id"] for m in res["misses"]}),
                               "ahead": sorted({p for _, p, _ in res.get("lookahead", [])})}  # fmt: skip
        pending += res["pending"]
        ready += not res["pending"]
        for call_json, meta in res["misses"]:
            call = ModelCall.model_validate(call_json)
            if call.key() in seen_now:
                continue
            seen_now.add(call.key())
            now[(call.model.repo, call.prompt_id)] += 1
            if writer is not None:
                writer.add(call, {}, {**meta, "page_id": res["id"]})
        for repo, prompt, key in res.get("lookahead", []):
            if key in seen_now or key in seen_ahead:
                continue
            seen_ahead.add(key)
            ahead[(repo, prompt)] += 1
    print(f"pages {len(rows)}: ready {ready}, pending {pending}, errors {len(errors)}; peak worker RSS {peak:.0f} MB")
    print("calls the next GPU pass needs (cache misses, unique keys):")
    for (repo, prompt), n in sorted(now.items()):
        print(f"  {n:6d}  {repo}  {prompt}")
    if ahead:
        print("look-ahead, calls of later passes (image-keyed: exact; answer-keyed: counted with stub answers):")
        for (repo, prompt), n in sorted(ahead.items()):
            kind = "exact" if prompt in IMAGE_KEYED else "stub-driven"
            print(f"  {n:6d}  {repo}  {prompt}  ({kind})")
    for line in errors[:20]:
        print(f"  error {line}")
    summary = {"pages": len(rows), "ready": ready, "pending": pending, "errors": errors, "peak_rss_mb": round(peak),
               "next_pass": {f"{r}|{p}": n for (r, p), n in sorted(now.items())},
               "lookahead": {f"{r}|{p}": n for (r, p), n in sorted(ahead.items())}, "per_page": per_page}  # fmt: skip
    base.mkdir(parents=True, exist_ok=True)
    (base / "plan.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    if writer is not None and now:
        _split_by_model(mdir, base)
    return 1 if errors else 0


def _split_by_model(mdir: Path, base: Path) -> None:
    """One manifest per model (`manifest_<alias>`), as `ext_eval` writes them: one model is served at a time."""
    writers: dict[str, ManifestWriter] = {}
    for call, meta in read_manifest(mdir):
        alias = call.model.repo.split("/")[-1]
        # Initializing a writer reads its existing manifest. Do that once per model, even on the full dataset.
        if alias not in writers:
            writers[alias] = ManifestWriter(base / f"manifest_{alias}")
        writers[alias].add(call, {h: (mdir / "blobs" / h).read_bytes() for h in call.inputs}, meta)


def _write_outputs(args: argparse.Namespace, mode: str, name: str) -> tuple[Path, int]:
    base = run_dir(name)
    base.mkdir(parents=True, exist_ok=True)
    rows = _selection(args)
    outputs: dict[str, Any] = {}
    failed: list[str] = []
    peak = 0.0
    for res in _run(_jobs(args, mode, rows), args.workers):
        peak = max(peak, res["rss_mb"])
        if "error" in res:
            failed.append(f"{res['id']}: {res['error']}")
        else:
            outputs[res["id"]] = res["outputs"]
    (base / "outputs.json").write_text(json.dumps(outputs, ensure_ascii=False), encoding="utf-8")
    (base / "ids.json").write_text(json.dumps([r["page_id"] for r in rows]), encoding="utf-8")
    print(f"written {len(outputs)}, failed {len(failed)}; peak worker RSS {peak:.0f} MB -> {base / 'outputs.json'}")
    for line in failed[:20]:
        print(f"  failed {line}")
    return base, len(failed)


def cmd_write(args: argparse.Namespace) -> int:
    _, failed = _write_outputs(args, "write", args.name)
    return 1 if failed else 0


def cmd_smoke(args: argparse.Namespace) -> int:
    """The whole pipeline on real OPB pages with stub answers (no cache, no model), then OPB's format check and
    `opb grade --partial`: proves the pages parse end to end and every output is one OPB reads. Not a score."""
    base, failed = _write_outputs(args, "smoke", f"smoke-{args.name}")
    args.name, args.partial = f"smoke-{args.name}", True
    rc = cmd_grade(args, smoke=True)
    return 1 if failed or rc else 0


def cmd_grade(args: argparse.Namespace, smoke: bool = False) -> int:
    base = run_dir(args.name)
    ids = json.loads((base / "ids.json").read_text(encoding="utf-8"))
    root = dataset_dir()
    version = args.scorer
    conv = json.loads(
        opb_side(["predictions", str(base / "outputs.json"), str(base)], version).strip().splitlines()[-1]
    )
    print(f"predictions: {conv['written']} pages, {conv['malformed_blocks']} with malformed blocks")
    graded = base / f"graded-{version}"
    if graded.exists():
        shutil.rmtree(graded)
    graded.mkdir()
    (graded / "predictions").symlink_to(base / "predictions")
    cmd = [str(ensure_scorer(version).parent / "opb"), "grade", str(graded), "--dataset", str(root)]
    if len(ids) != len(manifest()):
        name = f"sel-{len(ids)}-{hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:10]}"
        (base / "ids_path.json").write_text(json.dumps(ids))
        opb_side(["subset", str(root), name, str(base / "ids_path.json")], version)
        cmd += ["--manifest", f"manifests/{name}.parquet"]
    if args.partial:
        cmd.append("--partial")
    env = _single_thread_env()
    done = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if done.returncode:
        print(done.stdout[-2000:], done.stderr[-4000:], file=sys.stderr)
        return done.returncode
    (graded / "grade.json").write_text(done.stdout, encoding="utf-8")
    summary = json.loads(done.stdout)["scorers"]["unit_tests"]
    print(f"OPB {version}: rows {summary.get('rows')}, failed {summary.get('failed')}, "
          f"coverage {summary.get('coverage')}")  # fmt: skip
    if smoke:
        return 0
    seen = base / "seen.json"
    seen.write_text(json.dumps(list(SEEN_SUITES)))
    report = graded / "report.json"
    opb_side(["report", str(graded), str(root), str(base / "ids.json"), str(seen), str(report)], version)
    print_report(json.loads(report.read_text(encoding="utf-8")), version)
    return 0


# The six systems the plan compares against; README rows for systems results.parquet does not hold (OCRia-1).
BASELINES = ("chandra-ocr-2", "dots.mocr", "MinerU2.5-Pro", "LlamaParse", "Reducto")
README_ONLY = {"OCRia-1 (+ vendor grounding, Docling Heron)": {"headline": 87.1, "text": 82.7, "tables": 84.9,
                                                               "layout": 93.8}}  # fmt: skip
# Printed names for the report's groups of pages and its overall-score column; the report's keys stay as they are.
GROUP_NAMES = {"all": "all pages", "unseen_sources": "new sources", "seen_sources": "known sources",
               "input_pdf": "PDF pages", "input_png": "PNG pages"}  # fmt: skip
COLUMN_NAMES = {"headline": "overall"}


def print_report(rep: dict, version: str) -> None:
    fams = ("headline", "text", "tables", "layout", "format")
    note = "" if version == "1.8.0" else "  (published rows are 1.7.0/1.8.0 verdicts: not the same scorer)"
    print(f"\nsame pages, OPB {version} for ours{note}\n"
          "New sources: document sets never used while building the parser, the honest test. Known sources score "
          "high, like an exam you've already seen.")  # fmt: skip
    for sl in ("all", "unseen_sources", "seen_sources", "input_pdf", "input_png"):
        if sl not in rep["ours"]:
            continue
        print(f"\n[{GROUP_NAMES[sl]}]  {'system':34s}" + "".join(f"{COLUMN_NAMES.get(f, f):>9s}" for f in fams))
        rows = [("docparse (this run)", rep["ours"][sl])]
        rows += [(s, rep["published"][s][sl]) for s in BASELINES if sl in rep["published"].get(s, {})]
        for name, sc in rows:
            print(
                f"      {name:34s}" + "".join(f"{sc[f]:9.2f}" if sc.get(f) is not None else f"{'-':>9s}" for f in fams)
            )
    if "all" in rep["ours"] and rep["ours"]["all"]["tests"].get("text", 0) >= 16000:
        for name, sc in README_ONLY.items():
            print(f"      {name[:34]:34s}" + "".join(f"{sc[f]:9.2f}" if f in sc else f"{'-':>9s}" for f in fams))
    print("\nper suite, overall score (ours / chandra-ocr-2):")
    for sl in sorted(k for k in rep["ours"] if k.startswith("suite:")):
        ch = rep["published"].get("chandra-ocr-2", {}).get(sl, {}).get("headline")
        ours = rep["ours"][sl]["headline"]
        print(f"  {sl[6:]:24s} {ours if ours is not None else '-':>7}  {ch if ch is not None else '-':>7}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="evalkit.external.omni_parse_bench", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fetch", "plan", "write", "grade", "smoke"):
        p = sub.add_parser(name)
        if name != "grade":  # a run is graded on the pages it wrote
            g = p.add_mutually_exclusive_group()
            g.add_argument("--sample", type=int, default=10, help="OPB's evenly spaced sample (rows.sample)")
            g.add_argument("--all", action="store_true", help="all 2,937 pages")
            g.add_argument("--only", default="", help="comma-separated page ids")
        if name in ("plan", "write", "smoke"):
            p.add_argument("--config", type=Path, required=True)
            p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
            p.add_argument("--workers", type=int, default=1, help="page workers (1 on the Mac)")
            p.add_argument("--blocks-everywhere", action="store_true", help="layout on pages without layout tests too")
        if name in ("plan", "write", "grade", "smoke"):
            p.add_argument("--name", required=name != "smoke", default="opb")
        if name == "plan":
            p.add_argument("--blobs", action="store_true", help="write the GPU manifests (blobs included)")
            p.add_argument("--no-lookahead", action="store_true")
        if name in ("grade", "smoke"):
            p.add_argument("--scorer", choices=SCORERS, default=DEFAULT_SCORER)
            p.add_argument("--partial", action="store_true", help="pages without an output fail instead of stopping")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    commands = {"fetch": cmd_fetch, "plan": cmd_plan, "write": cmd_write, "grade": cmd_grade, "smoke": cmd_smoke}
    return commands[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
