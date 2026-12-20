"""The Omni Parse Bench side of `evalkit.external.omni_parse_bench`: run ONLY with an isolated OPB venv's Python.

    <venv>/bin/python -I opb_side.py manifest-json DATASET OUT.json
    <venv>/bin/python -I opb_side.py subset DATASET NAME IDS.json            # -> DATASET/manifests/NAME.parquet
    <venv>/bin/python -I opb_side.py predictions OUTPUTS.json RUN_DIR        # -> RUN_DIR/predictions/<page_id>.json
    <venv>/bin/python -I opb_side.py report RUN_DIR DATASET IDS.json SEEN.json OUT.json

It imports nothing from this repository, so the OPB scorer and its pinned dependencies never mix with the project's
lock file. Every format step uses OPB's own code, the way its adapters do for every vendor (docs/providers.md, "The
two outputs"): a page's markdown goes through `markdown.to_html`, a block is `{label, bbox, text}` and is checked
with `views.blocks`. Grading itself is the `opb grade` command of the same venv (called by the parent module).
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path


def _markdown():
    try:
        from omni_parse_bench.reading import markdown  # 1.10
    except ImportError:  # pragma: no cover - older layout
        from omni_parse_bench import markdown
    return markdown


def _views():
    try:
        from omni_parse_bench.reading import views
    except ImportError:  # pragma: no cover
        from omni_parse_bench import views
    return views


def manifest_json(dataset: Path, out: Path) -> None:
    import pyarrow.parquet as pq

    rows = pq.read_table(dataset / "manifest.parquet").to_pylist()
    out.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(f"{len(rows)} rows -> {out}")


def subset(dataset: Path, name: str, ids_path: Path) -> None:
    """A manifest of the chosen rows, in the full manifest's order, for `opb grade --manifest`."""
    import pyarrow.parquet as pq

    ids = set(json.loads(ids_path.read_text(encoding="utf-8")))
    table = pq.read_table(dataset / "manifest.parquet")
    keep = [i for i, pid in enumerate(table.column("page_id").to_pylist()) if pid in ids]
    if len(keep) != len(ids):
        raise SystemExit(f"{len(ids) - len(keep)} ids are not in the manifest")
    target = dataset / "manifests" / f"{name}.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table.take(keep), target)
    print(f"{len(keep)} rows -> {target}")


def to_block(block: dict) -> dict:
    """One of our blocks (`label`, `bbox` as fractions, `md`) as OPB's `{label, bbox, text}`; the text is the block's
    markdown as a reader sees it, as OPB's OCRia-1 adapter writes it (`views.text(markdown.to_html(md))`)."""
    md, views = _markdown(), _views()
    text = " ".join(views.text(md.to_html(block.get("md") or "")).split())
    return {"label": block["label"], "bbox": [float(v) for v in block["bbox"]], "text": text}


def page_prediction(page: dict) -> dict:
    """`{"pages": [{"html": ..., "blocks": [...]}]}` for one page of `outputs.json`; an output we did not produce is
    left out (OPB then fails that output's tests, as for any system)."""
    md = _markdown()
    out: dict = {}
    if page.get("markdown") is not None:
        out["html"] = md.to_html(page["markdown"])
    if page.get("blocks") is not None:
        out["blocks"] = [to_block(b) for b in page["blocks"]]
        _views().blocks(out["blocks"])  # raises MalformedOutput on a block OPB cannot read
    return {"pages": [out]}


def predictions(outputs_path: Path, run_dir: Path) -> None:
    outputs = json.loads(outputs_path.read_text(encoding="utf-8"))
    pred = run_dir / "predictions"
    pred.mkdir(parents=True, exist_ok=True)
    for stale in pred.glob("*.json"):
        stale.unlink()
    malformed = 0
    for page_id, page in outputs.items():
        try:
            body = page_prediction(page)
        except ValueError as exc:  # MalformedOutput is a ValueError: the page keeps its html, its blocks fail
            malformed += 1
            print(f"MALFORMED {page_id}: {exc}", file=sys.stderr)
            body = page_prediction({**page, "blocks": None})
        (pred / f"{page_id}.json").write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"written": len(outputs), "malformed_blocks": malformed}))


def _family_of() -> dict[str, str]:
    from omni_parse_bench import vocab

    return dict(vocab.FAMILIES)


HEADLINE = ("text", "tables", "layout")


def _scores(counts: dict[str, list[int]]) -> dict:
    """Pass rates (percent) per category from `{category: [passed, tests]}`, and the overall score (key "headline"):
    the mean of the text, tables and layout categories present, OPB's rule."""
    fam = {f: p / n for f, (p, n) in counts.items() if n}
    head = [fam[f] for f in HEADLINE if f in fam]
    return {
        "headline": round(sum(head) / len(head) * 100, 2) if head else None,
        **{f: round(rate * 100, 2) for f, rate in fam.items()},
        "tests": {f: n for f, (_, n) in counts.items()},
    }


def report(run_dir: Path, dataset: Path, ids_path: Path, seen_path: Path, out: Path) -> None:
    """Our graded verdicts and OPB's published verdicts (`results.parquet`) on the same pages, grouped the same way:
    all pages, known sources (document sets this pipeline was built or checked on, listed in SEEN.json) and new
    sources (the rest), PDF and image inputs, each suite, and a few tags. The format category is reported beside
    the overall score, as OPB does."""
    import pyarrow.parquet as pq

    family = _family_of()
    ids = set(json.loads(ids_path.read_text(encoding="utf-8")))
    seen = json.loads(seen_path.read_text(encoding="utf-8"))
    rows = pq.read_table(dataset / "manifest.parquet").to_pylist()
    kind = {r["page_id"]: r["doc_path"].rsplit(".", 1)[-1].lower() for r in rows}
    suite_of = {r["page_id"]: r["suite"] for r in rows}

    def is_seen(suite: str) -> bool:
        return any(suite == s or (s.endswith("*") and suite.startswith(s[:-1])) for s in seen)

    tags_of_interest = ("handwriting", "math", "rotated", "degraded", "table", "eng")

    def slices(page_id: str, tags: list[str]) -> list[str]:
        s = suite_of[page_id]
        out = ["all", "seen_sources" if is_seen(s) else "unseen_sources", f"input_{kind[page_id]}", f"suite:{s}"]
        out += [f"tag:{t}" for t in tags if t in tags_of_interest]
        scripts = [t for t in tags if len(t) == 4 and t[0].isupper() and t[1:].islower()]  # ISO 15924: Latn, Hebr
        out += ["tag:non_latin"] if scripts and "Latn" not in scripts else []
        return out

    ours: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    n_lines = 0
    for path in sorted((run_dir / "unit_tests" / "details").glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            t = json.loads(line)
            if t["page_id"] not in ids:
                continue
            n_lines += 1
            f = family.get(t["test_type"], "format")
            for sl in slices(t["page_id"], t.get("tags") or []):
                c = ours[sl][f]
                c[0] += t["result"] == "pass"
                c[1] += 1
    base: dict[str, dict[str, dict[str, list[int]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(lambda: [0, 0]))
    )
    res = pq.read_table(dataset / "results.parquet", columns=["system", "page_id", "test_type", "tags", "result"])
    for t in res.to_pylist():
        if t["page_id"] not in ids:
            continue
        f = family.get(t["test_type"], "format")
        for sl in slices(t["page_id"], t.get("tags") or []):
            c = base[t["system"]][sl][f]
            c[0] += t["result"] == "pass"
            c[1] += 1
    result = {
        "tests_graded": n_lines,
        "ours": {sl: _scores(c) for sl, c in ours.items()},
        "published": {sys_: {sl: _scores(c) for sl, c in d.items()} for sys_, d in base.items()},
    }
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{n_lines} verdicts -> {out}")


def main(argv: list[str]) -> int:
    cmd, *rest = argv
    if cmd == "manifest-json":
        manifest_json(Path(rest[0]), Path(rest[1]))
    elif cmd == "subset":
        subset(Path(rest[0]), rest[1], Path(rest[2]))
    elif cmd == "predictions":
        predictions(Path(rest[0]), Path(rest[1]))
    elif cmd == "report":
        report(Path(rest[0]), Path(rest[1]), Path(rest[2]), Path(rest[3]), Path(rest[4]))
    else:
        raise SystemExit(f"unknown command {cmd!r}")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.cpu_count = lambda: 1  # Keep pool sizing single-threaded in the isolated scorer process.
    raise SystemExit(main(sys.argv[1:]))
