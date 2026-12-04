"""Scan jury, formatting carry-over: keep the words of the reading the jury chose, with the other reading's marks.

    uv run python scripts/gates/gate_jury_fmt.py --variant base     # open90_v6 on the jury-scoped dev cases
    uv run python scripts/gates/gate_jury_fmt.py --variant jury     # open90_v6_jury as it was run
    uv run python scripts/gates/gate_jury_fmt.py --variant carry    # the jury's words with the base's marks
    uv run python scripts/gates/gate_jury_fmt.py --report

On a page where the jury takes OCRia-1's reading, Chandra-2's bold, italic, underline, strikethrough and heading
marks go with Chandra's reading. `carry(base_md, jury_md)` puts them back on the chosen words:

1. Both pages are read into words. Each word has its style (bold, italic, underline, strikethrough) and its
   line's heading level. Tables, code blocks, display formulas and lines with a link are left as they are.
2. The two word lists are aligned in reading order (`difflib`, on the letters and digits of each word). Inside a
   stretch that differs, words are paired one to one when both sides have as many words and each pair is alike.
3. A chosen word that has a partner takes the partner's style. A word without a partner keeps its own.
4. A chosen line becomes a heading of the partner's level when more than half of its words have partners in
   one heading; a chosen heading becomes body text when more than half of its words have partners in body
   text. Any other line keeps its own level.

The words, their order, the line breaks and the list markers of the chosen reading are not changed. Nothing in
it looks at a file name, a document type or the reference.

Scoring. The 121 dev cases the jury asks about (106 scored as Markdown, 15 as layout) are taken from the runs
`v6a-base-md`, `v6a-jury-md`, `v6a-base-lay` and `v6a-jury-lay` (the model-call cache replays of 2 December,
jurors' own answers). `carry` rewrites the Markdown of the cases where the two runs differ and scores the same
121 cases. One variant per invocation, one scorer worker, the memory watchdog and lock of the other gate
scorers. Dev fold only: every id is checked against the split file.
"""

from __future__ import annotations

import argparse
import difflib
import fcntl
import json
import random
import re
import shutil
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import DATA, GT_DIR, assert_dev  # noqa: E402
from gate1_score_local import harness_command, run_harness  # noqa: E402

RUNS = DATA / "runs" / "fable90"
OUT = DATA / "runs" / "gates" / "jury_fmt"
SOURCE = {"base": ("v6a-base-md", "v6a-base-lay"), "jury": ("v6a-jury-md", "v6a-jury-lay")}
SCOPE_RUNS = ("v6w-jury", "v6d-lay-jury")  # the runs over exactly the cases the jury asks about
FINAL_DEV = RUNS / "v6-final-dev" / "scores.json"
VARIANTS = ("base", "jury", "carry")
GT_SUFFIXES = (".pdf", ".test.json", ".md")
MOVED = 1e-9

B, I, U, S = 1, 2, 4, 8  # noqa: E741
OPEN = {B: "**", I: "*", U: "<u>", S: "~~"}
CLOSE = {B: "**", I: "*", U: "</u>", S: "~~"}
TAG_BIT = {"b": B, "strong": B, "i": I, "em": I, "u": U, "ins": U, "s": S, "del": S, "strike": S}
ALIKE = 0.5  # two words of a differing stretch are the same word read twice when their letters are this alike

_PIECE = re.compile(
    r"(?P<esc>\\[*_~\\`])|(?P<code>`[^`]*`)|(?P<math>\$[^$]+\$)"
    r"|(?P<tag></?(?:b|strong|i|em|u|ins|s|del|strike)\s*>)|(?P<star>\*{1,3})|(?P<under>_{1,3})|(?P<tilde>~~)",
    re.I,
)
_PREFIX = re.compile(r"^(?:\s*(?:>|[-+*•]|\d{1,3}[.)])(?=\s))*\s*")
_HEADING = re.compile(r"^(\s*)(#{1,6})\s+(?=\S)")
_OPAQUE = re.compile(r"^\s*(\||<(?!/?(?:b|strong|i|em|u|ins|s|del|strike)\b)|!\[|\$\$|(?:[-*_]\s*){3,}$)", re.I)
_KEY = re.compile(r"[\W_]+", re.UNICODE)


@dataclass
class Word:
    text: str  # as written, without the style marks
    space: str  # the white space before it
    bits: int = 0
    key: str = ""
    partner: Word | None = None
    line: Line | None = None


@dataclass
class Line:
    raw: str
    opaque: bool = True
    prefix: str = ""
    level: int = 0
    words: list[Word] = field(default_factory=list)
    tail: str = ""  # white space after the last word


def _key(text: str) -> str:
    return _KEY.sub("", unicodedata.normalize("NFKC", text).casefold())


def _pieces(text: str) -> list[tuple[str, str]]:
    """(kind, text) pieces of a line's content: literal text and candidate style marks."""
    out, at = [], 0
    for m in _PIECE.finditer(text):
        if m.start() > at:
            out.append(("text", text[at : m.start()]))
        kind = m.lastgroup or "text"
        out.append(("text" if kind in ("esc", "code", "math") else kind, m.group(0)))
        at = m.end()
    if at < len(text):
        out.append(("text", text[at:]))
    return out


def _marks(pieces: list[tuple[str, str]]) -> list[int]:
    """For every piece of a paragraph: +bits when it opens a style, -bits when it closes one, 0 when it is text.
    A mark counts only when it has a partner in the same paragraph."""
    role = [0] * len(pieces)
    open_at: dict[int, int] = {}

    def neighbour(n: int, last: bool) -> str:
        if not 0 <= n < len(pieces):
            return " "
        kind, text = pieces[n]
        return (text[-1:] if last else text[:1]) if kind == "text" else "x"

    for n, (kind, text) in enumerate(pieces):
        if kind == "text":
            continue
        before, after = neighbour(n - 1, True), neighbour(n + 1, False)
        if kind == "tag":
            bit = TAG_BIT[re.sub(r"[^a-z]", "", text.lower())]
            can_open, can_close = not text.startswith("</"), text.startswith("</")
        else:
            bit = S if kind == "tilde" else {1: I, 2: B, 3: B | I}[len(text)]
            can_open, can_close = not after.isspace(), not before.isspace()
            if kind == "under" and before.isalnum() and after.isalnum():
                continue  # snake_case
        if can_close and bit in open_at:
            role[open_at.pop(bit)], role[n] = bit, -bit
        elif can_open and bit not in open_at:
            open_at[bit] = n
    return role


def _words(line: Line, segments: list[tuple[str, int]]) -> None:
    """Cut a line's (text, style) segments into words. A word has the style of its first character."""
    text, bits, space = "", 0, ""
    for seg, seg_bits in segments:
        for m in re.finditer(r"\s+|\S+", seg):
            if m.group(0).isspace():
                if text:
                    line.words.append(Word(text, space, bits, _key(text), line=line))
                    text, space = "", ""
                space += m.group(0)
            else:
                if not text:
                    bits = seg_bits
                text += m.group(0)
    if text:
        line.words.append(Word(text, space, bits, _key(text), line=line))
        space = ""
    line.tail = space


def _close(paragraph: list[Line]) -> None:
    pieces: list[tuple[str, str]] = []
    owner: list[int] = []
    for n, line in enumerate(paragraph):
        content = _HEADING.sub("", line.raw) if line.level else line.raw[len(line.prefix) :]
        for piece in _pieces(content):
            pieces.append(piece)
            owner.append(n)
        pieces.append(("text", "\n"))  # a line break is white space for the marks on either side
        owner.append(-1)
    segments: list[list[tuple[str, int]]] = [[] for _ in paragraph]
    bits = 0
    for (_kind, text), role, n in zip(pieces, _marks(pieces), owner, strict=True):
        if role:
            bits = bits | role if role > 0 else bits & ~-role
        elif n >= 0:
            segments[n].append((text, bits))
    for line, segs in zip(paragraph, segments, strict=True):
        _words(line, segs)
    paragraph.clear()


def parse(markdown: str) -> list[Line]:
    lines = [Line(raw) for raw in markdown.split("\n")]
    fenced = table = False
    paragraph: list[Line] = []
    for line in lines:
        raw = line.raw
        if re.match(r"^\s*(```|~~~)", raw):
            _close(paragraph)
            fenced = not fenced
            continue
        if fenced:
            continue
        table = table or bool(re.search(r"<table\b", raw, re.I))
        if table:
            _close(paragraph)
            table = not re.search(r"</table\s*>", raw, re.I)
            continue
        if not raw.strip() or _OPAQUE.match(raw) or "](" in raw:
            _close(paragraph)
            continue
        line.opaque = False
        head = _HEADING.match(raw)
        if head:
            _close(paragraph)
            line.level, line.prefix = len(head.group(2)), head.group(1)
            paragraph.append(line)
            _close(paragraph)
            continue
        line.prefix = _PREFIX.match(raw).group(0)  # type: ignore[union-attr]
        paragraph.append(line)
    _close(paragraph)
    return lines


def align(base: list[Word], chosen: list[Word]) -> int:
    """Give chosen words their partner in `base`. Returns how many got one."""
    a = [w for w in base if w.key]
    b = [w for w in chosen if w.key]
    sm = difflib.SequenceMatcher(None, [w.key for w in a], [w.key for w in b], autojunk=False)
    n = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            pairs = zip(a[i1:i2], b[j1:j2], strict=True)
        elif tag == "replace" and i2 - i1 == j2 - j1:
            pairs = (
                (x, y) for x, y in zip(a[i1:i2], b[j1:j2], strict=True)
                if difflib.SequenceMatcher(None, x.key, y.key, autojunk=False).ratio() >= ALIKE
            )  # fmt: skip
        else:
            continue
        for x, y in pairs:
            y.partner = x
            n += 1
    return n


def emit(line: Line) -> str:
    if line.opaque:
        return line.raw
    out, n = [], 0
    while n < len(line.words):
        m = n
        while m + 1 < len(line.words) and line.words[m + 1].bits == line.words[n].bits:
            m += 1
        run = line.words[n : m + 1]
        opening = "".join(OPEN[b] for b in (U, S, B, I) if run[0].bits & b)
        closing = "".join(CLOSE[b] for b in (I, B, S, U) if run[0].bits & b)
        body = run[0].text + "".join(w.space + w.text for w in run[1:])
        out.append((run[0].space if n else "") + opening + body + closing)
        n = m + 1
    return line.prefix + ("#" * line.level + " " if line.level else "") + "".join(out) + line.tail


def carry(base_md: str, chosen_md: str) -> tuple[str, dict]:
    """`chosen_md` with the style and heading marks of `base_md` on the words the two share."""
    base, chosen = parse(base_md), parse(chosen_md)
    base_words = [w for line in base for w in line.words]
    chosen_words = [w for line in chosen for w in line.words]
    paired = align(base_words, chosen_words)
    info = {"words": sum(1 for w in chosen_words if w.key), "paired": paired, "style_changed": 0, "level_changed": 0}
    for line in chosen:
        if line.opaque:
            continue
        keyed = [w for w in line.words if w.key]
        for w in keyed:
            if w.partner is not None and w.partner.bits != w.bits:
                w.bits = w.partner.bits
                info["style_changed"] += 1
        for n, w in enumerate(line.words):  # a mark between two styled words belongs to their run
            if not w.key and 0 < n < len(line.words) - 1:
                w.bits = line.words[n - 1].bits & line.words[n + 1].bits
        levels: dict[int, int] = {}
        for w in keyed:
            if w.partner is not None and w.partner.line is not None:
                levels[w.partner.line.level] = levels.get(w.partner.line.level, 0) + 1
        if keyed:
            level, votes = max(levels.items(), key=lambda kv: kv[1], default=(line.level, 0))
            if 2 * votes > len(keyed) and level != line.level:
                if not line.level:  # a list marker does not stay in front of a heading
                    line.prefix = re.match(r"^\s*", line.raw).group(0)  # type: ignore[union-attr]
                line.level = level
                info["level_changed"] += 1
    return "\n".join(emit(line) for line in chosen), info


# --------------------------------------------------------------------------- scoring


def scope() -> list[str]:
    ids: list[str] = []
    for run in SCOPE_RUNS:
        ids += json.loads((RUNS / run / "scores.json").read_text(encoding="utf-8"))["per_example"]
    return sorted(assert_dev(e) for e in ids)


def result_path(variant: str, example_id: str) -> Path:
    subset, stem = example_id.split("/", 1)
    run = SOURCE[variant][1 if subset == "layout" else 0]
    return RUNS / run / "out" / subset / run / f"{stem}.result.json"


def build_tree(variant: str, ids: list[str], base: Path) -> dict:
    pipeline = f"jury-fmt-{variant}"
    out, gt = base / "out", base / "gt"
    for d in (out, gt, base / "rep"):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    infos: dict[str, dict] = {}
    subsets: set[str] = set()
    for eid in ids:
        subset, stem = eid.split("/", 1)
        subsets.add(subset)
        result = json.loads(result_path("base" if variant == "base" else "jury", eid).read_text(encoding="utf-8"))
        md = result["output"]["markdown"]
        if variant == "carry":
            base_md = json.loads(result_path("base", eid).read_text(encoding="utf-8"))["output"]["markdown"]
            if base_md != md and len(result["output"]["pages"]) == 1:
                new, info = carry(base_md, md)
                infos[eid] = {**info, "rewritten": new != md}
                result["output"]["markdown"] = new
                result["output"]["pages"][0]["markdown"] = new
        result["pipeline_name"] = result["output"]["pipeline_name"] = pipeline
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
                "source": "gate_jury_fmt"}  # fmt: skip
        (out / subset / pipeline / "_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    sources = {
        s: {"output_dir": str((out / s / pipeline).resolve()), "test_cases_dir": str((gt / s).resolve())}
        for s in sorted(subsets)
    }
    return {"sources": sources, "pages": infos}


def case_scores(tree: dict) -> dict[str, dict[str, float]]:
    scores: dict[str, dict[str, float]] = {}
    for subset, src in tree["sources"].items():
        report = json.loads((Path(src["output_dir"]) / "_evaluation_report.json").read_text(encoding="utf-8"))
        for r in report["per_example_results"]:
            row = {m["metric_name"]: float(m["value"]) for m in r.get("metrics") or [] if m["value"] is not None}
            scores[f"{subset}/{r['example_id'].split('/')[-1]}"] = row
    return scores


def interval(diffs: list[float], draws: int = 5000) -> tuple[float, float]:
    rng = random.Random(42)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    return means[int(0.025 * draws)], means[int(0.975 * draws)]


def compare(a: dict, b: dict, subset: str, metric: str) -> dict | None:
    ids = sorted(e for e in a if e.startswith(subset + "/") and metric in a[e] and metric in b.get(e, {}))
    if not ids:
        return None
    diffs = [b[e][metric] - a[e][metric] for e in ids]
    lo, hi = interval(diffs)
    return {"cases": len(ids), "from": 100 * sum(a[e][metric] for e in ids) / len(ids),
            "to": 100 * sum(b[e][metric] for e in ids) / len(ids), "sum": sum(diffs),
            "up": sum(d > MOVED for d in diffs), "down": sum(d < -MOVED for d in diffs),
            "lo": 100 * lo, "hi": 100 * hi}  # fmt: skip


def report() -> int:
    found = {}
    for v in VARIANTS:
        path = OUT / v / "summary.json"
        if path.exists():
            found[v] = json.loads(path.read_text(encoding="utf-8"))
    if len(found) < len(VARIANTS):
        print(f"scored so far: {sorted(found)}; all of {VARIANTS} are needed for the report")
        return 1
    slots = json.loads(FINAL_DEV.read_text(encoding="utf-8"))["slots"]
    docs = {(s["subset"], s["metric"]): (s["documents"], s["weight"]) for d in slots.values() for s in d["slots"]}
    rows = (
        ("text", "text_next"),
        ("text", "formatting_v2"),
        ("headings", "formatting_v2"),
        ("strikeout", "formatting_v2"),
        ("underline", "formatting_v2"),
        ("layout", "layout_grounding_pass_rate"),
    )
    dims = {"text_next": "text", "formatting_v2": "formatting", "layout_grounding_pass_rate": "layout"}
    for a, b in (("base", "jury"), ("base", "carry"), ("jury", "carry")):
        print(f"\n{b} against {a}")
        head = ("cases", a, b, "delta", "up", "down")
        print(f"{'subset':10s} {'metric':27s} " + " ".join(f"{h:>7s}" for h in head) + "  95% interval")
        dev: dict[str, float] = {}
        for subset, metric in rows:
            c = compare(found[a]["scores"], found[b]["scores"], subset, metric)
            if c is None:
                continue
            delta = c["to"] - c["from"]
            print(f"{subset:10s} {metric:27s} {c['cases']:7d} {c['from']:7.2f} {c['to']:7.2f} {delta:+7.2f} "
                  f"{c['up']:7d} {c['down']:7d}  {c['lo']:+.2f} to {c['hi']:+.2f}")  # fmt: skip
            if (subset, metric) not in docs:
                continue
            n, weight = docs[(subset, metric)]
            dev[dims[metric]] = dev.get(dims[metric], 0.0) + 100 * weight * c["sum"] / n
        print("whole dev fold: " + ", ".join(f"{d} {v:+.2f}" for d, v in dev.items())
              + f"; overall (mean of six) {sum(dev.values()) / 6:+.3f}")  # fmt: skip
    info = found["carry"]["pages"]
    print(f"\ncarry: {len(info)} cases differ between the two runs; {sum(i['rewritten'] for i in info.values())} "
          f"rewritten; {sum(i['paired'] for i in info.values())} of {sum(i['words'] for i in info.values())} chosen "
          f"words have a partner; {sum(i['style_changed'] for i in info.values())} word styles and "
          f"{sum(i['level_changed'] for i in info.values())} heading levels changed")  # fmt: skip
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=VARIANTS, help="the one variant to score in this invocation")
    ap.add_argument("--report", action="store_true", help="compare the scored variants")
    ap.add_argument("--workers", type=int, default=1, choices=(1,), help="always 1 on this machine")
    ap.add_argument("--rss-cap-mb", type=float, default=400.0)
    ap.add_argument("--dry-run", action="store_true", help="build the result tree; no scoring")
    args = ap.parse_args(argv)
    if args.report:
        return report()
    if not args.variant:
        ap.error("--variant or --report")
    ids = scope()
    base = OUT / args.variant
    base.mkdir(parents=True, exist_ok=True)
    lock = (OUT / ".lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another gate_jury_fmt.py is running; one scorer at a time on this Mac")
        return 2
    tree = build_tree(args.variant, ids, base)
    print(f"{args.variant}: {len(ids)} cases written; {sum(i['rewritten'] for i in tree['pages'].values())} rewritten")
    if args.dry_run:
        print("dry run; nothing scored")
        return 0
    t0 = time.monotonic()
    rc, peak_one, peak_total = run_harness(harness_command(base, tree["sources"]), base, args.rss_cap_mb)
    print(f"scorer exit {rc} in {time.monotonic() - t0:.0f}s; peak memory {peak_one:.0f} MB in one process, "
          f"{peak_total:.0f} MB over the scorer and its worker")  # fmt: skip
    if rc != 0:
        print((base / "rep" / "_stdout.log").read_text(encoding="utf-8")[-2000:])
        return 1
    summary = {
        "variant": args.variant,
        "scores": case_scores(tree),
        "pages": tree["pages"],
        "peak_rss_mb": round(peak_one),
    }
    (base / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"summary: {base / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
