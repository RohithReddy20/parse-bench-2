"""Replay the saved Gate 3 answers on the Mac, with no GPU: why answers were refused, and what looser rules give.

    uv run python scripts/gates/gate3_replay.py --breakdown             # counts only, no scoring
    uv run python scripts/gates/gate3_replay.py --variant loose_words   # slice B
    uv run python scripts/gates/gate3_replay.py --variant unlocated_ok  # slice B
    uv run python scripts/gates/gate3_replay.py --variant relaxed       # slice B: both of the above
    uv run python scripts/gates/gate3_replay.py --variant any_vote      # slice A
    uv run python scripts/gates/gate3_replay.py --report

It reads `rank.jsonl` and `header.jsonl` of the GPU run and asks the model nothing.

Slice B. Every saved header answer goes through `check_header_tree` again with a looser rule set:

    loose_words   words are compared after Unicode compatibility folding, with every punctuation mark a break,
                  and a word cut at another place counts as the same word
    unlocated_ok  a header none of whose labels can be located in the text layer is not refused for that
    relaxed       both

A rewrite that the looser check lets through was never shown to the ranker, so these variants have no veto:
they are compared with `header_no_rollback` of `gate3_score_local.py` (every checked rewrite is used). With
no rule relaxed the replay must give the statuses of the run; `--breakdown` says whether it does.

Slice A. `any_vote` takes the other reading when at least one of the two orders gave an answer and every
answer given names it (the run needs both orders to answer and to agree).

The crop words the check needs are read again from the PDFs, one document at a time, and kept in
`runs/gates/gate3/replay/words.json`. Scoring is `gate3_score_local.py`'s: one variant per invocation, one
worker, the same lock file and memory watchdog. Dev fold only.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import gc
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gate3_score_local as sc  # noqa: E402
from common import assert_dev, pdf_path, rss_mb  # noqa: E402

REPLAY = sc.GATE3 / "replay"
RELAX = {
    "loose_words": frozenset({"loose_words"}),
    "unlocated_ok": frozenset({"unlocated_ok"}),
    "relaxed": frozenset({"loose_words", "unlocated_ok"}),
}
VARIANTS = (*RELAX, "any_vote")
USED = ("accepted", "rolled_back", "unlocked")  # no veto: every rewrite that passes the check


def clause(reason: str) -> str:
    """A refusal with its numbers and word lists removed, so that equal clauses count together."""
    return re.sub(r"\d+", "N", re.sub(r":\s*\[.*", "", reason))


# --------------------------------------------------------------------------- slice B


def crop_words(jobs: list[dict], cap_mb: float) -> dict[str, dict]:
    """{key: {"size", "words"}} as the VM made them. Cached; one PDF open at a time."""
    path = REPLAY / "words.json"
    have = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    todo = [j for j in jobs if j["key"] not in have]
    if not todo:
        return have
    import gate2_chart_tools as tools

    for n, j in enumerate(todo, 1):
        chart = tools.load_chart(pdf_path(assert_dev(j["id"])), int(j.get("page", 0)), j["box"])
        have[j["key"]] = {
            "size": list(chart.size),
            "words": [{"text": w["text"], "bbox": w["bbox"]} for w in chart.words],
        }
        chart.image.close()
        del chart
        if n % 10 == 0:
            gc.collect()
            if rss_mb() > cap_mb:
                raise SystemExit(f"memory {rss_mb():.0f} MB is over the {cap_mb:.0f} MB limit; stopped")
    REPLAY.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(have), encoding="utf-8")
    return have


def replay_header(
    header: dict[str, dict], jobs: dict[str, dict], words: dict[str, dict], relax: frozenset[str]
) -> dict:
    """The saved rows with the check run again. A rewrite the run never produced gets the status "unlocked"."""
    import gate3_colab_a100 as g3

    out: dict[str, dict] = {}
    for key, row in header.items():
        if "answer" not in row:
            out[key] = row
            continue
        meta = words[key]
        check = g3.check_header_tree(jobs[key]["html"], copy.deepcopy(row["answer"]), meta["words"],
                                     float(meta["size"][0]), relax=relax)  # fmt: skip
        new = {k: v for k, v in row.items() if k not in ("new_tables", "status")}
        new["check"] = {k: check[k] for k in ("ok", "reasons", "changed", "x_checked", "x_violations")}
        if not check["ok"]:
            new["status"] = "rejected_check"
        elif not check["changed"]:
            new["status"] = "unchanged"
        else:
            same = row.get("new_tables") == check["tables"]
            new["status"] = row["status"] if same and row["status"] in ("accepted", "rolled_back") else "unlocked"
            new["new_tables"] = check["tables"]
        out[key] = new
    return out


def for_scoring(rows: dict[str, dict]) -> dict[str, dict]:
    return {k: ({**r, "status": "accepted"} if r.get("status") in USED else r) for k, r in rows.items()}


# --------------------------------------------------------------------------- slice A


def vote_kind(row: dict) -> str:
    """both_agree, order_flip, one_vote (the other order gave no answer) or no_vote."""
    given = [v for v in (row.get("ab"), row.get("ba")) if v in ("a", "b")]
    if len(given) == 2:
        return "both_agree" if given[0] == given[1] else "order_flip"
    return "one_vote" if given else "no_vote"


def any_vote(rank: dict[str, dict]) -> dict[str, dict]:
    out = {}
    for key, row in rank.items():
        given = {v for v in (row.get("ab"), row.get("ba")) if v in ("a", "b")}
        out[key] = {**row, "choice": "b" if given == {"b"} else "a" if given == {"a"} else "none"}
    return out


# --------------------------------------------------------------------------- output


def load(manifest: dict, results: Path, cap_mb: float) -> tuple[dict, dict, dict, dict, dict]:
    from gate3_build_manifest import vm_payload  # our own tables, checked against the manifest's hashes

    payload = vm_payload(manifest)
    jobs = {j["key"]: j for j in payload["header_tables"]}
    units = {u["key"]: u for u in payload["rank_units"]}
    rank, header = sc.load_rows(results / "rank.jsonl"), sc.load_rows(results / "header.jsonl")
    words = crop_words([jobs[k] for k in header if k in jobs], cap_mb)
    return jobs, units, rank, header, words


def breakdown(manifest: dict, results: Path, cap_mb: float) -> int:
    jobs, _units, rank, header, words = load(manifest, results, cap_mb)
    role = {p["id"]: p.get("role", "") for p in manifest["pages"]}
    answered = [r for r in header.values() if "answer" in r]
    strict = replay_header(header, jobs, words, frozenset())
    same = sum(1 for k, r in header.items() if strict[k]["status"] == r["status"])
    print(f"slice B: {len(header)} tables, {len(answered)} with an answer; the unchanged check gives the run's "
          f"status on {same} of {len(header)}")  # fmt: skip
    refused = [r for r in header.values() if r["status"] == "rejected_check"]
    by_clause: Counter = Counter()
    for r in refused:
        for c in {clause(x) for x in r["check"]["reasons"]}:
            by_clause[(c, role[r["id"]])] += 1
    roles = Counter(role[r["id"]] for r in refused)
    print(f"refused by the check: {len(refused)} (" + ", ".join(f"{n} {k}" for k, n in sorted(roles.items())) + ")")
    total = Counter()
    for (c, _role), n in by_clause.items():
        total[c] += n
    for c, n in total.most_common():
        print(f"  {n:3d}  (target {by_clause[(c, 'target')]:2d}, control {by_clause[(c, 'control')]:2d})  {c}")
    for name, relax in RELAX.items():
        rows = replay_header(header, jobs, words, relax)
        moved = Counter(
            (header[k]["status"], r["status"]) for k, r in rows.items() if r["status"] != header[k]["status"]
        )
        unlocked = [r for r in rows.values() if r["status"] == "unlocked"]
        print(f"{name}: " + (", ".join(f"{n} {a} -> {b}" for (a, b), n in sorted(moved.items())) or "no status moves")
              + f"; unlocked rewrites on targets {sum(role[r['id']] == 'target' for r in unlocked)}, on controls "
              f"{sum(role[r['id']] == 'control' for r in unlocked)}")  # fmt: skip
    secs, toks = sum(r.get("seconds", 0) for r in header.values()), sum(r.get("tokens_out", 0) for r in header.values())
    print(f"slice B cost basis: {len(header)} tables, {secs:.0f} request-seconds, {toks} output tokens of the "
          f"header answers")  # fmt: skip

    kinds = Counter(vote_kind(r) for r in rank.values())
    print(f"slice A: {len(rank)} units: " + ", ".join(f"{n} {k}" for k, n in sorted(kinds.items())))
    cut = sum(1 for r in rank.values() for v in r["votes"].values() if v.get("better") is None)
    full = sum(1 for r in rank.values() for v in r["votes"].values()
               if v.get("better") is None and v.get("tokens_out", 0) >= 1500)  # fmt: skip
    print(f"  votes with no answer: {cut} of {2 * len(rank)}; {full} of them used the whole 1,500-token limit")
    ours, other = (sc.GATE3 / "score" / v / "summary.json" for v in ("baseline", "always_b"))
    if ours.exists() and other.exists():
        a, b = (json.loads(p.read_text(encoding="utf-8"))["per_page"] for p in (ours, other))
        right: Counter = Counter()
        for r in rank.values():
            e = r["id"]
            if e not in a or e not in b or abs(a[e] - b[e]) <= sc.REGRESSION:
                continue
            better = "a" if a[e] > b[e] else "b"
            for v in (r.get("ab"), r.get("ba")):
                if v in ("a", "b"):
                    right[(vote_kind(r), v == better)] += 1
        for kind in ("both_agree", "order_flip", "one_vote"):
            ok, bad = right[(kind, True)], right[(kind, False)]
            if ok + bad:
                print(f"  {kind}: {ok} of {ok + bad} answers name the reading that scores higher on its page")
    return 0


def score(variant: str, manifest: dict, results: Path, cap_mb: float, dry_run: bool) -> int:
    jobs, units, rank, header, words = load(manifest, results, cap_mb)
    if variant == "any_vote":
        base_variant, slice_ = "ranker", "A"
        rank, header = any_vote(rank), {}
    else:
        base_variant, slice_ = "header_no_rollback", "B"
        header = for_scoring(replay_header(header, jobs, words, RELAX[variant]))
    pages = [p for p in manifest["pages"] if p["slice"] == slice_]
    base = sc.GATE3 / "score" / f"replay_{variant}"
    base.mkdir(parents=True, exist_ok=True)
    lock = (sc.GATE3 / "score" / ".lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another Gate 3 scorer is running; one scorer at a time on this Mac")
        return 2
    tree = sc.build_tree(base_variant, pages, units, rank, header, base)
    infos = tree["pages"]
    print(f"{variant}: {len(infos)} pages written; {sum(i['changed'] for i in infos.values())} of "
          f"{sum(i['jobs'] for i in infos.values())} units or tables replaced on "
          f"{sum(1 for i in infos.values() if i['changed'])} pages")  # fmt: skip
    cmd = sc.harness_command(base, tree["sources"])
    if dry_run:
        print("dry run; nothing scored")
        return 0
    t0 = time.monotonic()
    rc, peak_one, peak_total = sc.run_harness(cmd, base, cap_mb)
    print(f"scorer exit {rc} in {time.monotonic() - t0:.0f}s; peak memory {peak_one:.0f} MB in one process, "
          f"{peak_total:.0f} MB over the scorer and its worker")  # fmt: skip
    if rc != 0:
        print((base / "rep" / "_stdout.log").read_text(encoding="utf-8")[-2000:])
        return 1
    scores = sc.page_scores(tree)
    summary = {"variant": variant, "groups": sc.group_rows(pages, scores), "pages": infos, "per_page": scores,
               "peak_rss_mb": round(peak_one)}  # fmt: skip
    (base / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return report_rows({variant: summary})


def report_rows(found: dict[str, dict]) -> int:
    cols = ("pages", "score", "baseline", "delta", "up", "down")
    print(f"{'variant':20s} {'group':11s} " + " ".join(f"{c:>8s}" for c in cols))
    for name, s in found.items():
        for group, r in s["groups"].items():
            if r["scored"]:
                print(f"{name:20s} {group:11s} {r['scored']:8d} {r['mean']:8.2f} {r['baseline_mean']:8.2f} "
                      f"{r['delta']:+8.2f} {r['pages_up']:8d} {r['pages_down']:8d}")  # fmt: skip
    return 0


def report() -> int:
    found = {}
    for name in ("ranker", "header", "header_no_rollback", *(f"replay_{v}" for v in VARIANTS)):
        path = sc.GATE3 / "score" / name / "summary.json"
        if path.exists():
            s = json.loads(path.read_text(encoding="utf-8"))
            slice_a = name in ("ranker", "replay_any_vote")
            s["groups"] = {g: r for g, r in s["groups"].items() if (g == "slice_a") == slice_a}
            found[name] = s
    if not found:
        print("nothing has been scored yet")
        return 1
    return report_rows(found)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=VARIANTS, help="the one variant to score in this invocation")
    ap.add_argument("--breakdown", action="store_true", help="count the refusals and the votes; no scoring")
    ap.add_argument("--report", action="store_true", help="print the scored variants")
    ap.add_argument("--results", type=Path, default=sc.GATE3 / "gate3", help="folder with rank.jsonl and header.jsonl")
    ap.add_argument("--rss-cap-mb", type=float, default=400.0)
    ap.add_argument("--dry-run", action="store_true", help="build the result tree; no scoring")
    args = ap.parse_args(argv)
    if args.report:
        return report()
    manifest = json.loads(sc.MANIFEST.read_text(encoding="utf-8"))
    if args.breakdown:
        return breakdown(manifest, args.results, args.rss_cap_mb)
    if not args.variant:
        ap.error("--variant, --breakdown or --report")
    return score(args.variant, manifest, args.results, args.rss_cap_mb, args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
