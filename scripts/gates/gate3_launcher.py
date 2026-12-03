"""Mac-side launcher for Gate 3 (table ranker and header rewrite, Inkling-2-Mini, one Colab A100-40GB).

    uv run python scripts/gates/gate3_launcher.py          # DRY RUN: print the plan, build and compile the boot file

It does nothing on Colab unless both `--launch` and `--audit-ok` are given. `--audit-ok` is the director's
go-ahead after the pre-flight audit; without it `--launch` refuses.

With both flags it does what the Gate 2 launcher does: pre-flight (balance, nothing running), `colab new` on an
A100, `colab exec` of one generated boot file, `colab download` of `gate3_results.tar.gz`, and in `finally`
`colab stop` until `colab usage` shows no active assignment. The boot file also arms a timer on the VM that
unassigns the runtime after `--vm-deadline-min`.

The boot file holds the Gate 3 runner and renderer, the Gate 2 runner and chart tools (serving stack and crop
loader) and the VM payload: ids, crop boxes and our own candidate tables as HTML. No score, no scorer event
and no reference text is in it. The Mac only shuttles text. The default Colab sign-in is used as it is.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gate2_launcher as g2l  # noqa: E402
from gate1_launcher import colab, release, usage, usage_rate  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("DOCPARSE_DATA") or Path.home() / ".cache" / "docparse-v2")
OUT = DATA / "runs" / "gates" / "gate3"
MANIFEST = HERE / "gate3_manifest.json"
VM_FILES = ("gate3_colab_a100.py", "gate3_render_table.py", "gate2_colab_a100.py", "gate2_chart_tools.py")
BOOT_TEMPLATE = g2l.BOOT_TEMPLATE.replace("gate2", "gate3").replace("GATE2", "GATE3")

# Planning numbers for the estimate only; none is measured. Replace them after the first run.
A100_CU_PER_HOUR = 6.0  # the real rate is read from `colab usage` once the runtime is up
BOOT_MIN = 9.0  # vLLM nightly install, 20 GB of weights, model load (Gate 2's figure, also unmeasured)
RANK_TOKENS = 450  # one ranking answer, reasoning included
TREE_TOKENS = 900  # one header answer
REWRITES_RANKED = 0.5  # share of header answers that pass the checker, change something and go to the ranker
TOKENS_PER_SECOND = 800  # aggregate output on one A100 at 32 requests in flight


def build_boot(payload: dict, run_deadline: float, vm_deadline: float, extra: list[str]) -> Path:
    files = {name: (HERE / name).read_bytes() for name in VM_FILES}
    for name in VM_FILES:
        compile(files[name], name, "exec")
    files["vm_manifest.json"] = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    packed = {k: base64.b64encode(zlib.compress(v, 9)).decode() for k, v in files.items()}
    text = (
        BOOT_TEMPLATE.replace("__FILES__", json.dumps(packed))
        .replace("__VM_DEADLINE__", repr(float(vm_deadline)))
        .replace("__RUN_DEADLINE__", str(run_deadline))
        .replace("__EXTRA__", repr(extra))
    )
    compile(text, "gate3_boot.py", "exec")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "gate3_boot.py"
    path.write_text(text, encoding="utf-8")
    return path


def plan(manifest: dict, units: int, tables: int) -> tuple[float, list[str]]:
    a, b = manifest["slice_a"], manifest["slice_b"]
    rank_calls = 2 * units + 2 * REWRITES_RANKED * tables
    tokens = rank_calls * RANK_TOKENS + tables * TREE_TOKENS
    infer = tokens / TOKENS_PER_SECOND / 60
    total = BOOT_MIN + infer
    t, c = b["targets"], b["controls"]
    lines = [
        f"slice A  {a['pages']} scanned complex-header pages, baseline {100 * a['baseline_mean']:.2f}: "
        f"{a['units_to_rank']} units to rank, two orders each",
        f"slice B  {t['pages']} target pages ({t['tables']} tables, baseline {100 * t['baseline_mean']:.2f}) and "
        f"{c['pages']} control pages ({c['tables']} tables, baseline {100 * c['baseline_mean']:.2f})",
        f"this run: {units} rank units, {tables} header tables: {tables} header answers and about "
        f"{rank_calls:.0f} ranking answers, about {tokens / 1e6:.2f}M output tokens, {infer:.0f} min at "
        f"{TOKENS_PER_SECOND} tok/s",
        f"boot {BOOT_MIN:.0f} min + inference = about {total:.0f} min on the A100",
        f"at {A100_CU_PER_HOUR:.1f} CU/h (assumed) that is about {total / 60 * A100_CU_PER_HOUR:.1f} compute units",
    ]
    return total, lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--launch", action="store_true", help="really create the Colab runtime (default: dry run)")
    ap.add_argument("--audit-ok", action="store_true", help="the director approved this launch after the audit")
    ap.add_argument("--session", default="gate3")
    ap.add_argument("--limit", type=int, default=0, help="only the first N rank units and N header tables")
    ap.add_argument("--run-deadline-min", type=float, default=40.0, help="the runner starts no new work after this")
    ap.add_argument("--vm-deadline-min", type=float, default=60.0, help="the VM unassigns itself after this")
    ap.add_argument("--min-balance", type=float, default=20.0, help="refuse to launch under this many compute units")
    ap.add_argument("--new-attempts", type=int, default=4, help="tries at getting an A100")
    ap.add_argument("--new-wait-s", type=float, default=150.0, help="pause between those tries")
    args = ap.parse_args(argv)

    from gate3_build_manifest import vm_payload  # reads our own outputs and the Gate 1 answers; dev ids only

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    payload = vm_payload(manifest)
    units = len(payload["rank_units"][: args.limit] if args.limit else payload["rank_units"])
    tables = len(payload["header_tables"][: args.limit] if args.limit else payload["header_tables"])
    extra = ["--limit", str(args.limit)] if args.limit else []
    boot = build_boot(payload, args.run_deadline_min, args.vm_deadline_min, extra)
    _, lines = plan(manifest, units, tables)
    m = manifest["model"]
    print(f"Gate 3 plan (dev table pages, dataset {manifest['dataset']['revision'][:7]}):")
    print(f"  model {m['repo']} @ {m['revision'][:7]} ({m['size_gb']} GB on disk)")
    print("\n".join("  " + ln for ln in lines))
    ceiling = args.vm_deadline_min / 60 * A100_CU_PER_HOUR
    print(f"  ceiling: runner deadline {args.run_deadline_min:.0f} min, VM dead-man {args.vm_deadline_min:.0f} min "
          f"(about {ceiling:.1f} CU at the assumed rate)")  # fmt: skip
    print(f"  boot file: {boot} ({boot.stat().st_size / 1e3:.0f} KB; the only thing sent to the VM)")
    print(f"  results:   {OUT}")
    if not args.launch:
        print("\nDry run. Nothing was created on Colab.")
        return 0
    if not args.audit_ok:
        print("\nRefusing to launch: Gate 3 has not been audited. Pass --audit-ok only with the director's go-ahead.")
        return 2

    if shutil.which("colab") is None:
        print("colab CLI not found")
        return 2
    balance, active, raw = usage()
    print(f"colab usage: {raw!r}")
    if balance is None or balance < args.min_balance:
        print(f"refusing to launch: balance {balance} is under {args.min_balance} compute units")
        return 2
    if active:
        print(f"refusing to launch: {active} assignment(s) already active; run `colab sessions` and stop them first")
        return 2

    def interrupted(signum, _frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    log_path = OUT / f"launch_{time.strftime('%Y%m%d_%H%M%S')}.log"
    env = [e for k in ("HF_TOKEN",) if os.environ.get(k) for e in ("--env", f"{k}={os.environ[k]}")]
    created = ok = stuck = False
    t0 = time.monotonic()
    try:
        r = None
        for attempt in range(1, args.new_attempts + 1):
            r = colab("new", "-s", args.session, "--gpu", "A100", timeout=600)
            text = " ".join((r.stdout + " " + r.stderr).split())
            print(f"[new {attempt}/{args.new_attempts} A100] exit {r.returncode}: {text[-200:]}", flush=True)
            if r.returncode == 0:
                break
            _, active, _ = usage()
            if active:  # the request failed here but an assignment exists: release it, do not guess
                created = True
                raise RuntimeError("colab new failed but an assignment is active")
            if attempt < args.new_attempts:
                time.sleep(args.new_wait_s)
        if r is None or r.returncode != 0:
            raise RuntimeError("no A100 could be assigned")
        created = True
        t0 = time.monotonic()
        print(f"GATE3-GPU A100: usage rate {usage_rate()} CU/h", flush=True)
        wall = 60 * (args.run_deadline_min + 15)
        finished = False
        with log_path.open("w", encoding="utf-8") as fh:
            proc = subprocess.Popen(
                ["colab", "exec", "-s", args.session, "--timeout", "900", *env, "-f", str(boot)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    fh.write(line)
                    fh.flush()
                    if "GATE3" in line or "===" in line or " status " in line or "ready" in line or "FAILED" in line:
                        print(line.rstrip()[:400], flush=True)
                    finished = finished or "GATE3-FINISHED" in line
                    if time.monotonic() - t0 > wall:
                        raise TimeoutError(f"exec passed the {wall / 60:.0f} min wall limit")
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
        print(f"exec ended after {(time.monotonic() - t0) / 60:.1f} min (finished marker: {finished})", flush=True)
        tar_path = OUT / "gate3_results.tar.gz"
        for attempt in range(1, 4):  # partial results are worth having too
            d = colab("download", "-s", args.session, "/content/gate3/gate3_results.tar.gz", str(tar_path), timeout=900)
            if d.returncode == 0 and tar_path.exists() and tar_path.stat().st_size > 0:
                break
            print(f"download attempt {attempt} failed: {(d.stderr or d.stdout).strip()[-300:]}", flush=True)
            time.sleep(10)
        if tar_path.exists() and tar_path.stat().st_size > 0:
            with tarfile.open(tar_path, "r:gz") as tf:
                tf.extractall(OUT, filter="data")
            done = json.loads((OUT / "gate3" / "DONE.json").read_text(encoding="utf-8"))
            run = done.get("run") or {}
            print(f"  status: {done.get('status')}; rank rows {run.get('rank_rows')} of {units} "
                  f"({run.get('rank_choice')}); header rows {run.get('header_rows')} of {tables} "
                  f"({run.get('header_status')})")  # fmt: skip
            ok = (finished and done.get("status") == "ok" and run.get("rank_rows") == units
                  and run.get("header_rows") == tables)  # fmt: skip
        else:
            print("no results archive came back")
    except KeyboardInterrupt as exc:
        print(f"interrupted: {exc}", flush=True)
    except Exception as exc:
        print(f"launch failed: {type(exc).__name__}: {exc}", flush=True)
    finally:
        if created:
            released = release(args.session)
            balance_after, active_after, _ = usage()
            print(f"runtime released: {released}; active assignments: {active_after}; balance: {balance_after} "
                  f"(was {balance}); wall {(time.monotonic() - t0) / 60:.1f} min", flush=True)  # fmt: skip
            if not released:
                stuck = True
                print("!!! THE COLAB RUNTIME MAY STILL BE RUNNING. Run: colab stop -s " + args.session, flush=True)
    if stuck:
        return 3
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
