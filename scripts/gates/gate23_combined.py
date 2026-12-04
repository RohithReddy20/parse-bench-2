"""Gate 2 (charts) and Gate 3 (tables) on ONE warm Inkling-2-Mini server (GPU VM only).

One install, one weight download and one `vllm serve` for both gates: the second boot (about 9 minutes) is not
paid. Everything else is the two runners as they are: this file only orders their steps.

    1. the runner's own libraries, then side by side: the vLLM install, the weights, and one preparation thread
       that makes the Gate 2 chart crops and then the Gate 3 table crops (PDFium is not thread-safe);
    2. `vllm serve` once, the request-shape probe once;
    3. Gate 2 (`gate2_colab_a100.run_all`), with at most `--gate2-max-min` minutes when Gate 3 follows;
    4. Gate 3 (`gate3_colab_a100.run_all`) on the same server;
    5. the GPU is freed and each gate's results are packed exactly as its own runner packs them
       (`gate2_results.tar.gz`, `gate3_results.tar.gz`), so the two local scorers read them unchanged.

A gate that fails does not stop the other. Either manifest may be left out to run one gate alone.
On a machine where Python runs in a virtual environment (CloudRift) the installs go into that environment
instead of the system Python.
On a card with more than 70,000 MiB (a 96 GB RTX PRO 6000) the server's `--max-num-seqs` goes from 48 to 80 and
the requests in flight from 24 (Gate 2) and 32 (Gate 3) to 48 each.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

G3_COUNTS = {"rank": 0, "rank_done": 0, "chosen_b": 0, "header": 0, "header_done": 0, "accepted": 0}
BIG_GPU_MIB = 70000  # above this (a 96 GB card) the limits below replace the 40 GB A100 ones
BIG_GPU = {"max_num_seqs": 80, "gate2_in_flight": 48, "gate3_in_flight": 48}


def retarget(installs: list[list[list[str]]], python: str) -> list[list[list[str]]]:
    """The install commands with `--system` replaced by `--python <python>` (for a virtual environment)."""
    out = []
    for alternatives in installs:
        out.append(
            [[y for x in cmd for y in (("--python", python) if x == "--system" else (x,))] for cmd in alternatives]
        )
    return out


def link_cuda_runtime(prefix: Path) -> list[str]:
    """Make pip's CUDA runtime under `prefix` linkable; returns the links it made.

    The wheels put it in `nvidia/cu13/lib` with versioned names only (`libcudart.so.13`). FlashInfer compiles its
    kernels at the first server start and links with `-L$CUDA_HOME/lib64 -lcudart`, which then finds nothing.
    """
    made = []
    for cuda in sorted(prefix.glob("lib/python3*/site-packages/nvidia/cu[0-9]*")):
        lib = cuda / "lib"
        if not lib.is_dir():
            continue
        if not (cuda / "lib64").exists():
            (cuda / "lib64").symlink_to("lib")
            made.append(str(cuda / "lib64"))
        for so in sorted(lib.glob("lib*.so.*")):
            plain = lib / (so.name.split(".so.")[0] + ".so")
            if not plain.exists():
                plain.symlink_to(so.name)
                made.append(str(plain))
    return made


def with_max_num_seqs(flags: list[str], n: int) -> list[str]:
    """A copy of one `vllm serve` flag list with the value after `--max-num-seqs` set to `n`."""
    out = list(flags)
    for i, flag in enumerate(out[:-1]):
        if flag == "--max-num-seqs":
            out[i + 1] = str(n)
    return out


def autoscale(gpu: list[str], g2: Any, g3: Any) -> dict[str, int] | None:
    """On a card with more than BIG_GPU_MIB of memory (a 96 GB RTX PRO 6000) raise the server's sequence limit
    and both gates' requests in flight, so the card is kept full. `gpu`: [name, memory.total in MiB].
    Returns what was set, or None when the card is smaller or its memory could not be read."""
    try:
        mib = int(float(gpu[1]))
    except (IndexError, TypeError, ValueError):
        return None
    if mib <= BIG_GPU_MIB:
        return None
    g2.MAX_NUM_SEQS = BIG_GPU["max_num_seqs"]
    g2.EPISODES_IN_FLIGHT = BIG_GPU["gate2_in_flight"]
    g3.IN_FLIGHT = BIG_GPU["gate3_in_flight"]
    g2.BASE_FLAGS = with_max_num_seqs(g2.BASE_FLAGS, g2.MAX_NUM_SEQS)
    g2.SERVE_FLAGS = [with_max_num_seqs(flags, g2.MAX_NUM_SEQS) for flags in g2.SERVE_FLAGS]
    return {"gpu_mib": mib, **BIG_GPU}


def same_model(a: dict | None, b: dict | None) -> bool:
    return a is None or b is None or (a["repo"], a["revision"]) == (b["repo"], b["revision"])


def pack(results: Path, summary: dict, tar_path: Path, arcname: str, logs: list[Path], tail) -> None:
    for folder in logs:
        for name in sorted(p.name for p in folder.glob("*.log")):
            (results / f"{name}.tail.txt").write_text(tail(folder / name, 150), encoding="utf-8")
    (results / "DONE.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(results, arcname=arcname)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gate2-manifest", type=Path, help="Gate 2 VM manifest (left out: Gate 2 is not run)")
    ap.add_argument("--gate3-manifest", type=Path, help="Gate 3 VM payload (left out: Gate 3 is not run)")
    ap.add_argument("--work-dir", type=Path, default=Path("/content/gate23"))
    ap.add_argument("--deadline-min", type=float, default=70.0, help="stop starting work after this many minutes")
    ap.add_argument("--gate2-max-min", type=float, default=30.0, help="Gate 2's share of inference when Gate 3 follows")
    ap.add_argument("--limit", type=int, default=0, help="a smoke run: the first N pages / units / tables of each gate")
    args = ap.parse_args(argv)

    if sys.platform != "linux" or shutil.which("nvidia-smi") is None:
        print("This runner is for a GPU VM. It does nothing on a machine without an NVIDIA GPU.")
        return 2
    if not (args.gate2_manifest or args.gate3_manifest):
        print("nothing to run: give --gate2-manifest, --gate3-manifest or both")
        return 2

    import gate2_colab_a100 as g2
    import gate3_colab_a100 as g3

    if sys.prefix != sys.base_prefix:  # a virtual environment: `uv pip install --system` would miss it
        g2.INSTALLS = retarget(g2.INSTALLS, sys.executable)

    work = args.work_dir
    w2, w3 = work / "gate2", work / "gate3"
    for sub in ("results/transcripts", "results/overlays", "logs", "sessions"):
        (w2 / sub).mkdir(parents=True, exist_ok=True)
    for sub in ("results", "logs", "crops"):
        (w3 / sub).mkdir(parents=True, exist_ok=True)
    m2 = json.loads(args.gate2_manifest.read_text(encoding="utf-8")) if args.gate2_manifest else None
    m3 = json.loads(args.gate3_manifest.read_text(encoding="utf-8")) if args.gate3_manifest else None
    if args.limit:
        if m2:
            m2["pages"] = m2["pages"][: args.limit]
        if m3:
            m3["rank_units"] = m3["rank_units"][: args.limit]
            m3["header_tables"] = m3["header_tables"][: args.limit]
    model = (m2 or m3)["model"]
    deadline = time.monotonic() + 60 * args.deadline_min
    s2 = g2.State(w2, m2 or {"model": model, "pages": []}, deadline)
    s3 = g2.State(w3, m3 or {"model": model, "rank_units": [], "header_tables": []}, deadline)
    s3.counts = dict(G3_COUNTS)
    gpu = g2.gpu_query("name,memory.total")
    g2.log(f"GPU: {gpu}")
    scaled = autoscale(gpu, g2, g3)  # before start_server: the flag lists carry --max-num-seqs
    g2.log(f"concurrency: max_num_seqs={g2.MAX_NUM_SEQS} gate2_in_flight={g2.EPISODES_IN_FLIGHT} "
           f"gate3_in_flight={g3.IN_FLIGHT} ({'raised for a big card' if scaled else 'defaults'})")  # fmt: skip
    shared: dict[str, Any] = {"gpu": gpu, "model": model, "combined_run": True,
                              "concurrency": {"max_num_seqs": g2.MAX_NUM_SEQS,
                                              "gate2_in_flight": g2.EPISODES_IN_FLIGHT,
                                              "gate3_in_flight": g3.IN_FLIGHT, "autoscaled": bool(scaled)}}  # fmt: skip
    sum2: dict[str, Any] = {"status": "not run"}
    sum3: dict[str, Any] = {"status": "not run"}
    server = None
    try:
        if not same_model(m2 and m2["model"], m3 and m3["model"]):
            raise RuntimeError("the two manifests name different models: they cannot share one server")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        threading.Thread(target=g2.monitor, args=(s2,), daemon=True).start()
        s2.phase = "prepare"
        if g2.sh(g2.INSTALLS[0][0], w2 / "logs" / "env.log") != 0:
            raise RuntimeError("could not install the runner's libraries")
        # Load what the preparation thread uses before the vLLM install starts replacing libraries on disk.
        import gate2_chart_tools  # noqa: F401
        import gate3_render_table  # noqa: F401
        import pypdfium2.raw  # noqa: F401
        from huggingface_hub import snapshot_download  # noqa: F401
        from PIL import Image

        Image.init()

        def prepare() -> None:  # one thread for both gates: PDFium is not thread-safe
            if m2:
                g2.prepare_charts(s2)
            else:
                s2.charts = "ok"
            if m3:
                g3.prepare_crops(s3)
            else:
                s3.charts = "ok"

        for fn in (lambda: g2.build_env(s2), lambda: g2.download_weights(s2), prepare):
            threading.Thread(target=fn, daemon=True).start()
        while not (s2.env and s2.weights and s2.charts and s3.charts) and s2.left() > 120:
            time.sleep(2)
        problems = [v for v in (s2.env, s2.weights) if v.startswith("ERROR") or not v]
        if problems:
            raise RuntimeError(f"preparation failed: {problems[0] or 'not ready before the deadline'}")
        s3.env, s3.weights = s2.env, s2.weights
        linked = link_cuda_runtime(Path(sys.prefix))  # after the vLLM install: it brings the CUDA runtime
        g2.log(f"cuda runtime links made: {len(linked)}")
        s2.phase = "load"
        t0 = time.monotonic()
        for i, flags in enumerate(g2.SERVE_FLAGS):
            g2.free_gpu(None)
            server = g2.start_server(s2, flags, w2 / "logs" / "serve.log")
            if server is not None:
                shared["serve_flags"] = i
                break
        if server is None:
            raise RuntimeError("vllm did not start with any flag set (see serve.log.tail.txt)")
        shared["load_seconds"] = round(time.monotonic() - t0, 1)
        shared["vram_after_load_mib"] = g2.gpu_query("memory.used")
        chat = g2.Chat()
        shared["probe"] = chat.probe()
        g2.log(f"probe: {json.dumps(shared['probe'])[:400]}")
        if not shared["probe"].get("tool_call_parsed"):
            g2.log("WARNING: the probe's tool call was not parsed; Gate 2 episodes fall back to fenced code blocks")

        if m2:
            g2.log("=== gate2 ===")
            try:
                if s2.charts != "ok":
                    raise RuntimeError(f"chart crops: {s2.charts or 'not ready before the deadline'}")
                s2.phase = "inference"
                if m3:
                    s2.deadline = min(deadline, time.monotonic() + 60 * args.gate2_max_min)
                t1 = time.monotonic()
                sum2 = {"run": g2.run_all(s2, chat, Path(g2.__file__).with_name("gate2_chart_tools.py"))}
                sum2["inference_seconds"] = round(time.monotonic() - t1, 1)
                sum2["status"] = "ok"
            except Exception as exc:
                sum2["status"] = f"failed: {type(exc).__name__}: {str(exc)[:400]}"
                g2.log(f"GATE2 FAILED: {sum2['status']}")
            g2.log("=== gate2 done: " + json.dumps({k: sum2.get(k) for k in ("status", "run")}, default=str))
        s2.stop.set()  # Gate 2's status lines end here
        time.sleep(6)
        if m3:
            g2.log("=== gate3 ===")
            try:
                if s3.charts != "ok":
                    raise RuntimeError(f"table crops: {s3.charts or 'not ready before the deadline'}")
                threading.Thread(target=g3.monitor, args=(s3,), daemon=True).start()
                s3.phase = "inference"
                t1 = time.monotonic()
                sum3 = {"run": g3.run_all(s3, chat)}
                sum3["inference_seconds"] = round(time.monotonic() - t1, 1)
                sum3["tokens_out"] = s3.tokens_out
                sum3["status"] = "ok"
            except Exception as exc:
                sum3["status"] = f"failed: {type(exc).__name__}: {str(exc)[:400]}"
                g2.log(f"GATE3 FAILED: {sum3['status']}")
            g2.log("=== gate3 done: " + json.dumps({k: sum3.get(k) for k in ("status", "run")}, default=str))
        shared["status"] = "ok"
    except Exception as exc:
        shared["status"] = f"failed: {type(exc).__name__}: {str(exc)[:400]}"
        g2.log(f"GATE23 FAILED: {shared['status']}")
        for s in (sum2, sum3):
            if s["status"] == "not run":
                s["status"] = shared["status"]
    finally:
        s2.phase = s3.phase = "wrap-up"
        g2.free_gpu(server)
        s2.stop.set()
        s3.stop.set()
        shared["finished_unix"] = time.time()
        versions = w2 / "results" / "versions.txt"
        if versions.exists():
            shutil.copy(versions, w3 / "results" / "versions.txt")
        logs = [w2 / "logs", w3 / "logs"]
        if m2:
            pack(w2 / "results", {**shared, **sum2}, work / "gate2_results.tar.gz", "gate2", logs, g2.tail)
        if m3:
            pack(w3 / "results", {**shared, **sum3}, work / "gate3_results.tar.gz", "gate3", logs, g2.tail)
        g2.log(
            "GATE23-SUMMARY " + json.dumps({"boot": shared.get("status"), "gate2": sum2, "gate3": sum3}, default=str)
        )
        g2.log("GATE23-FINISHED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
