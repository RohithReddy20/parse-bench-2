"""OmniParseBench on one rented GPU: the `plan --blobs -> execute -> import -> re-plan` loop, run on the GPU host.

    uv run --no-sync python -m serve.run_opb_gpu --target colab --sample 200              # dry run (the default)
    uv run --no-sync python -m serve.run_opb_gpu --target cloudrift --all                 # dry run
    uv run --no-sync python -m serve.run_opb_gpu --target colab --sample 200 --launch     # assign, run, pull, release
    python -m serve.run_opb_gpu host --name N --sample 200 --vllm V --out F               # ON THE GPU HOST ONLY

Nothing is rented unless `--launch` is given and `--dry-run` is not. A dry run (the default, and `--dry-run` with or
without `--launch`) reads the selection and the last `plan.json`, prints the call counts, the time and the cost,
writes the boot files it would send, and stops: it parses no page, starts no model and calls no cloud CLI.

Where the loop runs. On the GPU host, not on the Mac: the Mac's uplink measured 25 KB/s on 2026-12-02 while one pass
of page images is hundreds of MB, and a Mac re-plan between passes would leave the rented GPU idle. Only the source
(about 0.4 MB) and optional seed answers go up. The host fetches the OPB pages from the Hub at the harness's pinned
REVISION, then repeats, until no page is pending, `--max-passes`, or a pass that adds no answer:

    1. `omni_parse_bench plan --blobs`         the calls the next pass needs, one manifest per model; after the
                                                first pass only the pages still pending are re-planned
    2. each manifest on its model, warm        vLLM servers (Chandra-OCR-2, OCRia-1, Qwen3.8-27B-FP8) are started
                                                once and kept across passes (all at once on a card of 80 GB or
                                                more); Heron, PP-DocLayoutV3 and OCRia-1's attention pass run in
                                                the host process on the same card
    3. `serve.run_manifest.import_results`     the answers into the host's model-call cache

then `omni_parse_bench write`. What comes back is text: `outputs.json`, every pass's `plan.json`, and the answers
(each pass's `manifest.jsonl` without blobs plus its `results.jsonl`), which also seed a later run (`--seed`). The
Mac grades with `omni_parse_bench grade` (OPB's own scorer, one thread). Qwen3.8-27B-FP8 needs a card of 44 GB or
more: on a smaller one its calls are deferred and reported, and a short run on a bigger card with `--seed` ends them.

The host publishes a checkpoint after each pass that adds answers. CloudRift runs detached and the Mac copies
checkpoints while connected. Repeat --seed to reuse answers from multiple runs. A finally block attempts release
on completion, errors, Ctrl-C, SIGTERM and SIGHUP. Keep the launcher running and reconnect before the VM deadline.
On Colab the timer unassigns the runtime. On CloudRift it powers off the VM and the Mac must still terminate the
rental. A full run retries through a control API outage for at least 16 hours from launch. The timer cannot cap
charges. Exit codes are 0 for complete, 1 for incomplete, 2 for refused and 3 for unconfirmed release.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import cycle
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = "configs/open90_v6.yaml"  # the config the 200-page pilot was planned with (2026-12-04)
VLLM_VERSION = "0.34.0"  # every vLLM run in docs/results (OCRia-1, Chandra-OCR-2, Qwen3.8-27B-FP8)
ATTENTION_TRANSFORMERS = "5.22.2"  # the runtime string of OCRia-1's attention calls (serve/modal_attention.py)
BUNDLE = ("src", "serve", "configs", "pyproject.toml", "uv.lock", "README.md")
WORK = {"colab": "/content/opb", "cloudrift": "/home/riftuser/opb"}
RESULTS = "opb_results.tar.gz"
MAX_PASSES = 8
SSH_KEY_NAME = "fable90"  # the key registered with CloudRift; its private half is ~/.ssh/id_ed25519
CLOUDRIFT_IMAGE = "https://cloud-images.ubuntu.com/noble/current/noble-server-cloudimg-amd64.img"
SHOWN = ("OPB-", "===", "Traceback", "Error")  # remote log lines echoed on the Mac


# ---------------------------------------------------------------------------------------------------- models


@dataclass(frozen=True)
class Model:
    repo: str
    min_gpu_gb: int  # smallest card it is served on
    share: float = 0.0  # vLLM --gpu-memory-utilization when every server is warm on one big card (0: torch)
    max_model_len: int = 0
    max_seqs: int = 0  # requests in flight (OCRia-1's own run: 40 to 48 keeps the KV cache out of the 98% zone)
    max_images: int = 1
    reasoning: bool = False


# Keyed by the manifest folder's alias, `manifest_<alias>`: the repo's last path part, as
# `omni_parse_bench._split_by_model` names it. The vLLM shares add up to 0.82, leaving the torch passes room.
MODELS = {
    "chandra-ocr-2": Model("datalab-to/chandra-ocr-2", 22, 0.17, 32768, 48),
    "OCRia-1": Model("llamaindex/OCRia-1", 22, 0.17, 32768, 48),
    "Qwen3.8-27B-FP8": Model("Qwen/Qwen3.8-27B-FP8", 44, 0.48, 32768, 48, max_images=4, reasoning=True),
    "docling-layout-heron": Model("docling-project/docling-layout-heron", 4),
    "PP-DocLayoutV3_safetensors": Model("PaddlePaddle/PP-DocLayoutV3_safetensors", 4),
}
# How each call is run, in the order a pass runs them: `vllm:<alias>` on a served model, `torch:<what>` in the host
# process. OCRia-1's manifest holds both its page reads and its attention pass, which are split here.
RUNNERS = {
    "vllm:chandra-ocr-2": "chandra-ocr-2",
    "vllm:OCRia-1": "OCRia-1",
    "torch:ppdoclayout": "PP-DocLayoutV3_safetensors",
    "torch:heron": "docling-layout-heron",
    "torch:attention": "OCRia-1",
    "vllm:Qwen3.8-27B-FP8": "Qwen3.8-27B-FP8",
}
BIG_CARD_GB = 80  # every server warm at once
SMALL_CARD_GB = 32  # under this, the context and the requests in flight of serve/run_colab_pilot.py's L4 setting
SMALL_CARD_LEN, SMALL_CARD_SEQS = 12288, 16


def runner_of(alias: str, prompt_id: str) -> str:
    if alias == "OCRia-1" and prompt_id.endswith("/attention"):
        return "torch:attention"
    runner = {"docling-layout-heron": "torch:heron", "PP-DocLayoutV3_safetensors": "torch:ppdoclayout"}.get(
        alias, f"vllm:{alias}"
    )
    if runner not in RUNNERS:
        raise ValueError(f"no runner for {alias} ({prompt_id}): add the model to MODELS and RUNNERS")
    return runner


def vllm_command(alias: str, revision: str, port: int, gpu_gb: float, vllm: str = "vllm") -> list[str]:
    m = MODELS[alias]
    small = gpu_gb < SMALL_CARD_GB
    cmd = [
        vllm, "serve", m.repo, "--revision", revision, "--served-model-name", alias, "--port", str(port),
        "--host", "127.0.0.1", "--dtype", "bfloat16", "--trust-remote-code",
        "--max-model-len", str(min(m.max_model_len, SMALL_CARD_LEN) if small else m.max_model_len),
        "--max-num-seqs", str(SMALL_CARD_SEQS if small else m.max_seqs),
        "--gpu-memory-utilization", f"{m.share if gpu_gb >= BIG_CARD_GB else 0.90:.2f}",
        "--limit-mm-per-prompt", json.dumps({"image": m.max_images}),
    ]  # fmt: skip
    return cmd + (["--reasoning-parser", "qwen3"] if m.reasoning else [])


# ---------------------------------------------------------------------------------------------------- estimate


@dataclass(frozen=True)
class Gpu:
    mem_gb: int
    usd_h: float  # CloudRift price per hour of one GPU (0 on Colab)
    cu_h: float  # Colab compute units per hour (0 on CloudRift)
    chandra_s: float
    ocria_s: float
    qwen_s: float  # one read by the larger model (Qwen3.8-27B-FP8) at full concurrency (0: the card cannot serve it)
    workers: int  # plan and write workers the host's CPUs and RAM allow (the host computes the real number)
    setup_min: float  # assign or rent to environments ready
    basis: str
    pp_s: float = 0.3  # prior detector estimate from Heron on Apple MPS
    heron_s: float = 0.3
    attention_s: float = 7.5  # prior estimate from 524 attention calls on a Modal A10G
    plan_s: float = 2.0  # assumed CPU seconds per page and worker


GPUS = {
    "L4": Gpu(24, 0.0, 2.73, 4.5, 4.5, 0.0, 7, 6.0,
              "2.73 CU/h and 6 min boot measured (Gate 1, 2026-12-03); reader from granite-vision-4b's 3.55 s per "
              "page there, scaled to OCRia-1's 2,252 output tokens; 12,288-token context"),
    "A100": Gpu(40, 0.0, 8.2, 3.6, 3.6, 0.0, 11, 6.0,
                "reader measured: OCRia-1 own run, 4,247 pages in 4.26 GPU-hours on an A100-40GB (2026-11-25); "
                "CU/h not measured (Gate 1's 6.0 assumption times the L4's measured/assumed 1.37)"),
    "RTX PRO 6000": Gpu(96, 2.00, 0.0, 264 / 200, 616 / 200, 820 / 113, 6, 5.0,
                        "$2.00/h (2026-12-04 pilot); 1.32 s Chandra, 3.08 s OCRia, 7.26 s Qwen per call",
                        pp_s=28 / 195, heron_s=12 / 49, attention_s=72 / 49, plan_s=0.75),
    "L40S": Gpu(48, 0.66, 0.0, 3.1, 3.1, 14.5, 6, 10.0,
                "$0.66/h (2026-12-03); speeds extrapolated before the pilot, not measured"),
    "2x RTX 5090": Gpu(64, 1.30, 0.0, 1.32, 3.08, 9.0, 12, 10.0,
                       "Unmeasured estimate using pilot reader throughput and 9 s per pipelined Qwen call",
                       pp_s=28 / 195, heron_s=12 / 49, attention_s=72 / 49, plan_s=0.75),
}  # fmt: skip
# Both host_summary.json files from opb-gpu-p200 and opb-gpu-p200-tail, including retries and chart samples.
PPDOC_PER_PAGE = 195 / 200
QWEN_PER_PAGE = (42 + 54 + 17) / 200
LOAD_MIN = 3.0  # one vLLM server, weights downloaded (Gate 1: 1.8 to 5.4 min)
SWEEPS = 4.0  # first two passes, the shrinking pending set, and the final write
PACK_MIN = 4.0  # checkpoint overhead, final pull and release (estimate)
TAIL_GPU = "RTX PRO 6000"  # where deferred Qwen3.8 calls are finished


def estimate(pages: int, blocks: int, gpu: str, seeded: Counter[str] | None = None) -> dict[str, Any]:
    """Calls, minutes and cost of one host run over `pages` pages of which `blocks` have layout tests."""
    g = GPUS[gpu]
    calls = {"chandra-ocr-2/ocr-layout": pages, "ocria-1/page": pages,
             "pp-doclayout-v3/detect": round(pages * PPDOC_PER_PAGE), "heron/detect": blocks,
             "ocria-1/attention": blocks, "qwen3.8": round(pages * QWEN_PER_PAGE)}  # fmt: skip
    if seeded:
        calls = {key: max(0, n - seeded[key]) for key, n in calls.items()}
    qwen = calls["qwen3.8"]
    fits = g.mem_gb >= MODELS["Qwen3.8-27B-FP8"].min_gpu_gb
    gpu_s = calls["chandra-ocr-2/ocr-layout"] * g.chandra_s + calls["ocria-1/page"] * g.ocria_s
    gpu_s += calls["pp-doclayout-v3/detect"] * g.pp_s + calls["heron/detect"] * g.heron_s
    gpu_s += calls["ocria-1/attention"] * g.attention_s
    gpu_s += qwen * g.qwen_s if fits else 0.0
    servers = int(calls["chandra-ocr-2/ocr-layout"] > 0) + int(calls["ocria-1/page"] > 0) + int(fits and qwen > 0)
    load = servers * LOAD_MIN * (1.0 if g.mem_gb >= BIG_CARD_GB else 1.5)
    cpu = SWEEPS * pages * g.plan_s / g.workers / 60
    wall = g.setup_min + load + gpu_s / 60 + cpu + PACK_MIN
    out = {"gpu": gpu, "calls": calls, "gpu_min": gpu_s / 60, "load_min": load, "cpu_min": cpu, "wall_min": wall,
           "usd": wall / 60 * g.usd_h, "cu": wall / 60 * g.cu_h, "deferred_qwen": 0 if fits else qwen}  # fmt: skip
    if not fits:
        t = GPUS[TAIL_GPU]
        tail = t.setup_min + LOAD_MIN + qwen * t.qwen_s / 60 + 2 * pages * t.plan_s / t.workers / 60 + PACK_MIN
        out["tail_min"], out["tail_usd"] = tail, tail / 60 * t.usd_h
    return out


def format_estimate(e: dict[str, Any]) -> list[str]:
    g = GPUS[e["gpu"]]
    price = f"${e['usd']:.2f}" if g.usd_h else f"{e['cu']:.1f} CU"
    lines = [f"{e['gpu']:13s} wall {e['wall_min']:6.0f} min = {price:>9s}  (GPU work {e['gpu_min']:.0f}, server "
             f"loads {e['load_min']:.0f}, CPU re-plans {e['cpu_min']:.0f}, setup {g.setup_min:.0f} min)"]  # fmt: skip
    if e["deferred_qwen"]:
        lines.append(f"{'':13s} + {e['deferred_qwen']} Qwen3.8 calls deferred (card under 44 GB): a {TAIL_GPU} tail "
                     f"run with --seed, about {e['tail_min']:.0f} min = ${e['tail_usd']:.2f}")  # fmt: skip
    lines.append(f"{'':13s} basis: {g.basis}")
    return lines


# ---------------------------------------------------------------------------------------------------- the host


def gpu_info() -> tuple[str, float]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout.splitlines()[0]  # fmt: skip
    name, mib = (s.strip() for s in out.split(",")[:2])
    return name, float(mib) / 1024


WORKER_GB = 3.5  # the pilot's peak worker RSS was 2.9 GB (one large PDF page); maxtasksperchild=8 recycles it
RESERVED_GB = 16.0  # host RAM left to the vLLM servers


def host_workers(cpus: int | None = None, avail_gb: float | None = None) -> int:
    """Plan and write workers on the GPU host (never on the Mac, which runs one): one CPU kept free, and the RAM
    left after the servers divided by a worker's peak."""
    cpus = cpus or os.cpu_count() or 1
    if avail_gb is None:
        try:
            found = re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())
        except OSError:
            found = None
        avail_gb = int(found.group(1)) / (1 << 20) if found else RESERVED_GB + WORKER_GB
    return max(1, min(cpus - 1, int((avail_gb - RESERVED_GB) // WORKER_GB)))


def _single(values: Iterator[str], what: str) -> str:
    found = set(values)
    if len(found) != 1:
        raise ValueError(f"expected one {what}, found {sorted(found)}")
    return found.pop()


def stop_group(proc: Any, grace_s: float = 60.0) -> None:
    """Stop a server and every process it started (EngineCore, TP workers): its whole process group."""
    for sig, wait_s in ((signal.SIGTERM, grace_s), (signal.SIGKILL, 30.0)):
        if proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=wait_s)
            return
        except subprocess.TimeoutExpired:
            continue


def reap_gpu(timeout_s: float = 90.0) -> None:
    """Wait until no process but this one holds the GPU; kill stragglers after 20 s. A killed `vllm serve` can leave
    its workers holding the card's memory (CloudRift, 2026-11-29)."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                           capture_output=True, text=True)  # fmt: skip
        pids = {int(p) for p in r.stdout.split() if p.strip().isdigit()} - {os.getpid()}
        if r.returncode or not pids:
            return
        if time.monotonic() - t0 > 20:
            for pid in pids:
                try:
                    os.kill(pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
        time.sleep(3)


class WarmPool:
    """The run's models, loaded once and kept: vLLM servers (each in its own process group and port) and the torch
    passes in this process. On a card of BIG_CARD_GB or more everything stays loaded for the whole run; on a
    smaller card one vLLM server runs at a time, and a torch pass first stops it."""

    def __init__(self, vllm: str, gpu_name: str, gpu_gb: float, log_dir: Path, popen: Callable = subprocess.Popen,
                 *, pair: bool = False):  # fmt: skip
        self.vllm, self.gpu_name, self.gpu_gb, self.log_dir, self.popen = vllm, gpu_name, gpu_gb, log_dir, popen
        self.pair = pair
        if pair:
            # nvidia-smi reports slightly under 32 GiB usable on a 32 GiB 5090. Preserve full reader context.
            self.gpu_gb = 32
        self.servers: dict[str, tuple[Any, int, str]] = {}  # alias -> (process, port, revision)
        self.torch: dict[str, Callable] = {}
        self.port = 8000

    @property
    def big(self) -> bool:
        return self.gpu_gb >= BIG_CARD_GB

    def fits(self, runner: str) -> bool:
        if self.pair and runner == "vllm:Qwen3.8-27B-FP8":
            return True
        return self.gpu_gb >= MODELS[RUNNERS[runner]].min_gpu_gb

    def concurrency(self, runner: str) -> int:
        if runner.startswith("torch:"):
            return 1
        if self.pair and runner == "vllm:Qwen3.8-27B-FP8":
            return 12  # leave room for the long form reads to decode without repeated cache preemption
        return SMALL_CARD_SEQS if self.gpu_gb < SMALL_CARD_GB else MODELS[RUNNERS[runner]].max_seqs

    def server(self, alias: str, revision: str, device: int | None = None) -> str:
        key = alias if device is None else f"{alias}-{device}"
        if key in self.servers:
            if self.servers[key][2] != revision:
                raise ValueError(f"{key} is served at {self.servers[key][2]}, a call asks for {revision}")
            return f"http://127.0.0.1:{self.servers[key][1]}/v1"
        if not self.big and device != 1:
            self.stop_servers()
            self.drop_torch()
        elif alias == "Qwen3.8-27B-FP8":
            self.drop_torch()  # free PyTorch attention (~20 GB) before Qwen3.8 grabs 48% VRAM
        port, self.port = self.port, self.port + 1
        self.log_dir.mkdir(parents=True, exist_ok=True)
        path = self.log_dir / f"vllm_{key}.log"
        env = {k: v for k, v in os.environ.items() if k != "OMP_NUM_THREADS"}  # its image preprocessing is CPU work
        cmd = vllm_command(alias, revision, port, self.gpu_gb, self.vllm)
        if device is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(device)
        elif self.pair:
            cmd[cmd.index("--max-num-seqs") + 1] = str(self.concurrency(f"vllm:{alias}"))
            cmd += ["--pipeline-parallel-size", "2", "--distributed-executor-backend", "mp"]
            env["NCCL_P2P_DISABLE"] = "1"
        with path.open("ab") as log:
            proc = self.popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        self.servers[key] = (proc, port, revision)
        wait_ready(proc, f"http://127.0.0.1:{port}", path)
        print(f"OPB-SERVER {key} ready on port {port}", flush=True)
        return f"http://127.0.0.1:{port}/v1"

    def executor(self, runner: str, calls: list) -> tuple[Callable, int]:
        from serve.executors import openai_chat_executor, vlm_chat_executor

        alias = RUNNERS[runner]
        revision = _single((c.model.revision for c in calls), "model revision")
        if runner.startswith("torch:"):
            if not self.big:
                self.stop_servers()
            elif runner == "torch:attention" and "Qwen3.8-27B-FP8" in self.servers:
                stop_group(self.servers.pop("Qwen3.8-27B-FP8")[0])
                reap_gpu()
            if runner not in self.torch:
                self.torch[runner] = build_torch_executor(runner, calls, self.gpu_name)
            return self.torch[runner], 1
        need = max(int(c.params.get("n_images", 1)) for c in calls)
        if need > MODELS[alias].max_images:
            raise ValueError(f"{alias} calls need {need} images, the server takes {MODELS[alias].max_images}")
        # Separate full-context readers on the pair. Only Qwen needs both devices for a single model.
        devices = [0, 1] if self.pair and alias != "Qwen3.8-27B-FP8" else [None]
        urls = [self.server(alias, revision, device) for device in devices]
        if alias == "OCRia-1":  # page reads exactly as the ParseBench harness sends them
            from huggingface_hub import hf_hub_download

            prompt = Path(hf_hub_download(MODELS[alias].repo, "prompt.txt", revision=revision)).read_text("utf-8")
            ctx = SMALL_CARD_LEN if self.gpu_gb < SMALL_CARD_GB else MODELS[alias].max_model_len
            readers = [openai_chat_executor(url, alias, prompt, max_model_len=ctx, gpu_type=self.gpu_name)
                       for url in urls]  # fmt: skip
        else:
            readers = [vlm_chat_executor(url, alias, gpu_type=self.gpu_name) for url in urls]
        if len(readers) == 1:
            return readers[0], self.concurrency(runner)
        replicas = cycle(readers)
        return lambda call, blobs: next(replicas)(call, blobs), self.concurrency(runner)

    def stop_servers(self) -> None:
        if not self.servers:
            return
        for proc, _port, _rev in self.servers.values():
            stop_group(proc)
        self.servers.clear()
        reap_gpu()

    def drop_torch(self) -> None:
        if not self.torch:
            return
        if "torch:attention" in self.torch:
            # OCRia's registered probe closes over Grounder and keeps its 10 GiB model on GPU 0.
            # The pinned transformers version registers class-wide, but del removes only local overrides.
            from transformers import AttentionInterface

            AttentionInterface._global_mapping.pop("ocria_ground_probe", None)
        self.torch.clear()
        import gc

        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:  # no torch here: nothing to free
            pass

    def close(self) -> None:
        self.drop_torch()
        self.stop_servers()


def wait_ready(proc: Any, base: str, log: Path, timeout_s: float = 1800.0) -> None:
    import httpx

    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            tail = log.read_text(errors="replace")[-3000:] if log.exists() else ""
            raise RuntimeError(f"vLLM exited with code {proc.returncode}:\n{tail}")
        try:
            if httpx.get(f"{base}/v1/models", timeout=5).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(5)
    raise TimeoutError(f"vLLM at {base} was not ready after {timeout_s:.0f} s")


def build_torch_executor(runner: str, calls: list, gpu_name: str) -> Callable:
    if runner == "torch:heron":
        from serve.local_detector import heron_executor

        return heron_executor("cuda")
    if runner == "torch:ppdoclayout":
        from serve.local_detector import ppdoclayout_executor

        return ppdoclayout_executor("cuda")
    # OCRia-1's attention pass, as serve/modal_attention.py runs it: the pinned snapshot's own grounding code
    import importlib

    import transformers
    from huggingface_hub import snapshot_download

    from serve.executors import attention_executor

    want = f"transformers-{ATTENTION_TRANSFORMERS}"
    if transformers.__version__ != ATTENTION_TRANSFORMERS or {c.runtime for c in calls} != {want}:
        raise RuntimeError(f"attention calls need {want}; this host has transformers-{transformers.__version__}")
    heads = calls[0].params["heads"]
    if any(c.params["heads"] != heads for c in calls):
        raise ValueError("the attention calls mix head sets")
    model_dir = snapshot_download(MODELS["OCRia-1"].repo, revision=calls[0].model.revision)
    sys.path.insert(0, model_dir)
    capture = importlib.import_module("ocria_grounding.capture")
    ground, blocks = (importlib.import_module(f"ocria_grounding.{m}") for m in ("ground", "blocks"))
    prompt = (Path(model_dir) / "prompt.txt").read_text(encoding="utf-8")
    grounder = capture.Grounder(model_dir, [tuple(h) for h in heads], prompt)
    return attention_executor(grounder, ground, blocks, heads, gpu_type=gpu_name)


def split_by_runner(base: Path, n: int) -> dict[str, Path]:
    """This pass's `manifest_<alias>` folders as one folder per runner, `answers/pass<n>-<runner>`, in run order:
    the call lines (no blobs; `blobs` links to the pass's) and, once run, `results.jsonl`. Those two files are the
    answers sent back to the Mac and accepted by `--seed`."""
    lines: dict[str, list[str]] = {}
    blobs: dict[str, Path] = {}
    for mdir in sorted(base.glob("manifest_*")):
        alias = mdir.name.removeprefix("manifest_")
        for line in (mdir / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                runner = runner_of(alias, json.loads(line)["call"]["prompt_id"])
                lines.setdefault(runner, []).append(line)
                blobs[runner] = mdir / "blobs"
    out: dict[str, Path] = {}
    for runner in (r for r in RUNNERS if r in lines):
        d = base / "answers" / f"pass{n}-{runner.replace(':', '-')}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "manifest.jsonl").write_text("\n".join(lines[runner]) + "\n", encoding="utf-8")
        link = d / "blobs"
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(blobs[runner].resolve())
        out[runner] = d
    return out


def import_answers(answers: Path, cache: Any) -> int:
    """Every answer folder under `answers` (a `manifest.jsonl` and its `results.jsonl`) into `cache`."""
    from serve.run_manifest import import_results

    added = 0
    for d in sorted(answers.glob("*")):
        if (d / "manifest.jsonl").exists() and (d / "results.jsonl").exists():
            added += import_results(d, d / "results.jsonl", cache)
    return added


def result_files(base: Path) -> Iterator[Path]:
    """What goes back to the Mac: text only (no page image, no blob)."""
    for name in ("outputs.json", "ids.json", "host_summary.json"):
        if (base / name).is_file():
            yield base / name
    yield from sorted(base.glob("plan.pass*.json"))
    for d in sorted((base / "answers").glob("pass*")):
        for name in ("manifest.jsonl", "results.jsonl"):
            if (d / name).is_file():
                yield d / name
    yield from sorted((base / "logs").glob("*.log"))


def pack(base: Path, out: Path) -> None:
    """Keep the previous archive readable while publishing the next one, including during an SCP transfer."""
    tmp = out.with_suffix(".part")
    try:
        with tarfile.open(tmp, "w:gz", compresslevel=1) as tf:
            for p in result_files(base):
                tf.add(p, arcname=f"{base.name}/{p.relative_to(base)}")
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)


def checkpoint(base: Path, out: Path, summary: dict) -> None:
    (base / "host_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    pack(base, out)


def _selection_args(args: argparse.Namespace) -> list[str]:
    return ["--all"] if args.all else ["--sample", str(args.sample)]


def host_main(argv: list[str]) -> int:
    """On the GPU host: fetch, then plan -> run -> import until nothing is pending; write; pack the text results."""
    ap = argparse.ArgumentParser(prog="serve.run_opb_gpu host")
    _add_selection(ap)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--name", required=True)
    ap.add_argument("--vllm", default="vllm", help="the vllm executable (its own venv)")
    ap.add_argument("--out", type=Path, required=True, help="the results archive")
    ap.add_argument("--seed", type=Path, help="answers of an earlier run, imported before the first pass")
    ap.add_argument("--max-passes", type=int, default=MAX_PASSES)
    ap.add_argument("--run-deadline-min", type=float, default=600.0, help="no new pass or model after this")
    ap.add_argument("--workers", type=int, default=0, help="plan/write workers (0: from the CPUs and RAM)")
    ap.add_argument("--rtx5090-pair", action="store_true")
    args = ap.parse_args(argv)

    from huggingface_hub import snapshot_download

    from docparse.fixes.layout import ocria_code_dir
    from docparse.models.cache import Cache
    from docparse.models.manifest import read_manifest
    from evalkit import paths
    from evalkit.external import omni_parse_bench as opb
    from serve.run_manifest import import_results, run_manifest

    code_dir = ocria_code_dir()
    if not (code_dir / "ocria_grounding" / "layout.py").exists():
        snapshot_download(
            MODELS["OCRia-1"].repo,
            revision=code_dir.name,
            allow_patterns=["ocria_grounding/**"],
            local_dir=str(code_dir),
        )

    deadline = time.monotonic() + 60 * args.run_deadline_min
    sel = _selection_args(args)
    harness = [sys.executable, "-m", "evalkit.external.omni_parse_bench"]
    named = ["--config", args.config, "--name", args.name]
    gpu_name, gpu_gb = gpu_info()
    if args.rtx5090_pair:
        cards = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], text=True
        ).splitlines()
        if len(cards) != 2 or any("5090" not in card or int(card.split(",")[-1]) < 30 * 1024 for card in cards):
            raise SystemExit(f"OPB-FAILED expected two RTX 5090s, got {cards}")
        gpu_name = f"2x {gpu_name}"
    workers = args.workers or host_workers()
    print(f"OPB-HOST gpu {gpu_name} ({gpu_gb:.0f} GB), {workers} plan workers", flush=True)
    if subprocess.run([*harness, "fetch", *sel]).returncode:
        raise SystemExit("OPB-FAILED fetch")
    base = opb.run_dir(args.name)
    cache = Cache(paths.cache_dir())
    if args.seed:
        print(f"OPB-SEED {import_answers(args.seed, cache)} answers imported from {args.seed}", flush=True)
    pool = WarmPool(args.vllm, gpu_name, gpu_gb, base / "logs", pair=args.rtx5090_pair)
    summary: dict[str, Any] = {"gpu": gpu_name, "gpu_gb": round(gpu_gb), "workers": workers, "passes": [],
                               "deferred": {}, "finished": False}  # fmt: skip
    pending: list[str] = []
    try:
        for n in range(1, args.max_passes + 1):
            t0 = time.monotonic()
            scope = ["--only", ",".join(pending)] if pending else sel
            (base / "plan.json").unlink(missing_ok=True)  # a plan that dies must not leave the last pass's behind
            subprocess.run([*harness, "plan", *named, *scope, "--blobs", "--no-lookahead", "--workers", str(workers)])
            if not (base / "plan.json").exists():
                raise RuntimeError(f"plan of pass {n} wrote no plan.json")
            plan = json.loads((base / "plan.json").read_text(encoding="utf-8"))
            shutil.copy(base / "plan.json", base / f"plan.pass{n}.json")
            pending = sorted(pid for pid, p in plan["per_page"].items() if p["pending"])
            plan_s = time.monotonic() - t0
            entry = {"pass": n, "planned": plan["pages"], "pending": len(pending), "errors": len(plan["errors"]),
                     "plan_s": round(plan_s), "next_pass": plan["next_pass"], "runners": {}}  # fmt: skip
            summary["passes"].append(entry)
            per_page = plan_s * workers / max(1, plan["pages"])
            print(f"OPB-PASS {n}: {plan['pages']} pages planned in {plan_s:.0f} s ({per_page:.1f} s a page and "
                  f"worker), {len(pending)} pending, next {plan['next_pass']}", flush=True)  # fmt: skip
            if not plan["next_pass"]:
                break
            added_pass = 0
            for runner, mdir in split_by_runner(base, n).items():
                calls = [c for c, _ in read_manifest(mdir)]
                if not pool.fits(runner):
                    summary["deferred"][runner] = len(calls)
                    print(f"OPB-DEFERRED {runner}: {len(calls)} calls need a card of "
                          f"{MODELS[RUNNERS[runner]].min_gpu_gb} GB or more", flush=True)  # fmt: skip
                    continue
                if time.monotonic() > deadline:
                    entry["runners"][runner] = {"skipped": "deadline"}
                    continue
                try:
                    executor, inflight = pool.executor(runner, calls)
                    try:
                        stats = run_manifest(mdir, mdir / "results.jsonl", executor, max_workers=inflight)
                    finally:
                        del executor  # release the last attention closure before vLLM allocates GPU memory
                    added = import_results(mdir, mdir / "results.jsonl", cache)
                except Exception as exc:  # one model failing must not lose the others' answers
                    entry["runners"][runner] = {"error": f"{type(exc).__name__}: {exc}"[:500]}
                    print(f"OPB-RUNNER-FAILED {runner}: {type(exc).__name__}: {exc}"[:800], flush=True)
                    continue
                added_pass += added
                entry["runners"][runner] = {"calls": stats.total, "answered": stats.done + stats.skipped,
                                            "failed": stats.failed, "seconds": round(stats.seconds),
                                            "new": added}  # fmt: skip
                print(f"OPB-RUNNER {runner}: {stats.done + stats.skipped}/{stats.total} answered, {stats.failed} "
                      f"failed, {added} new in the cache, {stats.seconds:.0f} s", flush=True)  # fmt: skip
            if added_pass:
                try:
                    checkpoint(base, args.out, summary)
                    print(f"OPB-CHECKPOINT pass {n}", flush=True)
                except (OSError, tarfile.TarError) as exc:
                    print(f"OPB-CHECKPOINT-FAILED pass {n}: {exc}", flush=True)
            else:
                print(f"OPB-STALLED pass {n} added no answer (deferred: {summary['deferred']})", flush=True)
                break
            if time.monotonic() > deadline:
                print("OPB-DEADLINE reached: no further pass", flush=True)
                break
    except Exception as exc:  # still write what is answered and send it back
        summary["loop_error"] = f"{type(exc).__name__}: {exc}"[:500]
        print(f"OPB-LOOP-FAILED {summary['loop_error']}", flush=True)
    finally:
        pool.close()  # the GPU is idle from here on: the write and the pack are CPU work
    write = subprocess.run([*harness, "write", *named, *sel, "--workers", str(workers)]).returncode
    summary["finished"] = write == 0 and not summary["deferred"] and "loop_error" not in summary
    checkpoint(base, args.out, summary)
    size = args.out.stat().st_size / 1e6
    print(f"OPB-{'FINISHED' if summary['finished'] else 'INCOMPLETE'} write exit {write}, deferred "
          f"{summary['deferred']}; results {args.out} ({size:.1f} MB)", flush=True)  # fmt: skip
    return 0 if summary["finished"] else 1


# ---------------------------------------------------------------------------------------------------- boot files

DISK_CHECK = r"""free_kib=$(df -Pk "__WORK__" | awk 'NR == 2 { print $4 }')
[[ "$free_kib" =~ ^[0-9]+$ ]] || fail "cannot measure free space in __WORK__"
(( free_kib >= 95 * 1024 * 1024 )) || fail "need 95 GiB free in __WORK__, have $((free_kib / 1024 / 1024)) GiB"
"""

HOST_SH = r"""#!/usr/bin/env bash
# Generated by serve/run_opb_gpu.py: the two environments, then the OmniParseBench loop on this GPU host.
set -u
WORK="__WORK__"
cd "$WORK"
say() { echo "OPB-BOOT $(date +%T) $*"; }
fail() { echo "OPB-BOOT-FAILED $*"; echo "OPB-BOOT-END 1"; exit 1; }
export PATH="$HOME/.local/bin:$PATH"
export UV_HTTP_TIMEOUT=180 UV_HTTP_RETRIES=5
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh > uv-install.log 2>&1 \
  || python3 -m pip install -q uv > uv-install.log 2>&1 || fail "uv"
tar -xJf bundle.tar.xz -C "$WORK" || fail "bundle"
# vLLM in a venv of its own (its torch and transformers pins), installed while the project syncs. uv's own Python
# builds carry Python.h, which triton needs at engine start. Each install has its own uv cache (lock timeouts).
( export UV_CACHE_DIR="$WORK/uv-cache-vllm"
  uv venv "$WORK/vllm-venv" --python 3.12 --python-preference only-managed -q \
  && uv pip install --python "$WORK/vllm-venv/bin/python" -q "vllm==__VLLM__" ninja pip && echo VLLM_INSTALLED
) > vllm-install.log 2>&1 &
VLLM_PID=$!
cd "$WORK/repo"
export UV_CACHE_DIR="$WORK/uv-cache-proj" UV_PROJECT_ENVIRONMENT="$WORK/proj-venv" UV_PYTHON_PREFERENCE=only-managed
uv sync --frozen --no-dev --group detect -q > "$WORK/proj-install.log" 2>&1 \
  || { tail -n 30 "$WORK/proj-install.log"; fail "project venv"; }
uv pip install --python "$WORK/proj-venv/bin/python" -q "transformers==__TRANSFORMERS__" \
  >> "$WORK/proj-install.log" 2>&1 || fail "transformers __TRANSFORMERS__ (the attention calls' runtime)"
wait $VLLM_PID
grep -q VLLM_INSTALLED "$WORK/vllm-install.log" || { tail -n 30 "$WORK/vllm-install.log"; fail "vllm venv"; }
NV="$WORK/vllm-venv/lib/python3.12/site-packages/nvidia/cu13"
if [ -d "$NV/lib" ]; then
  [ -e "$NV/lib64" ] || ln -s lib "$NV/lib64"
  for so in "$NV"/lib/lib*.so.*; do
    [ -e "$so" ] || continue
    plain="${so%%.so.*}.so"
    [ -e "$plain" ] || ln -s "$(basename "$so")" "$plain"
  done
  export CUDA_HOME="$NV" PATH="$NV/bin:$PATH"
fi
export CPATH="$("$WORK/vllm-venv/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')"
"$WORK/vllm-venv/bin/vllm" download-kernels > "$WORK/kernels.log" 2>&1 \
  || say "no FlashInfer kernels (slower, not wrong)"
say "environments ready: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
export DOCPARSE_DATA="$WORK/data" OMP_NUM_THREADS=1 HF_XET_HIGH_PERFORMANCE=1
"$WORK/proj-venv/bin/python" -u -m serve.run_opb_gpu host __HOST_ARGS__ \
  --vllm "$WORK/vllm-venv/bin/vllm" --out "$WORK/__RESULTS__"
echo "OPB-BOOT-END $?"
"""

COLAB_BOOT = r'''"""Generated by serve/run_opb_gpu.py. In the Colab kernel: unpack, arm the dead-man, run host.sh."""
import base64, subprocess, threading
from pathlib import Path

WORK = Path("__WORK__")
WORK.mkdir(parents=True, exist_ok=True)
(WORK / "bundle.tar.xz").write_bytes(base64.b64decode("__BUNDLE__"))
(WORK / "host.sh").write_bytes(base64.b64decode("__HOST_SH__"))


def _deadman():  # release the runtime even if the Mac never comes back for it
    print("OPB-DEADMAN: VM deadline reached, unassigning the runtime", flush=True)
    try:
        from google.colab import runtime
        runtime.unassign()
    except Exception as exc:
        print(f"OPB-DEADMAN: unassign failed: {exc}", flush=True)


_timer = threading.Timer(60 * __VM_DEADLINE__, _deadman)
_timer.daemon = True
_timer.start()
proc = subprocess.Popen(["bash", str(WORK / "host.sh")], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                        bufsize=1, cwd=str(WORK))
for line in proc.stdout:
    print(line, end="", flush=True)
print(f"OPB-RUNNER-EXIT {proc.wait()}", flush=True)
'''

# A plain Ubuntu 24.04 image: no NVIDIA driver, user riftuser with sudo. The steps that worked on CloudRift on
# 2026-12-02 and 2026-12-04 (HTTPS mirror, driver 595, the modprobe loop); an L40S node that gives the card no BAR0
# needs the PCI rescan of open91-gates' gate23_launcher, which this draft does not carry.
RIFT_BOOT_SH = r"""#!/usr/bin/env bash
# Generated by serve/run_opb_gpu.py --target cloudrift. Runs as riftuser on the rented VM.
set -u
say() { echo "OPB-BOOT $(date +%T) $*"; }
fail() { echo "OPB-BOOT-FAILED $*"; echo "OPB-BOOT-END 1"; exit 1; }
( sleep $((60 * __VM_DEADLINE__)); echo "OPB-DEADMAN powering off"; sudo shutdown -h now ) > /dev/null 2>&1 &
__DISK_CHECK__
APT="sudo DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a apt-get -o DPkg::Lock::Timeout=300 -o Acquire::Retries=3"
for M in https://mirrors.ocf.berkeley.edu/ubuntu https://mirror.math.princeton.edu/pub/ubuntu; do
  if curl -s -m 15 -o /dev/null "$M/dists/noble/InRelease"; then
    printf 'Types: deb\nURIs: %s/\nSuites: noble noble-updates noble-backports noble-security\n' "$M" \
      | sudo tee /etc/apt/sources.list.d/ubuntu.sources > /dev/null
    printf 'Components: main restricted universe multiverse\nSigned-By: %s\n' \
      /usr/share/keyrings/ubuntu-archive-keyring.gpg | sudo tee -a /etc/apt/sources.list.d/ubuntu.sources > /dev/null
    break
  fi
done
$APT update -q > apt.log 2>&1 && $APT install -y -q nvidia-driver-595-open git >> apt.log 2>&1 \
  || { tail -n 30 apt.log; fail "driver packages"; }
for i in $(seq 1 12); do
  sudo modprobe nvidia 2>/dev/null; sudo modprobe nvidia_uvm 2>/dev/null
  nvidia-smi > /dev/null 2>&1 && break
  sleep 5
done
nvidia-smi > /dev/null 2>&1 || fail "the GPU does not answer"
say "driver ready"
exec bash "__WORK__/host.sh"
"""


def _skip_caches(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
    parts = Path(info.name).parts
    return None if "__pycache__" in parts or info.name.endswith((".pyc", ".DS_Store")) else info


def answer_dirs(seeds: list[Path]) -> Iterator[Path]:
    for seed in seeds:
        for d in sorted(seed.iterdir()):
            if (d / "manifest.jsonl").is_file() and (d / "results.jsonl").is_file():
                yield d


def seed_counts(seeds: list[Path], page_ids: set[str]) -> Counter[str]:
    """Estimate reuse by page and prompt. The host still requires an exact model-call key."""
    counts: Counter[str] = Counter()
    seen: set[str] = set()
    for d in answer_dirs(seeds):
        ok = set()
        with (d / "results.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue  # interrupted run, as in run_manifest._read_results
                if row.get("ok"):
                    ok.add(row["key"])
        with (d / "manifest.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                if row["key"] in seen or row["key"] not in ok or row.get("meta", {}).get("page_id") not in page_ids:
                    continue
                seen.add(row["key"])
                prompt = row["call"]["prompt_id"]
                counts["qwen3.8" if prompt.startswith("qwen/") else prompt] += 1
    return counts


def build_bundle(dest: Path, seeds: list[Path] | None = None) -> Path:
    """The source the host runs (working tree, so uncommitted files go too) and the seed answers, as one tar.xz."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dest, "w:xz") as tf:
        for rel in BUNDLE:
            tf.add(ROOT / rel, arcname=f"repo/{rel}", filter=_skip_caches)
        # Multiple runs can have the same pass names. Keep each manifest paired with its own results.
        for i, d in enumerate(answer_dirs(seeds or [])):
            for filename in ("manifest.jsonl", "results.jsonl"):
                tf.add(d / filename, arcname=f"seed/{i}-{d.name}/{filename}", recursive=False)
    return dest


def host_args(args: argparse.Namespace, run_deadline: float, work: str) -> str:
    extra = [f"--seed {work}/seed"] if args.seed else []
    if getattr(args, "rtx5090_pair", False):
        extra.append("--rtx5090-pair")
    return " ".join([f"--name {args.name}", f"--config {args.config}", *_selection_args(args),
                     f"--max-passes {args.max_passes}", f"--run-deadline-min {run_deadline:.0f}", *extra])  # fmt: skip


def build_boot_files(args: argparse.Namespace, out: Path, run_deadline: float, vm_deadline: float) -> dict[str, Path]:
    """The only files sent to the GPU host: the bundle, host.sh, and the target's boot file."""
    work = WORK[args.target]
    bundle = build_bundle(out / "bundle.tar.xz", args.seed)
    host_sh = (HOST_SH.replace("__WORK__", work).replace("__VLLM__", VLLM_VERSION)
               .replace("__TRANSFORMERS__", ATTENTION_TRANSFORMERS).replace("__RESULTS__", RESULTS)
               .replace("__HOST_ARGS__", host_args(args, run_deadline, work)))  # fmt: skip
    files = {"bundle": bundle, "host.sh": out / "host.sh"}
    files["host.sh"].write_text(host_sh, encoding="utf-8")
    if args.target == "colab":
        boot = (COLAB_BOOT.replace("__WORK__", work).replace("__VM_DEADLINE__", repr(float(vm_deadline)))
                .replace("__BUNDLE__", base64.b64encode(bundle.read_bytes()).decode())
                .replace("__HOST_SH__", base64.b64encode(host_sh.encode()).decode()))  # fmt: skip
        compile(boot, "opb_colab_boot.py", "exec")
        files["boot"] = out / "opb_colab_boot.py"
    else:
        boot = RIFT_BOOT_SH.replace("__DISK_CHECK__", DISK_CHECK).replace("__WORK__", work)
        boot = boot.replace("__VM_DEADLINE__", str(int(vm_deadline)))
        files["boot"] = out / "rift_boot.sh"
    files["boot"].write_text(boot, encoding="utf-8")
    return files


# ---------------------------------------------------------------------------------------------------- targets


class Refused(RuntimeError):
    """The pre-flight said no: nothing was created."""


def _cli(tool: str) -> Callable[..., subprocess.CompletedProcess]:
    def run(*args: str, timeout: float = 120) -> subprocess.CompletedProcess:
        try:
            return subprocess.run([tool, *args], capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return subprocess.CompletedProcess([tool, *args], 124, "", f"{tool} timed out after {timeout:.0f} s")

    return run


def stream(cmd: list[str], log_path: Path, wall_s: float, popen: Callable = subprocess.Popen) -> bool:
    """Run `cmd`, copy its output to `log_path`, echo the marker lines, kill it at `wall_s`. True when the host
    reported every page written."""
    finished = False
    fired = threading.Event()
    proc = popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

    def kill() -> None:
        fired.set()
        proc.kill()

    timer = threading.Timer(wall_s, kill)
    timer.daemon = True
    timer.start()
    try:
        with log_path.open("a", encoding="utf-8") as fh:
            for line in proc.stdout:
                fh.write(line)
                fh.flush()
                if any(k in line for k in SHOWN):
                    print(line.rstrip()[:400], flush=True)
                finished = finished or "OPB-FINISHED" in line
    finally:
        timer.cancel()
        if proc.poll() is None:
            proc.kill()
        proc.wait()
    if fired.is_set():
        raise TimeoutError(f"the remote run passed the {wall_s / 60:.0f} min wall limit")
    return finished


class ColabTarget:
    """One Colab runtime of the default sign-in (the account with the compute units; never a keyring override)."""

    def __init__(self, session: str, gpus: list[str], files: dict[str, Path], log: Path, min_balance: float,
                 wall_s: float, cli: Callable | None = None, sleep: Callable = time.sleep):  # fmt: skip
        self.session, self.gpus, self.files, self.log, self.min_balance, self.wall_s = (
            session, gpus, files, log, min_balance, wall_s)  # fmt: skip
        self.cli, self.sleep, self.real_cli = cli or _cli("colab"), sleep, cli is None
        self.gpu = ""

    def usage(self) -> tuple[float | None, int | None]:
        out = self.cli("usage").stdout
        bal, act = re.search(r"balance:\s*([\d.]+)", out), re.search(r"Active assignments:\s*(\d+)", out)
        return (float(bal.group(1)) if bal else None, int(act.group(1)) if act else None)

    def preflight(self) -> None:
        if self.real_cli and shutil.which("colab") is None:
            raise Refused("the colab CLI is not on PATH")
        balance, active = self.usage()
        if balance is None or balance < self.min_balance:
            raise Refused(f"compute-unit balance {balance} is under {self.min_balance}")
        if active:
            raise Refused(f"{active} assignment(s) already active: `colab sessions`, then stop them")
        print(f"pre-flight: {balance} compute units, no active assignment", flush=True)

    def acquire(self) -> None:
        for g in self.gpus:  # "Service Unavailable" means none of that type is free
            r = self.cli("new", "-s", self.session, "--gpu", g, timeout=600)
            print(f"[colab new {g}] exit {r.returncode}: {' '.join((r.stdout + r.stderr).split())[-200:]}", flush=True)
            if r.returncode == 0:
                self.gpu = g
                return
            if self.usage()[1]:
                raise RuntimeError("colab new failed but an assignment is active")
        raise RuntimeError(f"no GPU of {self.gpus} could be assigned")

    def execute(self) -> bool:
        env = [e for k in ("HF_TOKEN",) if os.environ.get(k) for e in ("--env", f"{k}={os.environ[k]}")]
        cmd = ["colab", "exec", "-s", self.session, "--timeout", "900", *env, "-f", str(self.files["boot"])]
        return stream(cmd, self.log, self.wall_s)

    def fetch(self, dest: Path) -> bool:
        for attempt in range(1, 4):
            r = self.cli("download", "-s", self.session, f"{WORK['colab']}/{RESULTS}", str(dest), timeout=900)
            if r.returncode == 0 and dest.exists() and dest.stat().st_size:
                return True
            print(f"download attempt {attempt} failed: {(r.stderr or r.stdout).strip()[-300:]}", flush=True)
            self.sleep(10)
        return False

    def release(self, tries: int = 12, wait_s: float = 20.0) -> bool:
        for attempt in range(1, tries + 1):
            r = self.cli("stop", "-s", self.session, timeout=120)
            active = self.usage()[1]
            print(f"[release {attempt}/{tries}] colab stop exit {r.returncode}; active: {active}", flush=True)
            if active == 0:
                return True
            self.sleep(wait_s)
        return False

    def stuck_hint(self) -> str:
        return f"colab stop -s {self.session}   (then `colab usage` must show 0 active assignments)"


def parse_instance_types(text: str) -> list[dict]:
    """Rows of `rift instance-type list`: name, brand, variants, available, cents per hour (largest variant)."""
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5 or not all(re.fullmatch(r"\d+", x) for x in parts[-3:]):
            continue
        variants, available, cents = (int(x) for x in parts[-3:])
        rows.append({"name": parts[0], "brand": " ".join(parts[1:-3]), "variants": variants, "available": available,
                     "cents": cents})  # fmt: skip
    return rows


def pick_instance_type(rows: list[dict], max_usd: float, gpu: str) -> dict | None:
    """The cheapest free one-GPU type of `gpu` at or under `max_usd` an hour: {"type", "usd"}, or None."""
    best = None
    for row in rows:
        if gpu.lower() not in row["brand"].lower() or row["available"] < 1 or row["variants"] < 1:
            continue
        usd = row["cents"] / row["variants"] / 100
        if usd <= max_usd and (best is None or usd < best["usd"]):
            best = {"type": f"{row['name']}.1", "usd": round(usd, 4)}
    return best


def pick_5090_pair(max_usd: float) -> dict | None:
    """Check the two-card variant itself. The CLI only shows aggregate stock for an instance family."""
    body = {"version": "~upcoming", "data": {"selector": {"ByServiceAndLocation": {"services": ["vm"]}}}}
    req = urllib.request.Request(
        "https://api.cloudrift.ai/api/v1/instance-types/list",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=20) as response:
        types = json.load(response)["data"]["instance_types"]
    candidates = [
        {"type": v["name"], "usd": v["cost_per_hour"] / 100}
        for row in types
        if row["brand_short"] == "RTX 5090"
        for v in row["variants"]
        if v["gpu_count"] == 2 and v["available_nodes"] and 0 < v["cost_per_hour"] <= 100 * max_usd
    ]
    return min(candidates, key=lambda p: p["usd"], default=None)


def active_instances(listed: list[dict]) -> list[dict]:
    gone = ("inactive", "terminated", "deleted")
    return [i for i in listed if not i.get("resources_released") and str(i.get("status", "")).lower() not in gone]


def ssh_endpoint(info: dict) -> tuple[str, int] | None:
    """CloudRift uses a mapped SSH port on shared addresses and native port 22 on a ready public VM."""
    host = info.get("host_address")
    if not host:
        return None
    ports = {int(a): int(b) for a, b in (info.get("port_mappings") or [])}
    if 22 in ports:
        return host, ports[22]
    if not ports and info.get("status") == "Active" and any(vm.get("ready") for vm in info.get("virtual_machines", [])):
        return host, 22
    return None


def ssh_options(port: int, scp: bool = False) -> list[str]:
    return ["-P" if scp else "-p", str(port), "-i", str(Path.home() / ".ssh" / "id_ed25519"),
            "-o", "ConnectTimeout=30", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
            "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR", "-o", "ServerAliveInterval=15"]  # fmt: skip


class CloudRiftTarget:
    """One CloudRift GPU through the `rift` CLI: an RTX PRO 6000 (96 GB) within `max_usd`, else an L40S (48 GB)
    within `max_usd_l40s`. Powering the VM off does not stop the billing: only `rift instance terminate` does."""

    def __init__(self, session: str, files: dict[str, Path], log: Path, max_usd: float, max_usd_l40s: float,
                 wall_s: float, cli: Callable | None = None, sleep: Callable = time.sleep):  # fmt: skip
        self.session, self.files, self.log, self.max_usd, self.max_usd_l40s, self.wall_s = (
            session, files, log, max_usd, max_usd_l40s, wall_s)  # fmt: skip
        self.cli, self.sleep, self.real_cli = cli or _cli("rift"), sleep, cli is None
        self.instance_id: str | None = None
        self.pair = False
        self.addr: tuple[str, int] | None = None
        self.state = log.parent / "instance.json"
        self.local_checkpoint = log.with_suffix(".tar.gz")
        self.reconnect_until = 0.0  # extended only for a full run when the control API is unreachable

    def save_instance(self) -> None:
        """Only the information needed for manual recovery after a launcher crash. Never save credentials."""
        info = {"id": self.instance_id, "session": self.session, "ssh": self.addr, "log": str(self.log)}
        tmp = self.state.with_suffix(".tmp")
        tmp.write_text(json.dumps(info, indent=2), encoding="utf-8")
        tmp.replace(self.state)

    def instances(self) -> list[dict] | None:
        """`rift instance list --json`, or None when it failed (never read as "no instance")."""
        r = self.cli("instance", "list", "--json")
        try:
            data = json.loads(r.stdout) if r.returncode == 0 else None
        except json.JSONDecodeError:
            return None
        return data if isinstance(data, list) else None

    def preflight(self) -> None:
        missing = [t for t in ("rift", "ssh", "scp") if shutil.which(t) is None]
        if missing and self.real_cli:
            raise Refused(f"not on PATH: {missing}")
        listed = self.instances()
        if listed is None:
            raise Refused("`rift instance list --json` did not answer")
        if active_instances(listed):
            raise Refused(f"{len(active_instances(listed))} instance(s) already active: terminate them first")

    def acquire(self) -> None:
        if self.pair:
            pick = pick_5090_pair(self.max_usd)
        else:
            rows = parse_instance_types(self.cli("instance-type", "list").stdout)
            pick = pick_instance_type(rows, self.max_usd, "RTX PRO 6000") or pick_instance_type(
                rows, self.max_usd_l40s, "L40S"
            )
        if pick is None:
            raise RuntimeError("no free requested GPU configuration within the price caps")
        print(f"renting {pick['type']} at ${pick['usd']:.2f}/h", flush=True)
        r = self.cli("instance", "rent", "--instance-type", pick["type"], "--ssh-key", SSH_KEY_NAME,
                     "--with-public-ip", "--name", self.session, "--image", CLOUDRIFT_IMAGE, timeout=300)  # fmt: skip
        ids = re.findall(r"^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$", r.stdout, re.M)
        self.instance_id = ids[0] if ids else None
        if self.instance_id:
            self.save_instance()
        if r.returncode or not self.instance_id:
            raise RuntimeError(f"rent failed: {(r.stdout + r.stderr).strip()[-300:]}")
        for _ in range(60):  # the address and the port mapped to 22
            r = self.cli("instance", "inspect", self.instance_id, "--json")
            try:
                info = json.loads(r.stdout)
                self.addr = ssh_endpoint(info)
                if self.addr:
                    self.save_instance()
                    return
            except (ValueError, AttributeError):
                pass
            self.sleep(10)
        raise RuntimeError("the instance never showed an ssh address")

    def ssh(self, command: str, timeout: float = 90) -> subprocess.CompletedProcess:
        assert self.addr is not None
        host, port = self.addr
        try:
            # text=True translates bare CR to LF, making our line count disagree with remote tail -n.
            r = subprocess.run(["ssh", *ssh_options(port), f"riftuser@{host}", command], capture_output=True,
                               timeout=timeout)  # fmt: skip
            return subprocess.CompletedProcess(r.args, r.returncode, r.stdout.decode(errors="replace"),
                                               r.stderr.decode(errors="replace"))  # fmt: skip
        except subprocess.TimeoutExpired:
            return subprocess.CompletedProcess([], 124, "", "ssh timed out")

    def scp(self, src: str, dst: str, attempts: int = 4) -> bool:
        assert self.addr is not None
        for _ in range(attempts):
            try:
                r = subprocess.run(["scp", *ssh_options(self.addr[1], scp=True), src, dst], capture_output=True,
                                   text=True, timeout=900)  # fmt: skip
            except subprocess.TimeoutExpired:
                continue
            if r.returncode == 0:
                return True
            self.sleep(5)
        return False

    def execute(self) -> bool:
        assert self.addr is not None
        host = self.addr[0]
        for _ in range(30):
            if self.ssh("mkdir -p opb").returncode == 0:
                break
            self.sleep(10)
        for f in self.files.values():
            if not self.scp(str(f), f"riftuser@{host}:opb/{f.name}"):
                raise RuntimeError(f"upload of {f.name} failed")
        env = " ".join(f"{k}={shlex.quote(os.environ[k])}" for k in ("HF_TOKEN",) if os.environ.get(k))
        # Background only nohup. With 'cd ... && nohup ... &' a subshell holds the SSH pipes open
        # until the whole GPU job exits, so SSH times out even when startup succeeded.
        start = f"cd opb || exit 1; nohup env {env} bash rift_boot.sh > opb.log 2>&1 < /dev/null & echo $! > boot.pid"
        if self.ssh(start).returncode and self.ssh("test -s opb/boot.pid").returncode:
            raise RuntimeError("could not confirm remote start")
        return self.monitor()

    def monitor(self) -> bool:
        # The VM's clock keeps moving while the laptop is asleep.
        lines, finished, until = 0, False, time.time() + self.wall_s
        pending_copy = False
        with self.log.open("a", encoding="utf-8") as fh:
            while time.time() < until:
                r = self.ssh(f"tail -n +{lines + 1} opb/opb.log", timeout=60)
                if r.returncode == 0 and r.stdout:
                    for raw in r.stdout.split("\n")[:-1]:  # newline-terminated only; do not split on tqdm '\r'
                        lines += 1
                        line = raw.rsplit("\r", 1)[-1] + "\n"
                        fh.write(line)
                        if any(k in line for k in SHOWN):
                            print(line.rstrip()[:400], flush=True)
                        finished = finished or "OPB-FINISHED" in line
                        if line.startswith("OPB-CHECKPOINT pass "):
                            pending_copy = True
                        if "OPB-BOOT-END" in line:
                            return finished
                fh.flush()
                if pending_copy and r.returncode == 0 and self.download(self.local_checkpoint, attempts=1):
                    pending_copy = False
                    print(f"Saved checkpoint: {self.local_checkpoint}", flush=True)
                self.sleep(20)
        print(f"Remote wall limit reached ({self.wall_s / 60:.0f} min), retrieving the last archive", flush=True)
        return False

    def download(self, dest: Path, attempts: int = 4) -> bool:
        if not self.addr:
            return False
        tmp = dest.with_suffix(".part")
        try:
            if not self.scp(f"riftuser@{self.addr[0]}:opb/{RESULTS}", str(tmp), attempts):
                return False
            if not tmp.stat().st_size:
                return False
            tmp.replace(dest)
            return True
        finally:
            tmp.unlink(missing_ok=True)

    def fetch(self, dest: Path) -> bool:
        while not self.download(dest):
            if time.time() >= self.reconnect_until or self.instances() is not None:
                if not self.local_checkpoint.exists():
                    return False
                print("Final download failed. Using the last local checkpoint.", flush=True)
                self.local_checkpoint.replace(dest)
                return True
            self.sleep(30)
        self.local_checkpoint.unlink(missing_ok=True)
        return True

    def release(self, tries: int = 45, wait_s: float = 8.0) -> bool:
        """Terminate only our rental. Retain its id until the API confirms release."""
        attempt = 0
        while attempt < tries:
            attempt += 1
            listed = self.instances()
            active = active_instances(listed) if listed is not None else None
            if self.instance_id:
                targets = {self.instance_id}
                if active is not None and not any(i.get("id") == self.instance_id for i in active):
                    targets.clear()
            else:
                targets = {i["id"] for i in active or [] if i.get("instance_name") == self.session and i.get("id")}
            if active is not None and not targets:
                self.state.unlink(missing_ok=True)
                print(f"[terminate] rental released, {len(active)} active instances (check {attempt})", flush=True)
                return True
            for target in sorted(targets):
                r = self.cli("instance", "terminate", "-y", target, timeout=180)
                print(f"[terminate {attempt}/{tries}] {target}: exit {r.returncode}", flush=True)
            if listed is None and time.time() < self.reconnect_until:
                # A disconnected Mac cannot confirm termination. Keep retrying after Wi-Fi returns.
                attempt -= 1
                self.sleep(60)
            else:
                self.sleep(wait_s)
        return False

    def stuck_hint(self) -> str:
        return f"rift instance terminate -y {self.instance_id or '<id from `rift instance list`>'}"


def launch(target: Any, dest: Path) -> int:
    """Pre-flight, acquire, execute, fetch; the `finally` releases whenever acquire was reached, whatever happened.
    0: the results came back; 1: they did not; 2: the pre-flight refused; 3: the release was not confirmed."""

    def interrupted(signum, _frame):
        raise KeyboardInterrupt(f"signal {signum}")

    handled = (signal.SIGTERM, signal.SIGHUP)
    old = {s: signal.signal(s, interrupted) for s in handled}
    reached = False
    released = True
    rc = 1
    try:
        target.preflight()
        reached = True  # from here on something may exist that bills
        target.acquire()
        try:
            target.execute()
        finally:
            try:  # partial results are worth having too
                rc = 0 if target.fetch(dest) else 1
            except Exception as exc:
                print(f"fetch failed: {type(exc).__name__}: {exc}", flush=True)
    except Refused as exc:
        print(f"refusing to launch: {exc}", flush=True)
        rc = 2
    except KeyboardInterrupt as exc:
        print(f"interrupted: {exc}", flush=True)
        rc = 1
    except Exception as exc:
        print(f"launch failed: {type(exc).__name__}: {exc}", flush=True)
        rc = 1
    finally:
        if reached:
            quiet = {s: signal.signal(s, signal.SIG_IGN) for s in (signal.SIGINT, *handled)}
            try:
                released = bool(target.release())
            except Exception as exc:
                print(f"release raised {type(exc).__name__}: {exc}", flush=True)
                released = False
            finally:
                for s, h in quiet.items():
                    signal.signal(s, h)
            if not released:
                print(f"!!! THE GPU MAY STILL BE BILLING. Run: {target.stuck_hint()}", flush=True)
        for s, h in old.items():
            signal.signal(s, h)
    return rc if released else 3


# ---------------------------------------------------------------------------------------------------- the Mac


def _add_selection(ap: argparse.ArgumentParser) -> None:
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--sample", type=int, default=200, help="OPB's evenly spaced sample (rows.sample)")
    g.add_argument("--all", action="store_true", help="all 2,937 pages")


def selection_counts(sample: int, all_pages: bool) -> dict[str, int]:
    from evalkit.external import omni_parse_bench as opb

    rows = opb.select(opb.manifest(), 0 if all_pages else sample)

    def seen(suite: str) -> bool:
        return any(suite == s or (s.endswith("*") and suite.startswith(s[:-1])) for s in opb.SEEN_SUITES)

    return {"pages": len(rows), "pdf": sum(r["doc_path"].endswith(".pdf") for r in rows),
            "png": sum(r["doc_path"].endswith(".png") for r in rows),
            "blocks": sum("blocks" in r["outputs"] for r in rows),
            "seen": sum(seen(r["suite"]) for r in rows)}  # fmt: skip


def finish_locally(dest: Path, name: str, import_cache: bool) -> bool:
    """Unpack the results next to the run's other files and (optionally) put the answers in the Mac's cache.
    Returns whether the host reported every page written."""
    from evalkit.external import omni_parse_bench as opb

    base = opb.run_dir(name)
    with tarfile.open(dest, "r:gz") as tf:
        tf.extractall(base.parent, filter="data")
    summary = json.loads((base / "host_summary.json").read_text(encoding="utf-8"))
    if import_cache:
        from docparse.models.cache import Cache
        from evalkit import paths

        print(f"{import_answers(base / 'answers', Cache(paths.cache_dir()))} answers added to the Mac's cache")
    for p in summary["passes"]:
        print(f"  pass {p['pass']}: {p['planned']} planned, {p['pending']} pending, runners {p['runners']}")
    print(f"host: finished {summary['finished']}, deferred {summary['deferred']}")
    if summary["finished"]:
        print("next: OMP_NUM_THREADS=1 uv run --no-sync python -m evalkit.external.omni_parse_bench "
              f"grade --name {name}")  # fmt: skip
    else:
        print(f"partial run: keep the original seeds and add --seed {base / 'answers'} with a new run name")
    return bool(summary["finished"])


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["host"]:
        return host_main(argv[1:])
    ap = argparse.ArgumentParser(prog="serve.run_opb_gpu", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--target", choices=("colab", "cloudrift"), default="colab")
    _add_selection(ap)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--name", default="", help="run name (default opb-gpu-p<N> or opb-gpu-all)")
    ap.add_argument("--launch", action="store_true", help="really assign or rent the GPU")
    ap.add_argument("--dry-run", action="store_true", help="never launch, even with --launch")
    ap.add_argument("--gpus", default="A100", help="Colab GPU types to ask for, in order (A100, L4)")
    ap.add_argument("--min-balance", type=float, default=15.0, help="Colab: refuse under this many compute units")
    ap.add_argument("--rtx5090-pair", action="store_true", help="CloudRift only, rent a two-card RTX 5090 VM")
    ap.add_argument("--max-usd-per-hour", type=float, default=2.20, help="CloudRift RTX PRO 6000 or 5090 pair cap")
    ap.add_argument("--max-usd-per-hour-l40s", type=float, default=1.00, help="CloudRift L40S cap")
    ap.add_argument("--seed", type=Path, action="append", default=[], help="earlier run's answers/ (repeatable)")
    ap.add_argument("--max-passes", type=int, default=MAX_PASSES)
    ap.add_argument("--run-deadline-min", type=float, default=0.0, help="0: 1.5 times estimate, min 60 (600 for --all)")
    ap.add_argument("--vm-deadline-min", type=float, default=0.0, help="0: run deadline plus 30 (60 for --all)")
    ap.add_argument("--session", default="opb")
    ap.add_argument("--no-import", action="store_true", help="do not put the answers in the Mac's cache")
    args = ap.parse_args(argv)
    args.name = args.name or ("opb-gpu-all" if args.all else f"opb-gpu-p{args.sample}")
    for seed in args.seed:
        if not seed.is_dir() or not any(answer_dirs([seed])):
            ap.error(f"--seed {seed} must contain at least one manifest.jsonl and results.jsonl pair")
    if args.target == "colab":
        if args.rtx5090_pair:
            ap.error("--rtx5090-pair requires --target cloudrift")
        gpus = [g for g in args.gpus.split(",") if g]
    elif args.rtx5090_pair:
        gpus = ["2x RTX 5090"]
    else:
        caps = {"RTX PRO 6000": args.max_usd_per_hour, "L40S": args.max_usd_per_hour_l40s}
        gpus = [gpu for gpu, cap in caps.items() if cap > 0]
        if not gpus:
            ap.error("both CloudRift price caps are disabled")
    if not gpus or any(g not in GPUS for g in gpus):
        ap.error(f"--gpus must name some of {sorted(GPUS)}")

    from evalkit.external import omni_parse_bench as opb

    counts = selection_counts(args.sample, args.all)
    print(f"OmniParseBench {opb.REVISION[:7]}, {args.config}: {counts['pages']} pages ({counts['pdf']} PDF, "
          f"{counts['png']} PNG), {counts['blocks']} with layout tests, {counts['seen']} from known "
          "sources")  # fmt: skip
    plan_json = opb.run_dir(args.name) / "plan.json"
    if plan_json.exists():
        p = json.loads(plan_json.read_text(encoding="utf-8"))
        print(f"last plan ({plan_json}): ready {p['ready']}, pending {p['pending']}, next pass {p['next_pass']}")
    seeded = Counter()
    if args.seed:
        selected = opb.select(opb.manifest(), 0 if args.all else args.sample)
        seeded = seed_counts(args.seed, {row["page_id"] for row in selected})
        print(f"seed: {seeded.total()} unique successful calls on selected pages; reuse assumes matching call keys")
    ests = [estimate(counts["pages"], counts["blocks"], g, seeded) for g in gpus]
    print("calls: " + ", ".join(f"{k} {v}" for k, v in ests[0]["calls"].items()))
    for e in ests:
        print("\n".join("  " + ln for ln in format_estimate(e)))
    run_deadline = args.run_deadline_min or max(600 if args.all else 60, 1.5 * max(e["wall_min"] for e in ests))
    vm_deadline = args.vm_deadline_min or run_deadline + (60 if args.all else 30)
    if run_deadline <= 0 or vm_deadline <= run_deadline or args.max_passes < 1:
        ap.error("need positive passes and run deadline, and a later VM deadline")
    out = opb.run_dir(args.name) / "gpu"
    files = build_boot_files(args, out, run_deadline, vm_deadline)
    sizes = ", ".join(f"{p.name} {p.stat().st_size / 1e3:.0f} KB" for p in files.values())
    print(f"boot files (the only things sent): {sizes} in {out}; run deadline {run_deadline:.0f} min, "
          f"VM dead-man {vm_deadline:.0f} min")  # fmt: skip
    if args.dry_run or not args.launch:
        print("\nDry run: nothing was assigned or rented. Add --launch (without --dry-run) to run.")
        return 0

    log = out / f"launch_{time.strftime('%Y%m%d_%H%M%S')}.log"
    if args.target == "colab":
        target: Any = ColabTarget(args.session, gpus, files, log, args.min_balance, 60 * (vm_deadline + 10))
    else:
        # Leave time for a last fetch before the VM powers off, even if the boot marker never arrives.
        wall_s = 60 * (vm_deadline - min(5, (vm_deadline - run_deadline) / 2))
        target = CloudRiftTarget(args.session, files, log, args.max_usd_per_hour, args.max_usd_per_hour_l40s, wall_s)
        target.pair = args.rtx5090_pair
        if args.all:
            target.reconnect_until = time.time() + 60 * max(16 * 60, vm_deadline + 60)
    dest = out / RESULTS
    rc = launch(target, dest)
    if rc == 0:
        return 0 if finish_locally(dest, args.name, not args.no_import) else 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
