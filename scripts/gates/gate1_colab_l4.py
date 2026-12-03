"""Gate 1 bake-off runner. Runs ON the Colab VM (one L4, 24 GB), never on the Mac.

    python gate1_colab_l4.py --manifest /content/gate1/vm_manifest.json --work-dir /content/gate1

Nothing is uploaded from the Mac but this file, `otsl.py` and a small manifest (page ids, slices, crop boxes).
The VM fetches the benchmark PDFs from `llamaindex/ParseBench-2` at the pinned revision and renders every
input itself.

Order of work
    1. In the background, all at once: build the Python environments, download every model's weights (one
       after another, in run order), fetch the PDFs and render the page images.
    2. Models run one after another on the one GPU. A model starts as soon as its environment, weights and
       images are ready, so the GPU never waits for something it does not need.
    3. Each model: `vllm serve` from the local snapshot, then every request at once through a pool of
       CONCURRENCY threads (no serial warm-up). Each answer is appended to `results/<model>.jsonl` and
       flushed as it arrives. Then the server and every process on the GPU are killed and the run waits
       for the memory to be released before the next model loads.
    4. `gate1_results.tar.gz` and `DONE.json` are written last, after the answer counts are checked.

A model that fails (install, load, or requests) is recorded in `DONE.json` and the run moves on.

Model settings come from each model card (read 2026-12-03):
    granite-vision-5.0-4b   `vllm serve <model>` (vLLM >= 0.32), table crops, user text `<tables_otsl>` (the
                            chat template expands it), max_tokens 4096, temperature 0
    granite-docling-v2-2b   vLLM nightly + transformers 5.23.0, `--model-impl transformers`, MTP speculative
                            decoding, pages at 144 DPI, user text `<doclang>` / `<doclang> [<table>]`,
                            max_tokens 16384, skip_special_tokens false
    MinerU2.5-Pro-2605      `mineru-vl-utils[vllm]`, `--logits-processors mineru_vl_utils:MinerULogitsProcessor`,
                            `MinerUClient(backend="http-client").batch_two_step_extract`, `json2md`
    FireRed-OCR             Qwen3-VL-2B; the prompt of `conv_for_infer.py` in its GitHub repository, image
                            first, max_tokens 8192, temperature 0 (the card documents transformers only)
    GLM-OCR (optional)      image first then `Text Recognition:` / `Table Recognition:`, max_tokens 8192
    altslate/indic-ocr-0.9b `--trust-remote-code --max-model-len 8192`, text-block crops, user text `OCR:`,
                            max_tokens 2048, repetition_penalty 1.05 (printed text only, by its card)
    bodhan-ai/indic-ocr     gated (licence click-through). Never run here: with an HF token that has access
                            the runner saves its README and architecture notes, otherwise it records why not.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

PORT = 8000
SERVED = "gate1"
CONCURRENCY = 48  # requests in flight; the server batches up to MAX_NUM_SEQS
MAX_NUM_SEQS = 64
MAX_SIDE = 2400  # pixels: a rendered page is at most this on its long side
VLLM_MAIN = "vllm==0.34.0"  # the release the earlier Colab pilots ran on

FIRERED_PROMPT_URL = "https://raw.githubusercontent.com/FireRedTeam/FireRed-OCR/main/conv_for_infer.py"
FIRERED_FALLBACK = (
    "You are an AI assistant specialized in converting PDF images to Markdown format. Convert all text in the "
    "image to Markdown, keep the document structure, write formulas in LaTeX and tables in HTML (<table>...</table>), "
    "ignore figures, and output only the Markdown without any explanation."
)

ENVS: dict[str, dict[str, Any]] = {
    # the system Python of the Colab image, as in serve/colab_boot.py
    "main": {
        "venv": False,
        "installs": [
            [["uv", "pip", "install", "--system", "-q", VLLM_MAIN, "httpx", "pillow", "pypdfium2", "huggingface_hub"]],
            [["{py}", "-m", "pip", "install", "-q", VLLM_MAIN, "httpx", "pillow", "pypdfium2", "huggingface_hub"]],
        ],
    },
    "docling": {
        "venv": True,
        "installs": [
            [
                ["uv", "pip", "install", "--python", "{py}", "-U", "vllm", "--pre", "transformers==5.23.0",
                 "--extra-index-url", "https://wheels.vllm.ai/nightly"],
                ["uv", "pip", "install", "--python", "{py}", "docling-core", "httpx", "pillow"],
            ],
            [  # the same, letting uv compare versions across both indexes
                ["uv", "pip", "install", "--python", "{py}", "-U", "vllm", "--pre", "transformers==5.23.0",
                 "--extra-index-url", "https://wheels.vllm.ai/nightly", "--index-strategy", "unsafe-best-match"],
                ["uv", "pip", "install", "--python", "{py}", "docling-core", "httpx", "pillow"],
            ],
        ],
    },
    "mineru": {
        "venv": True,
        "installs": [
            [["uv", "pip", "install", "--python", "{py}", "-U", "mineru-vl-utils[vllm]", "pillow", "httpx"]],
        ],
    },
}  # fmt: skip

COMMON = ["--max-num-seqs", str(MAX_NUM_SEQS), "--limit-mm-per-prompt", '{"image": 1}']
# Per model: the `vllm serve` flag sets to try in order (the first is the card's), and the request settings.
JOBS: dict[str, dict[str, Any]] = {
    "granite_vision": {
        "serve": [
            [*COMMON, "--max-model-len", "16384", "--gpu-memory-utilization", "0.90"],
            [*COMMON, "--max-model-len", "12288", "--gpu-memory-utilization", "0.92", "--enforce-eager"],
        ],
        "dpi": 200,
        "max_tokens": 4096,
    },
    "firered_ocr": {
        "serve": [[*COMMON, "--max-model-len", "16384", "--gpu-memory-utilization", "0.90"]],
        "dpi": 200,
        "max_tokens": 8192,
    },
    "glm_ocr": {
        "serve": [
            [*COMMON, "--max-model-len", "16384", "--gpu-memory-utilization", "0.90"],
        ],
        "dpi": 200,
        "max_tokens": 8192,
    },
    "indic_altslate": {
        "serve": [[*COMMON, "--trust-remote-code", "--max-model-len", "8192", "--gpu-memory-utilization", "0.90"]],
        "dpi": 200,
        "max_tokens": 2048,
        "extra": {"repetition_penalty": 1.05},
    },
    "mineru25_pro": {
        "serve": [
            [*COMMON, "--logits-processors", "mineru_vl_utils:MinerULogitsProcessor",
             "--gpu-memory-utilization", "0.90"],
        ],
        "dpi": 200,
    },
    "granite_docling": {
        "serve": [
            [  # the card's command; --api-server-count is left at its default (the VM has 12 cores, not 32)
                "--model-impl", "transformers", "--max-model-len", "32768", "--max-num-batched-tokens", "16384",
                "--limit-mm-per-prompt", '{"image": 1}', "--max-num-seqs", str(MAX_NUM_SEQS),
                "--speculative-config", '{"method": "mtp", "num_speculative_tokens": 3}',
                "--gpu-memory-utilization", "0.90",
            ],
            [  # without speculative decoding (the card: MTP does not change the output)
                "--model-impl", "transformers", "--max-model-len", "32768", "--max-num-batched-tokens", "16384",
                "--limit-mm-per-prompt", '{"image": 1}', "--max-num-seqs", str(MAX_NUM_SEQS),
                "--gpu-memory-utilization", "0.90",
            ],
        ],
        "dpi": 144,
        "max_tokens": 16384,
        "extra": {"skip_special_tokens": False},
    },
}  # fmt: skip
RUN_ORDER = ["granite_vision", "firered_ocr", "glm_ocr", "indic_altslate", "mineru25_pro", "granite_docling"]
TABLE_SLICES = {"uneven_tables", "scanned_complex_headers"}

_print_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sh(cmd: list[str], log_path: Path, env: dict[str, str] | None = None, timeout: float = 1800) -> int:
    with log_path.open("ab") as fh:
        fh.write(("\n$ " + " ".join(cmd) + "\n").encode())
        fh.flush()
        try:
            return subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            return 124


def tail(path: Path, n: int = 40) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
    except OSError:
        return ""


# --------------------------------------------------------------------------- state shared with the helpers


class State:
    def __init__(self, work: Path, manifest: dict, deadline: float):
        self.work = work
        self.manifest = manifest
        self.deadline = deadline
        self.env_ready: dict[str, str] = {}  # env -> "ok" or the failure
        self.env_python: dict[str, str] = {}
        self.weights: dict[str, str] = {}  # model key -> local snapshot dir, or "ERROR: ..."
        self.images: dict[int, str] = {}  # dpi -> "ok" or the failure
        self.phase = "boot"
        self.current = ""
        self.done: dict[str, dict] = {}
        self.stop = threading.Event()

    def left(self) -> float:
        return self.deadline - time.monotonic()


def gpu_query(fields: str) -> list[str]:
    out = subprocess.run(
        ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"], capture_output=True, text=True
    ).stdout.strip()
    return [x.strip() for x in out.splitlines()[0].split(",")] if out else []


def monitor(state: State) -> None:
    """Every 5 s: GPU utilisation and memory to gpu_util.csv. Every 30 s: one status line (this also keeps
    `colab exec --timeout` from seeing a silent run)."""
    path = state.work / "results" / "gpu_util.csv"
    with path.open("a", encoding="utf-8") as fh:
        fh.write("unix,phase,job,util_pct,mem_used_mib\n")
        n = 0
        while not state.stop.wait(5):
            q = gpu_query("utilization.gpu,memory.used")
            if len(q) == 2:
                fh.write(f"{time.time():.0f},{state.phase},{state.current},{q[0]},{q[1]}\n")
                fh.flush()
            n += 1
            if n % 6 == 0:
                envs = " ".join(f"{k}={v[:12]}" for k, v in state.env_ready.items())
                log(
                    f"status phase={state.phase} job={state.current or '-'} gpu={q[0] if q else '?'}% "
                    f"vram={q[1] if len(q) > 1 else '?'}MiB envs[{envs}] weights={len(state.weights)} "
                    f"left={state.left() / 60:.0f}min"
                )


# --------------------------------------------------------------------------- background preparation


def build_env(state: State, name: str) -> None:
    spec = ENVS[name]
    logp = state.work / "logs" / f"env_{name}.log"
    env = {**os.environ, "UV_CACHE_DIR": str(state.work / "uv-cache" / name)}  # one cache each: no lock waits
    try:
        if spec["venv"]:
            py = state.work / "venvs" / name / "bin" / "python"
            if not py.exists():
                rc = sh(["uv", "venv", str(py.parents[1]), "--python", sys.executable, "--seed"], logp, env)
                if rc != 0:
                    raise RuntimeError(f"uv venv exit {rc}")
        else:
            py = Path(sys.executable)
        ok = False
        for attempt in spec["installs"]:
            ok = all(sh([a.replace("{py}", str(py)) for a in cmd], logp, env) == 0 for cmd in attempt)
            if ok:
                break
        if not ok:
            raise RuntimeError("every install attempt failed")
        state.env_python[name] = str(py)
        ver = subprocess.run(
            [
                str(py),
                "-c",
                "import vllm, transformers as tf, torch; print(vllm.__version__, tf.__version__, torch.__version__)",
            ],
            capture_output=True,
            text=True,
        )
        log(f"env {name} ready: vllm/transformers/torch = {ver.stdout.strip() or ver.stderr.strip()[-200:]}")
        (state.work / "results" / f"versions_{name}.txt").write_text(ver.stdout + ver.stderr)
        state.env_ready[name] = "ok" if ver.returncode == 0 else f"ERROR: import failed: {ver.stderr.strip()[-200:]}"
    except Exception as exc:
        state.env_ready[name] = f"ERROR: {exc}"
        log(f"env {name} FAILED: {exc}\n{tail(logp, 25)}")


def download_weights(state: State, order: list[str]) -> None:
    from huggingface_hub import snapshot_download

    models = {m["key"]: m for m in state.manifest["models"]}
    for key in order:
        m = models[key]
        t0 = time.monotonic()
        try:
            path = snapshot_download(m["repo"], revision=m["revision"], token=os.environ.get("HF_TOKEN") or None)
            state.weights[key] = path
            log(f"weights {key} ready in {time.monotonic() - t0:.0f}s: {path}")
        except Exception as exc:
            state.weights[key] = f"ERROR: {type(exc).__name__}: {str(exc)[:200]}"
            log(f"weights {key} FAILED: {state.weights[key]}")


def safe(example_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", example_id)


def page_png(state: State, example_id: str, dpi: int) -> Path:
    return state.work / "img" / str(dpi) / f"{safe(example_id)}.png"


def fetch_and_render(state: State, dpis: list[int]) -> None:
    """PDFs from the dataset repository, then one PNG per page and DPI. One thread only: PDFium is not
    thread-safe."""
    try:
        import pypdfium2 as pdfium
        from huggingface_hub import snapshot_download

        ds = state.manifest["dataset"]
        files = sorted({p["pdf"] for p in state.manifest["pages"]})
        root = Path(snapshot_download(ds["repo"], repo_type="dataset", revision=ds["revision"], allow_patterns=files))
        missing = [f for f in files if not (root / f).exists()]
        if missing:
            raise RuntimeError(f"{len(missing)} PDFs missing from the dataset snapshot, e.g. {missing[:3]}")
        log(f"dataset: {len(files)} PDFs fetched")
        for dpi in dpis:
            (state.work / "img" / str(dpi)).mkdir(parents=True, exist_ok=True)
            for p in state.manifest["pages"]:
                out = page_png(state, p["id"], dpi)
                if out.exists():
                    continue
                pdf = pdfium.PdfDocument(str(root / p["pdf"]))
                try:
                    page = pdf[int(p.get("page", 0))]
                    w, h = page.get_size()
                    scale = min(dpi / 72.0, MAX_SIDE / max(w, h))
                    image = page.render(scale=scale).to_pil().convert("RGB")
                    page.close()
                finally:
                    pdf.close()
                tmp = out.with_suffix(".tmp.png")
                image.save(tmp, format="PNG")
                tmp.rename(out)
            state.images[dpi] = "ok"
            log(f"images at {dpi} DPI ready ({len(state.manifest['pages'])} pages)")
    except Exception as exc:
        for dpi in dpis:
            state.images.setdefault(dpi, f"ERROR: {type(exc).__name__}: {str(exc)[:200]}")
        log(f"images FAILED: {exc}")


# --------------------------------------------------------------------------- requests


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def crop_png(path: Path, box: list[float] | None) -> bytes:
    from PIL import Image

    if box is None:
        return path.read_bytes()
    with Image.open(path) as im:
        w, h = im.size
        x0, y0, x1, y1 = box
        crop = im.crop((int(x0 * w), int(y0 * h), max(int(x0 * w) + 8, int(x1 * w)), max(int(y0 * h) + 8, int(y1 * h))))
        buf = io.BytesIO()
        crop.save(buf, format="PNG")
        return buf.getvalue()


def firered_prompt() -> str:
    """The exact prompt of the model's repository (the card does not print it)."""
    import ast
    import urllib.request

    try:
        src = urllib.request.urlopen(FIRERED_PROMPT_URL, timeout=30).read().decode("utf-8")
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "PROMPT" for t in node.targets):
                value = ast.literal_eval(node.value)
                if isinstance(value, str) and len(value) > 200:
                    return value
        raise ValueError("no PROMPT assignment found")
    except Exception as exc:
        log(f"firered: could not read the repository prompt ({exc}); using the short fallback")
        return FIRERED_FALLBACK


def build_requests(state: State, key: str) -> list[dict]:
    """One dict per request: key, id, variant, part, box (None: whole page), prompt."""
    model = next(m for m in state.manifest["models"] if m["key"] == key)
    want = set(model["slices"])
    pages = [p for p in state.manifest["pages"] if want & set(p["slices"])]
    out: list[dict] = []
    prompt_fr = firered_prompt() if key == "firered_ocr" else ""
    for p in pages:
        is_table = bool(TABLE_SLICES & set(p["slices"]))
        if key == "granite_vision":
            boxes = p.get("table_boxes") or [None]
            for i, box in enumerate(boxes):
                whole = box is None or (box[2] - box[0]) * (box[3] - box[1]) > 0.85
                out.append({"id": p["id"], "variant": "tables_otsl", "part": i, "box": None if whole else box,
                            "prompt": "<tables_otsl>"})  # fmt: skip
        elif key == "granite_docling":
            out.append({"id": p["id"], "variant": "doclang_full", "part": 0, "box": None, "prompt": "<doclang>"})
            if is_table:
                out.append({"id": p["id"], "variant": "doclang_table", "part": 0, "box": None,
                            "prompt": "<doclang> [<table>]"})  # fmt: skip
        elif key == "firered_ocr":
            out.append({"id": p["id"], "variant": "page", "part": 0, "box": None, "prompt": prompt_fr})
        elif key == "glm_ocr":
            crop_page = p["id"].startswith("complex_table_headers/")  # those pages are table crops already
            out.append({"id": p["id"], "variant": "table" if crop_page else "text", "part": 0, "box": None,
                        "prompt": "Table Recognition:" if crop_page else "Text Recognition:"})  # fmt: skip
        elif key == "indic_altslate":
            for i, box in enumerate(p.get("text_blocks") or [None]):
                out.append({"id": p["id"], "variant": "block", "part": i, "box": box, "prompt": "OCR:"})
        elif key == "mineru25_pro":
            out.append({"id": p["id"], "variant": "two_step", "part": 0, "box": None, "prompt": ""})
    for r in out:
        r["key"] = f"{key}|{r['variant']}|{r['id']}|{r['part']}"
    return out


def done_keys(path: Path) -> set[str]:
    keys: set[str] = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("ok"):
                keys.add(row["key"])
    return keys


def run_chat_requests(state: State, key: str, todo: list[dict], out_path: Path) -> tuple[int, int]:
    import httpx
    from PIL import Image

    spec = JOBS[key]
    dpi = spec["dpi"]
    client = httpx.Client(
        base_url=f"http://127.0.0.1:{PORT}/v1",
        timeout=900.0,
        limits=httpx.Limits(max_connections=CONCURRENCY + 8, max_keepalive_connections=CONCURRENCY + 8),
    )
    lock = threading.Lock()
    ok = failed = 0

    def one(req: dict) -> tuple[dict, dict | None, str | None]:
        png = crop_png(page_png(state, req["id"], dpi), req["box"])
        max_tokens = spec["max_tokens"]
        started = time.monotonic()
        err = "no attempt"
        for attempt in range(4):
            body = {
                "model": SERVED,
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64(png)}},
                    {"type": "text", "text": req["prompt"]},
                ]}],
                "temperature": 0.0,
                "max_tokens": max_tokens,
                **spec.get("extra", {}),
            }  # fmt: skip
            try:
                resp = client.post("/chat/completions", json=body)
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
                time.sleep(2)
                continue
            if resp.status_code == 400 and attempt < 3:
                # too long for the context: shrink the image and the answer budget, then retry
                err = f"HTTP 400: {resp.text[:200]}"
                with Image.open(io.BytesIO(png)) as im:
                    small = im.resize((max(32, int(im.width * 0.7)), max(32, int(im.height * 0.7))))
                    buf = io.BytesIO()
                    small.save(buf, format="PNG")
                    png = buf.getvalue()
                max_tokens = max(1024, max_tokens // 2)
                continue
            if resp.status_code != 200:
                err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                time.sleep(2)
                continue
            data = resp.json()
            choice = data["choices"][0]
            usage = data.get("usage") or {}
            return (
                req,
                {
                    "output": choice["message"].get("content") or "",
                    "finish_reason": choice.get("finish_reason"),
                    "tokens_in": usage.get("prompt_tokens"),
                    "tokens_out": usage.get("completion_tokens"),
                    "seconds": round(time.monotonic() - started, 2),
                    "attempts": attempt + 1,
                },
                None,
            )
        return req, None, err

    t0 = time.monotonic()
    with out_path.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        futures = [pool.submit(one, r) for r in todo]
        for fut in as_completed(futures):
            req, res, err = fut.result()
            row = {"job": key, "key": req["key"], "id": req["id"], "variant": req["variant"], "part": req["part"]}
            with lock:
                if res is None:
                    failed += 1
                    fh.write(json.dumps({**row, "ok": False, "error": err}, ensure_ascii=False) + "\n")
                else:
                    ok += 1
                    fh.write(json.dumps({**row, "ok": True, **res}, ensure_ascii=False) + "\n")
                fh.flush()
                n = ok + failed
                if n % 25 == 0 or n == len(todo):
                    log(f"  {key}: {n}/{len(todo)} answered ({failed} failed) in {time.monotonic() - t0:.0f}s")
            if state.left() < 60:
                log(f"  {key}: deadline reached, leaving {len(todo) - n} requests unanswered")
                for f in futures:
                    f.cancel()
                break
    client.close()
    return ok, failed


# Runs under the `mineru` environment's Python (it needs mineru_vl_utils).
MINERU_CLIENT = r"""
import dataclasses, inspect, json, sys, time
from PIL import Image
from mineru_vl_utils import MinerUClient
from mineru_vl_utils.post_process import json2md

todo_path, out_path, url, served, concurrency = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
todo = json.load(open(todo_path, encoding="utf-8"))
kwargs = {"backend": "http-client", "server_url": url}
params = inspect.signature(MinerUClient.__init__).parameters
if "model_name" in params:
    kwargs["model_name"] = served
if "max_concurrency" in params:
    kwargs["max_concurrency"] = concurrency
client = MinerUClient(**kwargs)

def plain(block):
    if dataclasses.is_dataclass(block):
        return dataclasses.asdict(block)
    if isinstance(block, dict):
        return dict(block)
    return {k: v for k, v in vars(block).items() if not k.startswith("_")}

t0 = time.monotonic()
with open(out_path, "a", encoding="utf-8") as fh:
    for start in range(0, len(todo), 64):
        chunk = todo[start : start + 64]
        images = [Image.open(r["image"]).convert("RGB") for r in chunk]
        try:
            results = client.batch_two_step_extract(images)
            errors = [None] * len(chunk)
        except Exception as exc:  # one bad page must not lose the chunk
            results, errors = [], []
            for im in images:
                try:
                    results.append(client.two_step_extract(im)); errors.append(None)
                except Exception as inner:
                    results.append(None); errors.append(f"{type(inner).__name__}: {inner}")
        for r, blocks, err in zip(chunk, results, errors):
            row = {"job": "mineru25_pro", "key": r["key"], "id": r["id"], "variant": r["variant"], "part": 0}
            if err is not None or blocks is None:
                row.update(ok=False, error=err or "no result")
            else:
                try:
                    md = json2md(blocks)
                except Exception as exc:
                    md = None
                    row["json2md_error"] = f"{type(exc).__name__}: {exc}"
                row.update(ok=True, markdown=md, blocks=[plain(b) for b in blocks])
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            fh.flush()
        n = min(start + 64, len(todo))
        print(f"  mineru25_pro: {n}/{len(todo)} pages in {time.monotonic() - t0:.0f}s", flush=True)
"""

# Runs under the `docling` environment's Python (it needs docling-core).
DOCLANG_CONVERT = r"""
import json, sys
from docling_core.transforms.deserializer.doclang import DocLangDocDeserializer

src, dst = sys.argv[1], sys.argv[2]
n = bad = 0
with open(src, encoding="utf-8") as fin, open(dst, "w", encoding="utf-8") as fout:
    for line in fin:
        row = json.loads(line)
        if row.get("ok"):
            n += 1
            try:
                doc = DocLangDocDeserializer().deserialize_str(row["output"])
                row["markdown"] = doc.export_to_markdown()
                row["html"] = doc.export_to_html()
            except Exception as exc:
                bad += 1
                row["convert_error"] = f"{type(exc).__name__}: {exc}"
        fout.write(json.dumps(row, ensure_ascii=False) + "\n")
print(f"  granite_docling: converted {n - bad}/{n} DocLang outputs with docling-core", flush=True)
"""


# --------------------------------------------------------------------------- the GPU


def free_gpu(server: subprocess.Popen | None) -> None:
    """Stop the server, kill whatever still holds the GPU, wait for the memory to come back."""
    if server is not None and server.poll() is None:
        try:
            os.killpg(server.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(server.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        pids = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True
        ).stdout.split()
        for pid in pids:  # engine workers can outlive the API server and keep the memory
            try:
                os.kill(int(pid), signal.SIGKILL)
            except (ProcessLookupError, ValueError, PermissionError):
                pass
        used = gpu_query("memory.used")
        if not pids and used and int(used[0]) < 1000:
            return
        time.sleep(2)
    log(f"WARNING: GPU memory not released after 90 s: {gpu_query('memory.used')} MiB")


def start_server(state: State, key: str, flags: list[str], logp: Path) -> subprocess.Popen | None:
    import httpx

    model = next(m for m in state.manifest["models"] if m["key"] == key)
    py = Path(state.env_python[model["env"]])
    exe = py.parent / "vllm"
    vllm = str(exe) if exe.exists() else (shutil.which("vllm") or "vllm")
    cmd = [vllm, "serve", state.weights[key], "--served-model-name", SERVED, "--port", str(PORT), *flags]
    log(f"{key}: starting  {' '.join(cmd)}")
    fh = logp.open("ab")
    fh.write(("\n$ " + " ".join(cmd) + "\n").encode())
    fh.flush()
    env = {**os.environ, "PATH": f"{py.parent}:{os.environ.get('PATH', '')}"}
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True, env=env)
    t0 = time.monotonic()
    limit = min(1200.0, max(60.0, state.left() - 120))
    while time.monotonic() - t0 < limit:
        if proc.poll() is not None:
            log(f"{key}: vllm exited with code {proc.returncode} before it was ready\n{tail(logp, 30)}")
            return None
        try:
            if httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=5).status_code == 200:
                root = httpx.get(f"http://127.0.0.1:{PORT}/v1/models", timeout=10).json()["data"][0].get("root")
                log(f"{key}: ready in {time.monotonic() - t0:.0f}s (root={root}, vram={gpu_query('memory.used')} MiB)")
                return proc
        except Exception:
            pass
        time.sleep(3)
    log(f"{key}: not ready after {limit:.0f}s\n{tail(logp, 30)}")
    free_gpu(proc)
    return None


def run_job(state: State, key: str) -> dict:
    results = state.work / "results"
    out_path = results / f"{key}.jsonl"
    requests = build_requests(state, key)
    todo = [r for r in requests if r["key"] not in done_keys(out_path)]
    info: dict[str, Any] = {"requests": len(requests), "skipped_done": len(requests) - len(todo)}
    if not todo:
        return {**info, "status": "ok", "ok": 0, "failed": 0}
    logp = state.work / "logs" / f"serve_{key}.log"
    server = None
    t0 = time.monotonic()
    try:
        for i, flags in enumerate(JOBS[key]["serve"]):
            free_gpu(None)
            server = start_server(state, key, flags, logp)
            if server is not None:
                info["serve_flags"] = i
                break
        if server is None:
            return {**info, "status": "failed: vllm did not start", "log_tail": tail(logp, 15)}
        info["load_seconds"] = round(time.monotonic() - t0, 1)
        state.phase = "inference"
        t1 = time.monotonic()
        if key == "mineru25_pro":
            dpi = JOBS[key]["dpi"]
            todo_path = state.work / "mineru_todo.json"
            todo_path.write_text(
                json.dumps([{**r, "image": str(page_png(state, r["id"], dpi))} for r in todo]), encoding="utf-8"
            )
            script = state.work / "mineru_client.py"
            script.write_text(MINERU_CLIENT, encoding="utf-8")
            py = state.env_python["mineru"]
            rc = subprocess.run(
                [py, str(script), str(todo_path), str(out_path), f"http://127.0.0.1:{PORT}", SERVED, str(CONCURRENCY)],
                timeout=max(60.0, state.left() - 60),
            ).returncode
            answered = done_keys(out_path)
            ok = sum(1 for r in todo if r["key"] in answered)
            failed = len(todo) - ok
            if rc != 0:
                info["client_exit"] = rc
        else:
            ok, failed = run_chat_requests(state, key, todo, out_path)
        info.update(ok=ok, failed=failed, inference_seconds=round(time.monotonic() - t1, 1))
        info["vram_used_mib_at_end"] = gpu_query("memory.used")
    except Exception as exc:
        info["status"] = f"failed: {type(exc).__name__}: {str(exc)[:300]}"
    finally:
        state.phase = "unload"
        free_gpu(server)
    if key == "granite_docling" and out_path.exists():
        script = state.work / "doclang_convert.py"
        script.write_text(DOCLANG_CONVERT, encoding="utf-8")
        conv = results / f"{key}.converted.jsonl"
        rc = subprocess.run([state.env_python["docling"], str(script), str(out_path), str(conv)]).returncode
        info["doclang_convert_exit"] = rc
    info.setdefault("status", "ok" if info.get("failed", 1) == 0 else f"partial: {info.get('failed')} requests failed")
    return info


def probe_bodhan(state: State) -> dict:
    """bodhan-ai/indic-ocr is gated and ships its own pipeline (layout + OCR weights, `indic_ocr.py`). Nothing
    is run. With a token that has access, its documents are saved so a runner can be written from them."""
    from huggingface_hub import HfApi, hf_hub_download

    model = next((m for m in state.manifest["models"] if m["key"] == "indic_bodhan"), None)
    if model is None:
        return {"status": "not in the manifest"}
    token = os.environ.get("HF_TOKEN") or None
    if not token:
        return {"status": "skipped: gated repository and no HF_TOKEN was passed"}
    try:
        HfApi(token=token).auth_check(model["repo"])
    except Exception as exc:
        return {
            "status": f"skipped: this token has no access ({type(exc).__name__}); accept the licence on the model page"
        }
    saved = []
    dest = state.work / "results" / "indic_bodhan_docs"
    dest.mkdir(parents=True, exist_ok=True)
    for name in (
        "README.md",
        "ARCHITECTURE.md",
        "TROUBLESHOOTING.md",
        "requirements.txt",
        "install.sh",
        "indic_ocr.py",
    ):
        try:
            p = hf_hub_download(model["repo"], name, revision=model["revision"], token=token)
            shutil.copy(p, dest / name)
            saved.append(name)
        except Exception:
            pass
    return {
        "status": "access ok; documents saved, no inference run (its pipeline needs its own runner)",
        "saved": saved,
    }


# --------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, default=Path("/content/gate1"))
    ap.add_argument("--only", default="", help="comma-separated model keys (default: every non-optional model)")
    ap.add_argument("--also", default="", help="comma-separated optional model keys to add (glm_ocr)")
    ap.add_argument("--deadline-min", type=float, default=75.0, help="stop starting work after this many minutes")
    args = ap.parse_args(argv)

    if sys.platform != "linux" or shutil.which("nvidia-smi") is None:
        print("This runner is for the Colab GPU VM. It does nothing on a machine without an NVIDIA GPU.")
        return 2

    work = args.work_dir
    for sub in ("results", "logs", "venvs", "img"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    state = State(work, manifest, time.monotonic() + 60 * args.deadline_min)
    gpu = gpu_query("name,memory.total")
    log(f"GPU: {gpu}")

    only = {s for s in args.only.split(",") if s}
    also = {s for s in args.also.split(",") if s}
    known = {m["key"]: m for m in manifest["models"]}
    selected = [
        k for k in RUN_ORDER if k in known and (k in only if only else (not known[k].get("optional") or k in also))
    ]
    log(f"models: {selected}")
    (work / "results" / "run_config.json").write_text(
        json.dumps({"gpu": gpu, "models": selected, "concurrency": CONCURRENCY, "max_num_seqs": MAX_NUM_SEQS}, indent=1)
    )

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    threading.Thread(target=monitor, args=(state,), daemon=True).start()

    state.phase = "prepare"
    envs = list(dict.fromkeys(known[k]["env"] for k in selected))
    dpis = sorted({JOBS[k]["dpi"] for k in selected})
    # The separate environments build in the background from the first second. The system environment is
    # installed here, before anything imports huggingface_hub, PIL or httpx: pip replaces those packages on
    # disk, and a thread importing them at that moment would fail.
    for e in envs:
        if ENVS[e]["venv"]:
            threading.Thread(target=build_env, args=(state, e), daemon=True).start()
    build_env(state, "main")  # also holds this runner's own libraries, whether or not a model uses it
    if state.env_ready.get("main") != "ok":
        log("the system environment failed to install; nothing can run")
    threading.Thread(target=download_weights, args=(state, selected), daemon=True).start()
    threading.Thread(target=fetch_and_render, args=(state, dpis), daemon=True).start()

    pending = list(selected)
    try:
        while pending and state.left() > 120:
            ready = None
            for key in list(pending):
                env, dpi = known[key]["env"], JOBS[key]["dpi"]
                problems = [
                    v for v in (state.env_ready.get(env), state.weights.get(key), state.images.get(dpi))
                    if isinstance(v, str) and v.startswith("ERROR")
                ]  # fmt: skip
                if problems:
                    state.done[key] = {"status": f"failed before start: {problems[0]}"}
                    pending.remove(key)
                    log(f"{key}: {state.done[key]['status']}")
                elif state.env_ready.get(env) == "ok" and key in state.weights and state.images.get(dpi) == "ok":
                    ready = key
                    break
            if ready is None:
                state.phase = "prepare"
                time.sleep(2)
                continue
            pending.remove(ready)
            state.current, state.phase = ready, "load"
            log(f"=== {ready} ===")
            state.done[ready] = run_job(state, ready)
            log(f"=== {ready} done: {json.dumps({k: v for k, v in state.done[ready].items() if k != 'log_tail'})}")
            state.current = ""
        for key in pending:
            state.done[key] = {"status": "not run: deadline reached"}
    finally:
        state.phase = "wrap-up"
        free_gpu(None)
        try:
            state.done["indic_bodhan"] = probe_bodhan(state)
        except Exception as exc:
            state.done["indic_bodhan"] = {"status": f"probe failed: {exc}"}
        state.stop.set()
        results = work / "results"
        for name in sorted(p.name for p in (work / "logs").glob("*.log")):
            (results / f"{name}.tail.txt").write_text(tail(work / "logs" / name, 120), encoding="utf-8")
        counts = {p.stem: len(done_keys(p)) for p in results.glob("*.jsonl") if ".converted" not in p.name}
        summary = {"jobs": state.done, "answers": counts, "gpu": gpu, "finished_unix": time.time()}
        (results / "DONE.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        out_tar = work / "gate1_results.tar.gz"
        with tarfile.open(out_tar, "w:gz") as tf:
            tf.add(results, arcname="gate1")
        log(f"results: {out_tar} ({out_tar.stat().st_size / 1e6:.1f} MB)")
        log(
            "GATE1-SUMMARY "
            + json.dumps({"answers": counts, "status": {k: v.get("status") for k, v in state.done.items()}})
        )
        log("GATE1-FINISHED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
