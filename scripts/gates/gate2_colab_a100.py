"""Gate 2 runner: hybrid chart measurement with Inkling-2-Mini. Runs ON the Colab VM (one A100-40GB), never
on the Mac.

    python gate2_colab_a100.py --manifest /content/gate2/vm_manifest.json --work-dir /content/gate2

One episode per chart crop, four layers:

    1. prime     the crop at 2048 px with calibrated ruler lines and numbered tags (gate2_chart_tools, CPU)
    2. measure   Inkling-2-Mini with one tool, `python`: a sandboxed session holding the crop's paths, words
                 and pixels. At most MAX_TURNS model turns, reasoning effort "low", a token cap per turn and a
                 repetition stopper on the stream.
    3. check     the measured points drawn back on the unprimed crop; one turn: do the crosshairs sit on marks?
    4. accept    only if the deterministic verifier passes (axis R^2 > 0.999, every series bound, 95% of the
                 points within 3 px of a real mark, values equal to the axis reading of their pixel), every
                 legend entry is a series, and the check turn agrees. Otherwise the chart takes the fallback:
                 FALLBACK_SAMPLES reads of the primed crop, per-cell MAD-filtered median.

The fallback read runs for every chart, accepted or not, so the scorer can also report it alone.

GPU use: one `vllm serve`; EPISODES_IN_FLIGHT episodes and their fallback reads are in flight from the first
second (tool calls are milliseconds of CPU between turns). Environment, weights and chart crops are prepared in
parallel threads. `results/gpu_util.csv` records utilisation every 5 s.

Output: results/episodes.jsonl (one row per chart crop), results/transcripts/, results/overlays/,
results/DONE.json, and gate2_results.tar.gz in the work directory.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import select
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
SERVED = "inkling"
EPISODES_IN_FLIGHT = 24
MAX_NUM_SEQS = 48
MAX_MODEL_LEN = 65536
MAX_TURNS = 6  # model turns of the measuring loop
TURN_MAX_TOKENS = 4096
CHECK_MAX_TOKENS = 1024
READ_MAX_TOKENS = 3072
EPISODE_MAX_OUTPUT_TOKENS = 20000
FALLBACK_SAMPLES = 5
REASONING_EFFORT = "low"
TOOL_IMAGE_SIDE = 1280  # images returned by a tool call are shrunk to this
TOOL_TIMEOUT_S = 20

# Installs: each entry is a list of alternatives, tried in order. All into the system Python with uv.
INSTALLS: list[list[list[str]]] = [
    [["uv", "pip", "install", "--system", "-q", "httpx", "pillow", "numpy", "pypdfium2", "huggingface_hub",
      "pytesseract"]],
    [  # the vLLM recipe for Inkling-2-Mini: vLLM 0.35 or later, which is a nightly wheel today
        ["uv", "pip", "install", "--system", "-U", "vllm", "--torch-backend=auto",
         "--extra-index-url", "https://wheels.vllm.ai/nightly"],
        ["uv", "pip", "install", "--system", "-U", "vllm", "--pre", "--torch-backend=auto",
         "--extra-index-url", "https://wheels.vllm.ai/nightly", "--index-strategy", "unsafe-best-match"],
    ],
]  # fmt: skip
APT_OCR = ["apt-get", "install", "-y", "-qq", "tesseract-ocr"]  # words on raster crops; optional
DSPARK = '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'
BASE_FLAGS = [
    "--tensor-parallel-size", "1", "--reasoning-parser", "inkling", "--enable-auto-tool-choice",
    "--tool-call-parser", "inkling", "--max-model-len", str(MAX_MODEL_LEN), "--max-num-seqs", str(MAX_NUM_SEQS),
    "--limit-mm-per-prompt", '{"image": 16}', "--gpu-memory-utilization", "0.92",
]  # fmt: skip
SERVE_FLAGS = [  # tried in order; the first is the recipe's tool-calling command plus an FP8 KV cache
    [*BASE_FLAGS, "--kv-cache-dtype", "fp8", "--speculative-config", DSPARK],
    [*BASE_FLAGS, "--kv-cache-dtype", "fp8"],
    BASE_FLAGS,
]

TOOL = {
    "type": "function",
    "function": {
        "name": "python",
        "description": "Run Python code in this chart's persistent session. Variables stay between calls. The "
        "value of the last expression and anything printed come back, with any image the code asked to show.",
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string", "description": "Python source to run"}},
            "required": ["code"],
        },
    },
}

SYSTEM = """You measure charts with code. You do not estimate values by eye.

You get one chart image. Helper marks are drawn on it and are NOT part of the chart: light blue ruler lines at \
calibrated axis values (each labelled with its value), magenta boxes tagged T<n> on tick labels (n is the word \
index) and orange boxes tagged L<n> on legend swatches.

You have one tool, `python`: a persistent session about this chart (numpy is `np`). Coordinates are pixels of the \
chart image, origin top-left, size WIDTH x HEIGHT. Functions:

  axes()      fitted axes, best first: {id, orient ("y": the value runs along y), ticks, values, pixels, fit};
              fit.to_value(pixel) and fit.to_pixel(value) convert; fit.ok means 3+ ticks and R^2 > 0.999
  legend()    legend swatches: {id, label, rgb, bbox}
  words(box=None, numeric=False)             text words: {i, text, bbox, value}
  paths(color=None, tol=40, kind=None, box=None)   vector marks: {i, kind "rect"|"line"|"poly", fill, stroke, bbox, n}
  path_points(i)                             an (n, 2) array of a path's points (a line's vertices are its data)
  color_at(x, y) / color_mask(rgb, tol=40, box=None) / profile(mask, axis="x")   pixels, for raster charts
  trace_line_columns(mask, xs, y_hint=None)  the y of one curve at each x, keeping its line through crossings
  fit_axis(pixels, values, scale="auto")     your own axis from tick positions you found (linear or log)
  crop(box, zoom=2.0)                        look closer at a region (the image comes back)
  overlay_markers(table)                     draw your points back on the chart and look at them
  submit(table)                              hand in the result; returns the verification
  give_up(reason)                            this chart cannot be measured this way (3D perspective, pie, no axis)

How to work:
1. Take the value axis from axes(). If none is ok, find the tick labels yourself and call fit_axis.
2. For each legend entry find its marks by colour: bars are "rect" paths (the value end is the edge away from the \
baseline), lines are "line" paths (use path_points), raster charts need color_mask and trace_line_columns.
3. Convert every mark's pixel to a value with the axis fit. Bind each mark to its category by position along the \
other axis (the category labels are words).
4. Build the table, call overlay_markers(table), then submit(table).

Table:
  {"title": str, "x_label": str, "y_label": str, "unit": str, "axis": "<axis id>" or fit.summary() of your own fit
   plus "orient", "series": [{"name": <legend label>, "color": [r, g, b],
   "points": [{"x": <category label or x value>, "value": <number>, "px": [x_pixel, y_pixel]}]}]}
"px" is the pixel you measured and "value" is the axis reading of that pixel. If the image holds several charts, \
submit a list with one table per chart.

Limits: at most {turns} tool calls in total. Keep code short, print little. If submit returns "pass": true, stop: \
do not re-check. If it returns false and calls remain, fix what "misses" names and submit again. When you are \
done, answer with the single word DONE."""

CHECK_PROMPT = """The image is a chart with measurement crosshairs drawn on it. Each crosshair is labelled \
"<series number>.<point number> <value>" and is meant to sit exactly on the data mark it measures: the top (or \
end) of a bar, a vertex or the centre of a line, a scatter point.

Series: {series}

Look at every crosshair. Answer in JSON: {{"all_on_marks": true or false, "off": ["<series>.<point>", ...], \
"missing_series": ["<name of a plotted series with no crosshairs>", ...]}}."""

READ_PROMPT = """Read this chart into data tables. The light blue lines are a ruler: each is labelled with the \
axis value at that position; use them to read values that are not printed. Magenta and orange boxes are helper \
tags, not part of the chart.

Answer in JSON: {"tables": [{"title": str, "x_label": str, "y_label": str, "unit": str, "categories": [str, ...], \
"series": [{"name": str, "values": [number or null, ...]}]}]}. One table per chart in the image. Each series has \
one value per category, in the order of "categories"."""

CHECK_SCHEMA = {
    "type": "object",
    "properties": {
        "all_on_marks": {"type": "boolean"},
        "off": {"type": "array", "items": {"type": "string"}},
        "missing_series": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["all_on_marks", "off", "missing_series"],
}
READ_SCHEMA = {
    "type": "object",
    "properties": {
        "tables": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "x_label": {"type": "string"},
                    "y_label": {"type": "string"},
                    "unit": {"type": "string"},
                    "categories": {"type": "array", "items": {"type": "string"}},
                    "series": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "values": {"type": "array", "items": {"type": ["number", "null"]}},
                            },
                            "required": ["name", "values"],
                        },
                    },
                },
                "required": ["title", "categories", "series"],
            },
        }
    },
    "required": ["tables"],
}

_print_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sh(cmd: list[str], log_path: Path, timeout: float = 1800) -> int:
    with log_path.open("ab") as fh:
        fh.write(("\n$ " + " ".join(cmd) + "\n").encode())
        fh.flush()
        try:
            return subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return 124


def tail(path: Path, n: int = 40) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
    except OSError:
        return ""


def safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text)


def gpu_query(fields: str) -> list[str]:
    out = subprocess.run(
        ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"], capture_output=True, text=True
    ).stdout.strip()
    return [x.strip() for x in out.splitlines()[0].split(",")] if out else []


class State:
    def __init__(self, work: Path, manifest: dict, deadline: float):
        self.work, self.manifest, self.deadline = work, manifest, deadline
        self.env = ""  # "ok" or the failure
        self.weights = ""  # the snapshot directory, or "ERROR: ..."
        self.charts = ""  # "ok" or the failure
        self.phase = "boot"
        self.counts = {"episodes": 0, "done": 0, "accepted": 0, "looped": 0, "reads": 0}
        self.tokens_out = 0
        self.stop = threading.Event()
        self.lock = threading.Lock()

    def left(self) -> float:
        return self.deadline - time.monotonic()


def monitor(state: State) -> None:
    """Every 5 s: GPU utilisation and memory to gpu_util.csv. Every 30 s: one status line."""
    with (state.work / "results" / "gpu_util.csv").open("a", encoding="utf-8") as fh:
        fh.write("unix,phase,util_pct,mem_used_mib\n")
        n = 0
        while not state.stop.wait(5):
            q = gpu_query("utilization.gpu,memory.used")
            if len(q) == 2:
                fh.write(f"{time.time():.0f},{state.phase},{q[0]},{q[1]}\n")
                fh.flush()
            n += 1
            if n % 6 == 0:
                c = state.counts
                weights = "ok" if state.weights and "ERROR" not in state.weights else state.weights[:10] or "-"
                log(
                    f"status phase={state.phase} gpu={q[0] if q else '?'}% vram={q[1] if len(q) > 1 else '?'}MiB "
                    f"env={state.env[:10] or '-'} weights={weights} charts={state.charts[:10] or '-'} "
                    f"episodes={c['done']}/{c['episodes']} accepted={c['accepted']} looped={c['looped']} "
                    f"reads={c['reads']} out_tokens={state.tokens_out} left={state.left() / 60:.0f}min"
                )


# --------------------------------------------------------------------------- preparation (parallel threads)


def build_env(state: State) -> None:
    logp = state.work / "logs" / "env.log"
    try:
        for alternatives in INSTALLS:
            if not any(sh(cmd, logp) == 0 for cmd in alternatives):
                raise RuntimeError(f"install failed: {' '.join(alternatives[-1][:6])} ...")
        ver = subprocess.run(
            [sys.executable, "-c", "import vllm, transformers as tf, torch; "
             "print(vllm.__version__, tf.__version__, torch.__version__, torch.version.cuda)"],
            capture_output=True, text=True,
        )  # fmt: skip
        (state.work / "results" / "versions.txt").write_text(ver.stdout + ver.stderr)
        if ver.returncode != 0:
            raise RuntimeError(f"import failed: {ver.stderr.strip()[-300:]}")
        log(f"env ready: vllm/transformers/torch/cuda = {ver.stdout.strip()}")
        state.env = "ok"
    except Exception as exc:
        state.env = f"ERROR: {exc}"
        log(f"env FAILED: {exc}\n{tail(logp, 25)}")


def download_weights(state: State) -> None:
    from huggingface_hub import snapshot_download

    m = state.manifest["model"]
    t0 = time.monotonic()
    try:
        state.weights = snapshot_download(m["repo"], revision=m["revision"], token=os.environ.get("HF_TOKEN") or None)
        log(f"weights ready in {time.monotonic() - t0:.0f}s: {state.weights}")
    except Exception as exc:
        state.weights = f"ERROR: {type(exc).__name__}: {str(exc)[:200]}"
        log(f"weights FAILED: {state.weights}")


def episode_dir(state: State, page_id: str, chart: int) -> Path:
    return state.work / "sessions" / f"{safe(page_id)}__{chart}"


def prepare_charts(state: State) -> None:
    """PDFs from the dataset repository, then one session folder per chart crop: crop.png, chart.json,
    primed.png. One thread: PDFium is not thread-safe."""
    try:
        import gate2_chart_tools as g2
        from huggingface_hub import snapshot_download

        if sh(APT_OCR, state.work / "logs" / "apt.log", timeout=300) != 0:
            log("tesseract did not install: raster crops without a text layer get no words")
        ds = state.manifest["dataset"]
        files = sorted({p["pdf"] for p in state.manifest["pages"]})
        root = Path(snapshot_download(ds["repo"], repo_type="dataset", revision=ds["revision"], allow_patterns=files))
        missing = [f for f in files if not (root / f).exists()]
        if missing:
            raise RuntimeError(f"{len(missing)} PDFs missing from the dataset snapshot, e.g. {missing[:3]}")
        n = raster = 0
        for p in state.manifest["pages"]:
            for c in p["charts"]:
                folder = episode_dir(state, p["id"], c["index"])
                if (folder / "primed.png").exists():
                    continue
                chart = g2.load_chart(root / p["pdf"], int(p.get("page", 0)), c["box"])
                if chart.source == "raster":
                    raster += 1
                    if not chart.words:
                        chart.words = g2.ocr_words(chart.image)
                chart.save(folder)
                g2.primed_image(chart).save(folder / "primed.png")
                n += 1
        log(f"charts ready: {n} crops prepared ({raster} raster)")
        state.charts = "ok"
    except Exception as exc:
        state.charts = f"ERROR: {type(exc).__name__}: {str(exc)[:200]}"
        log(f"charts FAILED: {state.charts}")


# --------------------------------------------------------------------------- the GPU


def free_gpu(server: subprocess.Popen | None) -> None:
    if server is not None and server.poll() is None:
        try:
            os.killpg(server.pid, signal.SIGTERM)
            server.wait(timeout=20)
        except ProcessLookupError:
            pass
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
        for pid in pids:
            try:
                os.kill(int(pid), signal.SIGKILL)
            except (ProcessLookupError, ValueError, PermissionError):
                pass
        used = gpu_query("memory.used")
        if not pids and used and int(used[0]) < 1000:
            return
        time.sleep(2)


def start_server(state: State, flags: list[str], logp: Path) -> subprocess.Popen | None:
    import httpx

    cmd = [shutil.which("vllm") or "vllm", "serve", state.weights, "--served-model-name", SERVED,
           "--port", str(PORT), *flags]  # fmt: skip
    log(f"starting  {' '.join(cmd)}")
    fh = logp.open("ab")
    fh.write(("\n$ " + " ".join(cmd) + "\n").encode())
    fh.flush()
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.monotonic()
    limit = min(1200.0, max(60.0, state.left() - 120))
    while time.monotonic() - t0 < limit:
        if proc.poll() is not None:
            log(f"vllm exited with code {proc.returncode} before it was ready\n{tail(logp, 30)}")
            return None
        try:
            if httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=5).status_code == 200:
                log(f"server ready in {time.monotonic() - t0:.0f}s (vram={gpu_query('memory.used')} MiB)")
                return proc
        except Exception:
            pass
        time.sleep(3)
    log(f"server not ready after {limit:.0f}s\n{tail(logp, 30)}")
    free_gpu(proc)
    return None


# --------------------------------------------------------------------------- one chat call


def data_url(image_bytes: bytes) -> dict:
    return {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64," + base64.b64encode(image_bytes).decode()},
    }


def png_bytes(path: Path, max_side: int | None = None) -> bytes:
    from PIL import Image

    if max_side is None:
        return path.read_bytes()
    with Image.open(path) as im:
        if max(im.size) > max_side:
            z = max_side / max(im.size)
            im = im.resize((max(1, round(im.width * z)), max(1, round(im.height * z))), Image.LANCZOS)
        buf = io.BytesIO()
        im.convert("RGB").save(buf, format="PNG")
        return buf.getvalue()


class Chat:
    """Streaming chat completions with a repetition stopper. `effort_style` is settled by `probe`."""

    def __init__(self):
        import httpx

        self.client = httpx.Client(
            base_url=f"http://127.0.0.1:{PORT}/v1",
            timeout=httpx.Timeout(600.0, connect=30.0),
            limits=httpx.Limits(max_connections=96, max_keepalive_connections=96),
        )
        self.effort_style = "both"

    def effort(self) -> dict:
        if self.effort_style == "both":
            return {
                "reasoning_effort": REASONING_EFFORT,
                "chat_template_kwargs": {"reasoning_effort": REASONING_EFFORT},
            }
        if self.effort_style == "kwargs":
            return {"chat_template_kwargs": {"reasoning_effort": REASONING_EFFORT}}
        return {"reasoning_effort": REASONING_EFFORT}

    def probe(self) -> dict:
        """Find the request shape this server accepts for the reasoning effort, and check that a tool call
        comes back parsed. Returns what it found (written to DONE.json)."""
        found: dict[str, Any] = {}
        messages = [{"role": "user", "content": "Call the python tool with the code `1 + 1`."}]
        for style in ("both", "kwargs", "field"):
            self.effort_style = style
            r = self.client.post("/chat/completions", json={
                "model": SERVED, "messages": messages, "tools": [TOOL], "tool_choice": "auto",
                "max_tokens": 512, "temperature": 0.0, **self.effort()})  # fmt: skip
            found[f"effort_{style}"] = r.status_code
            if r.status_code == 200:
                msg = r.json()["choices"][0]["message"]
                found["tool_call_parsed"] = bool(msg.get("tool_calls"))
                found["reasoning_field"] = next((k for k in ("reasoning_content", "reasoning") if msg.get(k)), None)
                found["usage"] = r.json().get("usage")
                break
            found[f"effort_{style}_error"] = r.text[:200]
        else:
            raise RuntimeError(f"no request shape accepted: {found}")
        found["effort_style"] = self.effort_style
        return found

    def stream(self, body: dict, stopper) -> dict:
        """One streamed completion. Returns content, reasoning, tool_calls, finish_reason, usage, stopped."""
        content: list[str] = []
        reasoning: list[str] = []
        calls: dict[int, dict] = {}
        finish = None
        usage: dict = {}
        stopped = None
        body = {**body, "model": SERVED, "stream": True, "stream_options": {"include_usage": True}}
        with self.client.stream("POST", "/chat/completions", json=body) as resp:
            if resp.status_code != 200:
                resp.read()
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
            for line in resp.iter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                chunk = json.loads(payload)
                usage = chunk.get("usage") or usage
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    finish = choice.get("finish_reason") or finish
                    text = ""
                    if delta.get("content"):
                        content.append(delta["content"])
                        text += delta["content"]
                    piece = delta.get("reasoning_content") or delta.get("reasoning")
                    if piece:
                        reasoning.append(piece)
                        text += piece
                    for tc in delta.get("tool_calls") or []:
                        slot = calls.setdefault(tc.get("index", 0), {"id": "", "name": "", "arguments": ""})
                        slot["id"] = tc.get("id") or slot["id"]
                        fn = tc.get("function") or {}
                        slot["name"] = fn.get("name") or slot["name"]
                        if fn.get("arguments"):
                            slot["arguments"] += fn["arguments"]
                            text += fn["arguments"]
                    if text and stopper is not None and stopper.feed(text):
                        stopped = stopper.reason
                        break
                if stopped:
                    break  # leaving the block closes the connection; the server aborts the generation
        return {
            "content": "".join(content),
            "reasoning": "".join(reasoning),
            "tool_calls": [calls[k] for k in sorted(calls)],
            "finish_reason": finish,
            "usage": usage,
            "stopped": stopped,
        }


# --------------------------------------------------------------------------- the sandbox


class Sandbox:
    """One `gate2_chart_tools.py --serve` process per episode: no network (unshare -n when the VM allows it,
    and sockets disabled inside), its own working directory, a timeout per call."""

    unshare: bool | None = None

    def __init__(self, folder: Path, tools_py: Path):
        self.folder, self.tools_py = folder, tools_py
        self.proc: subprocess.Popen | None = None
        self.restarts = 0

    def _start(self) -> None:
        if Sandbox.unshare is None:
            Sandbox.unshare = (
                shutil.which("unshare") is not None
                and subprocess.run(["unshare", "-n", "true"], capture_output=True).returncode == 0
            )
        cmd = [sys.executable, "-I", "-u", str(self.tools_py), "--serve", str(self.folder)]
        if Sandbox.unshare:
            cmd = ["unshare", "-n", *cmd]
        env = {"PATH": os.environ.get("PATH", ""), "HOME": str(self.folder), "OMP_NUM_THREADS": "1",
               "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}  # fmt: skip
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
            cwd=str(self.folder), env=env, start_new_session=True,
        )  # fmt: skip

    def run(self, code: str) -> dict:
        if self.proc is None or self.proc.poll() is not None:
            self._start()
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        try:
            self.proc.stdin.write(json.dumps({"code": code, "timeout": TOOL_TIMEOUT_S}) + "\n")
            self.proc.stdin.flush()
            ready, _, _ = select.select([self.proc.stdout], [], [], TOOL_TIMEOUT_S + 15)
            line = self.proc.stdout.readline() if ready else ""
        except (BrokenPipeError, OSError):
            line = ""
        if not line:
            self.close()
            self.restarts += 1
            return {"stdout": "", "error": "the session crashed or timed out and was restarted: variables are gone",
                    "images": [], "submitted": None, "verify": None, "gave_up": None}  # fmt: skip
        return json.loads(line)

    def close(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):  # already gone (macOS reports a dead group as EPERM)
                pass
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        self.proc = None


# --------------------------------------------------------------------------- one episode


def extract_code(turn: dict) -> tuple[str | None, str, str | None]:
    """(code, tool call id, problem). Falls back to a fenced block in the text when no tool call was parsed."""
    for call in turn["tool_calls"]:
        if call["name"] == "python":
            try:
                args = json.loads(call["arguments"] or "{}")
            except json.JSONDecodeError:
                return None, call["id"] or "call_0", "the tool arguments were not valid JSON"
            code = args.get("code") if isinstance(args, dict) else None
            if isinstance(code, str) and code.strip():
                return code, call["id"] or "call_0", None
            return None, call["id"] or "call_0", 'the tool needs {"code": "..."}'
    m = re.search(r"```(?:python)?\s*\n(.*?)```", turn["content"], flags=re.S)
    if m:
        return m.group(1), "", None
    return None, "", None


def legend_bound(legend: list[dict], tables: list[dict]) -> bool:
    def norm(s: Any) -> str:
        return re.sub(r"[^a-z0-9]+", "", str(s).lower())

    names = [norm(s.get("name", "")) for t in tables for s in t.get("series") or []]
    return all(any(norm(sw["label"]) in n or n in norm(sw["label"]) for n in names if n) for sw in legend)


def tool_result_text(res: dict, turns_left: int) -> str:
    parts = []
    if res["stdout"].strip():
        parts.append(res["stdout"].rstrip())
    if res["error"]:
        parts.append("ERROR: " + res["error"])
    if res["verify"] is not None:
        parts.append("submit -> " + json.dumps(res["verify"], default=str)[:1500])
    if res["images"]:
        parts.append(f"({len(res['images'])} image(s) follow)")
    parts.append(f"[tool calls left: {turns_left}]")
    return "\n".join(parts)


def measure(state: State, chat: Chat, folder: Path, tools_py: Path, row: dict, transcript: list) -> dict | None:
    """Layer 2. Returns the submitted {"tables": [...]} with its verification, or None."""
    import gate2_chart_tools as g2

    chart = g2.Chart.load(folder)
    hints = g2.ChartTools(chart).hints()
    row["source"] = hints["source"]
    row["legend"] = hints["legend"]
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM.replace("{turns}", str(MAX_TURNS))},
        {"role": "user", "content": [
            data_url((folder / "primed.png").read_bytes()),
            {"type": "text", "text": "The chart. What the session already knows:\n" + json.dumps(hints)},
        ]},
    ]  # fmt: skip
    box = Sandbox(folder, tools_py)
    best: dict | None = None
    seen_code: set[str] = set()
    out_tokens = 0
    try:
        for turn_no in range(1, MAX_TURNS + 1):
            if state.left() < 45 or out_tokens > EPISODE_MAX_OUTPUT_TOKENS:
                row["stop"] = "deadline" if state.left() < 45 else "token budget"
                break
            stopper = g2.LoopStopper(max_chars=4 * TURN_MAX_TOKENS)
            body = {"messages": messages, "tools": [TOOL], "tool_choice": "auto", "max_tokens": TURN_MAX_TOKENS,
                    "temperature": 0.2, **chat.effort()}  # fmt: skip
            turn = chat.stream(body, stopper)
            usage = turn["usage"] or {}
            out_tokens += int(usage.get("completion_tokens") or len(stopper.text) // 4)
            row["tokens_in"] = row.get("tokens_in", 0) + int(usage.get("prompt_tokens") or 0)
            row["turns"] = turn_no
            transcript.append({"turn": turn_no, "reasoning": turn["reasoning"][-3000:], "content": turn["content"],
                               "tool_calls": turn["tool_calls"], "finish": turn["finish_reason"],
                               "stopped": turn["stopped"]})  # fmt: skip
            if turn["stopped"]:
                row["looped"] = turn["stopped"]
                break
            code, call_id, problem = extract_code(turn)
            if code is None and problem is None:
                break  # a plain answer: the model is done
            assistant: dict[str, Any] = {"role": "assistant", "content": turn["content"] or ""}
            if call_id:
                assistant["tool_calls"] = [{"id": call_id, "type": "function", "function": {
                    "name": "python", "arguments": json.dumps({"code": code or ""})}}]  # fmt: skip
            messages.append(assistant)
            left = MAX_TURNS - turn_no
            if code is None:
                res = {"stdout": "", "error": problem, "images": [], "submitted": None, "verify": None, "gave_up": None}
            elif code in seen_code:
                row["looped"] = "same code twice"
                break
            else:
                seen_code.add(code)
                res = box.run(code)
                row["tool_calls"] = row.get("tool_calls", 0) + 1
            transcript.append({"tool": {k: res[k] for k in ("stdout", "error", "images", "verify", "gave_up")}})
            if res["gave_up"]:
                row["gave_up"] = res["gave_up"]
                break
            if res["submitted"] is not None:
                best = {"tables": res["submitted"]["tables"], "verify": res["verify"]}
                if res["verify"] and res["verify"].get("pass"):
                    break
            text = tool_result_text(res, left)
            if call_id:
                messages.append({"role": "tool", "tool_call_id": call_id, "content": text})
            else:
                messages.append({"role": "user", "content": "Result of your code:\n" + text})
            if res["images"]:
                messages.append({"role": "user", "content": [
                    {"type": "text", "text": "Image(s) from the last call:"},
                    *[data_url(png_bytes(folder / name, TOOL_IMAGE_SIDE)) for name in res["images"]],
                ]})  # fmt: skip
    finally:
        box.close()
        row["sandbox_restarts"] = box.restarts
        row["tokens_out"] = out_tokens
    return best


def check_overlay(state: State, chat: Chat, folder: Path, tables: list[dict], row: dict, key: str) -> dict:
    """Layer 3: the points drawn back on the unprimed crop, one turn."""
    import gate2_chart_tools as g2

    chart = g2.Chart.load(folder)
    merged = {"series": [s for t in tables for s in t.get("series") or []]}
    overlay = g2.overlay_markers(chart, merged)
    small = overlay.copy()
    small.thumbnail((1024, 1024))
    small.convert("RGB").save(state.work / "results" / "overlays" / f"{key}.jpg", quality=70)
    buf = io.BytesIO()
    overlay.save(buf, format="PNG")
    names = "; ".join(f"{i + 1} = {s.get('name', '')}" for i, s in enumerate(merged["series"]))
    turn = chat.stream({
        "messages": [{"role": "user", "content": [data_url(buf.getvalue()),
                                                  {"type": "text", "text": CHECK_PROMPT.format(series=names)}]}],
        "max_tokens": CHECK_MAX_TOKENS, "temperature": 0.0, **chat.effort(),
        "response_format": {"type": "json_schema", "json_schema": {"name": "check", "schema": CHECK_SCHEMA}},
    }, g2.LoopStopper(max_chars=4 * CHECK_MAX_TOKENS))  # fmt: skip
    row["tokens_out"] = row.get("tokens_out", 0) + int((turn["usage"] or {}).get("completion_tokens") or 0)
    try:
        answer = json.loads(turn["content"])
        return {"ok": bool(answer.get("all_on_marks")) and not answer.get("missing_series"), **answer}
    except (json.JSONDecodeError, AttributeError):
        return {"ok": False, "error": "no JSON answer", "raw": turn["content"][:300], "stopped": turn["stopped"]}


def fallback_read(state: State, chat: Chat, folder: Path) -> dict:
    """Layer 4: FALLBACK_SAMPLES independent reads of the primed crop, per-cell MAD-filtered median."""
    import gate2_chart_tools as g2

    r = chat.client.post("/chat/completions", json={
        "model": SERVED,
        "messages": [{"role": "user", "content": [data_url((folder / "primed.png").read_bytes()),
                                                  {"type": "text", "text": READ_PROMPT}]}],
        "n": FALLBACK_SAMPLES, "max_tokens": READ_MAX_TOKENS, "temperature": 0.7, **chat.effort(),
        "response_format": {"type": "json_schema", "json_schema": {"name": "tables", "schema": READ_SCHEMA}},
    })  # fmt: skip
    if r.status_code != 200:
        return {"ok": False, "error": f"HTTP {r.status_code}: {r.text[:200]}"}
    data = r.json()
    samples = []
    for choice in data["choices"]:
        try:
            samples.append(json.loads(choice["message"].get("content") or "")["tables"])
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
    tables, used = g2.ensemble_tables(samples)
    with state.lock:
        state.counts["reads"] += 1
        state.tokens_out += int((data.get("usage") or {}).get("completion_tokens") or 0)
    return {"ok": bool(tables), "tables": tables, "samples_parsed": len(samples), "samples_used": used,
            "tokens_out": (data.get("usage") or {}).get("completion_tokens")}  # fmt: skip


def run_episode(state: State, chat: Chat, tools_py: Path, page: dict, chart: dict) -> dict:
    key = f"{safe(page['id'])}__{chart['index']}"
    folder = episode_dir(state, page["id"], chart["index"])
    row: dict[str, Any] = {"key": key, "id": page["id"], "chart": chart["index"], "box": chart["box"],
                           "stratum": page["stratum"]}  # fmt: skip
    transcript: list = []
    t0 = time.monotonic()
    try:
        best = measure(state, chat, folder, tools_py, row, transcript)
        if best is None:
            row["status"] = "unmeasurable" if row.get("gave_up") else "looped" if row.get("looped") else "no_submit"
        else:
            row["tables"], row["verify"] = best["tables"], best["verify"]
            row["legend_bound"] = legend_bound(row.get("legend") or [], best["tables"])
            row["check"] = check_overlay(state, chat, folder, best["tables"], row, key)
            ok = bool(best["verify"] and best["verify"].get("pass")) and row["legend_bound"] and row["check"]["ok"]
            row["status"] = "accepted" if ok else "rejected"
        row["ok"] = True
    except Exception as exc:
        row.update(ok=False, status="error", error=f"{type(exc).__name__}: {str(exc)[:300]}")
    row["seconds"] = round(time.monotonic() - t0, 1)
    (state.work / "results" / "transcripts" / f"{key}.json").write_text(
        json.dumps(transcript, ensure_ascii=False, default=str), encoding="utf-8"
    )
    with state.lock:
        state.counts["done"] += 1
        state.counts["accepted"] += row["status"] == "accepted"
        state.counts["looped"] += bool(row.get("looped"))
        state.tokens_out += int(row.get("tokens_out") or 0)
    return row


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


def run_all(state: State, chat: Chat, tools_py: Path) -> dict:
    results = state.work / "results"
    todo = [(p, c) for p in state.manifest["pages"] for c in p["charts"]]
    ep_path, fb_path = results / "episodes.jsonl", results / "fallback.jsonl"
    ep_done, fb_done = done_keys(ep_path), done_keys(fb_path)
    state.counts["episodes"] = len(todo)
    state.counts["done"] = len(ep_done)

    def read_job(page: dict, chart: dict) -> dict:
        key = f"{safe(page['id'])}__{chart['index']}"
        try:
            res = fallback_read(state, chat, episode_dir(state, page["id"], chart["index"]))
        except Exception as exc:
            res = {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
        return {"key": key, "id": page["id"], "chart": chart["index"], "stratum": page["stratum"], **res}

    write = threading.Lock()
    # Episodes first in the queue, reads behind them: both kinds are in flight together once threads free up.
    with ep_path.open("a", encoding="utf-8") as ep_fh, fb_path.open("a", encoding="utf-8") as fb_fh, \
            ThreadPoolExecutor(max_workers=EPISODES_IN_FLIGHT + 8) as pool:  # fmt: skip
        futures = {}
        for p, c in todo:
            key = f"{safe(p['id'])}__{c['index']}"
            if key not in ep_done:
                futures[pool.submit(run_episode, state, chat, tools_py, p, c)] = ep_fh
            if key not in fb_done:
                futures[pool.submit(read_job, p, c)] = fb_fh
        for fut in as_completed(futures):
            with write:
                futures[fut].write(json.dumps(fut.result(), ensure_ascii=False, default=str) + "\n")
                futures[fut].flush()
            if state.left() < 30:
                for f in futures:
                    f.cancel()
                log("deadline reached: leaving the remaining episodes unanswered")
                break
    rows = [json.loads(x) for x in ep_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    status: dict[str, int] = {}
    for r in rows:
        status[r.get("status", "?")] = status.get(r.get("status", "?"), 0) + 1
    return {"episodes": len(todo), "rows": len(rows), "status": status,
            "looped": sum(1 for r in rows if r.get("looped")),
            "mean_turns": round(sum(r.get("turns", 0) for r in rows) / max(1, len(rows)), 2),
            "tokens_out": sum(int(r.get("tokens_out") or 0) for r in rows)}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, default=Path("/content/gate2"))
    ap.add_argument("--deadline-min", type=float, default=45.0, help="stop starting work after this many minutes")
    ap.add_argument("--limit", type=int, default=0, help="only the first N pages (a smoke run)")
    args = ap.parse_args(argv)

    if sys.platform != "linux" or shutil.which("nvidia-smi") is None:
        print("This runner is for the Colab GPU VM. It does nothing on a machine without an NVIDIA GPU.")
        return 2

    work = args.work_dir
    for sub in ("results/transcripts", "results/overlays", "logs", "sessions"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(work))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if args.limit:
        manifest["pages"] = manifest["pages"][: args.limit]
    state = State(work, manifest, time.monotonic() + 60 * args.deadline_min)
    gpu = gpu_query("name,memory.total")
    log(f"GPU: {gpu}")
    summary: dict[str, Any] = {"gpu": gpu, "model": manifest["model"]}
    server = None
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        threading.Thread(target=monitor, args=(state,), daemon=True).start()
        state.phase = "prepare"
        # The first install (this runner's own libraries) finishes before anything imports them; the vLLM
        # install, the weights and the chart crops then run side by side.
        if sh(INSTALLS[0][0], work / "logs" / "env.log") != 0:
            raise RuntimeError("could not install the runner's libraries")
        # Load everything the preparation threads use now: the vLLM install replaces libraries on disk, and a
        # thread importing one of them at that moment would fail.
        import gate2_chart_tools  # noqa: F401
        import pypdfium2.raw  # noqa: F401
        from huggingface_hub import snapshot_download  # noqa: F401
        from PIL import Image

        Image.init()
        threads = [threading.Thread(target=fn, args=(state,), daemon=True)
                   for fn in (build_env, download_weights, prepare_charts)]  # fmt: skip
        for t in threads:
            t.start()
        while not (state.env and state.weights and state.charts) and state.left() > 120:
            time.sleep(2)
        problems = [v for v in (state.env, state.weights, state.charts) if v.startswith("ERROR") or not v]
        if problems:
            raise RuntimeError(f"preparation failed: {problems[0] or 'not ready before the deadline'}")
        state.phase = "load"
        t0 = time.monotonic()
        for i, flags in enumerate(SERVE_FLAGS):
            free_gpu(None)
            server = start_server(state, flags, work / "logs" / "serve.log")
            if server is not None:
                summary["serve_flags"] = i
                break
        if server is None:
            raise RuntimeError("vllm did not start with any flag set (see serve.log.tail.txt)")
        summary["load_seconds"] = round(time.monotonic() - t0, 1)
        summary["vram_after_load_mib"] = gpu_query("memory.used")
        chat = Chat()
        summary["probe"] = chat.probe()
        log(f"probe: {json.dumps(summary['probe'])[:400]}")
        if not summary["probe"].get("tool_call_parsed"):
            log("WARNING: the probe's tool call was not parsed; episodes fall back to fenced code blocks")
        state.phase = "inference"
        t1 = time.monotonic()
        summary["run"] = run_all(state, chat, work / "gate2_chart_tools.py")
        summary["inference_seconds"] = round(time.monotonic() - t1, 1)
        summary["status"] = "ok"
    except Exception as exc:
        summary["status"] = f"failed: {type(exc).__name__}: {str(exc)[:400]}"
        log(f"GATE2 FAILED: {summary['status']}")
    finally:
        state.phase = "wrap-up"
        free_gpu(server)
        state.stop.set()
        results = work / "results"
        for name in sorted(p.name for p in (work / "logs").glob("*.log")):
            (results / f"{name}.tail.txt").write_text(tail(work / "logs" / name, 150), encoding="utf-8")
        summary["finished_unix"] = time.time()
        (results / "DONE.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
        out_tar = work / "gate2_results.tar.gz"
        with tarfile.open(out_tar, "w:gz") as tf:
            tf.add(results, arcname="gate2")
        log(f"results: {out_tar} ({out_tar.stat().st_size / 1e6:.1f} MB)")
        log("GATE2-SUMMARY " + json.dumps({k: summary.get(k) for k in ("status", "run", "serve_flags")}, default=str))
        log("GATE2-FINISHED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
