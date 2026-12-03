# open91 gates

Gate 0 is done; results are in `docs/results/2026-12-03-gate0-readiness.md`. Gate 1 is done (run on a Colab L4, every
model a KILL); results are in `docs/results/2026-12-03-gate1-bakeoff.md`. Gate 2 is built and **not launched**:
its audit notes are the last section of this file.

## Files

| File | Runs on | What it does |
|---|---|---|
| `gate0_audit.py` (+ `gate0_charts.py`, `gate0_tables.py`, `gate0_forms.py`, `common.py`) | Mac, one process, about 100 MB | Gate 0A / 0B / 0C and the results document |
| `gate1_build_manifest.py` → `gate1_manifest.json` | Mac, one process | Dev pages, slices, baseline scores, crop boxes from cached Heron detections, per-model counts |
| `otsl.py`, `test_otsl.py` | Mac and VM | OTSL (granite-vision and DocLang dialects) to rectangular HTML; 10 unit tests |
| `gate1_colab_l4.py` | Colab VM only | Builds environments, fetches PDFs and weights, runs the models one after another, writes JSONL |
| `gate1_launcher.py` | Mac (text only) | Dry run by default; with `--launch`: rent the L4, run, download, release in `finally` |
| `gate1_score_local.py` | Mac, one scorer worker | Scores one model at a time against the baseline of the same pages |

## Pages (dev fold only, 261 unique)

| Slice | Pages | Baseline mean (`open90_v6`) |
|---|---:|---:|
| `uneven_tables` (seed 42, from 160 pages with uneven rows) | 60 | 66.0 |
| `scanned_complex_headers` | 82 | 74.8 |
| `scanned_text` | 86 | 81.1 |
| `indic_hw_text` (39 `text_multilang` + 13 `text_handwritting`) | 52 | 71.8 |

- 5 pages are in both table slices and 14 in both text slices. Each is listed once with both tags and is run
  once per model.
- The pool of uneven-row pages is 160 by rule R1 of `gate0_tables.py`; the loss analysis counted 166. The
  60-page sample averages 66.0, below the pool's 70.3, so the blueprint's "go at 80" is a larger jump here.
- Only 7 of the 52 `indic_hw_text` pages are in an Indic script (the dataset's "multilang" group is mostly
  CJK, Cyrillic and Latin-script languages).

## Models

| Key | Model @ revision | Environment on the VM | Unique pages | Requests |
|---|---|---|---:|---:|
| `granite_vision` | `ibm-granite/granite-vision-5.0-4b` @ `3f33665` | system Python, `vllm==0.34.0` | 137 | 174 table crops |
| `firered_ocr` | `FireRedTeam/FireRed-OCR` @ `7bf5e9d` | same | 168 | 168 |
| `indic_altslate` | `altslate/indic-ocr-0.9b` @ `a163620` | same, `--trust-remote-code` | 52 | 1,006 text blocks |
| `mineru25_pro` | `opendatalab/MinerU2.5-Pro-2605-1.2B` @ `08aaea8` | venv, `mineru-vl-utils[vllm]` | 223 | 223 (two-step, inside the client) |
| `granite_docling` | `ibm-granite/granite-docling-v2-2b` @ `1a54253` | venv, vLLM nightly + `transformers==5.23.0` | 223 | 360 (223 full pages + 137 table-only) |
| `glm_ocr` (optional, `--also glm_ocr`) | `zai-org/GLM-OCR` @ `2e85a62` | system Python | 168 | 168 |
| `indic_bodhan` (not run) | `bodhan-ai/indic-ocr` @ `cd50d30` | n/a | 52 | n/a |

Run order: `granite_vision`, `firered_ocr`, `indic_altslate`, `mineru25_pro`, `granite_docling` (riskiest
environments last).

## What the model cards say, and what follows from it

- **FireRed vs GLM-OCR.** The repository is `FireRedTeam/FireRed-OCR` (`FireRed-OCR-2B` does not exist). It
  is a Qwen3-VL-2B fine-tune, the architecture our earlier Colab pilots already served on `vllm==0.34.0`, so
  it is the default. GLM-OCR's vLLM recipe still asks for a nightly wheel and transformers from source, so
  it is optional.
- **granite-docling-v2-2b needs its own environment.** The card (2026-11-23) installs a vLLM nightly with
  `transformers==5.23.0` and serves with `--model-impl transformers` plus MTP speculative decoding. The
  runner tries the card's flags, then the same without MTP. A nightly is not pinned: this is the model most
  likely to fail to start, and it runs last.
- **MinerU2.5-Pro.** The `mineru-vl-utils` README states vLLM `>=0.19.1,<0.31.0`, so it gets its own
  environment and its own resolver. Published MinerU2.5-Pro-2605 outputs for every benchmark page are
  already in the call cache (`published/mineru2605pro_vllm`), so this slice can also be scored with no GPU.
- **altslate/indic-ocr-0.9b reads printed text blocks, not pages, and not handwriting** (its card). It is
  given Heron text blocks in reading order. Expect movement on the 7 Indic pages only.
- **bodhan-ai/indic-ocr is gated** (licence click-through) and ships its own layout + OCR pipeline. This Mac
  has no Hugging Face token. It is not run. With `HF_TOKEN` set to an account that has accepted the licence,
  the runner saves its README and architecture notes so a runner can be written.
- **granite-vision-5.0-4b** takes table crops with the user text `<tables_otsl>`; the chat template expands
  the tag. Crops come from cached Heron table boxes (6 table pages have none and are sent whole).

## GPU use

- One `vllm serve` at a time, `--gpu-memory-utilization 0.90`, `--max-num-seqs 64`, 48 requests in flight
  from the first second. No serial warm-up.
- Weights are 8.0, 4.3, 1.9, 2.3 and 5.4 GB in bf16 (run order), each alone on the 24 GB card.
- Between models: the server's process group is killed, then every PID `nvidia-smi` still lists, then the
  run waits for memory under 1 GB.
- `results/gpu_util.csv` records utilisation and memory every 5 s with the phase and model, for the audit
  after the run.
- **Known idle time:** about 5 to 6 minutes at boot (pip install of vLLM, first weights), and each model's
  load. The system environment is installed before the download threads start, on purpose: pip replaces
  libraries those threads import. The two venvs build in the background from the first second.

## Estimate

About 41 minutes on the L4 by `gate1_launcher.py` (planning throughputs, not measured). At 2 CU/h that is
about 1.4 compute units; the runner stops starting work at 75 minutes and the VM unassigns itself at 100
minutes, so the ceiling is about 3.3 units. Balance on 2026-12-03: 171.68 units, no active assignment.

## Teardown

1. `finally` in the launcher: `colab stop`, retried for four minutes until `colab usage` shows no active
   assignment. Runs on success, error, Ctrl-C, SIGTERM and SIGHUP.
2. A timer in the boot file calls `google.colab.runtime.unassign()` after 100 minutes even if the Mac is
   asleep. This call is not tested from the CLI kernel; the launcher's `finally` is the primary guard.
3. The exec call has a wall limit of the run deadline plus 15 minutes.

## Scoring

Local, one model per call: `uv run python scripts/gates/gate1_score_local.py --model <key>`.

- Chosen over scoring on the VM because scoring is CPU work (the L4 would be billed idle) and the harness
  would be installed there untested.
- `--max_workers 1` is not enough on its own: the harness sets its per-document table fan-out from
  `os.cpu_count()`, which is 8 here. The scorer runs the harness with `os.cpu_count` patched to 1.
- That leaves two processes (the harness and its one worker). Importing the harness takes 162 MB per
  process (measured, import only). A watchdog kills the run if either passes 400 MB. Measured over the
  Gate 1 scoring runs: 182 to 227 MB in one process.

## Not verified here

Nothing in `gate1_colab_l4.py` has run on a GPU. Checked on the Mac: it parses, its embedded client scripts
parse, its request builder produces the manifest's counts with unique keys, and the boot file compiles.

## Gate 2 (hybrid chart measurement): audit before launch

Not launched. `gate2_launcher.py` is a dry run; `--launch` refuses unless `--audit-ok` is also given.

| File | Runs on | What it does |
|---|---|---|
| `gate2_build_manifest.py` → `gate2_manifest.json` | Mac, one process, 74 MB | 48 targeted + 20 control dev chart pages, chart boxes from cached Heron `picture` detections |
| `gate2_chart_tools.py`, `test_gate2_chart_tools.py` | Mac (tests) and VM | The model's tools, the primed image, the overlay, the verifier, the fallback ensemble, the loop stopper, the sandbox worker; 16 tests |
| `gate2_colab_a100.py`, `test_gate2_runner.py` | Colab VM only (tests on the Mac) | Environment, weights, crops, one `vllm serve`, the episodes; 6 tests of its GPU-free parts |
| `gate2_launcher.py` | Mac (text only) | Dry run; with `--launch --audit-ok`: rent an A100, run, download, release in `finally` |
| `gate2_score_local.py`, `test_gate2_score.py` | Mac, one scorer worker | Merges the new tables into the page Markdown and scores one variant per call; 6 tests |

### Pages (dev fold only)

Pool: 326 dev chart pages tagged `need_estimate`. Seed 42.

| Stratum | Pages (of pool) | Chart crops | Baseline mean |
|---|---:|---:|---:|
| `3d` (tag `3d_chart`) | 10 (65) | 11 | 61.5 |
| `multi_chart` (4+ charts) | 10 (13) | 26 | 76.5 |
| `raster` (under 8 vector marks in the chart boxes) | 12 (48) | 12 | 84.1 |
| `vector_line` (8+ marks, all charts line charts) | 16 (56) | 19 | 89.1 |
| **Targeted** | **48** | **68** | **79.5** |
| `control` (baseline 0.95 or more) | 20 (155) | 26 | 99.7 |

- 94 chart episodes in all. The reference file is read for the tags, the chart count and the chart type only.
- Vector or raster is decided inside the chart boxes. Gate 0A's page-level rule (60 paths on the page) also
  counts table rules around a chart that is itself an image, so the raster pool here is 48, not 139.
- On 4 of the 10 multi-chart pages Heron gives one box for all the charts (21 of 68 pages differ from the
  reference chart count). A crop with several charts submits a list of tables.
- Tools on the real crops (CPU, 92 of 94 crops checked): 52 are vector, 68 have a value axis with 3+ ticks at
  R² > 0.999, 50 have a legend found by geometry. Raster crops: 0 vector, 5 of 12 with a calibrated axis.

### Model and serving

`thinkingmachines/Inkling-2-Mini` @ `fcd43a4`, 20.2 GB on disk (mixed NVFP4 and MXFP8), Apache-2.0, not gated.

- **vLLM.** The vLLM recipe needs vLLM 0.35 or later, which today is a nightly wheel
  (`uv pip install -U vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly`). The
  nightlies are built for CUDA 13.2; whether the Colab A100 driver takes them is not known.
- **Flags** (the recipe's tool-calling command, plus limits): `--reasoning-parser inkling
  --enable-auto-tool-choice --tool-call-parser inkling --speculative-config {dspark, 7 tokens}
  --kv-cache-dtype fp8 --max-model-len 65536 --max-num-seqs 48`. Fallbacks: without DSpark, then without the FP8
  cache.
- **A100 fit is the main risk.** The recipe says Ampere is "supported, with BF16 expert activations" and lists
  no A100 among the verified GPUs (B200, GB200, B300, GB300, H100, H200, DGX Spark). The model card recommends
  32 GB or more. If the weights are expanded to BF16 at load (about 52 GB) it will not fit 40 GB. The runner
  then fails at load, within about 12 minutes, and tears down.
- **Reasoning effort.** The chat template reads `reasoning_effort` ("low" maps to 0.2). The card does not say
  how a request passes it, so the runner probes three request shapes at start and records which one worked.
- **Loops.** The card warns of long reasoning loops. Guards: effort `low`, 6 model turns, 4,096 tokens per
  turn, 20,000 output tokens per episode, a stream stopper (repeated unit, repeated line, length) that closes
  the connection, and a stop when the same code is sent twice.

### GPU use and estimate

- 24 episodes in flight plus the fallback reads (5 samples in one request) from the first second; tool calls
  are milliseconds of CPU on the VM between turns.
- vLLM install, the 20 GB download and the chart crops run in parallel threads. Known idle time: that
  preparation and the model load, about 9 minutes.
- Estimate: about 0.70M output tokens, 23 minutes on the A100, about 2.3 compute units at an assumed 6 CU/h.
  Throughput (800 tokens/s) and the CU rate are assumptions; the launcher prints the real rate once the
  runtime is up. Ceiling: runner deadline 45 minutes, VM dead-man 65 minutes, about 6.5 units.

### Acceptance rule (in code, no labels)

A measured table replaces the fallback only when all hold: the table's value axis has 3+ ticks at R² > 0.999;
no series is empty; 95% of the points lie within 3 px of a real mark of the series colour; every value equals
the axis reading of its own pixel to 1% of the axis range; every legend entry found is a series; and the
overlay check turn agrees. The fallback (5 ruler-primed reads, per-cell MAD-filtered median) runs for every
chart, so the scorer can report it alone.

### Not verified

- Nothing in `gate2_colab_a100.py` has run on a GPU. The Inkling tool-call format, the streamed field names
  and structured output with this model are untested.
- The sandbox is not a security boundary: `unshare -n` when the VM allows it, sockets disabled in the worker,
  a timeout per call. The code it runs comes from our own model.
- Tesseract words for raster crops are optional (apt on the VM); without them the model reads the ticks itself.

### Scoring (after the run)

`uv run python scripts/gates/gate2_score_local.py --variant <name>`, one variant per call, then `--report`.

- Variants: `baseline`, `roundtrip`, `hybrid` (the measured table when the episode was accepted, else the
  fallback read), `fallback_only`, `measured_only` (accepted pages only; every other page unchanged).
- A page takes new tables only when every one of its chart crops has one; otherwise it keeps the baseline
  Markdown. New tables replace the page's `<table>` blocks one for one when the counts match, else they all go
  where the first one was. Appending instead would score the better of the old and the new table.
- Same protections as the Gate 1 scorer: one worker, `os.cpu_count` patched to 1, a 400 MB watchdog, a lock.
- Checked on the Mac, 68 pages, 6 s and 181 MB per run: `baseline` reproduces the recorded baseline on every
  page (largest difference 0.000000); `roundtrip` (100 baseline tables parsed and written back) scores the
  same; synthetic fallback rows built from the baseline tables score 79.48 against 79.49.
- `--report` prints the per-stratum means and deltas of every scored variant, the accepted crops per stratum
  and the hybrid verdict (go: targeted +4.5 or more, at most 4 pages down by more than 0.02, control drop of
  at most 1.0, 50% of the targeted 2D crops accepted; kill: under +2.0).
