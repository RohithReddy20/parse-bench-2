# open91 gates

Gate 0 is done; results are in `docs/results/2026-12-03-gate0-readiness.md`. Gate 1 is done (run on a Colab L4, every
model a KILL); results are in `docs/results/2026-12-03-gate1-bakeoff.md`. Gate 2 passed its audit and is
launched with `gate2_launcher.py --launch --audit-ok` (Colab A100 only). Gate 3 passed its audit and is **not launched**.
No A100 was assigned on 2026-12-03 (six requests refused). `gate23_launcher.py` runs both gates on one server;
its notes are the last section of this file.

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

## Gate 3 (tables: render-back ranker and frozen-body header rewrite): audit before launch

Not launched. `gate3_launcher.py` is a dry run; `--launch` refuses unless `--audit-ok` is also given.

### Files

| File | Runs on | What it does |
|---|---|---|
| `gate3_render_table.py`, `test_gate3_render_table.py` | Mac and VM | HTML table to PNG with Pillow only: grid lines, grey bold header, open merges, wrapped text, hatched holes for uneven rows; 13 tests on the pixels |
| `gate3_build_manifest.py` → `gate3_manifest.json` | Mac, one process, 84 MB | Slice A and slice B pages, crop boxes, hashes of the candidate tables; `vm_payload` builds what the VM gets |
| `gate3_colab_a100.py`, `test_gate3_runner.py` | Colab VM only (pure parts tested on the Mac, 14 tests) | Ranker in both orders; header rewrite, deterministic checker, ranker rollback |
| `gate3_launcher.py` | Mac (text only) | Dry run by default; A100 only; same teardown as Gate 2 |

### Pages (dev fold only)

| Slice | Pages | Jobs | Baseline mean |
|---|---:|---:|---:|
| A: scanned complex headers, ours against `granite-vision-5.0-4b` (Gate 1 answers) | 82 | 82 rank units (75 single tables, 7 whole pages) | 74.75 |
| B targets: born-digital pages with the largest header loss | 40 | 104 tables | 72.71 |
| B controls: born-digital pages at 0.95 or more (seed 42) | 40 | 62 tables | 99.08 |

- Slice A needs no new reading: both candidates exist. The ceiling is known from Gate 1: 88.57 with a perfect
  choice per page, against 74.75 (ours) and 76.79 (always the other reading).
- Slice B targets are chosen with the scorer's own event labels for our baseline run (header loss = (1 - score)
  x the weighted share of header events), among pages whose body tokens are at least 90% in the text layer.
  274 born-digital dev pages under 0.95 have a header event; their header loss adds up to 1.0 point of the
  dev table mean (1,398 pages). That is the most this rewrite can return on dev tables.
- 7 of the 40 targets carry a no-reference trigger of Gate 0B (uneven rows, flat header, side by side,
  repeated header). The other 33 were found through the score only: a production trigger for them does not
  exist yet.
- Crop boxes of slice B: where the table's own words sit in the text layer, joined with the Heron table box
  they overlap (110 tables); the Heron box by order (23); the whole page (33).
- Scores and event labels stay in the manifest. The VM payload holds ids, boxes and our own HTML tables.

### What the model is asked

- **Ranker** (`RANK_PROMPT`): the crop, then the two candidates drawn by `gate3_render_table.py`, labelled
  Candidate 1 and Candidate 2. JSON answer: problems of each and `better` = 1, 2 or same. Asked twice with the
  candidates swapped. A candidate is chosen only when both answers name it; anything else keeps the baseline.
- **Header rewrite** (`TREE_PROMPT`): the crop and our table as rows of text. JSON answer: how many of our
  leading rows are header rows, the new header rows (text, colspan, rowspan), and rows where the header is
  printed again.
- **Checker** (`check_header_tree`, no model). The answer is dropped unless: every header row covers exactly
  the body's columns; no header word is new (it must be in our header or in the crop's text layer); no word of
  our header is gone; every label's words sit over the columns it is given (column x-ranges from the body
  words in the text layer); a split is only at a row that repeats the header. The body rows are copied byte
  for byte under the new header.
- **Rollback**: a rewrite that passes the checker and changes something goes to the ranker against our
  original table. It is kept only if both orders prefer it.

### Checked on the Mac without a model

- Tests: 40 for Gate 3 and the combined run (78 with the earlier gates), `ruff` clean.
- The checker fed each of the 166 slice B tables its own header: 55 of 62 control tables pass, 5 cannot be
  checked (no body column could be located in the text layer), 1 is rejected on position (a false reject) and
  1 on header width. Of the 104 target tables 68 pass and 23 cannot be checked; 6 are rejected on position and
  5 on header width, which are header faults of ours, and 3 on other shape grounds.
- 28 of the 166 tables cannot be position-checked, so no rewrite of them can be accepted in this design.
- Dry run: boot file 267 KB (Gate 2: 47 KB), compiles; 82 rank units and 166 header tables.

### Estimate (unmeasured planning numbers)

About 330 ranking answers and 166 header answers, 0.30M output tokens: 6 minutes of inference after a
9-minute boot, about 15 minutes and 1.5 compute units at an assumed 6 CU/h. Deadlines: runner 40 minutes,
VM dead-man 60.

### Not verified, and the risks

- Nothing in `gate3_colab_a100.py` below the `# ---- VM` line has run. It shares Gate 2's unverified points:
  the vLLM nightly on Colab's driver, Inkling-2-Mini in 40 GB, the reasoning-effort request shape.
- The boot file is six times Gate 2's. `colab exec -f` has not been tried with a file this large.
- Fonts on the VM: DejaVu and Noto CJK are installed with apt; if that fails, Liberation or Pillow's built-in
  font is used and non-Latin cells are drawn as boxes.
- Image cost: every ranking request carries three images (crop at 1,600 px, two drawings up to 1,400 px wide).
  The token cost of images for this model is not known here.

### Scoring (after the run, on the Mac)

`uv run python scripts/gates/gate3_score_local.py --variant <name>`, one variant per call, then `--report`.

| Variant | Pages | What changes |
|---|---:|---|
| `baseline` | 162 | nothing: must reproduce the recorded baseline |
| `ranker` | 82 (slice A) | a unit takes the granite-vision reading only where both ranker orders chose it |
| `always_b` | 82 (slice A) | every unit takes the granite-vision reading |
| `header` | 80 (slice B) | a table is replaced by its accepted rewrite |
| `header_no_rollback` | 80 (slice B) | as `header`, plus the rewrites the ranker rolled back |

- A table-by-table unit replaces the page's table of the same index; a whole-page unit replaces all of the
  page's tables where the first one was. The rest of the page Markdown is kept.
- `--report`: per-group means and deltas (slice A, slice B targets, slice B controls), the ranker's choices and
  the header statuses, the slice A verdict on Gate 1's lines for that slice (go 81, kill 78), the better
  reading per page (from `baseline` and `always_b`), how often the ranker took the better one, and whether
  the slice B controls stay within 1.0 point. No go / kill line was set for slice B.
- Same protections as the other scorers: one worker, `os.cpu_count` patched to 1, a 400 MB watchdog, a lock.
- Checked on the Mac: 7 tests on the page assembly and the tables; `--dry-run` builds the result trees for
  `baseline` (162 pages) and `always_b` (82 pages) at 31 to 34 MB. **The scoring harness itself was not run
  for Gate 3**: its two processes together take about 370 MB, over the 300 MB limit of this task. The
  `baseline` variant is the first thing to run once that is allowed (about a minute).

## Gates 2 and 3 on one server (`gate23_combined.py`, `gate23_launcher.py`)

Both gates use the same model and serving flags, so one install, one 20 GB download and one `vllm serve` can
feed both. `gate23_combined.py` orders the steps of the two runners and adds nothing of its own to them:

1. the runner's libraries; then side by side the vLLM install, the weights, and one thread that prepares the
   Gate 2 chart crops and then the Gate 3 table crops (PDFium is not thread-safe);
2. `vllm serve` and the request-shape probe, once;
3. Gate 2, with at most 30 minutes of inference when Gate 3 follows; then Gate 3 on the same server;
4. each gate's results packed as its own runner packs them (`gate2_results.tar.gz`, `gate3_results.tar.gz`),
   so `gate2_score_local.py` and `gate3_score_local.py` read them unchanged.

A gate that fails does not stop the other. `--gates gate2` or `--gates gate3` runs one gate alone.

`uv run python scripts/gates/gate23_launcher.py [--backend colab|cloudrift]` is a dry run.

| Backend | GPU | Estimate (unmeasured) | Launch |
|---|---|---|---|
| `colab` | one A100 (40 GB) | 9 min boot + 14 + 6 min = 30 min, about 3.0 CU at an assumed 6 CU/h (39 min run apart) | `--launch --audit-ok`; same pre-flight, dead-man and `finally` release as the Gate 2 launcher |
| `cloudrift` | one RTX PRO 6000 (96 GB) | 16 min boot + 14 + 6 min = 37 min, about 1.3 USD at an assumed 2.10 USD/h | `--launch --audit-ok`; `rift` CLI, see below |

The `cloudrift` launch (Rohith approved one RTX PRO 6000 rental on 2026-12-03):

- **Before renting.** `rift instance list --json` must show no active instance. `rift instance-type list` must
  show an RTX PRO 6000 type with at least one free and a per-GPU price at or under `--max-usd-per-hour`
  (default 2.50; the listed price is for the largest variant, so it is divided by the variant count). The
  cheapest such type is rented as `<name>.1`. When no RTX PRO 6000 qualifies, an L40S (48 GB) at or under
  `--max-usd-per-hour-l40s` (default 1.00) is taken instead; it runs with the A100 limits. If neither
  qualifies the launcher stops and nothing is rented.
- **The rental.** `rift instance rent` with SSH key `fable90` and the Ubuntu 24.04 cloud image. From the rent
  call on, everything is inside `try/finally`: on success, an error, Ctrl-C, SIGTERM, SIGHUP or the
  `--vm-deadline-min` wall limit, `rift instance terminate -y` is repeated until `rift instance list` shows
  no active instance. A list call that fails is never read as "none left". If the rent printed no id the
  instance is found by its name. If the instance will not go, the launcher says so and exits 3.
- **Uploads.** Only the boot file (277 KB) and `gate23_cloudrift_boot.sh`, by `scp`. The VM builds everything
  else: NVIDIA driver 595 over an HTTPS mirror, `uv`, a Python 3.12 environment, then the same boot file.
  vLLM is installed by the runner after the driver is up, because `--torch-backend=auto` reads the driver.
- **A GPU that does not answer.** On the L40S node (first launch, 2026-12-03) the driver built and loaded but
  the VM had given the card no BAR0 (`NVRM: BAR0 is 0M @ 0x0`). The boot script now asks the kernel to lay
  the card's bridge out again (PCI remove and rescan) and, if that does not help, reboots once with
  `pci=realloc`; cron starts the script again and the launcher's log follower reconnects. A boot that fails
  prints the kernel's messages and the launcher terminates without waiting for archives.
- **Following the run.** The boot script runs under `nohup`; the launcher follows `gate23.log` with
  `ssh tail -F`, reconnects from the next line when ssh drops, writes every line to `launch_*.log` and prints
  the status, `gpu=` and `GATE23` lines.
- **Deadlines.** `--run-deadline-min` counts from the rent, not from the runner's start, so the boot time is
  inside it. `--vm-deadline-min` is the wall limit on the Mac.
- **Results.** The two archives come back by `scp`, the instance is terminated, and only then are they
  unpacked. Scoring is a separate step.
- **The Mac must stay awake.** Powering the VM off does not end a CloudRift rental; only `rift instance
  terminate` from this Mac does. The launcher holds `caffeinate` for its lifetime; closing the lid can still
  put the Mac to sleep.
- On a card with more than 70,000 MiB the combined runner raises `--max-num-seqs` from 48 to 80 and the
  requests in flight to 48 for each gate (24 and 32 on the A100).
- In a virtual environment the combined runner sends the installs to that environment (`uv pip install
  --python ...` in place of `--system`).
- Risks on CloudRift: the driver and kernel steps were last used with vLLM 0.34, not this nightly; PDFium
  draws some pages slightly differently on Linux, which is the same on Colab.
- Not verified before the first launch: nothing in `gate23_combined.py` had run on a GPU, and the boot script
  had not run on a VM. 18 tests cover the install retargeting, the model guard, the plan, both boot files,
  the launch locks, the big-card limits, the `rift` output parsers, the pre-flight refusals, the terminate
  loop (failure, interrupt, wall limit, missing id, an instance that will not go) and the log follower.

## Replays without a GPU (4 December)

Results: `docs/results/2026-12-04-free-signals-audit.md`. Both scripts score with the wrapper of
`gate1_score_local.py`: one variant per call, one worker, a lock file and the 400 MB watchdog. Dev fold only.

- **`gate3_replay.py`** reads the saved `rank.jsonl` and `header.jsonl`. `--breakdown` counts the header
  refusals by clause and the ranker's missing votes. `--variant loose_words | unlocated_ok | relaxed` runs the
  saved header answers through `check_header_tree(..., relax=...)` again and scores slice B with no veto;
  `--variant any_vote` scores slice A when one answered order is enough. `relax` is empty in the GPU run, so
  the runner behaves as before. The crop words are read again from the PDFs, one document at a time, and kept
  in `runs/gates/gate3/replay/words.json`.
- **`gate_jury_fmt.py`** holds `carry(base_md, jury_md)`: the words of the reading the scan jury chose, with
  the bold, italic, underline, strikethrough and heading marks of the other reading on the words the two share.
  `--variant base | jury | carry` scores the 121 jury-scoped dev cases from the runs `v6a-base-*` and
  `v6a-jury-*`; `--report` compares them. `test_gate_jury_fmt.py` has 7 tests.

