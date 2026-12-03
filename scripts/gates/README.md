# open91 gates

Gate 0 is done; results are in `docs/results/2026-12-03-gate0-readiness.md`. Gate 1 is built and **not
launched**. This file is what to audit before launching it.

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
  process (measured, import only). A watchdog kills the run if either passes 400 MB. The scoring run itself
  has not been executed in this task.

## Not verified here

Nothing in `gate1_colab_l4.py` has run on a GPU. Checked on the Mac: it parses, its embedded client scripts
parse, its request builder produces the manifest's counts with unique keys, and the boot file compiles.
