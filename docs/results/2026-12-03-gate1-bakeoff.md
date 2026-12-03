# Gate 1 bake-off: small table and scan readers against `open90_v6`

Date: 2026-12-03. Dev fold only (261 pages, `scripts/gates/gate1_manifest.json`). Baseline: `open90_v6`
(`runs/fable90/v6-final-dev`). Scorer: `scripts/gates/gate1_score_local.py`, one worker, one model per call.

## Result

**No model passes. Every model is a KILL on every slice it was given.** None of the five replaces any part of
`open90_v6`.

| Model | Slice | Pages | Model | `open90_v6` | Delta | Pages up / down by more than 0.02 | Bar | Verdict |
|---|---|---:|---:|---:|---:|---:|---|---|
| `granite-vision-5.0-4b` | Scanned complex headers | 82 | 76.79 | 74.75 | +2.04 | 41 / 25 | go 81, kill 78 | **KILL** |
| `granite-vision-5.0-4b` | Uneven tables | 60 | 37.42 | 66.04 | −28.61 | 10 / 39 | go 80, kill 75 | **KILL** |
| `granite-docling-v2-2b` | Scanned complex headers | 82 | 57.25 | 74.75 | −17.50 | 21 / 47 | go 81, kill 78 | **KILL** |
| `granite-docling-v2-2b` | Uneven tables | 60 | 41.80 | 66.04 | −24.23 | 12 / 42 | go 80, kill 75 | **KILL** |
| `granite-docling-v2-2b` | Scanned text | 86 | 66.45 | 81.10 | −14.65 | 6 / 70 | go 84.5 | **KILL** |
| `FireRed-OCR` | Scanned complex headers | 82 | 62.34 | 74.75 | −12.41 | 26 / 41 | go 81, kill 78 | **KILL** |
| `FireRed-OCR` | Scanned text | 86 | 62.27 | 81.10 | −18.84 | 4 / 63 | go 84.5 | **KILL** |
| `altslate/indic-ocr-0.9b` | Indic and handwritten text | 52 | 36.94 | 71.84 | −34.90 | 3 / 42 | none set | **KILL** |
| `MinerU2.5-Pro-2605` | Uneven tables | 60 | 58.39 | 66.04 | −7.65 | 22 / 30 | go 80, kill 75 | **KILL** |
| `MinerU2.5-Pro-2605` | Scanned complex headers | 82 | 38.94 | 74.75 | −35.81 | 20 / 53 | go 81, kill 78 | **KILL** |
| `MinerU2.5-Pro-2605` | Scanned text | 86 | 65.41 | 81.10 | −15.70 | 11 / 51 | go 84.5 | **KILL** |

The blueprint sets no bar for the Indic and handwritten slice; a 35-point loss with 42 of 52 pages down is a
kill by any bar. On the 7 pages that are in an Indic script it scores 36.69 against our 40.00.

## The one lead: `granite-vision-5.0-4b` on scanned complex headers

It is the only model that beats the baseline anywhere: +2.04 points, 41 pages up against 25 down. That is
below the kill line of 78, so it does not replace our table reader. As a second reader it has room: taking
the better of the two outputs on every page gives 88.57, which is +13.8 over the baseline, but that number
needs a perfect per-page selector, and we have none. No other model has a comparable margin on this slice
(`FireRed-OCR` 81.32, `granite-docling` 79.51, `MinerU` 78.64). On uneven tables the same model loses 28.6
points, so any use has to be limited to scanned pages with complex headers.

## Other notes

- **`granite-docling` prompt.** The table-only prompt changes nothing that matters: 43.37 on uneven tables
  (against 41.80 with the full-page prompt) and 57.28 on scanned complex headers (against 57.25).
- **`MinerU2.5-Pro-2605`** was scored from the published outputs already in the call cache
  (`scripts/gates/gate1_published_rows.py`, all 223 pages present), with no GPU. The provider returned an
  empty page for 20 scanned complex-header pages and 4 uneven-table pages; they score as empty parses above.
  On the pages it did answer it is still far behind: 51.50 against 77.47 on 62 complex-header pages, 62.56
  against 68.69 on 56 uneven-table pages.
- **Not run.** `bodhan-ai/indic-ocr` is a gated repository and no token was passed. `GLM-OCR` is in the
  manifest but was not in the launch order.
- **Scorer check.** The same scorer fed our own baseline outputs returns the baseline: 66.04 and 74.75 on the
  two table slices exactly, 81.29 against 81.10 on scanned text (two pages move when the layout fields are
  blanked).

## The GPU run

One Colab L4 (23 GB), one `vllm serve` at a time, 1,708 requests, 0 failed.

| Model | Requests | Answered | Load | Inference | GPU utilisation in inference |
|---|---:|---:|---:|---:|---:|
| `granite-docling-v2-2b` | 360 | 360 | 5.4 min | 14.2 min | 100% |
| `granite-vision-5.0-4b` | 174 | 174 | 4.6 min | 10.3 min | 100% |
| `FireRed-OCR` | 168 | 168 | 2.5 min | 8.8 min | 100% |
| `altslate/indic-ocr-0.9b` | 1,006 | 1,006 | 1.8 min | 0.9 min | 89% mean, 100% median |

- **Cost: 2.13 compute units** (balance 171.68 to 169.55) for 51.9 minutes of wall time. The L4 bills at
  2.73 units an hour, not the 2.0 the plan assumed.
- **Time: 51.8 minutes against a planned 34.** Boot took 3 minutes (the `uv` installs, the weight downloads
  and the page renders ran side by side). Inference was two to three times slower than planned: the last
  pages of each model are long generations.
- **Teardown.** The launcher stopped the runtime; `colab usage` afterwards shows 0 active assignments and a
  usage rate of 0, and `colab sessions` shows none.
- **Capacity.** Colab refused every L4 and A100 request with "Service Unavailable" between 19:27 and 20:09
  IST (three rounds of both types in the last launch). The fourth L4 request was assigned.
- Libraries on the VM: vLLM 0.34.0, transformers 5.22.2, torch 2.14.0+cu130; `granite-docling` in its own
  environment with vLLM 0.35.0rc1.dev150 and transformers 5.23.0.

## Scoring cost on the Mac

One model per call, 4 to 53 seconds each. Peak memory in one process: 182 to 227 MB. The scorer and its
worker together peaked between 362 and 408 MB; the 408 MB was `granite-vision` (227 MB in the larger
process), 8 MB over the 400 MB line when the two processes are added up.

## Files

- Answers and run logs: `~/.cache/docparse-v2/runs/gates/gate1/gate1/` (`DONE.json`, `gpu_util.csv`,
  `<model>.jsonl`).
- Scores: `~/.cache/docparse-v2/runs/gates/gate1/score/<model>/summary.json`.
- Re-score one model: `uv run python scripts/gates/gate1_score_local.py --model <key>`.
