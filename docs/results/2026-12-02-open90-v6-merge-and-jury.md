# open90_v6: the merge, a two-model scan jury, and the ParseBench-only GPU manifest

**What this means.** The audited tables and charts branches were merged, and a scan jury was built: on scanned pages
without tables, two other open models also read the page, and OCRia-1's reading replaces Chandra's only when both of
their readings are closer to it. Estimated from those models' published readings rather than real runs, the jury adds
+0.08 overall on the tuning pages, far too little to reach 90. The GPU run it needs, together with the visual arbiters
(each a model that picks between two readings by looking at the page), was planned at 2,444 calls and about $6 but
not run.

Date: 2026-12-02. Branch `open90-v6`. No GPU was used. Every score is a CPU replay of the model-call cache on
ParseBench 2 **tuning** pages (the cases settings are chosen on); no held-back page (the cases split off by source
document and never used to choose settings) was opened or scored, and RealDocBench and olmOCR-bench were not run
(they are kept for milestones).

**The two audited branches are merged, and the scan jury is built: on a page without a usable text layer and
without a table, LightOnOCR-3-4B and dots.mocr read the page too, and OCRia-1's reading replaces Chandra's only
when both resemble it more. Using the two models' published readings in place of running them, the tuning-page text
dimension gains +0.63 and tuning-page formatting loses 0.15, which is +0.08 overall on the tuning pages.** The jury
changes 29 of the 99 tuning-page text cases it is asked about (24 up, 5 down; 75.53 to 78.06 on those 99). It is an
estimate until the jurors are run: the published readings are the leaderboard's, not the pipeline's own calls.

- **Juror set:** LightOnOCR-3-4B plus dots.mocr (4.5B and 3.0B), unanimous vote. Infinity-Parser2-Pro (35B) as a
  third juror adds +0.35 on the 86 tuning-page scans measured, which is three pages; it is not worth a 70 GB model
  and a third adapter.
- **Tables:** the jury stays off every page with a table. On the 82 tuning-page scanned complex-header pages, three
  general table similarities each change sign with the margin (section 3.3).
- **GPU manifest, ParseBench only (section 4):** 326 juror calls (163 pages, each read by both jurors), about 15
  minutes on one RTX PRO 6000, next to the 602 Qwen3.8 calls of wave 1 (600 `qwen/form-kv-v3`, 2 `qwen/chart-v2b`).
- **The visual arbiters are merged and wired (section 5).** `open90-arbiters` (`c0396d7`) is merged, both arbiters
  are in the pipeline behind options that are off in `open90_v6.yaml`, and `configs/open90_v6_full.yaml` turns on
  the jury and both arbiters. **One combined ParseBench-only run is 2,444 calls:** 2,118 Qwen3.8 (602 form
  rewrites, 2 chart reads, 940 table-arbiter, 574 chart-arbiter) and 326 juror calls; about 3 hours and $6 on one
  RTX PRO 6000.
- **A score of 90 does not come from this.** The jury is worth about +0.1 overall.

## 1. The merge

`open90-charts-scans-plan` (`d79a3dd`) merged into `open90-tables-clean` (`56cbc25`) without conflicts
(`a19fe5a`; `core/config.py` merged automatically). On the merged base, before any new code:
`uv run pytest -q` 664 passed, `uv run ruff check src tests` clean.

`configs/open90_v6.yaml` is `configs/mixed_v5.yaml` plus `table_options.stacked: true`,
`chart_options.densify: true` and `chart_options.wide_ticks: true`. Its table options equal
`open90_tables.yaml`'s and its chart options equal `open90_charts.yaml`'s. The jury and the arbiters are not on
in it; `configs/open90_v6_jury.yaml` adds the jury and `configs/open90_v6_full.yaml` the jury and both arbiters
(section 5).

## 2. The scan jury

**The problem.** On a born-digital page the PDF's text layer says which of the two readings (Chandra-OCR-2,
OCRia-1) is right. A scan has no such evidence, so Chandra's reading is always kept there, although OCRia-1's is
the better one on 25 of the 54 tuning-page scanned text pages where the two differ and neither has a table
(Chandra's on 22). Over the 86 tuning-page scanned text pages a perfect choice is worth +3.45, and always taking
OCRia-1's -0.27.

**The rule** (`fixes/jury.py`, `select.jury_choice`; `select_options.jury`).

1. **Scope.** A page without a healthy text layer, where both readings are usable, differ in their words, hold no
   formula (`skip_math`) and hold no table. Nothing is asked on any other page.
2. **Jurors.** Other open-weight readers read the page image. Their readings are never shown; they only vote.
3. **Similarity** (`select.reading_similarity`). The mean of three F1 scores between two readings: their words,
   their tokens with a digit, and their neighbouring word pairs. It is the pipeline's own measure, not the
   benchmark's scorer.
4. **Vote.** OCRia-1's reading replaces Chandra's only when every juror's reading resembles it more. A split
   vote, a missing juror (`jury_min: 2`) or an unusable answer (empty, cut off, not in the model's format) keeps
   Chandra's.

Nothing in it looks at a file name, a document type or a benchmark's wording.

**The juror requests are the ones ParseBench itself sends** (run-llama/ParseBench@6e4479a), so the published
readings are the nearest available substitute for the pipeline's own calls:

| juror | Hugging Face repo, revision | leaderboard pipeline | request |
|---|---|---|---|
| `lighton3_4b` (`models/adapters/lighton.py`) | `lightonai/LightOnOCR-3-4B` @ `b71010f0`, 4.5B, Apache-2.0 | `lightonocr3_4b_vllm` | page image capped at 5M pixels, then the prompt `grounding`; temperature 0.1, 12,288 new tokens, thinking off. Answer: `![label](x1,y1,x2,y2) text` blocks; the boxes are dropped |
| `dots_mocr` (`models/adapters/dots_mocr.py`) | `dots-studio/dots.mocr` @ `7c53434c`, 3.0B, MIT plus the dots.mocr licence agreement | `dots_ocr_1_5_parse` (the model's own card names this pipeline as its ParseBench 2 entry) | ParseBench's `PROMPT_LAYOUT_ALL_EN_V1_5` verbatim, then the page image at 300 DPI; temperature 0.1, top_p 0.9, 16,384 new tokens. Answer: a JSON list of `{bbox, category, text}`; the boxes are dropped |

- The fable-push90 LightOnOCR adapter sent the model card's plain transcription request (empty prompt, 2,048 px,
  4,096 tokens). The published readings were made with the grounding request, so the adapter now sends that.
- ParseBench's dots.mocr prompt differs from the model card's `prompt_layout_all_en` in one rule: chart pictures
  are read as tables. The adapter uses ParseBench's.
- Server flags the two models need are in each adapter's docstring (`--max-model-len 24576` for LightOnOCR;
  `--trust-remote-code --chat-template-content-format string` for dots.mocr).

**Published readings in place of the jurors** (`select_options.jury_standin: true`, offline estimates only). Each
juror's reading is then the one published in `llamaindex/ParseBench-2-results`, stored in the model-call cache by
`evalkit.standin.import_juror` under the page's pixel hash. A juror with no published reading for a page is absent,
and a lookup of a published reading can never become a planned model call.

## 3. Test with published readings (tuning-page scans only)

**Pages.** The 181 tuning cases, outside the layout subset, whose PDF has no text layer (under 50 characters): text
86, complex_table_headers 82, tables 5, strikeout 3, underline 3, charts 1, forms 1. Base: `open90_v6` with
`tier2_forms=false` (the post-audit form answers are not in the cache), run `v6j-base`: scanned text 80.76,
scanned complex headers 74.75. Each row below is a full pipeline replay of those 181 cases. The likely range comes
from resampling the pages, each scored with and without the jury (5,000 bootstrap draws).

### 3.1 Text: juror subsets, mean vote (the fable-push90 rule)

The reading whose mean similarity to the jurors is higher wins.

| jurors | scanned text, text_next (86 pages) | pages up / down | Likely range | text formatting (80 pages) |
|---|---:|---:|---|---:|
| LightOnOCR-3-4B | +1.31 | 19 / 5 | -0.64 to +3.23 | -0.06 |
| dots.mocr | +1.09 | 17 / 7 | -0.60 to +2.91 | -0.25 |
| LightOnOCR-3-4B + dots.mocr | +0.95 | 20 / 7 | -0.97 to +2.86 | -0.26 |
| LightOnOCR-3-4B + dots.mocr + Infinity-Parser2-Pro | +1.05 | 19 / 6 | -0.94 to +3.02 | -0.27 |
| Infinity-Parser2-Pro | +1.09 | 19 / 6 | -1.62 to +3.87 | -1.31 |
| all six published readings (those three, Surya 2, MinerU2.5-Pro, Qwen3.8-27B) | +1.88 | 22 / 5 | +0.34 to +3.64 | -0.16 |

- **Every small jury gains, and none of the gains can be told apart from zero or from each other.** Adding a
  juror to LightOnOCR-3-4B does not help under this rule.
- **Why it is noisy.** The two readings of a page usually differ in a few words, so the similarity differences
  are small: for LightOnOCR-3-4B they are under 0.02 on 34 of the 54 in-scope pages. The mean then follows
  whichever juror shares a misreading with one of the two. A margin does not help: with LightOnOCR-3-4B alone
  and a margin of 0.02 the result is -0.25 (5 up, 2 down), because the two largest losses have large margins.

### 3.2 Text: unanimous vote (the rule kept)

The alternative wins only when every juror resembles it more.

| jurors | scanned text, text_next (86 pages) | pages up / down | Likely range | text formatting (80 pages) |
|---|---:|---:|---|---:|
| **LightOnOCR-3-4B + dots.mocr** | **+1.51** | **14 / 3** | **+0.24 to +3.09** | **-0.08 (8 up, 8 down)** |
| LightOnOCR-3-4B + Infinity-Parser2-Pro | +1.60 | 17 / 2 | -0.14 to +3.42 | -0.13 |
| dots.mocr + Infinity-Parser2-Pro | +1.55 | 15 / 2 | +0.05 to +3.27 | -0.33 |
| LightOnOCR-3-4B + dots.mocr + Infinity-Parser2-Pro | +1.86 | 13 / 0 | +0.74 to +3.39 | -0.14 |
| all six published readings | +0.79 | 8 / 0 | +0.25 to +1.48 | -0.27 |

- **Two jurors that must agree beat either alone and beat their mean** (+1.51 against +1.31, +1.09 and +0.95),
  with fewer pages changed and fewer losses (3 against 5 to 7).
- **The third juror is not worth its cost.** Infinity-Parser2-Pro turns 14 up / 3 down into 13 up / 0 down, a
  difference of +0.35 that rests on three pages. It is a 35B model (about 70 GB), and ParseBench runs it through
  its own client with a second pass over figures, so it needs a larger adapter.
- **Six jurors are too many for unanimity:** they rarely all agree (8 pages).
- Requiring both jurors to be present (`jury_min: 2`) gives the same +1.51. A margin of 0.005 gives +1.17 (10 up,
  1 down); the margin stays 0.
- **Caution.** The unanimous rule was chosen on these same 86 pages after the mean vote turned out noisy, so
  +1.51 is somewhat optimistic. The held-back pages will say how much.

**Kept:** `select_options.jury: [lighton3_4b, dots_mocr]`, `jury_min: 2`, unanimous, no margin
(`configs/open90_v6_jury.yaml`).

### 3.3 Tables: no similarity holds up, so the jury stays off table pages

`jury_tables: true` lets the jury also decide pages where a reading has a table; 58 of the 82 tuning-page scanned
complex-header pages are then in scope (perfect choice +3.14, always OCRia-1 -5.11). Replays, table_next over the
82 pages, with `select.page_similarity` (the word similarity averaged with a table similarity: F1 of
(row label, column heading, value) records, with partial credit for a value that keeps its row or its column):

| jurors, vote | margin 0 | margin 0.02 | margin 0.05 |
|---|---:|---:|---:|
| LightOnOCR-3-4B, mean | -1.41 (13 up / 15 down) | +0.44 (8 / 5) | +1.50 (5 / 1) |
| dots.mocr, mean | -1.74 (13 / 12) | +0.69 (10 / 5) | +0.59 (4 / 1) |
| LightOnOCR-3-4B + dots.mocr, unanimous | -0.92 (11 / 8) | +0.66 (6 / 2) | +0.68 (3 / 0) |
| + Infinity-Parser2-Pro, unanimous | +0.15 (11 / 5) | +0.76 (5 / 1) | +0.68 (3 / 0) |

- At no margin the jury loses; with a margin it gains on three to six pages, and every likely range includes zero
  (the best, +1.50, is 0.00 to +3.82).
- The same holds offline for the table records alone and for the words alone: each is negative at margin 0 for
  the two-juror jury (-0.58 and -0.63) and turns positive only once a margin leaves a handful of pages.
- A sign that depends on the margin is a tuned threshold, not a signal. **The jury is strictly off pages with a
  table** (`jury_tables` is off; it exists only so that this measurement can be repeated). Scanned tables are the
  visual arbiter's work (`open90-arbiters`).

### 3.4 All tuning pages

The 86 pages above are the tuning-page scans with no text layer at all. The pipeline's own test is wider: a page is
out of the text layer's reach when the layer is missing, hidden under an image (an OCR layer), badly mapped or nearly
empty. The plan of section 4 lists every case the jury asks about: 121 tuning cases (text 99, layout 15, strikeout 3,
headings 2, underline 2). Replaying exactly those, `open90_v6` against `open90_v6_jury` with published readings
(`v6d-base`, `v6d-jury`; form rewrite off; layout cases with the second, larger model (Qwen3.8-27B) off as always,
`v6d-lay-*`):

| | cases | base | jury | pages up / down | Likely range |
|---|---:|---:|---:|---:|---|
| text, text_next | 99 | 75.53 | 78.06 | 24 / 5 | +1.02 to +4.24 |
| text, formatting | 99 | 90.75 | 89.93 | 12 / 16 | -2.05 to +0.17 |
| headings, strikeout, underline | 7 | | unchanged | 0 / 0 | |
| layout | 15 | 84.74 | 84.74 | 0 / 0 | |

Every other tuning case is untouched (no juror is asked). Over all tuning pages (395 text cases):

| tuning-page dimension | change |
|---|---:|
| text | +0.63 |
| formatting (text is 0.75 of it) | -0.15 |
| tables, charts, layout, forms | 0.00 |
| **overall (mean of six)** | **+0.08** |

- The formatting loss is real and comes with the choice: when OCRia-1's reading replaces Chandra's, its bold,
  italic and heading marks come with it, and they score a little lower on these pages. Carrying Chandra's marks
  over to the chosen words is the obvious follow-up; it is not built.
- The held-back pages have 40 such cases. They were not scored.

## 4. GPU manifest, ParseBench 2 only (planned, not run)

Plans: `fold_eval plan --fold all` over all 4,317 cases, for `open90_v6.yaml` (`runs/fable90/v6-plan-all`) and
`open90_v6_jury.yaml` (`v6-plan-jury`). Counts are exact cache misses.

| wave | model | request | calls | pages |
|---|---|---|---:|---|
| 1 | `Qwen/Qwen3.8-27B-FP8` | `qwen/form-kv-v3` | 600 | the post-audit form rewrite, 3,782 non-layout cases |
| 1 | `Qwen/Qwen3.8-27B-FP8` | `qwen/chart-v2b` | 2 | 2 tuning chart pages |
| jury | `lightonai/LightOnOCR-3-4B` | `lightonocr-3/grounding` | 163 | 163 pages of 161 cases |
| jury | `dots-studio/dots.mocr` | `dots.mocr/layout-all-en-v1.5` | 163 | the same 163 pages |
| | | **total** | **928** | |

- **Wave 1 is unchanged by the merge:** 600 of its 602 keys are the ones planned for mixed_v5 this morning
  (`t1-all-plan`).
- **The jury asks about 163 pages, not 249.** ParseBench 2 has 249 cases without a text layer (text 105, complex
  headers 101, layout 29, others 14). The jury skips those with a table in either reading (nearly all complex-header
  pages) and those whose two readings hold the same words, and it adds pages whose text layer exists but cannot be
  trusted. The 161 cases: text 133, layout 21, strikeout 3, headings 2, underline 2; tuning 121, held-back 40.
- **Layout cases** are planned with the config as is, which also lists 130 calls to the larger model on 108 layout
  cases (`qwen/chart-v2b` 83, `qwen/chart-single-v2b` 42, `qwen/form-kv-v3` 5). They are not part of the wave:
  layout has always been scored with the larger model's reads off (`--set tier2_charts=false --set tier2_forms=false`).

**Time and cost** (CloudRift RTX PRO 6000, $1.95/h for one GPU, $3.90/h for two; 15 to 20 minutes from rent to
serving).

| work | output tokens | GPU time | basis |
|---|---:|---|---|
| wave 1, 602 Qwen3.8 calls | about 2.2M | about 66 GPU-minutes | 3,600 tokens per form rewrite; 550 tokens/s per GPU (2026-11-26 queue) |
| jury, 326 calls | about 0.5M | under 6 minutes of generation, about 15 with two downloads (9 GB, 6 GB) and two server starts | 1,500 tokens per page at most (published readings: 2,974 and 2,205 characters a page, plus boxes); Chandra-OCR-2, a reader of the same size, ran 1,540 tokens/s per GPU here on 2026-11-26 |

- **One GPU:** jurors, then wave 1: about 100 minutes with setup, **about $3.30**.
- **Two GPUs:** Qwen3.8 on both, the jurors first on one of them: about 60 minutes with setup, **about $3.90**.
- The juror estimate is not a measurement: neither juror has been served here.

**Two things the plan shows that a run has to allow for.**

- **Fill-in after the jurors.** A page waiting for its jurors is planned no further, so 4 of wave 1's form
  rewrites sit behind juror pages, and where the jury takes OCRia-1's reading the form rewrite starts from another
  draft. Run the jurors first, or re-plan after both waves; either way the fill-in is a handful of calls.
- **Two form requests are not stable from run to run.** For 2 of the 600 pages the text-layer lines sent with the
  form request differ between two plans of the same code (`forms/filled__mexico--05_SRE_OP-7--p1__typed`: `U so`
  against `Uso`). The words are the same; the first page a process renders gets other line breaks than later
  ones (`pipeline._layer_lines`). It predates this branch (mixed_v5's fill-in had 3 such calls). Until it is
  fixed, a replay can miss the cache on these two pages, and the re-plan picks them up.

**Shipping the inputs.** The juror manifests hold 321 page images (655 MB): dots.mocr takes the page as rendered,
LightOnOCR-3-4B a copy capped at 5M pixels. From the Mac that is a 15-minute upload; rebuilding the blobs on the
VM from the PDFs (`cloudrift-gpu-workflow`, pixel-hash alias) avoids it.

## 5. The visual arbiters and the combined manifest

**Merge.** `open90-arbiters` (`c0396d7`: `fixes/arbiter.py`, `adapters/qwen_arbiter.py`, 42 tests, the design
note `2026-12-02-visual-arbiters-design.md`) merged without conflicts (`d268a6b`).

**Wiring** (`20c5e94`), as in section 6 of the design note:

- **Tables:** `select_options.arbiter`. After the text-layer choice and the jury, a page whose two readings
  disagree on a table's structure goes to `arbitrate_tables`; form-step pages are skipped; a page waiting for its
  arbiter calls is planned no further.
- **Charts:** `tier2_chart_options.arbiter` (`"arbiter"` added to `TIER2_CHART_OPTIONS`). A chart slot whose reads
  disagree on structure goes to `arbitrate_charts` in place of `fuse_reads`.
- **Configs:** both options are absent from `open90_v6.yaml` and `open90_v6_jury.yaml`.
  `configs/open90_v6_full.yaml` is `open90_v6.yaml` plus the jury (`[lighton3_4b, dots_mocr]`, `jury_min: 2`),
  `select_options.arbiter: {model: q38, min_share: 0.25, min_cells: 3}` and
  `tier2_chart_options.arbiter: {model: q38}`.
- **Nothing changes with the options off.** Replays of `open90_v6.yaml` after the wiring are byte-identical to
  the ones before it on the 181 tuning-page scanned cases and the 106 tuning-page jury cases, and the 465 tuning
  chart pages are byte-identical to the charts branch's `o90-ch-dense` (88.51). `uv run pytest -q` 725 passed;
  `uv run ruff check src tests` clean.

**The combined manifest** is the plan of `open90_v6_full.yaml` over all 4,317 cases (`v6-plan-full-md` for the
3,782 non-layout cases, `v6-plan-full-lay` for layout with the larger model's reads off) joined with wave 1. It is
written, one manifest per model, to `runs/fable90/v6-gpu-manifest/manifest_<model>`.

| model | request | calls | pages |
|---|---|---:|---:|
| `Qwen/Qwen3.8-27B-FP8` | `qwen/form-kv-v3` | 602 | 600 |
| `Qwen/Qwen3.8-27B-FP8` | `qwen/chart-v2b` | 2 | 2 |
| `Qwen/Qwen3.8-27B-FP8` | `qwen/arbiter-table-v1` | 940 | 470 |
| `Qwen/Qwen3.8-27B-FP8` | `qwen/arbiter-chart-v1` | 574 | 212 |
| `lightonai/LightOnOCR-3-4B` | `lightonocr-3/grounding` | 163 | 163 |
| `dots-studio/dots.mocr` | `dots.mocr/layout-all-en-v1.5` | 163 | 163 |
| | **total** | **2,444** | |

- **Qwen3.8: 2,118 calls on one server; jurors: 326.** Input blobs: 1,100 MB, 298 MB and 363 MB.
- **Arbiters: 1,514 calls**, against the design note's estimate of 1,546. Every table page is asked twice (A/B
  and B/A): 402 pages of non-layout cases and 75 of layout cases, 7 of which are the same page with the same
  request and are counted once. A chart page is asked 2 to 15 times (138 of the 212 twice).
- **Form rewrites: 602 calls for 600 pages.** The two unstable requests of section 4 came out in their other
  variant in this plan; the manifest holds both variants of both pages, so either replay hits the cache.
- **Fill-in after the run** is a handful of calls: 5 form rewrites sit on pages that wait for jurors (4) or the
  table arbiter (1) and start from another draft if the choice goes to OCRia-1's reading, and the 2 chart pages
  still waiting for a read get their arbiter calls only after it. Re-plan once after the run.

**Time and cost** (same prices as section 4).

| work | output tokens | GPU time | basis |
|---|---:|---|---|
| form rewrites and chart reads, 604 calls | about 2.2M | about 66 GPU-minutes | section 4 |
| arbiters, 1,514 calls | about 4.5M | about 87 GPU-minutes | design note: 3,000 tokens per call, 873 tokens/s per GPU |
| jurors, 326 calls | about 0.5M | about 15 minutes with downloads | section 4 |

- **One GPU:** about 190 minutes with setup, **about $6.10**.
- **Two GPUs:** Qwen3.8 on both, the jurors first on one: about 105 minutes with setup, **about $6.80**.

**After the run.** Replay the tuning pages with `open90_v6.yaml`, `open90_v6_jury.yaml` and `open90_v6_full.yaml`
and keep the jury and each arbiter only if the tuning pages gain; the held-back pages come after that choice is made.

## 6. Reproduce

```bash
S=<a scratch folder>; RUNS=~/.cache/docparse-v2/runs/fable90
# the dev scanned cases (no text layer, layout subset left out) are listed with evalkit.pagestats.text_layer_chars
BASE="--config configs/open90_v6.yaml --fold dev --ids $S/dev_scan_md.txt --set tier2_forms=false"
uv run python -m evalkit.fold_eval score $BASE --name v6j-base
# the kept jury, with stand-ins (unanimous vote; code at HEAD)
uv run python -m evalkit.fold_eval score $BASE --set select_options.jury_standin=true \
  --set 'select_options.jury=[lighton3_4b,dots_mocr]' --set select_options.jury_min=2 --name v6u-LD-min2
# a third stand-in juror by its leaderboard pipeline name; tables with jury_tables
uv run python -m evalkit.fold_eval score $BASE --set select_options.jury_standin=true \
  --set 'select_options.jury=[lighton3_4b,dots_mocr,infinity_parser2_pro_deep]' --name v6u-LDI-m0
uv run python -m evalkit.fold_eval score $BASE --set select_options.jury_standin=true \
  --set 'select_options.jury=[lighton3_4b,dots_mocr]' --set select_options.jury_tables=true \
  --set select_options.jury_margin=0.02 --name v6u-LD-T-m2
# the mean-vote rows of 3.1 are replays of commit 78a8bbc (runs v6j-*)
# the GPU manifests of section 4
uv run python -m evalkit.fold_eval plan --config configs/open90_v6.yaml --fold all --name v6-plan-all
uv run python -m evalkit.fold_eval plan --config configs/open90_v6_jury.yaml --fold all --name v6-plan-jury
# the combined manifest of section 5: non-layout cases, then layout with the Tier-2 reads off
MD=text,headings,strikeout,underline,tables,complex_table_headers,financial_tables,insurance_filing_tables,dense_tables,charts,forms,fillable_forms
uv run python -m evalkit.fold_eval plan --config configs/open90_v6_full.yaml --fold all --subsets $MD \
  --name v6-plan-full-md
uv run python -m evalkit.fold_eval plan --config configs/open90_v6_full.yaml --fold all --subsets layout \
  --set tier2_charts=false --set tier2_forms=false --name v6-plan-full-lay
uv run pytest -q tests/fixes/test_jury.py tests/fixes/test_arbiter.py
```
