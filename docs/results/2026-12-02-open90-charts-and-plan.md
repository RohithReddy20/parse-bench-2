# open90: yearly line tables filled from the PDF's polylines, the chart loss map, and the next open-weight GPU wave

**What this means.** One chart fix was kept: on born-digital yearly line charts, years the chart read left out are
filled in from the line the PDF itself draws. It adds 0.32 to chart pages and 0.05 overall across all cases, with no
change on the held-back pages or the outside benchmarks. The note also prices the next GPU work, about $10 in two
waves, which was not run here, and finds that both page readers have licences that are not open source; it concludes
that 90 on all cases is out of reach this way.

Date: 2026-12-02. Branch `open90-charts-scans-plan`, based on main `6a21f19` (the post-audit code). Config:
`configs/open90_charts.yaml`, which is `configs/mixed_v5.yaml` with `chart_options.densify: true` and
`chart_options.wide_ticks: true`. No GPU was used. Every score is a CPU replay of the model-call cache, and only
tuning pages were opened while looking for losses. (Tuning pages are the ParseBench 2 cases settings are chosen on;
held-back pages are split off by source document and never used to choose settings.)

**One general change is kept. When a born-digital line chart is drawn one vertex per year but labelled every few
years, and the chart read lists only some of the years, the missing years are filled in from the PDF's own
polyline.** Chart pages: tuning +0.39, held-back +0.00, all 568 +0.32. Overall: tuning +0.07, held-back +0.00, all
cases +0.05. No RealDocBench or olmOCR-bench document changes. Nothing else found on the chart side without a GPU is
worth shipping.

The next GPU work is costed in section 6 and was not run:

- **Wave 1, about $5:** 998 Qwen3.8 calls, mostly the post-audit form prompt. It is required before any full
  score of current main.
- **Wave 2, about $5:** an Apache-only scan jury and chart picks where the three reads disagree. It is worth
  about +0.2 to +0.3 overall.
- **An overall score of 90 on all cases is out of reach this way.**
- **Licences:** both page readers, Chandra-OCR-2 and OCRia-1, are under modified OpenRAIL-M licences, so the
  pipeline is open weights but not open source (section 5).

## 1. Result

| | post-audit (`6a21f19`) | open90_charts | change | pages changed (up / down) |
|---|---:|---:|---:|---:|
| PB2 charts, tuning (467) | 88.12 | 88.51 | +0.39 | 5 / 0 |
| PB2 charts, held-back (101) | 86.04 | 86.04 | +0.00 | 0 / 0 |
| PB2 charts, all (568) | 87.75 | 88.07 | +0.32 | 5 / 0 |
| PB2 overall, tuning / held-back / all | | | +0.07 / +0.00 / +0.05 | |
| RealDocBench (581 documents) | | | +0.00 | 0 documents |
| olmOCR-bench (1,403 pages) | | | +0.00 | 0 pages |

- The overall score is the mean of six dimensions, and the step changes only chart pages. Over the stored
  outputs of the 3,214 non-chart, non-layout pages, one page has a yearly line and no table qualifies. So the
  overall change is the charts change divided by six.
- Runs: `runs/fable90/o90-ch-base` (mixed_v5 at `6a21f19`) and `o90-ch-dense` (open90_charts), all 568 chart
  pages.
- The outside benchmarks were checked by running the step over the stored mixed_v5 outputs of every document
  (`o90-dense-rd`, `o90-dense-olm`). No table qualified.
- Full ParseBench totals for the post-audit code wait for wave (a) in section 6. The audit changed the form
  prompt to `qwen/form-kv-v3`, so every form rewrite misses the cache until it is run.

**The post-audit chart baseline.** The audit (`6a21f19`) moves charts from 88.30 to 87.75 on all 568 pages
(tuning 88.79 -> 88.12, held-back unchanged).

- 9 of the 11 tuning pages that move lose because `tier2_chart_options.table_figures` was removed (one page gains).
  That accounts for -0.37 on the tuning pages.
- The other 2 tuning pages (`Whatnextfortheglobalcarindustry_p36`, `World_Inequality_Report_2026_p78`) now ask for a
  chart read that is not in the cache, so they score 0 (-0.30). Their 2 calls are in wave (a).

## 2. Where tuning-page chart points are lost

Post-audit, 467 tuning pages, mean 88.12: 55.5 page-points are lost. The events are the scorer's own. Each page's
loss is split evenly among the event kinds on that page.

| event (chart_next) | events | page-points lost |
|---|---:|---:|
| value off (inside the scorer's budget, but charged) | 1,906 | 16.3 |
| wrong value | 910 | 13.6 |
| category missing | 298 | 5.5 |
| invented series or category | 72 | 5.4 |
| chart missing | 13 | 4.2 |
| series missing | 36 | 2.8 |
| title missing | 57 | 2.4 |
| point missing | 71 | 1.1 |
| everything else (renamed or reworded labels, typos, axis mislabeled, derived totals, ranges, lost legends) | 105 | 4.2 |

- **Most of the loss is value reading on charts that print no values.** The dataset tags 326 of the 467 pages
  `need_estimate`: their values have to be read off the axis. They hold 46.6 of the 55.5 page-points. Pages
  tagged `3d_chart` (68) hold 15.4.
- Value off plus wrong value is 54% of the loss. Only a better reader or a better choice among the three
  reads moves that (section 4 and wave (c)).
- On born-digital pages, the vector measurement already replaces an unlabelled value wherever a mark can be
  bound to it. Snapping more values to it loses (section 4).
- Category missing is mostly yearly line charts whose read lists only the labelled years. That is what
  section 3 fixes.
- Chart missing includes the 2 cache misses above (1.4 page-points).

## 3. The change: yearly line tables filled from the PDF's polylines (`fixes/charts_dense.py`)

**The failure.** A line chart of yearly data is drawn as one polyline with a vertex per year, but its axis is
often labelled only every fifth or tenth year. The read by the second, larger model (Qwen3.8-27B) writes the table
at the labelled years, or at a few more, and drops the rest. The scorer charges each reference year the table lacks
as a missing category.

**The evidence.** On a born-digital page the polyline is a path object, and the year axis and the value axis
are printed as numeric labels. Every year's value is therefore in the PDF, measured exactly as the existing
vector step measures marks (`charts.zones`, `charts._vertices`, `snap_axis`).

**The rule.**

1. **A yearly line.** A drawn line on a plot with a vertical value axis and a numeric year axis is yearly when its
   vertices sit one year apart: the least-squares slope of year against vertex index is within `dense_tol`
   (0.15) of 1, and every vertex is within 0.35 of a year of that fit. The vertices are then numbered
   `y0 + i` from the fitted centre, so a label printed a little off its point does not shift the run.
2. **A table that samples it.** The table has one label column of whole years, strictly ordered and with gaps.
   Every value cell is a plain number, and the body has no spans.
3. **Binding.** Each value column must bind to a different yearly line through its values at the table's own
   years. This is the same `charts.bind` (agreement and correlation) the vector step uses. A table with any
   unbound column is left as it is.
4. **Filling.** Rows are added for the years that every bound line draws and the table lacks. Values are the
   vertex values, printed at the axis's precision in the column's own number style. Rows the reader wrote stay
   byte for byte.
5. **Exclusions.** A table is not touched when at least half of its values are printed on the page outside
   the tick labels (a text table beside the chart, or data labels at the points). Rows the page does not
   print would be invented text there.

**Wide tick labels (`wide_ticks`).** Densify's axis finder also reads tick labels such as `.2`, `-.4`, `$100B`,
`50k` and `1.5 tn`. It reads the number as printed, so an axis of `$100B ... $600B` is in billions, as its
table writes it. This is off by default and used only by densify: changing the chart hint would change the
larger model's prompts and every cached chart call. It accounts for 2 of the 5 tuning pages, a report whose value
axes are `$100B ... $600B` and `$500B ... $2,500B`.

**Robustness.** `dense_tol` from 0.08 to 0.25 changes the same 5 tuning pages. No held-back, RealDocBench or
olmOCR-bench document has a table that qualifies. Tests in `tests/fixes/test_charts_dense.py` cover the
following on a generated PDF:

- filling an 11-year line from a 3-row table
- the cases that must not change: values that disagree, a complete table, years outside the drawing, a column
  no line stands for, and numbers printed on the page
- a monthly line, which is not yearly
- the page candidate (`fix.charts.dense`, provenance `pdf_drawing`)

## 4. Measured and not adopted (tuning pages only)

The larger model's three chart reads of every tuning page were dumped once. Each scheme below was scored with the
scorer on the 463 tuning pages that have those reads. Current cell-median voting scores 88.48 on this proxy.

| idea | proxy score (tuning, 463 pages) | pages up / down | why not |
|---|---:|---:|---|
| keep the first read only | 88.36 | 14 / 25 | worse |
| majority structure as the base, values voted on it | 88.42 | 13 / 8 | worse |
| align the reads by row and column labels instead of position | 88.50 | 18 / 7 | +0.02: noise for temperature-0.6 reads |
| snap voted values to the vector measurement | 88.23 | 13 / 19 | worse; confirms the 2026-11-27 finding |
| vector arbitration: where the reads disagree, take the read value nearest the vector measurement | 88.51 | 8 / 0 | +0.03, each page by 0.05 or less: not worth the code |

- **Where the reads disagree, the vote is weakest.** The three reads differ in table structure on 166 tuning pages
  (mean 82.8, 28.6 page-points lost). Taking the best of the three per page would gain 7.0 page-points; the
  vote cannot, because the structures do not align. Values-only disagreement (13 pages) adds 0.15. This is
  wave (c).
- **Forms.** `forms_acro.py` and `forms_ink.py` were read after the audit. What is left reads widget values and
  check-box states, plus ink and drawn boxes from the PDF, with no wording rules, so nothing was changed. No form
  change can be measured before wave (a): every post-audit form rewrite is a cache miss.

## 5. Licences: what "completely open weights and open source" rules out

Checked on 2026-12-02 against each model's Hugging Face licence tag and, where the tag is not a standard licence,
the licence file itself.

| Model | Role | Licence | Open source (no field-of-use limits)? |
|---|---|---|---|
| `datalab-to/chandra-ocr-2` | page reader (primary) | AI Pubs Open RAIL-M, modified. Not usable by an entity with over $2M revenue or $2M funding, except personal or research use; not usable by anyone offering a product that competes with Datalab | **No** |
| `llamaindex/OCRia-1` | page reader; attention pass for layout | "OCRia-1 Model and Code License", Open RAIL-M modified. The same $2M revenue / $2M funding limits; not usable "to provide, or as part of, a Competing Service" (any document parsing, OCR or extraction product competing with LlamaParse / LlamaCloud). Research Purposes are exempt, and they include benchmarking and publishing results | **No** |
| `Qwen/Qwen3.8-27B-FP8` | the larger model: charts, forms | Apache-2.0 | Yes |
| `docling-project/docling-layout-heron` | layout regions | Apache-2.0 | Yes |
| `PaddlePaddle/PP-DocLayoutV3_safetensors` | layout arbiter (decides which of two nested layout boxes to keep), chart boxes | Apache-2.0 | Yes |
| `Qwen/Qwen3.5-122B-A10B-FP8` | off in mixed_v5 | Apache-2.0 | Yes |
| `lightonai/LightOnOCR-3-4B` (4.5B) | proposed juror | Apache-2.0 | Yes |
| `infly/Infinity-Parser2-Pro` (35B MoE) and `-Flash` (2.2B) | proposed juror | Apache-2.0 | Yes |
| `opendatalab/MinerU2.5-Pro-2605-1.2B` | possible juror | Apache-2.0 (the older `MinerU2.5-2509-1.2B` is AGPL-3.0) | Yes |
| `dots-studio/dots.mocr` (3B) | juror through its published readings only | MIT, plus a "dots.mocr License Agreement" with prohibited uses, among them "unauthorized digitization of publications/document scanning or bulk scraping" | **No** (use restrictions) |
| `datalab-to/surya-ocr-2` | juror through its published readings only | OpenRAIL (Datalab, the same family as Chandra) | **No** |
| `KDLAI/KDL-Frontier-Parser-nano-v2` | not used | AGPL-3.0 | Yes, copyleft |

Code: every runtime dependency in `pyproject.toml` (pypdfium2, pypdf, pydantic, numpy, scipy, Pillow, zstandard,
markdown2, PyYAML) and vLLM is permissively licensed. The repository has no licence file, so it is not yet open
source in the formal sense. Adding one (Apache-2.0 would match the open models) is Rohith's call.

**The finding: both page readers fail the open-source test, not only Chandra.** OCRia-1 is not Apache-licensed: it
carries the same revenue cap as Chandra plus a no-competing-service clause aimed at document parsers. Every
ParseBench number so far rests on these two readers. Both licences allow research use that includes benchmarking
and publishing, so the scores themselves are legitimate. A product built on them is not open source.

**Keeping them, with a disclosure.** This costs nothing. The write-ups and README would say: "open weights; the
two page readers (Chandra-OCR-2, OCRia-1) are under modified OpenRAIL-M licences that restrict commercial use
above $2M revenue or funding, and use in competing products; every other model is Apache-2.0".

**Swapping both readers for Apache models** (Infinity-Parser2-Pro and LightOnOCR-3-4B, the best permissive
readers on the public board at 78.50 and 78.39 against OCRia-1's 85.24 and Chandra 2's 77.54) is a new
pipeline, not a patch:

- two reader adapters with their output parsers, and selection rules re-derived on the tuning pages
- a layout attention pass that does not use OCRia-1
- reader calls on every page: about 6,300 PB2, RealDocBench and olmOCR-bench pages, times two
- every call to the larger model again, because the chart hints and form drafts come from the readings

That is about 6 GPU-hours, about $15 on CloudRift, plus one to two days of engineering. On the single-model
numbers it would likely cost points: OCRia-1 is about 6.7 points ahead of the best Apache reader. Before
spending on it, a $0 estimate is possible. The published per-page readings of both Apache models are already in
the cache, where the jury uses them in place of running the models, so a swap can be scored offline from those
published readings, as the 2026-11-25 runs on published readings did for OCRia-1. Wave (b) below runs the same two
models on every scanned page, so its outputs also serve as the first real measurement for a swap.

## 6. The next GPU wave (costed, not run)

**Basis for the cost.** CloudRift, 2x RTX PRO 6000 (96 GB each), $3.90/h; or $1.95/h for one GPU.

- Qwen3.8-27B-FP8 with thinking on: on 2026-11-26 the 2-GPU queue answered 3,349 calls, with a mean of 2,282
  output tokens, in 115 minutes. That is at least 550 output tokens/s per GPU, used below.
- Setup, from rent to serving, has been 15 to 20 minutes with the scripted boot (`cloudrift-gpu-workflow`).
- Every plan below was made with `evalkit.fold_eval plan` / `evalkit.ext_eval plan` against the current cache.
  The manifests are in `runs/fable90/o90-plan-all`, `o90-plan-rd` and `o90-plan-olm`.

### (a) Re-run the post-audit form prompt `qwen/form-kv-v3`, plus the 2 chart misses: required before any full score

**Why it is required.** Without these calls every post-audit form page misses the cache, so no full ParseBench
or RealDocBench score of current main exists. Running them is also the first measurement of what the audit
cost on forms. No new code is needed.

**The calls** (the plan's exact list of cache misses):

| benchmark | `qwen/form-kv-v3` | `qwen/chart-v2b` | pages |
|---|---:|---:|---|
| ParseBench, all 4,317 cases | 600 | 2 | forms 413, fillable_forms 97, insurance tables 44, the other subsets 46; the 2 tuning chart pages of section 1 |
| RealDocBench (581 documents) | 386 | 1 | 394 documents pending |
| olmOCR-bench (1,403 pages) | 9 | 0 | 9 pages pending |
| **total** | **995** | **3** | |

**Time.** Earlier form rewrites averaged 6,700 input and 3,600 output tokens. The 998 calls are therefore about
3.6M output tokens: about 110 GPU-minutes at 550 tokens/s, or 55 minutes on two GPUs. A re-plan after the
answers are in may find a few second-wave calls (mixed_v5's fill-in had 3).

### (b) A real open-weight scan jury

**What it is.** On every page without a text layer, the pipeline's two readings are compared with the readings
of other open models. It keeps the one the jurors' readings resemble more (the in-house word, digit-token and
word-pair similarity; never the benchmark's scorer).

**What is known.** Only an estimate exists. It used the jurors' readings published for the leaderboard, in place of
running the models, on fable_v4:

- tuning-page text 87.42 -> 88.47 (36 pages up, 9 down); held-back text 90.26 -> 90.48 (10 up, 1 down)
- tuning-page text formatting 91.40 -> 91.19
- About +0.15 overall on the tuning pages and +0.04 on the held-back pages.
- On tables the in-house similarity changes sign with its margin, so the jury stays off pages with tables. The
  101 scanned complex-header pages get no jury until a table similarity holds up on the tuning pages.

**Jurors.** Apache-2.0 only:

- `lightonai/LightOnOCR-3-4B`: an adapter exists on `fable-push90`.
- `infly/Infinity-Parser2-Pro`: 35B MoE, about 70 GB in BF16, fits one GPU. It needs a new adapter.

dots.mocr and Surya, two of the six jurors in that estimate, are not open source (section 5) and are dropped. In
the offline study on published readings, LightOnOCR-3-4B alone gave 1.59 of the six jurors' 1.94 tuning-page text
points (with the benchmark's metric as the similarity), so an Apache-only jury should keep most of the gain.

**Pages.** All pages without a text layer: ParseBench 249 (tuning 201, held-back 48: text 105, complex headers 101,
layout 29, other 14), RealDocBench 408 of 581, olmOCR-bench 183 of 1,403. That is 840 pages per juror, 1,680
calls.

**Time.** LightOnOCR-3-4B takes about 15 minutes. Infinity-Parser2-Pro takes about 25 minutes after an
8-minute download. These are estimates: neither model has been served here yet.

**Code first, on CPU.** Port `models/adapters/jury.py` and `lighton.py` and the jury selection step from
`fable-push90`, and write the Infinity-Parser2 adapter. The selection step sits in `fixes/select.py`, which Fable
owns, so it goes in as a separate module that `select.py` calls. Before the rental, test the jury on the tuning
pages with the published readings.

**Keep it only if** RealDocBench and olmOCR-bench do not lose. 408 of RealDocBench's 581 documents are scans,
so this is a real outside test.

### (c) Qwen3.8-27B thinking verification of low-agreement charts only

**What it is.** Where the three chart reads disagree in table structure, the vote cannot align them and falls
back to one read. A Qwen3.8-27B thinking call is shown the chart crop and the distinct candidate tables, in two
orders. The choice is kept only when both orders agree, as in the 2026-11-27 pilot of an arbiter (a model that
picks between two readings), which was right 82% of the time where it decided.

**Pages.** 179 tuning pages (166 with a structure disagreement, 13 where only the values disagree) and 29
held-back pages, about 280 chart crops in all. The held-back pages were counted from the reads alone and not
opened. RealDocBench and olmOCR chart pages are selected by the same rule at plan time.

**Possible gain (tuning pages).** A perfect pick gains 7.1 page-points, +1.5 tuning-page chart points, which is
+0.25 overall. At the pilot's accuracy and decision rate, expect about +0.6 chart points, +0.1 overall.

**Calls.** About 560 calls (2 orders x 280 crops), at about 4,500 output tokens each. That is about 2.5M tokens,
about 40 minutes on two GPUs.

### The recommended wave

Two rentals, because (a) needs no code and unblocks every score, while (b) and (c) need code written and tested
on CPU first.

| wave | work | calls | GPU time | cost (2x RTX PRO 6000, $3.90/h) |
|---|---|---:|---|---:|
| 1, now | (a) form-kv-v3 and chart misses, one Qwen3.8 server per GPU | 998 | 20 min setup + about 55 min | about $5 |
| 2, after the code | (b) LightOnOCR-3-4B, then Infinity-Parser2-Pro on one GPU; (c) Qwen3.8 chart picks on the other | 1,680 + about 600 | 20 min setup + about 60 min | about $5 |

- **Total:** about $10. Each rental runs under the usual watchdog: it terminates on finished, failed, 15 minutes
  idle, or a deadline at twice the estimate.
- **After wave 1, on CPU:** re-plan until nothing is missing. Then score all 4,317 cases, the held-back pages,
  RealDocBench and olmOCR-bench for both mixed_v5 at `6a21f19` (the post-audit baseline) and open90_charts.
- **After wave 2:** (b) and (c) are each kept only if the tuning pages gain and neither outside benchmark loses.
  The held-back pages are scored last.

**Expected effect.** Wave 1 restores the ability to score; it adds nothing by itself. (b) is about +0.04 overall
on the held-back pages and +0.15 on the tuning pages, from the estimate on published readings. (c) is about +0.1 on
the tuning pages, with a ceiling of +0.25. Together that is about +0.2 to +0.3 overall. The audit has already taken
some points off mixed_v5's 89.48 on all cases: charts alone lost 0.09 overall. So **an overall score of 90 on all
cases is out of reach with this wave.** It would need better value reading on unlabelled charts (54% of the chart
loss), and Qwen3.8-27B is already the best open model on the board's chart dimension (65.15).

## 7. Reproduce

```bash
MD=text,headings,strikeout,underline,tables,complex_table_headers,financial_tables,insurance_filing_tables,dense_tables,charts,forms,fillable_forms
# chart pages, post-audit baseline and with densify (CPU replay)
uv run python -m evalkit.fold_eval score --config configs/mixed_v5.yaml --fold all --subsets charts --name o90-ch-base
uv run python -m evalkit.fold_eval score --config configs/open90_charts.yaml --fold all --subsets charts --name o90-ch-dense
# the GPU wave's call lists
uv run python -m evalkit.fold_eval plan --config configs/open90_charts.yaml --fold all --subsets $MD --name o90-plan-all
uv run python -m evalkit.ext_eval plan --bench realdoc --config configs/open90_charts.yaml --name o90-plan-rd
uv run python -m evalkit.ext_eval plan --bench olmocr --config configs/open90_charts.yaml --name o90-plan-olm
uv run pytest -q tests/fixes/test_charts_dense.py
```
