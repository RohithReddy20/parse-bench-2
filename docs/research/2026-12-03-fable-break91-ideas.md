# Breaking 91 with open weights: model audit, why the leaders win, and five ranked bets

Date: 2026-12-03. Task `R2-fable-frontier-architectures`. Author: Fable (`claude-fable-5-2`). Base: `open90-v6` at
`6146f3f`, `configs/open90_v6.yaml`: 89.45 on all pages, 89.55 on the tuning pages (the pages settings are
chosen on), 89.02 on the held-back pages (never used to choose settings).

Read-only work: no code changed, no GPU used, no commit, and no held-back page opened. Every local number below
is from the tuning pages, called "dev" in run names and in the tables below (`runs/fable90/v6-final-dev`).

**The gap to the leaders is not spread evenly over pages. It sits in a small set of pages where our output fails
badly, and in chart values that have to be measured.** On the tuning pages, LlamaParse Agentic Plus leads us by
4.98 points on the tables dimension, and 94% of that lead comes from the 15% of table pages where we score under
0.8. On pages where we already score 0.9 or more it is level with us or behind. So the work is to detect and
re-derive failures and to measure charts with code, not to raise average reading quality.

**Reaching 91.0 on all cases needs the top three bets to land near the top of their ranges. My estimate is about
90.3 to 90.5 if the bets realise half of their expected gain, and roughly a one-in-four chance of 91.0.**

## 1. What was measured, and what was not

| Evidence | Status |
|---|---|
| Dev loss map of `open90_v6` by subset, score bucket, text layer, table size, chart class and error kind | Measured here from `v6-final-dev` |
| Agentic Plus scored page by page on dev: text, the three formatting subsets, all five table subsets | Measured here (its published outputs, the harness scorer, dev pages only) |
| Agentic Plus on dev charts and forms; Webcite page by page; open readers on our failing pages | **Not measured.** The scoring run I started overloaded the Mac and was stopped on Neon's order |
| Live leaderboard (`leaderboard-v2.csv`, 2026-12-03) and PRs #309, #354 | Read |
| Model cards on Hugging Face (licence, size, vendor benchmarks) | Read; vendor numbers are not verified |

The scoring wrote only to my scratchpad. Nothing in the repository, the model-call cache or the ledger changed.

## 2. Where the points are (tuning pages, `open90_v6`)

Overall points lost on the tuning pages, by dimension: forms 2.31, text 2.02, charts 1.86, tables 1.70, layout
1.28, formatting 1.23. Total 10.4.

| Finding | Numbers |
|---|---|
| Table loss is in failed pages, not slips | Pages with five or more critical errors hold 46% (tables), 53% (complex headers) and 60% (dense) of each subset's loss. Pages with one or two criticals hold about 20% |
| Our table grids are often not rectangular | 166 of 1,398 dev table pages (11.9%) have rows of unequal width. They average 70.9 and hold 3.52 of the 10.17 tables-dimension points lost (35%). Agentic Plus: 59 pages (4.2%) |
| Table loss is not about size | Pages with at most 300 reference cells hold 67% of the loss; pages over 800 cells hold 12% |
| Top table error kinds (dimension points) | systematic column error 1.32, label reworded 1.14, cell errors in row 1.10, extra column 0.99, row missing 0.88, repeated row 0.75 |
| Chart loss is unlabelled values | 329 of 467 chart pages have unlabelled values. They average 85.8 and hold 90% of the loss: 10.0 chart points, 1.67 overall |
| The PDF already holds most of those values | 232 unlabelled pages have vector marks our code measures, and still average 87.3 (56% of chart loss). "Value off" and "wrong value" are 17.3 of their 29.5 page-points |
| Hardest chart classes | unlabelled line charts: 123 pages at 82.9 (40% of loss). 3D charts: 65 pages at 78.8 (26%). Pages with four or more charts: 37 pages at 75.2 (18%) |
| Forms lose mostly to uncapped minor errors | 93% of forms loss is set by the severity floor. Minor kinds are 53% of it: empty field omitted 14.0%, caption garbled 12.8%, printed text in a blank field 8.2%, extra text in value 7.4%, unchecked option omitted 5.8%, unchecked state lost 5.2% |
| Text loss splits three ways | text-layer pages 55.6% (mean 90.7), scans 33.9% (86 pages, mean 81.1), thin layer 10.5% (22 pages, mean 77.1) |
| Scanned complex headers | 82 pages at 74.8 hold 70% of that subset's loss |

The row-width check is my own quick parse of the output HTML with row spans carried down. Treat its counts as
approximate.

## 3. Why Webcite and Agentic Plus score higher

### 3.1 Tables and text: fewer failed pages, from a stronger reader

Agentic Plus against `open90_v6`, tuning pages, same scorer:

| Subset | Pages | Ours | Agentic Plus | Lead | Per-page best of the two |
|---|---:|---:|---:|---:|---:|
| text (`text_next`) | 396 | 87.89 | 89.60 | +1.72 | 92.44 |
| text (formatting) | 377 | 91.82 | 92.89 | +1.07 | 94.46 |
| tables | 390 | 93.79 | 96.50 | +2.70 | 98.06 |
| complex_table_headers | 121 | 75.48 | 89.63 | +14.15 | 90.74 |
| financial_tables | 258 | 91.40 | 94.52 | +3.12 | 95.73 |
| insurance_filing_tables | 324 | 89.09 | 93.55 | +4.46 | 96.01 |
| dense_tables | 305 | 87.48 | 94.81 | +7.34 | 96.49 |
| **tables dimension** | | **89.83** | **94.81** | **+4.98** | |

Its lead, in page-points, by how we score the page:

| Subset | under 0.5 | 0.5 to 0.8 | 0.8 to 0.9 | 0.9 to under 1 | 1.0 |
|---|---:|---:|---:|---:|---:|
| tables | +9.3 (14 pages) | +2.8 (25) | +1.3 (18) | +0.7 (87) | −3.5 (246) |
| complex_table_headers | +9.8 (18) | +5.5 (29) | +1.9 (20) | +0.3 (29) | −0.5 (25) |
| insurance_filing_tables | +12.8 (20) | +4.1 (27) | +0.5 (42) | +0.7 (86) | −3.7 (149) |
| dense_tables | +12.7 (23) | +8.8 (40) | +1.4 (30) | +1.9 (85) | −2.3 (127) |
| text | +7.8 (31) | +4.9 (40) | +0.8 (38) | −2.9 (109) | −3.7 (178) |

- **Our failed table pages.** 89 table pages in the tuning set score under 0.5; 78 of them have a text layer.
  Agentic Plus averages 76.5 on them. Their errors: systematic column error on 64 pages, extra column on 61, row
  missing on 46, repeated row on 41, table missing on 15.
- **What the failures look like.** Three pages where we score 0 and Agentic Plus 1:
  - `financial_tables/alegro2`: a cell printed on three lines ("10-11% / YoY / growth") became three rows under a
    row span.
  - `tables/FBLB-134215544_page106`: rows of 12 and 13 cells in one table, and a second table 24 or 25 wide where
    the page has 13 columns.
  - `insurance_filing_tables/07a249e6ce0da54f_p17`: two tables printed side by side became one table of double
    width.
- **Scans.** On the 82 scanned complex-header pages Agentic Plus gains 13.0 page-points (about +16 points). On the
  86 scanned text pages it gains only 2.1 page-points. On our 31 text pages under 0.5 (handwriting, Indic scripts,
  poor scans) it averages 47.3: those pages are hard for it too.
- **The reader behind it.** Frontier closed models reach these table and text scores in one pass, with no agent:
  tables Gemini 4 neon 95.26, GPT-6.2 sol 94.94, Claude Opus 5.5 94.23; text Opus 92.95, neon 91.62. Webcite
  (tables 95.21, text 91.50) and Agentic Plus (94.75, 90.56) match that profile. Agentic Plus over LlamaParse
  Agentic is +4.8 tables and +3.4 text.
- **No open general model reads like that.** Qwen3.8-27B thinking scores 76.86 on tables and 81.66 on text as a
  page reader, below our 4B readers. This is why yesterday's arbiters (models that pick between two readings) and
  the 122B re-read gained nothing: the larger open model is the weaker table reader.

### 3.2 Charts: a multi-pass pipeline

One-pass frontier models score 41 to 79 on charts. The systems above 85 all run a separate chart pipeline:
Webcite 93.33, Agentic Plus 92.65, Reducto 89.21, Pulse 86.89. Agentic Plus spends about 42K input and 6K output
tokens per chart page and gains 15.3 chart points over LlamaParse Agentic. We are at 88.33 by the same route
(vector measurement plus three reads). The remaining gap is values that must be measured (section 2).

### 3.3 Forms and layout

- **Forms.** Webcite's 90.38 is the outlier; the next best are Extend 88.27 and Agentic Plus 87.72. I have no
  page-level data for it. Our own loss table points at field inventory and caption fidelity.
- **Layout.** We lead: 90.55 against 88.23 and 87.69.

## 4. Open-weight model audit (late 2026)

**No open-weight model on the board outclasses our readers.** The live board's best open rows are OCRia-1 85.59,
KDL-nano-v2 80.45, Chandra 2 79.25, Infinity-Parser2 Pro 78.83, LightOnOCR-3 4B 78.75 and Qwen3.8-27B thinking
74.80. No open-weight row has been added since OCRia-1 on 2026-11-23. PR #354 (schift-ocr-2, 81.73) is a closed
API.

Candidates that are not on the board. Benchmark numbers are from the model cards.

| Model | Size, licence | Released | Card claims | Verdict |
|---|---|---|---|---|
| `thinkingmachines/Inkling-2-Mini` | 26.4B MoE, 5.4B effective active; Apache-2.0; vLLM recipe; images to 4096 px | 2026-11-17 | OmniDocBench v1.6 92.8 (Qwen3.8-27B 91.5). Chartography 22.1, **72.5 with a Python tool** (Qwen3.8-27B 12.2 and 52.1). ScreenSpot Pro 76.5 / 87.7 (Qwen 57.6 / 78.9) | **Replaces Qwen3.8-27B as the second, larger tool-using model** (bet 1). About 53 GB in BF16: one 96 GB GPU |
| `ibm-granite/granite-docling-v2-2b` | 2.2B; Apache-2.0; vLLM | 2026-11-23 | Page-text similarity (1 − NED): ParseBench 2 92.6 (dots.mocr 88.3, Chandra 83.1), RealDocBench 91.3 (others at most 81.5), olmOCR-bench 98.2. Tables as OTSL | **Test as scan reader and table re-reader** (bets 2, 3). Its metric is not `text_next`, and OCRia-1 is not in its table |
| `ibm-granite/granite-vision-5.0-4b` | 4.0B; Apache-2.0; vLLM | 2026-11-30 | Crop tasks: `<chart2csv>`, `<tables_html>`, `<tables_otsl>`, schema-driven key-value. SFT average 86.8 against 77.1 for v4.1; GRPO adds 0.6 | **Table-crop re-reader** (bet 2). Not for chart values (section 6) |
| `baidu/Unlimited-SVG` | 3.3B MoE, 0.5B active; MIT; vLLM | 2026-12-01 | Redraws an image as SVG; low temperature advised for charts | Optional tool inside bet 1 for raster charts. Geometric accuracy unknown |
| `davanstrien/ocr-decision-0.8b` | 0.9B; Apache-2.0 | 2026-11-29 | Yes/no checks of a transcription against the page: AUROC 0.985 to 1.0 for hallucinated text | Shows a 0.8B critic can be trained cheaply (bet 5). Its own checks are too coarse for us |
| `PaddlePaddle/PP-DocLayoutV4` | Apache-2.0 | 2026-08-27 | OmniDocBench v1.6 pipeline 96.33 to 97.44 over V3 | Drop-in for the layout arbiter; small (section 8) |
| `PaddlePaddle/PaddleOCR-VL-1.8` | 1.0B; Apache-2.0 | 2026-08-31 | Top OmniDocBench v1.6 among its comparisons | Low prior: version 1.6 scores 71.83 on the board |
| `meta-models/Muse-Glimmer-30B`, `google/gemma-4-31B-it` | 30B; Apache-2.0 | 2026-08, 2026-03 | OmniDocBench 75.8 (v1.5) and 82.5 (v1.6) | Worse than Qwen3.8-27B on documents. Skip |
| `Qwen/Qwen3.8-Flash-Next` | 125B on the card, 180B of weights; Qwen community licence | 2026-08-24 | No document numbers found | Needs both GPUs. Skip (section 8) |
| GLM-5.3, DeepSeek-V4.1-Flash, Kimi-K3.1-Pro, Inkling-2-Small, Mistral-Large-4, Qwen3.8-2.4T | 321B to 2.8T | | | Do not fit 2× 96 GB |
| `datalab-to/surya-parsebench-rl` | 0.7B; OpenRAIL | 2026-10-12 | Trained with RL on ParseBench documents | **Forbidden** by the no-leakage rule |
| Nanonets OCR-3 | | | 93.1 on olmOCR-bench (vendor) | No public weights found |

**Where our stack is outdated:**

- **The second, larger model.** Qwen3.8-27B (August) is behind Inkling-2-Mini on tool use and grounding by the
  card's numbers, and Inkling runs about a fifth of the active parameters per token.
- **Table re-reading.** We have no reader whose output is rectangular by construction. The two Granite models
  emit OTSL, which cannot produce uneven rows.
- **Page readers.** Chandra-OCR-2 and OCRia-1 are still the best open readers with ParseBench 2 evidence.
  granite-docling-v2-2b is the one credible challenger, on scans.
- **Charts and forms specialists.** None beats what we have. OCRia-1 was trained with chart rewards and scores
  77.66 on charts alone; our pipeline scores 88.33.

## 5. The five bets, ranked by expected gain per dollar and effort

| # | Bet | Dimensions | Expected overall gain | GPU cost | Gate |
|---|---|---|---:|---|---|
| 1 | Chart measurement agent with a Python tool | charts | +0.50 to +0.75 | $6 to $10 | Colab, about 8 CU |
| 2 | Table failure detection and constrained re-read | tables | +0.25 to +0.45 | Colab, about 15 CU | CPU, then Colab L4 |
| 3 | Scan reader bake-off | text, tables | +0.15 to +0.45 | Colab, about 10 CU | Colab L4 |
| 4 | Forms: field inventory first, then a schema fill | forms | +0.30 to +0.50 | $3 to $5 | CPU, then 5 CU |
| 5 | A trained table-grid critic | tables | +0.15 to +0.35 | 25 to 35 CU | AUROC on public tables |

Bets 2 and 5 overlap: both act on the same failing table pages. Summed at the centre the five give about +1.6; at
half realisation, about +0.8.

Compute available: 177 Colab units are about 33 A100-40GB hours or 104 L4 hours. CloudRift is $2.10 an hour for
one 96 GB GPU.

### Bet 1. Chart measurement agent: the model writes code that measures the chart

**Plan.**

1. **One episode per chart, not per page.** Each chart box gets its own crop at 2048 px or more. This alone
   addresses the 37 pages with four or more charts (mean 75.2).
2. **Model.** Inkling-2-Mini on one 96 GB GPU under vLLM with tool calling. Qwen3.8-27B-FP8 is the fallback and
   the model for the free gate.
3. **Tools,** in a sandboxed Python session with no network:
   - `paths()`: the chart region's vector primitives from pypdfium2 as a table (kind, fill and stroke colour,
     bounding box, vertices).
   - `words()`: text-layer words with boxes (tick labels, legend entries, data labels).
   - `crop(box, zoom)`: a zoomed image of any region.
   - `color_mask(rgb, tol)` and column or row pixel profiles, for raster charts.
   - `fit_axis(tick_boxes, tick_values)`: the pixel-to-value mapping, linear or log.
   - `overlay(table)`: draws the current table back onto the crop as markers at the computed pixel positions.
4. **Loop.** Read the structure (title, legend, categories). Calibrate the axes from tick labels. Bind marks to
   series by legend swatch colour and to categories by position. Compute the values in code. Call `overlay` and
   correct what does not sit on a mark.
5. **Acceptance without labels.** The agent's table replaces the current one only when every legend entry is
   bound and every value has a mark within a pixel tolerance. Otherwise the page keeps today's three-read vote.

**Why this is not one of the dead ends.** Snapping a read table to vector marks lost because the table's
structure and bindings were already wrong. Here the table is derived from the geometry, and the binding is done
by a reasoning model with code. Nothing is voted.

**Evidence.**

- 232 unlabelled pages in the tuning set have measurable vector marks and still lose 17.3 page-points to wrong
  values.
- The Inkling-2-Mini card reports Chartography at 22.1 without tools and 72.5 with Python; Qwen3.8-27B goes from
  12.2 to 52.1. The Chartography paper (arXiv 2608.10677) names sparse axis labels and 3D geometry as the main
  failures, which are our two worst classes.
- Visual Self-Refine (arXiv 2602.16455) reports gains from drawing the model's own point localisations back onto
  the chart.

**Expected gain.** Unlabelled pages hold 10.0 chart points on the tuning pages. Recovering 30% to 45% is
+3.0 to +4.5 chart points, +0.50 to +0.75 overall. That would put charts near 92, where Agentic Plus and
Webcite are.

**Cost and time.** About 720 unlabelled charts on ParseBench 2 at 8K to 10K output tokens each is 6M to 7M
tokens: about 3 hours on Qwen3.8-27B ($6.50), likely less on Inkling-2-Mini (its throughput here is unmeasured).
Add the chart pages of RealDocBench and olmOCR-bench. Engineering: 3 to 4 days, mostly the tool sandbox and the
acceptance rule.

**Biggest risk.** A 27B-class model may not hold an eight-step tool loop reliably; the Inkling card itself warns
of long reasoning loops. 3D charts have no linear axis, and series drawn in one colour cannot be bound by colour.

**Gate.** 48 chart pages from the tuning set, drawn at random from the 329 unlabelled pages in fixed numbers per
kind: 16 vector line, 12 raster, 10 3D, 10 with four or more charts. Qwen3.8-27B-FP8 on a Colab A100-40GB, about
85 charts, about 1.5 hours, about 8 CU, $0.

- **Keep it if:** mean `chart_next` on the 48 pages up by at least 4.0 points, at most 6 pages down by more than
  0.02, and the acceptance rule passing on at least half of the charts.
- **Drop it if:** under +2.0.
- **Between:** one rerun on Inkling-2-Mini on CloudRift, about $1.30.

### Bet 2. Table failures: detect them without labels, re-read with a reader that cannot produce them

**Plan.**

1. **Validators on every table,** all generic:
   - rows of equal width once spans are expanded;
   - on pages with a text layer, the words of each column share a horizontal band, and no cell's words fall in
     another column's band;
   - the row count against the text layer's line clusters, and exact repeated rows;
   - a vertical gutter through the whole table with header text repeated on both sides (two tables side by side);
   - an answer cut off at the token limit.
2. **Re-read on failure,** from a high-resolution crop of the table:
   - an OTSL reader (granite-vision-5.0-4b with `<tables_otsl>`, or granite-docling-v2-2b);
   - or Chandra-OCR-2 and OCRia-1 again under vLLM grammar-constrained decoding, with the column count fixed
     from the text layer's column bands and every body row held to that many cells;
   - split first when the gutter test fires, and split tables over 300 cells into row bands with the header
     repeated.
3. **Cell text from the PDF.** On pages with a text layer, words are assigned to cells by position, so the
   re-read only has to get the structure right.
4. **Selection by the validators.** The candidate that passes with the best column consistency wins. If none
   passes, the page keeps its original table. No model A/B choice is involved.

**Evidence.**

- Agentic Plus's whole table lead is on our failing pages (section 3.1), and it averages 76.5 on the 89 pages
  where we score under 0.5.
- The uneven-row check alone flags 12% of pages holding 35% of the loss. The earlier text-layer measure (cells
  whose words lie in another column) flagged 67 tuning pages losing 1.55 points.
- Column shifts and extra columns are what free HTML generation does when one cell is misplaced. A reader that
  must fill a fixed grid cannot make that error.
- DEC (arXiv 2608.09842) improves three frozen table parsers by 1.57 TEDS on average with decomposition, a
  consistency gate and rollback.

**Expected gain.** The flagged pages should hold about 4.5 of the 10.17 tables-dimension points lost.
Recovering 35% to 45% is +1.6 to +2.0 on tables, +0.25 to +0.35 overall; up to +0.45 if the scanned complex
headers respond. The ceiling shown by Agentic Plus is +0.83 overall.

**Cost and time.** The re-readers are 2B to 4B models: about 400 flagged ParseBench pages plus the outside
benchmarks fit in about 15 Colab units. Engineering: 3 days.

**Biggest risk.** The earlier text-layer column repair (`recolumn`) failed on repeated values and wide labels;
the validators share that weakness on rectangular tables whose columns are shifted. On scans there is no text
layer, so only the row-width and gutter checks apply.

**Gate.**

- **CPU, $0:** count how many of the 89 tuning pages under 0.5 the validators flag. Keep it at 60 or more, with
  at most 10% of pages scoring 0.95 or more flagged.
- **Colab L4, $0:** 60 pages drawn at random from the 166 uneven-row tuning pages (mean about 71). Keep it at a
  mean of 80 or more with at most 8 pages down; drop it under 75.

### Bet 3. Scan reader bake-off

**Plan.** Run granite-docling-v2-2b, PaddleOCR-VL-1.8 and Inkling-2-Mini as page readers on the 190 tuning pages
without a usable text layer (86 scanned text, 22 thin-layer text, 82 scanned complex headers). Score each as the
forced reader on those pages. A reader that wins a whole class replaces ours on that class, routed by the
existing no-text-layer test. There is no per-page selection, which is where the jury stalled.

**Evidence.**

- Scanned and thin-layer text pages hold 0.90 overall points; scanned complex headers hold 0.36.
- granite-docling-v2-2b's card puts it 10 to 14 points of text similarity above dots.mocr and Chandra on
  RealDocBench, which is 70% scans.
- Agentic Plus shows the scanned-table headroom is real (+16 points on those 82 pages). It does not show that for
  scanned text (+2.4 points).

**Expected gain.** +0.15 to +0.45 overall, with wide uncertainty. RealDocBench should move the same way, since
408 of its 581 documents are scans.

**Cost and time.** Three small models on 190 pages: about 10 Colab units on an L4, plus an A100 hour for
Inkling-2-Mini if a quantised build loads. Engineering: 2 days for the adapters.

**Biggest risk.** The card's metric is character similarity, not `text_next`, and the worst scanned pages
(handwriting, Indic scripts) defeat Agentic Plus too.

**Gate.** The bake-off is the gate, at $0. Keep a reader that reaches 84.5 or more on the 86 scanned text pages
(ours 81.1) or 80 or more on the 82 scanned complex-header pages (ours 74.8). Drop the bet otherwise.

### Bet 4. Forms: build the field inventory from the PDF, then have the model fill it

**Plan.**

1. **Inventory from geometry.** Fields come from AcroForm widgets, drawn boxes, underline rules, comb cells and
   check-box squares in the PDF's vector drawing. On scans they come from Docling Heron's check-box and key-value
   classes.
2. **Numbered marks.** Each field is drawn on the page image with a number.
3. **Schema fill.** Qwen3.8-27B or Inkling-2-Mini answers under vLLM structured output with one entry per mark:
   the caption, the value, the state. It cannot drop a field or add one.
4. **Text from the PDF.** The caption is the text-layer span the model points to, and the value is the text-layer
   words inside the field's box. The model decides associations; it does not transcribe.

**Evidence.** 53% of forms loss is minor errors that are never scaled down: omitted empty fields and unchecked
options, garbled captions, printed text in blank fields, extra text in values. Each is an inventory or copying
error, not a reading error. Webcite is 3.96 forms points ahead of us.

**Expected gain.** Removing 40% of the minor-error loss is +2.8 forms points, +0.47 overall. I put the range at
+0.30 to +0.50.

**Cost and time.** About 600 ParseBench form pages and 390 RealDocBench documents on Qwen3.8-27B: about 2 hours,
$3 to $5. Engineering: 4 days.

**Biggest risk.** This is the area where the audit removed benchmark-fit rules. The inventory must use geometry
only, and RealDocBench must be scored before ParseBench. The scorer's fields may also differ from drawn fields,
for example a blank marked only by dotted leaders.

**Gate.**

- **CPU, $0:** on 50 random form pages from the tuning set, detected fields against the reference's field count.
  Keep it at 85% recall or more with at most 15% spurious fields.
- **Colab A100, about 5 CU:** the fill on those 50 pages and on 60 RealDocBench documents. Keep it at +3.0
  `forms_v2` or more with RealDocBench not down; drop it under +1.5.

### Bet 5. A trained table-grid critic (the one training item)

**Plan.**

1. **Data.** Run Chandra-OCR-2 and OCRia-1 on about 20,000 pages of public table datasets with ground truth
   (PubTables-1M, FinTabNet). Label each output by GriTS against the truth. These are real reader errors, not
   synthetic ones, and no ParseBench page is involved.
2. **Model.** Fine-tune a 0.8B to 2B vision model (the base of `ocr-decision-0.8b` is a Qwen3.5-0.8B) to score,
   in one forward pass, whether a table rendered over its page image matches it.
3. **Use.** Rank the candidate tables of bet 2, and pick between our two readers where the validators cannot.

**Evidence.** The per-page best of our two readers is +2.12 tables points (+0.35 overall), and nothing so far
selects it: the Qwen3.8 arbiter moved 46 pages up and 30 down. `ocr-decision-0.8b` reaches AUROC 0.985 or more on
out-of-distribution OCR checks from a 0.8B fine-tune.

**Expected gain.** +0.15 to +0.35 overall, part of it shared with bet 2.

**Cost and time.** Reader inference on 20,000 pages is about 20 Colab units; training is 5 to 10 A100 hours.
About 30 units in all, $0. Engineering: 4 days.

**Biggest risk.** Public tables are cleaner than ParseBench's insurance and dense tables, so the critic may not
transfer.

**Gate.** On public tables not used in training, AUROC of 0.90 or more for "this grid has a structural error".
Then on 100 tuning pages where the two readers differ, the better one picked on at least 75% of decided pages.
Drop it under 65%.

## 6. Fine-tuning assessment

**Frozen models with a better architecture beat training for charts, forms and page reading at our compute. One
small discriminative model (bet 5) is worth training.**

| Option | Verdict | Reason |
|---|---|---|
| LoRA or GRPO for chart value reading | No | IBM trained granite-vision-5.0 on ChartNet (over a million charts) and ran GRPO for about 48 GPU-hours per adapter; GRPO added 0.6 points to its average. OCRia-1 was trained with chart rewards and scores 77.66 on charts; our frozen pipeline scores 88.33. A model that estimates a value by eye misses a 2%-of-range tolerance; code that measures it does not |
| Full-page SFT or RLVR of a reader | No | OCRia-1 needed about 101,000 curated pages and RLVR. 33 A100-40GB hours is one to two orders of magnitude short |
| LoRA for spanned-table HTML | No | The failure is structural drift in free generation. Constrained decoding and OTSL readers remove it without training |
| LoRA for form key-value alignment | No | The loss is inventory and copying (bet 4), not association quality |
| A small critic for table grids | Yes, after bet 2 | Discriminative, 0.8B to 2B, labels come free from public ground truth, and it attacks selection, which is what capped yesterday's arbiters |

## 7. Order of work

1. **Day 1, $0:** the CPU gates of bets 2 and 4, and the tool sandbox for bet 1.
2. **Day 2, about 20 CU:** the Colab gates of bets 1, 2 and 3.
3. **Days 3 to 6:** build what passed. One CloudRift rental of about 4 hours ($8 to $10) for the chart agent and
   the forms fill together, with the queue full for the whole rental.
4. **Milestone:** RealDocBench and olmOCR-bench before scoring the ParseBench held-back pages, as before.
5. **Bet 5** only if bet 2's validators leave the rectangular-but-shifted tables unsolved.

GPU spend for the whole plan: $10 to $15 on CloudRift and 60 to 80 Colab units.

## 8. Not worth pursuing

| Idea | Why not |
|---|---|
| A bigger open VLM as page or table re-reader (Qwen3.8-Flash-Next, GLM-5.3, another 122B pass) | General open VLMs read tables worse than our 4B readers (Qwen3.8 thinking: 76.86). The 122B re-read was negative |
| More jurors, voting or MBR among readers | +0.05 measured. The losses are failed pages, not disagreements of a few words |
| More VLM A/B arbitration, or a larger arbiter | +0.07 and +0.05 measured. The arbiter cannot see what the reader could not read |
| Chart fine-tuning | Section 6 |
| Decomposition for large tables alone | Pages over 800 cells hold 12% of table loss. It is a step inside bet 2 |
| Text on born-digital pages | 55.6% of text loss, but Agentic Plus is behind us on the pages where we score 0.9 or more. No lever found |
| Handwriting and Indic-script pages | Agentic Plus averages 47.3 on our 31 worst text pages |
| PP-DocLayoutV4 swap | Layout already leads the board. Under +0.15 overall |
| `ocr-decision-0.8b` as a scan selector | It detects loops, missing blocks and wrong-page text; our scan errors are at word level |
| Unlimited-SVG as its own bet | Raster unlabelled charts are 23% of chart loss and its accuracy on charts is unknown. Try it as a tool after bet 1's gate |
| `surya-parsebench-rl`, or anything tuned on ParseBench | Breaks the no-leakage rule |

## 9. Caveats

- **Tuning pages only.** Every headroom number is from the tuning pages. The held-back pages score lower on charts
  (86.04 against 88.82) and layout (86.74 against 91.60), so gains on the tuning pages will not transfer one for
  one.
- **Agentic Plus on charts and forms, and Webcite page by page, were not scored.** Sections 3.2 and 3.3 rest on
  board numbers.
- **Open readers on our failing pages were not scored.** Bet 2's re-readers and bet 3's readers have no
  ParseBench evidence yet; their gates supply it.
- **Model-card numbers are vendor-reported.** Inkling-2-Mini's throughput, its tool calling under vLLM and a
  quantised build for an A100-40GB are unverified.
- **Licences.** Inkling-2-Mini and the Granite models are Apache-2.0. Chandra-OCR-2 and OCRia-1 keep their
  modified OpenRAIL-M terms.

## Sources

- Live board and PRs: `run-llama/ParseBench` `leaderboard-v2.csv` (2026-12-03),
  [PR #309 Webcite](https://github.com/run-llama/ParseBench/pull/309),
  [PR #354](https://github.com/run-llama/ParseBench/pull/354)
- Published outputs: [llamaindex/ParseBench-2-results](https://huggingface.co/datasets/llamaindex/ParseBench-2-results)
- Model cards: [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini),
  [granite-docling-v2-2b](https://huggingface.co/ibm-granite/granite-docling-v2-2b),
  [granite-vision-5.0-4b](https://huggingface.co/ibm-granite/granite-vision-5.0-4b),
  [Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG),
  [ocr-decision-0.8b](https://huggingface.co/davanstrien/ocr-decision-0.8b),
  [PP-DocLayoutV4](https://huggingface.co/PaddlePaddle/PP-DocLayoutV4),
  [PaddleOCR-VL-1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8),
  [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B),
  [Muse-Glimmer-30B](https://huggingface.co/meta-models/Muse-Glimmer-30B),
  [surya-parsebench-rl](https://huggingface.co/datalab-to/surya-parsebench-rl)
- Papers: [DEC, arXiv 2608.09842](https://arxiv.org/abs/2608.09842),
  [Chartography, arXiv 2608.10677](https://arxiv.org/abs/2608.10677),
  [Visual Self-Refine, arXiv 2602.16455](https://arxiv.org/abs/2602.16455),
  [ParseFixer, arXiv 2606.11977](https://arxiv.org/abs/2606.11977),
  [OCRia-1, arXiv 2611.00092](https://arxiv.org/abs/2611.00092),
  [ChartNet, arXiv 2603.27064](https://arxiv.org/abs/2603.27064)
- Local: `docs/results/2026-12-02-open90-v6-colab-results.md`, `2026-12-02-open90-tables.md`,
  `2026-12-02-open90-charts-and-plan.md`, `2026-11-29-mixed-v5.md`; run `runs/fable90/v6-final-dev`
