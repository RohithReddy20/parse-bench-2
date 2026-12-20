# Breaking 91: where the tuning-page points are lost and four bets that could reach them

Date: 2026-12-03. Author: Opus (`claude-opus-5-5`), read-only research pass, task `R1-opus-failure-archaeology`.
Base: `open90-v6` at `6146f3f`, config `configs/open90_v6.yaml`. No GPU was used and no code changed. Only **tuning**
pages were opened: the pages settings are chosen on, called "dev" in run names and in the tables below. Every page
shown below comes from `runs/fable90/v6-final-dev/gt`, which holds tuning cases only. The held-back pages, never
used to choose settings, were not opened.

**Bottom line.** The 10.45 points lost on the tuning pages are not spread evenly. Most of the gap to the leaders is
in three structural faults that no tweak to our current pipeline touches:

1. **Table header trees and table boundaries.** On the pages where LlamaParse Agentic Plus beats us by the most, our
   cell values are already correct. We lose because we flatten multi-level headers and merge stacked tables.
2. **Chart values that are eyeballed instead of measured.** Our values look rounded and sometimes miss by a factor of
   10, even on vector charts where the exact geometry is in the PDF.
3. **Forms read as a text transcription instead of a list of fields.** Every system on the board stalls at about 86
   here.

Scanned text in non-Latin scripts and handwriting is a fourth, harder bucket.

Scored on our tuning pages, **Agentic Plus and open90_v6 fail on largely different pages.** Taking the better of the
two on each page would score **93.7 on the tuning pages**, against 89.55 for us and 90.89 for Agentic Plus. The
headroom is real, and it is complementary rather than the same hard pages everyone fails.

---

## 0. How this was measured

- **Our scores** are the per-page `_evaluation_report.json` files of `v6-final-all` (non-layout cases) and
  `v6-final-all-lay` (layout cases), filtered to the tuning pages with `src/evalkit/splits_data/v1.json`. They
  reproduce the published tuning-page numbers exactly: text 88.11, formatting 92.80, tables 89.83, charts 88.82,
  layout 91.60, forms 86.15, overall 89.55.
  - `v6-final-dev/scores.json` disagrees slightly (text 87.89). Use the tuning pages of `v6-final-all` as the
    canonical numbers.
- **Agentic Plus scores.** I downloaded `llamaindex/ParseBench-2-results/results/llamaparse_agentic_plus` and
  re-scored only its 3,412 tuning cases, with the pinned harness (`6e4479a`) against the pinned ground truth
  (`2e95407`).
  - Result: **90.89 on the tuning pages.** Text 89.60, formatting 93.46, tables 94.81, charts 92.57, layout 88.88,
    forms 86.01.
  - That is consistent with its 90.95 on the board.
- **Not completed: scoring the other cached parsers and the open-model oracle union.** Scoring them in parallel
  overloaded the MacBook Air and the director stopped it. Their outputs for the tuning pages are re-downloadable, and
  each gate below says which ones to score, one at a time and on targeted pages only.
- **Webcite** (`run-llama/ParseBench#309`) is not in the results dataset, so its outputs could not be inspected.
- **Conversions.** The overall score is the mean of six dimensions, so 1 dimension point = 0.167 overall, and
  +0.30 overall = 1.8 dimension points. One tuning page is worth this many dimension points:

| subset | dimension points per dev page |
|---|---:|
| text (text score) | 0.253 |
| text (formatting score) | 0.199 |
| tables | 0.128 |
| complex_table_headers | 0.103 |
| financial_tables | 0.048 |
| insurance_filing_tables | 0.039 |
| dense_tables | 0.041 |
| charts | 0.214 |
| forms | 0.231 |
| fillable_forms | 0.158 |
| layout | 0.238 |

## 1. Where the tuning pages lose points (dimension points lost, out of 100 per dimension)

| Dimension | Lost | Where it lives |
|---|---:|---|
| **Forms** | 13.85 | `forms` 13.27 (379 pages, mean 0.849), `fillable_forms` 0.59 |
| **Text** | 11.89 | Scanned-page OCR 4.29 (90 pages, mean 0.811); non-Latin scripts 2.12 (39 pages, mean 0.785); handwriting 1.58 (13 pages, mean **0.519**); multi-column 1.47; the rest 2.43 |
| **Charts** | 11.18 | Charts that need estimating, vector 5.29 (156 pages); estimate, few paths 2.05; **estimate, raster 1.96 (57 pages)**; labelled 1.89 |
| **Tables** | 10.17 | `tables` 3.10 (390 pages); **`complex_table_headers` 3.06 (121 pages, mean 0.755, 10 pages at 0)**; dense 1.57; insurance 1.36; financial 1.08 |
| **Layout** | 8.40 | `annotated` 6.07 (252 pages, mean 0.899). We already lead Agentic Plus by 2.71 |
| **Formatting** | 7.20 | Text-page formatting 5.95; headings, strikeout and underline 1.24 together |

### Text (11.89)

- **Scanned vs born-digital.** 86 tuning pages have no text layer. They lose 4.11 (mean 0.811). The 309 born-digital
  pages lose 7.78 (mean 0.901).
- **Missing content vs severity caps.** 5.14 is content never output; 6.74 is severity caps. Caps dominate: one
  critical event, such as a wrong number or identifier (134 events) or a changed name (54), costs about 10% of a page.
- **Ten pages score 0, costing 2.5 dimension points:**
  - three handwriting pages;
  - Bengali, Kannada, Malayalam and Tamil pages (Tamil: word recall 0.02);
  - a chemistry paper with 49 wrong numbers;
  - code, a PhD scan and a Traditional-Chinese paper.
- **What this means.** Our two 4B readers break on non-Latin scripts and on degraded or handwritten scans. That is a
  reader-capability failure, not a selection failure.

### Tables (10.17)

- **Half the loss is caps, not missing content.** Content 4.96, caps 5.21. Using the harness's own policy:
  - Ignoring only the header and column-structure event classes would restore **2.58 dimension points** of caps:
    `extra column`, `systematic column error`, `header rows differ`, `row-label header differs`,
    `tables merged/split`, `spanned cell not repeated` and `column groups wrapped`.
  - Ignoring every event would restore 5.21.
  - Structural errors also lower the content score, because the scorer matches (row, column-header path, value)
    triples. So 2.58 is a lower bound on the structure bucket.
- **Most frequent events** (complex_table_headers / tables): systematic column error 250 / 162, extra column
  175 / 97, label reworded 202 / 248, repeated row 86 / 64.
- **Scans.** 82 of the 121 `complex_table_headers` tuning pages are scans with no text layer. They hold 2.14 of that
  subset's 3.06 points. Every other table subset is 100% born-digital.

### Charts (11.18)

| | Ours | Agentic Plus |
|---|---:|---:|
| Content lost | 7.11 | 4.70 |
| Caps lost | 4.07 | 2.73 |
| `value off` events | 1,949 | 1,035 |
| `wrong value` events | 928 | 318 |
| Value shortfall (page-units) | 16.9 | 8.2 |
| Title shortfall (page-units) | 17.9 | 5.2 |
| Recall shortfall (page-units) | 32.6 | 21.6 |
| Precision shortfall (page-units) | 25.9 | 15.5 |

The gap is **value accuracy**. Agentic Plus has less than half our wrong values.

### Forms (13.85)

- **Missing content vs caps.** Content 8.48, of which much is coverage: atoms never located. Caps 4.78.
- **Lane scores:** empty fields 0.903, filled values 0.882, check boxes 0.949, signatures 0.955.
- **Events:**
  - empty field omitted 1,852
  - caption garbled 760
  - unchecked option omitted 541
  - value without its caption 371 (major)
  - printed text in a blank field 267
  - unchecked state lost 255
  - invented value 204 (critical)
  - wrong value 121 (critical)
- **Agentic Plus ties us** (−0.12), and on 8 of our 14 worst pages it scores exactly the same as we do.
  Forms is a shared ceiling of transcription-style parsers, not a weakness specific to us.

## 2. Agentic Plus vs open90_v6, page by page (tuning pages)

| Subset | AP − ours (dimension points) | AP wins (gross) | We win (gross) |
|---|---:|---:|---:|
| tables (all 5 subsets) | **+4.99** | **6.58** | 1.59 |
| ↳ complex_table_headers | +1.77 | 1.91 | 0.14 |
| ↳ tables | +1.35 | 2.13 | 0.78 |
| ↳ dense / insurance / financial | +0.92 / +0.56 / +0.39 | 1.13 / 0.87 / 0.54 | 0.21 / 0.31 / 0.15 |
| charts | **+3.75** | **6.38** | 2.63 |
| text | +1.72 | 4.56 | 2.84 |
| formatting (all) | +0.85 | 2.68 | 1.82 |
| forms (all) | −0.14 | 2.22 | 2.35 |
| layout | −2.71 | 2.29 | 5.00 |

The oracle of the two systems (the better one on each page) is 89.55 + 24.7/6 = **93.7 on the tuning pages**. The
leaders are not better everywhere: they are right on different pages, and the per-page evidence says why.

### Forensic cases (all tuning pages)

**`complex_table_headers/complex_header_006`: ours 0.00, Agentic Plus 1.00.**
- Every number is identical in both outputs.
- We merged five stacked sub-tables (Insects, Pollinator, Amphibians, …) into one `<table>`. We also flattened the
  two-row header into cells such as `1.5C<br/>GWL`, with `Std` beside them.
- Agentic Plus wrote one `<table>` per block, each with a two-level `<thead>` (`<th colspan="2">1.5C</th>` over
  `GWL | Std`).
- The flattening cost us `systematic column error` ×24 and `extra column` ×24, which capped the page to 0.

**`tables/FBLB-134215544_page106`: ours 0.00, Agentic Plus 1.00.**
- Values are identical again.
- We split `Year: 2019` into two header cells.
- We also pulled the form-style metadata above the table (`Experience Current As Of 20 23`, `Basic Limits:`,
  `Total Limits:`) into the header rows. The result was 18 systematic column errors.
- Agentic Plus kept that metadata as text above the table and wrote a clean two-row header.

**Chart pages:**

| Page | Ours → AP | What we got wrong |
|---|---|---|
| `charts/The_State_of_UK_Competition_Report_2024_p31` (raster image) | 0.00 → 1.00 | Every value 10× off (4.5 for 0.45, −2.0 for −0.2): axis-scale misread |
| `charts/ac8b3538-en_p48` (vector, 215 paths) | 0.36 → 1.00 | Rounded eyeball values 13.0 / 12.0 / 11.0 where the truth is 14.4 / 13.9 / 13.8 |
| `charts/MonthlyTreasuryStatement_202509_p8` (555 paths) | 0.30 → 0.76 | 115 for 125, 130 for 144 |
| `charts/Goldman_Sachs_BUY_report_p6` (116 paths) | 0.38 → 0.94 | 100 / 180 for 76 / 224 |

The three vector pages carry exact geometry in the PDF, yet our values came from looking at the picture.

**Agentic Plus vs us by chart class:**

| Chart class | Pages | We lose | AP loses | AP wins on |
|---|---:|---:|---:|---:|
| Vector, needs estimate | 156 | 5.29 | 3.52 | 2.87 |
| Raster, needs estimate | 57 | 1.96 | **0.57** | 1.55 |

On raster charts Agentic Plus measures where we estimate.

**`forms/filled__canada--21_ISP-1151--p13__typed`: ours 0.29, Agentic Plus 0.29.**
- We output a faithful matrix of radio buttons as a table of `[ ]` / `[x]` cells.
- The ground truth has 67 field atoms (one per option, each labelled with its question path). Only 9 were located,
  so both systems hit the coverage cap.
- Several other bottom pages show the same identical-score pattern: 0.11/0.11, 0.31/0.31, 0.36/0.36, 0.40/0.40,
  0.43/0.43, 0.45/0.45.

## 3. Root causes

1. **The table pipeline has no stage that owns structure.** Two 4B page readers emit flattened HTML. Every repair
   after them edits that grid: `regrid`, `stacked`, `head_fill`, `merge_apart`, the 122B re-read, and the Qwen3.8 A/B
   arbiter (a model that picks between two readings). When neither candidate has the header tree, choosing between
   them cannot help, which is why the arbiter gained only +0.07.
2. **Chart values come out of the VLM's mouth.** The vector measurement replaces a value only when it can bind a mark
   to a cell from geometry alone. Binding fails on exactly the pages above. Nothing measures raster charts at all.
3. **Forms are parsed as text, then rewritten.** The `form-kv` rewrite edits a draft transcription under a 93%
   word-retention guard. A field the draft never wrote cannot appear. That covers blank fields, the options of
   unchecked boxes and captions of rows inside a grid. Those are the top three form events (2,393 + 760 events).
4. **Script and degradation coverage of the readers.** The readers produce zero-score pages on Indic scripts,
   handwriting and low-quality scans. Page-level voting between two similar 4B readers cannot fix a script that
   neither of them reads.

## 4. The bets, ranked

Expected changes are to the overall ParseBench 2 score on the tuning pages. Every one replaces a stage of the
pipeline. None tunes the current stage.

### Bet 1: build tables structure-first, with a header tree generated against a fixed, verified body

**Hypothesis and mechanism.** Split table parsing into two steps:

- **(a) Body.** Keep our current body cells. Their values are already right on the high-loss pages, and on
  born-digital pages they are checked against the text layer.
- **(b) Structure.** A separate structure step answers only three questions:
  - Where does one table end and the next begin (stacked blocks, side-by-side tables)?
  - Which top rows and left columns are headers?
  - What is the header tree: rows, colspans and rowspans, and which header path each body column takes?

**The structure step's input:**

- the table crop at high zoom;
- our body as a fixed grid with numbered columns;
- the text-layer or OCR header tokens with their x-ranges.

**Its output:** a small JSON header tree, not a new table.

**A deterministic checker accepts the tree only if:**

- every header token exists in the source tokens;
- leaf headers number exactly as many as the body columns;
- each span's x-extent covers its children's token x-ranges.

If the checker rejects the tree, the page keeps today's table.

**Who produces the structure:**

- **Zero-shot first:** Qwen3.8-27B (already in the stack).
- **If that is not good enough:** a LoRA on a 4B base, trained on synthetic HTML tables with random multi-level
  headers, rendered to PDF and image. Synthetic data is generic, has zero benchmark overlap, and fits free Colab
  A100-40GB.
- **Alternative:** an off-the-shelf open table-structure model (Table Transformer v1.1, TableFormer) as a second
  proposer.

**Measured headroom on the tuning pages:**

- Agentic Plus wins 6.58 table dimension points gross. On its biggest wins the values match and only the structure
  differs.
- The structure-event caps alone are worth 2.58 points, a lower bound because triple content also recovers.
- complex_table_headers plus tables hold 6.16 of the 10.17 lost points.
- **Realistic capture: 2.0–3.5 table points, so +0.33 to +0.58 overall.**

**Why prior work could not reach it.** Every earlier attempt was one of three things:

- grid surgery on reader HTML (dead-end heuristics);
- full-table re-reads that re-exposed values, so the 122B strips introduced new value errors;
- a choice between two flattened candidates (the arbiter).

None asked a model for structure alone with values frozen, and none had a checker that can reject a hallucinated
header.

**Strongest reason it could fail.**

- **No text layer on most complex headers.** 82 of the 121 `complex_table_headers` tuning pages are scans, so the
  token check falls back to OCR tokens, which are noisier.
- **Header conventions are ambiguous.** For example, is `UTAH` a header cell or a row-group label? A correct-looking
  tree can still disagree with the ground truth.
- **Qwen3.8 may simply be bad at header trees.** It scores 94.20 tables on the board as a full parser only in its
  thinking-plus-layout configuration, and we have no evidence it isolates structure well.
  - **Correction:** 94.20 is Claude Opus 5.5's tables score on the board, not Qwen3.8's ([design spec](../superpowers/specs/2026-11-24-docparse-v2-design.md) §1); Qwen3.8-27B thinking scores 76.86 on tables ([fable-break91-ideas](2026-12-03-fable-break91-ideas.md) §3.1).
- **Splitting tables can backfire.** Wrong splits are charged as `table split` (major).

**Falsification gate (about $0.50, or free Colab A100-40GB).**

- **Pages.**
  - **Targeted set:** the 40 table pages in the tuning set with the largest Agentic Plus gross win. Recompute from
    the §2 method; the top ones are `complex_header_006`, `complex_header_187`, `complex_header_104`,
    `complex_header_040`, `FBLB-134215544_page106`, `SERFF_TX_random_pages 1_page3`,
    `drill angle hierarchical table header_page5`, `DS5795A-06_page15`, and so on.
  - **Control set:** 40 random table pages in the tuning set that already score at least 0.95.
- **Run** one Qwen3.8-27B-FP8 structure call per table, about 80 calls. Score the table subsets single-process.
- **Keep it** if the targeted mean rises by at least +0.20 page score (about +0.5 table points projected) and the
  control set loses at most 0.01 mean, with no more than 2 control pages down by more than 0.05.
- **Stop** if the targeted mean rises by less than +0.10. In that case decide whether the synthetic-LoRA proposer is
  worth one Colab session; if a second gate fails, drop the bet.

### Bet 2: chart de-rendering, where the VLM names the marks and geometry measures them (set-of-marks binding)

**Hypothesis and mechanism.** Stop asking the VLM for numbers.

1. **Detect marks without the VLM.**
   - Vector pages: the PDF's paths, meaning bars, markers and polyline vertices, clustered by fill or stroke colour.
   - Raster pages: colour-quantised connected components inside the chart crop.
2. **Calibrate the axes** from tick-label positions (text-layer boxes, or OCR boxes on rasters) by a robust linear
   fit, with a log test. This removes the 10× scale errors by construction.
3. **Let the VLM do binding only.** Render the crop with **numbered overlays on each mark cluster and on each tick
   label**. Ask Qwen3.8 for a discrete JSON answer:
   - chart type and orientation;
   - legend colour → series name;
   - category order;
   - stacked or grouped;
   - mark IDs → (series, category).
4. **Compute values deterministically** from the geometry.
5. **Verify by re-rendering** the extracted table with the bound geometry and computing mark-mask IoU against the
   original crop. If the IoU is low or the answer is malformed, fall back to today's three-read vote.

**Measured headroom on the tuning pages:**

- Agentic Plus wins 6.38 chart points gross. Our value events are 2,877 against its 1,353.
- The two need-estimate classes (vector and raster) cost us 7.25 points, against 4.09 for Agentic Plus.
- An earlier measurement found that picking the best of the three reads on each page would gain 7.0 page-points
  (1.5 chart points). That confirms the reads are often right in structure and wrong in values.
- **Realistic capture: 1.8–3.0 chart points, so +0.30 to +0.50 overall.**

**Why prior work could not reach it.** Vector snapping (a dead end) snapped VLM numbers to marks bound by geometry
heuristics. Binding was the failure, so snapping hurt (13 pages up, 19 down). Here the VLM performs the binding as a
discrete set-of-marks choice, which VLMs are good at, while geometry does the arithmetic. The VLM is bad at
arithmetic, which is today's failure. Raster charts get measurement for the first time.

**Strongest reason it could fail.**

- **Some charts cannot be measured:**
  - 68 tuning pages are tagged 3D and hold 15.4 page-points;
  - stacked areas, pies with exploded slices, dual axes, and charts whose marks are images inside a vector frame.
- **Clustering by colour breaks** on gradients, hatch patterns and anti-aliasing.
- **A wrong binding is worse than an estimate.** It turns `value off` into `wrong value`, so the IoU verifier must
  carry the safety.
- **Scope ceiling.** This only helps where structure and categories are already right. It does nothing for
  `category missing` (198 events).

**Falsification gate.**

- **Stage 1 ($0, single-process CPU).**
  - Take the 156 vector-and-estimate tuning pages.
  - Measure how often calibration succeeds: at least two tick labels per axis with a linear fit R² > 0.999.
  - Measure how often marks form at most 12 colour clusters.
  - **Drop it** if fewer than 50% of pages qualify.
- **Stage 2 (under $1).**
  - **Pages:** 30 tuning pages, 20 vector and 10 raster, chosen from the largest Agentic Plus wins:
    `ac8b3538-en_p48`, `MonthlyTreasuryStatement_202509_p8`, `Goldman_Sachs_BUY_report_p6`,
    `The_State_of_UK_Competition_Report_2024_p31`, `b263dc5d-en_p185`, …
  - **Control:** 30 random pages that already score at least 0.95.
  - **Run** one Qwen3.8 binding call per chart.
  - **Keep it** if the targeted mean rises by at least +0.15 and no more than 2 control pages drop by more than
    0.05.
  - **Drop it** otherwise.

### Bet 3: forms as a field graph from geometry, with VLM caption binding

**Hypothesis and mechanism.** Build an explicit field inventory before any text rewriting.

1. **Find candidate fields from the PDF.** 378 of the 379 forms pages in the tuning set have a text layer.
   Candidates are:
   - drawn boxes, underline runs and comb cells;
   - check-box squares and circles (already found by `forms_ink`);
   - AcroForm widgets;
   - typed text-layer words that sit inside a box.
2. **Bind captions with the VLM.** Show the page with **numbered overlays on each candidate field**. Ask Qwen3.8 to
   answer, per field ID:
   - its caption (copied from text-layer tokens near it, and checked against them);
   - its group path (for a radio matrix: question + option);
   - its value (filled text, empty, checked or unchecked).
3. **Emit one line per field**, including empty fields and every check-box option with its state. Keep the
   transcription for non-field text.

This is the representation standard key-value benchmarks (FUNSD, XFUND) and RealDocBench measure. It is not a
ParseBench template rule.

**Measured headroom on the tuning pages:**

- Forms lose 13.85 points, the largest dimension.
- Field-inventory events alone run to about 2,650: empty field omitted 1,852, unchecked option omitted 541,
  unchecked state lost 255. Caption events add more: caption garbled 760, value without its caption 371.
- Agentic Plus ties us, but Webcite scores **90.38** forms on the board, so about 4 points are demonstrably
  reachable.
- **Realistic capture: 2.0–3.5 form points, so +0.33 to +0.58 overall.**

**Why prior work could not reach it.**

- The `form-kv` rewrite is text-to-text on our draft, under a 93% word-retention guard. It can reformat what the
  draft wrote, but it cannot enumerate a field the draft skipped.
- The audit (correctly) removed template-shaped rules.
- No component ever built a field list from geometry.

**Strongest reason it could fail.**

- **Hallucinated values.** `invented value` (critical) is already 204 events. A VLM labelling empty boxes may write
  values into them, and one critical event costs 10% of a page.
- **Overlap with scorer representation.** Part of the bucket is how the scorer locates atoms: a radio matrix written
  as a table is not located. The honest test is RealDocBench forms (field values found): if this gains on ParseBench
  but not on RealDocBench, it is fitting the scorer and must be dropped.
- **Unbounded box sets.** Dense government forms have more than 100 boxes per page, which strains set-of-marks
  prompting.

**Falsification gate.**

- **Stage 1 ($0, CPU).** For 40 forms pages from the tuning set, chosen from the worst scorers, build the geometric
  field inventory. Count recall against the ground-truth atom count; this is analysis only, the pipeline never sees
  ground truth. **Drop it** if fewer than 60% of atoms have a candidate field.
- **Stage 2 (under $1).** Run Qwen3.8 binding on those 40 pages plus 40 control pages that already score at least
  0.95.
  - **Keep it** if the targeted forms mean rises by at least +0.10, the control set loses at most 0.01, and the
    binding adds no `invented value` events overall.
  - Then run RealDocBench on 100 forms. **Keep it only if RealDocBench does not drop.**

### Bet 4: re-read hard scans block by block with script-aware readers, patching words into the base reading

**Hypothesis and mechanism.** Use our layout boxes to cut text blocks from scanned or degraded pages (no text layer,
or reader disagreement above a threshold).

- **Route by Unicode script** detected in our own output:
  - non-Latin scripts → a reader that actually reads them: Qwen3.8-27B, or PaddleOCR-VL-1.6 (multilingual);
  - handwriting and low-quality scans → the largest open VLM at crop zoom with self-consistency (3 samples).
- **Do ROVER-style word alignment** across the block readings and the base reading.
- **Patch only words into the base reading.** Its formatting markup stays untouched, which removes the −0.18
  formatting loss that killed the page-level jury.

**Measured headroom on the tuning pages:**

- Scanned OCR, non-Latin script and handwriting pages lose 7.99 text points.
- Ten zero-score pages alone are 2.5 points.
- Agentic Plus wins 4.56 text points gross. Claude Opus 5.5's 92.62 text on the board shows about 4 points are
  readable.
- **Realistic capture: 1.8–2.8 text points, so +0.30 to +0.47 overall,** plus no formatting loss by construction.

**Why prior work could not reach it.**

- Page-level voting between 4B readers cannot fix a script neither reads (the jury gave +0.50 text).
- Swapping whole page readings broke formatting.
- No step re-read at block zoom, and no step routed by script.

**Strongest reason it could fail.**

- **Few pages, high variance.** The bucket is 142 pages, so the likely range of the change, with the same pages
  scored before and after, will be wide.
- **Qwen3.8 at crop level may not beat the 4B readers on Latin scans.**
- **Indic and handwriting may stay unreadable for every open model.** Check this first with the published outputs
  already on disk (§5).

**Falsification gate.**

- **Stage 1 ($0).** Read `runs/fable90/hunk_oracle_text.json` and `nvote_text.json`, which hold the earlier
  hunk-level oracle over the published open readers. If the open-reader oracle on non-Latin, handwriting and scan
  pages recovers less than 1.5 text points, **drop it**: no frozen open model reads them.
- **Stage 2 (under $1).** Run block re-reads on 30 tuning pages (all 13 handwriting, 10 non-Latin, 7 scanned) plus 30
  born-digital controls.
  - **Keep it** if the targeted text mean rises by at least +0.12, formatting on those pages does not drop, and the
    controls are unchanged.

### Combined path to 91 and above

**Low ends.** The low ends of the four bets add up to about +1.30 overall: Bet 1 +0.33, Bet 2 +0.30, Bet 3 +0.33,
Bet 4 +0.30. That puts the tuning pages at about **90.85**. Overlap between the bets is small, because they touch
disjoint subsets.

**What 91+ needs.** About the middle of the ranges on three of the four bets.

**Order.**

- Bets 1 and 2 first: largest measured gap to the leader, with values already right or geometry available.
- Then Bet 3: largest dimension, and a demonstrated ceiling (Webcite).
- Then Bet 4: highest variance.

**Each gate costs under $1.** Run them before any full-benchmark GPU wave.

## 5. Next measurements (cheap, and safe on a MacBook Air)

- **Score one published parser at a time, on targeted tuning pages only,** with a single process and no `xargs`. Score
  `qwen3_8_27b_thinking_parse_with_layout` on tables and charts, and `paddleocr_vl_1_6_pipeline` on text. This gives
  the open-model oracle per bucket and separates "a selection problem" from "every frozen open model fails".
- **Fetch Webcite's outputs** from `run-llama/ParseBench#309` if the PR carries them. Run the same page-level diff on
  forms and charts, where it leads.

## Appendix A: rejected low-ceiling ideas (under +0.30 overall)

- **Chart title recovery.** Our title shortfall is 17.9 page-units against Agentic Plus's 5.2. That is worth about
  0.3–0.5 chart points, so +0.05–0.08 overall. Fold it into Bet 2's binding prompt instead.
- **Formatting (strikeout, underline, headings).** All three subsets together hold 1.24 points: under +0.21 even at
  perfect.
- **Layout.** We already lead Agentic Plus by 2.71 on the tuning pages. `annotated` holds 6.07, spread thinly (mean
  0.899).
- **Multi-column reading order on text pages.** 1.47 points at mean 0.928: at most about +0.1.
- **Writing check-box matrices as key-value lines** (the `ISP-1151` pattern). This is mostly scorer representation
  and fails the zero-benchmaxxing rule unless it comes out of Bet 3's general field graph.

## Appendix B: process notes

- The parallel scoring of 24 downloaded leaderboard outputs was stopped at the director's order after it overloaded
  the machine. Only Agentic Plus finished. The scratchpad holding those outputs was lost in the crash, and the
  outputs can be re-downloaded from `llamaindex/ParseBench-2-results`.
- While stopping my own scoring, a broad `pkill -f "parse_bench.cli evaluation run"` also ended a scoring run that
  another session (scratchpad `…/56e2c186-…/pub/rep/llamaparse_agentic_plus`) had in progress. That session needs to
  re-run it.
