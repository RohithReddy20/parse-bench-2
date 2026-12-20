# Gate 0 readiness audit (open91-gates, 2026-12-03)

**What this means.** Gate 0 tried three cheap, CPU-only checks on the tuning pages before any GPU time was spent.
Only the chart check was kept: 136 of 156 vector chart pages (87.2%) had a value axis that could be calibrated,
against a target of 55%. The table failure detector (42 of 89 failed pages caught, target 60) and the form field
finder (64.3% of its candidate boxes matched no reference field, target 15% or less) were both dropped. On the way
it found one held-back page that was being scored with the tuning pages.

CPU only, one process, tuning pages only, no scorer and no model run. Produced by
`uv run python scripts/gates/gate0_audit.py`; per-page results are in
`~/.cache/docparse-v2/runs/gates/gate0/`. The `scripts/gates/` files named here are on branch `open91-gates`, not on `main`.

| Gate | Result | Target | Verdict |
|---|---|---|---|
| 0A charts: vector calibration | 136 / 156 pages (87.2%) | 55% or more | **Kept** |
| 0B tables: failure detector | 42 / 89 failed pages at 9.2% false positives (all rules: 52 / 89 at 35.0%) | 60 / 89 at 10% or less | **Dropped** |
| 0C forms: field inventory | recall 85.6%, unmatched candidates 64.3% | 85% or more, 15% or less | **Dropped** |

Peak memory: 100 MB.

**Found on the way:** `v6-final-dev` scores one held-back page, `text/text_simple__1colmit.test`. Its
files matched the file pattern of the tuning page `text_simple__1colmit` when the tuning-page view was built
(`fold_eval._gt_view`). Tuning-page text is 395 pages, not 396. The gate scripts drop that id and never open it.

## Gate 0A: chart vector calibration

**Verdict: kept.** 136 of 156 pages (87.2%) calibrate; the target was 55%.

- **Pages.** 326 tuning chart pages carry the dataset tag `need_estimate`. 156 of them are
  drawn with 60 or more painted vector paths. That threshold gives the 156
  pages (5.29 points lost) of the loss analysis.
- **Method.** Numeric text-layer words aligned in a column or a row; RANSAC over the label boxes for
  position = a * value + b, and the same on log10(value); a tick is an inlier within 1.5 pt. Runs of
  calendar years are counted as a time axis, not a value axis.

| Measure | Pages | Share |
|---|---:|---:|
| Value axis with 3 or more ticks, R² > 0.999 (the pass used for the verdict) | 136 | 87.2% |
| Value axis with 2 or more ticks, R² > 0.999 (2-tick fits cannot fail) | 153 | 98.1% |
| 12 or fewer colour clusters among the marks | 151 | 96.8% |
| Both: 3-tick calibration and 12 or fewer clusters | 131 | 84.0% |
| At least one calibrated value axis per reference chart on the page | 116 | 74.4% |
| Pages where a calibrated axis is logarithmic | 6 | 3.8% |

**Pages that do not calibrate:**

| Reason | Pages |
|---|---:|
| value axis has only 2 ticks (fit not falsifiable) | 17 |
| numbers printed but none aligned as an axis | 3 |

- 3 of the 20 failures are tagged `3d_chart` (39 of all 156 are).
- Reference chart types on the failing pages: line 9, combo 7, bar 4, stacked_bar 3, other 1, scatter 1, area 1.
- Colour clusters per page: median 6,
  largest 21.
- **Limit of this gate.** It shows the axis can be calibrated. It does not show that marks bind to
  series and categories, which is the step that lost before (2026-12-02 results, section 4).

## Gate 0B: table structural failure detector (`VC-Gate`)

**Verdict: dropped as specified.** All six rules together flag 52 of the
89 failed pages but also 323 of the 924 good ones (35.0%). The best
rule set that stays within 10% false positives flags 42 of 89 (47.2%);
the target was 60.

- **Pages.** All 1398 tuning table pages (`tables`, `complex_table_headers`, `dense_tables`,
  `financial_tables`, `insurance_filing_tables`). 89 score under 0.50, 224 under 0.80,
  924 score 0.95 or more. 87 have no text layer.
- **Method.** `scripts/gates/gate0_tables.py`: geometry only, no reference, no benchmark-specific
  pattern. Cells are located on the page through tokens that occur once in the text layer and once in
  the parse.

| Rule | Flags of 89 under 0.50 | Flags of 224 under 0.80 | Flags of 924 at 0.95+ | False-positive rate |
|---|---:|---:|---:|---:|
| R1 uneven row widths after span expansion | 34 | 79 | 32 | 3.5% |
| R2 words inside another column's x-band (text layer) | 7 | 10 | 24 | 2.6% |
| R3 header repeated across a vertical gutter | 2 | 9 | 30 | 3.2% |
| R4 header row repeated mid-table | 1 | 1 | 3 | 0.3% |
| R5a flattened header: `<br>`-joined cells, no colspan | 1 | 8 | 54 | 5.8% |
| R5b flattened header: PDF phrase spans columns, parse has no colspan | 6 | 28 | 128 | 13.9% |
| R6a no table, unclosed table, or a looping row | 9 | 15 | 1 | 0.1% |
| R6b word or row counts far from the PDF's | 9 | 22 | 95 | 10.3% |
| **All rules** | **52** | **130** | **323** | **35.0%** |
| **Best set within 10% (R1 + R2 + R3 + R6a)** | **42** | **96** | **85** | **9.2%** |

- **The two cheap rules carry it.** R1 + R6a alone flag 40 of 89 at
  3.6% false positives.
- **The best set was chosen on these same pages**, so its recall is an upper bound for new data.
- **What no rule sees** (37 of 89 failed pages, by subset: financial_tables 12, complex_table_headers 10, insurance_filing_tables 10, dense_tables 3, tables 2):
  - a rectangular grid with the wrong number of columns (two columns merged, or one split);
  - one table where the reference has several, or the reverse;
  - the right grid shape with wrong header spans or cells in the wrong place;
  - scanned pages: 11 of the 89 failures have no text layer, and R2, R5b and R6b
    cannot run on them.
- **Tried and dropped:** counting columns from whitespace gutters in the text layer. It fired on 11% to
  33% of the good pages (a currency sign set apart from its number reads as a column).
- **What this means for Module 2.** A deterministic gate can route about half of the failed pages
  at under 10% false positives. The other half needs a second opinion (a render-back check or a second
  reader's grid), not more geometry rules.

## Gate 0C: form field inventory from geometry

**Verdict: dropped as specified.** Recall is 85.6% with cached Heron boxes
(83.4% from geometry alone) against a target of 85%; 64.3% of the
candidates match no reference field against a target of 15%.

- **Pages.** 50 tuning `forms` pages drawn with `random.Random(42).sample` from the sorted tuning-page ids;
  1951 reference fields with a box (text 1274, checkbox 648, signature 29).
- **Method.** `scripts/gates/gate0_forms.py`. Candidates: drawn rectangles, cells of ruled grids, small
  squares and circles, comb runs, underline rules, AcroForm widgets; then text-layer leader runs; then
  cached `docling-layout-heron` checkbox boxes. Matching is one to one (IoU 0.2 or more, or one centre
  inside the other box with areas within 8x).
- **Heron cache.** All 50 pages have cached detections. Classes present:
  `checkbox_selected`, `checkbox_unselected`, `form`, `key_value_region` (plus the usual layout classes).
  No model was run.

| Candidate sources | Fields found | Recall | Candidates | Unmatched candidates | Unmatched share |
|---|---:|---:|---:|---:|---:|
| geometry (strict filters) | 1559 / 1951 | 79.9% | 3522 | 1963 | 55.7% |
| geometry | 1627 / 1951 | 83.4% | 3916 | 2289 | 58.5% |
| geometry+leaders | 1627 / 1951 | 83.4% | 3957 | 2330 | 58.9% |
| geometry+leaders+heron | 1670 / 1951 | 85.6% | 4682 | 3012 | 64.3% |

- **Recall by field type (all sources):** text 1107 / 1274 (86.9%), checkbox 535 / 648 (82.6%), signature 28 / 29 (96.6%).
- **AcroForm widgets:** 0 on these pages (the
  forms are flattened).
- **The unmatched share overstates the spurious rate.** The references are `mapped_fields_only`: a real
  field the dataset did not map counts as unmatched. Candidates per reference field: median
  1.61 per page, but 14.6 on the densest ruled page.
- **The strict filters lose.** Dropping boxes filled with print, underlined text and page-wide rules
  removes 394 of 3916 candidates and
  68 matched fields: on typed forms the value is
  text in the same place as a label would be.

**Fields no source found:**

| Field type | What is on the page there | Fields |
|---|---|---:|
| text | bare blank space inside a Heron form / key-value region | 72 |
| text | shares a box with another field (box not split per field) | 50 |
| checkbox | bare blank space inside a Heron form / key-value region | 36 |
| checkbox | shares a box with another field (box not split per field) | 32 |
| checkbox | inside a much larger box (over 8x the field) | 30 |
| text | only text at the field (typed value or label, nothing drawn) | 25 |
| text | inside a much larger box (over 8x the field) | 14 |
| checkbox | only text at the field (typed value or label, nothing drawn) | 14 |
| text | a ruled line is there but was filtered (too short, too long, or a box edge) | 6 |
| checkbox | a ruled line is there but was filtered (too short, too long, or a box edge) | 1 |
| signature | bare blank space inside a Heron form / key-value region | 1 |

- Pages with under 10 vector paths (raster or near-raster): 1 of 50, holding
  60 fields. Geometry matches
  0 of them.
- **What closes the gap.**
  - Recall: split a ruled box that holds several fields (one field per label inside it), and take blank
    space after a label inside a Heron `form` / `key_value_region` as a field. Those two classes are
    most of the misses.
  - Spurious boxes: geometry cannot tell a field from a ruled table cell or a label cell. The inventory
    needs a label-association step (a candidate is a field only if a label binds to it) before it is
    shown to a model as numbered boxes.
