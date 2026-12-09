# docparse v2

An open-weights PDF parser built for [ParseBench 2](https://github.com/run-llama/ParseBench), LlamaIndex's
benchmark of 4,317 single-page cases from 2,645 documents, scored on six equally weighted dimensions: text,
formatting, tables, charts, layout and forms. Two open 4B page readers, Chandra-OCR-2 and OCRia-1, read every page.
The PDF itself (its text layer, fonts, drawn lines and form widgets) checks their readings and corrects what they get
wrong, and one larger model, Qwen3.8-27B, re-reads chart pages and rewrites form pages. Nothing is trained or
fine-tuned. Every model call is cached, so the whole benchmark re-scores on a laptop CPU from stored answers.

The project started from OCRia-1 (LlamaIndex's open 4B document model, 85.24 on the board) and from
[docparse v1](https://github.com/RohithReddy20/docparse), which scored 80.60 on ParseBench v1.

## Results

Final config: [`configs/open90_v6.yaml`](configs/open90_v6.yaml), branch `open90-v6`, scored on 2026-12-02 and
written up in [`docs/results/2026-12-02-open90-v6-colab-results.md`](docs/results/2026-12-02-open90-v6-colab-results.md).
It is mixed_v5 after the audit: the benchmark-fit rules the audit found are out of the code
([list](#removed-after-the-audit)), every form rewrite was run again with the corrected prompt, and two audited CPU
changes were added (header cells printed over several lines, a row for every drawn year of a line chart).

| Benchmark | OCRia-1 alone | mixed_v5 (`69b519a`, before the audit) | **open90_v6 (after the audit)** |
|---|---:|---:|---:|
| ParseBench 2, all 4,317 cases | 85.24 | 89.48 | **89.45** |
| ParseBench 2, development fold (3,412 cases) | | | **89.55** |
| ParseBench 2, held-out check fold (905 cases, split by source document) | 85.34 | 88.95 | **89.02** |
| RealDocBench, 581 real forms (field values found, loose) | 91.21 | 94.42 | not re-run |
| olmOCR-bench, 1,403 pages (headers and footers removed) | 83.67 | 84.98 | not re-run |

**open90_v6 is the score of the code as it stands.** On the held-out check fold it is above the pre-audit mixed_v5
(89.02 against 88.95) without the removed rules; on all cases it is 0.03 below (89.45 against 89.48). The two
outside benchmarks were last run for mixed_v5 and have not been run on the post-audit code.

**These are self-run scores, not an official leaderboard submission.** ParseBench 2 is scored with the harness's own
scorer at pinned versions of the harness, dataset and published outputs (see [Evaluation](#evaluation-method)). The
all-cases number includes the 3,412 development cases that settings were chosen on; the check fold's 905 cases come
from source documents held out of that tuning.

For context, `leaderboard-v2.csv` at the pinned harness commit `6e4479a` has LlamaParse Agentic Plus first at
**90.95** and Claude Opus 5.5 second at **87.13**. Of the board's rows, only OCRia-1's was re-scored here; the others
are as published.

### Per dimension

| Dimension | OCRia-1, all | mixed_v5, all | **open90_v6, all** | OCRia-1, check | mixed_v5, check | **open90_v6, check** | Claude Opus 5.5 (board) | LlamaParse Agentic Plus (board) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Text | 87.87 | 88.53 | 88.59 | 88.63 | 90.26 | 90.26 | 92.62 | 90.26 |
| Formatting | 91.58 | 92.83 | 92.83 | 91.23 | 92.91 | 92.91 | 89.37 | 93.59 |
| Tables | 86.28 | 90.08 | 90.01 | 90.05 | 90.73 | 90.85 | 94.20 | 94.72 |
| Charts | 77.66 | 88.30 | 88.33 | 78.53 | 86.04 | 86.04 | 74.24 | 92.65 |
| Layout | 85.96 | 90.56 | 90.55 | 81.51 | 86.75 | 86.74 | 89.17 | 88.23 |
| Forms | 82.10 | 86.58 | 86.42 | 82.10 | 87.04 | 87.32 | 83.18 | 86.24 |
| **Overall** | **85.24** | **89.48** | **89.45** | **85.34** | **88.95** | **89.02** | **87.13** | **90.95** |

Sources: OCRia-1 rows from [`2026-11-24-ocria1-baseline.md`](docs/results/2026-11-24-ocria1-baseline.md); mixed_v5
all cases from [`2026-11-29-mixed-v5.md`](docs/results/2026-11-29-mixed-v5.md) §1.1; mixed_v5 check from the same
file §1.2 (text, tables, layout) and [`2026-11-28-mixed-v4.md`](docs/results/2026-11-28-mixed-v4.md) §1.1 for the
subsets that did not change; open90_v6 from
[`2026-12-02-open90-v6-colab-results.md`](docs/results/2026-12-02-open90-v6-colab-results.md) §1 (development fold:
text 88.11, formatting 92.80, tables 89.83, charts 88.82, layout 91.60, forms 86.15); board rows from the design
spec §1.

The overall score is the unweighted mean of the six dimensions. The largest gain is in charts: 77.66 to 88.33 on
all cases. The check fold and the development fold differ before any change (OCRia-1 scores 90.05 on check tables),
so gains are read as paired differences on the same pages, not as gaps between folds. Layout is the dimension
furthest apart between folds: 90.55 on all cases and 86.74 on check, as it was for OCRia-1 (85.96 and 81.51).

## How a page is parsed

```mermaid
flowchart TD
    A["PDF page"] --> B["Render at 300 DPI with pypdfium2,<br/>read text layer, fonts, drawn lines, form widgets"]
    B --> C["Turn upright if printed sideways or upside down"]
    C --> D["Chandra-OCR-2 reads the page image"]
    C --> E["OCRia-1 reads the page image"]
    D --> F{"Reader choice,<br/>checked against the PDF text layer"}
    E --> F
    F -->|"Chandra-OCR-2 kept"| G["Tier 2, Qwen3.8-27B-FP8:<br/>chart re-read or form rewrite,<br/>at most one per page, guarded"]
    F -->|"OCRia-1 kept"| H["Tier 2 form rewrite, guarded,<br/>text-layer fallback for a cut-off read"]
    G --> I["Word fusion with the other reading<br/>(pages without a Tier 2 answer)"]
    H --> I
    I --> J["PDF corrections: form widgets and check-box ink,<br/>respelling, strikeout and underline,<br/>table grids, chart values from vector drawings"]
    C --> K["Layout: Docling Heron and PP-DocLayoutV3 boxes,<br/>OCRia-1 attention, boxes tightened to PDF words"]
    E --> K
    J --> L["Markdown and layout items"]
    K --> L
```

The code is [`src/docparse/pipeline.py`](src/docparse/pipeline.py) (`parse`). Each step is a config switch, so it
can be measured alone.

1. **Render and read the PDF.** [`src/docparse/pdf/`](src/docparse/pdf/) renders each page at 300 DPI and extracts
   text-layer words with their fonts, drawn paths and AcroForm widgets (pypdfium2; pypdf for content streams that
   carry typed-in text). A page printed sideways or upside down is turned upright before any model reads it
   (`upright_read`), and its layout boxes are turned back afterwards.
2. **Two page readers.** Chandra-OCR-2 (`datalab-to/chandra-ocr-2`) and OCRia-1 (`llamaindex/OCRia-1`), both 4B,
   BF16, read every page image. Chandra-OCR-2's reading is the default. OCRia-1's is used when:
   - Chandra-OCR-2's answer was cut off at the token limit, is empty, or loops;
   - on a page with a healthy text layer, Chandra-OCR-2's reading recalls too few of the layer's words, has no table
     where the layer is tabular, or has tables whose cells do not line up with the layer, and OCRia-1's reading fixes
     that defect ([`fixes/verify.py`](src/docparse/fixes/verify.py));
   - the reader selector finds OCRia-1's reading agrees better with the text layer (F1 of words and of numbers),
     skipping pages with formulas; on pages routed by table geometry OCRia-1 needs a 0.05 margin
     ([`fixes/select.py`](src/docparse/fixes/select.py)).

   On a page where Chandra-OCR-2 drew a chart as a figure, OCRia-1's chart tables, with values measured from the
   PDF's vector drawing, are fused in.
3. **Tier 2 (Qwen3.8-27B-FP8).** At most one escalation per page
   ([`models/adapters/qwen_tier2.py`](src/docparse/models/adapters/qwen_tier2.py)):
   - **Charts:** when Chandra-OCR-2 drew a chart figure or PP-DocLayoutV3 found a chart box (score ≥ 0.40). The model
     gets the page, chart crops zoomed to 2048 px, the PDF's vector measurements as a hint, and the draft tables.
     It reads in thinking mode; a read that runs out of tokens or writes no table is read again plainly. Three
     independent reads are voted cell by cell ([`fixes/chart_vote.py`](src/docparse/fixes/chart_vote.py)). With no
     usable table the page keeps its own reading.
   - **Forms:** when the page looks like a form (a `Form` block, four or more check boxes, three or more AcroForm
     widgets, or a check box or runs of blanks in the draft). The draft is rewritten as `caption: value` lines. The rewrite is kept only
     if it holds at least 93% of the draft's words and keeps every data grid; the model may also answer that the page
     is not a form. Blank-field markers it writes into a data grid's empty cells are removed.
   - **Tables:** a Qwen3.5-122B-A10B-FP8 re-read of cut-off or low-recall tables in three overlapping strips exists in
     the code (`tier2_tables`) and is **off** in mixed_v5 ([why](#ablations-measured-page-by-page)).
4. **Word fusion.** Where the text layer sides with the other reader's plain words, the kept reading takes them
   (`select_options.fuse_words`).
5. **PDF corrections** ([`src/docparse/fixes/`](src/docparse/fixes/)): AcroForm values and check-box states read
   from the ink inside each box (`forms_acro.py`, `forms_ink.py`); words respelled from the text layer (`text.py`);
   strikeouts and underlines from lines drawn through or under words, and bold removed where the PDF font is regular
   (`formatting.py`); table grids rebuilt against the layer's word positions (`tables.py`); chart values measured
   from vector bars, lines and markers against tick-label axes (`charts.py`). On OCRia-1 pages, a cut-off or looping
   read that holds under half of the layer's words is replaced by the layer's text (a read with formulas is kept
   unless it holds under a fifth of them).
6. **Layout** ([`fixes/layout.py`](src/docparse/fixes/layout.py),
   [`fixes/layout_refine.py`](src/docparse/fixes/layout_refine.py)): Docling Heron regions plus OCRia-1's attention
   over its own answer place the text; PP-DocLayoutV3 arbitrates boxes, adds missed ones and keeps pictures; boxes are
   tightened to the PDF words they hold, words no box covers get their own items, and blank boxes are dropped. The
   output meets the harness's default layout adapter contract, so it is scored the way the board's entries are.

Nothing at parse time reads a file name, folder, case id or answer key; the [guards](#evaluation-method) test this.

## Evaluation method

The question behind every measurement here: is a gain a better parser, or a fit to one benchmark's documents and
scorer?

### Pinned versions

[`src/evalkit/pins.py`](src/evalkit/pins.py) fixes every external version, moved only at milestone gates:

| What | Pin |
|---|---|
| Harness | `run-llama/ParseBench@6e4479a` (also pinned in `pyproject.toml`) |
| Dataset | `llamaindex/ParseBench-2@2e954075` |
| Published outputs | `llamaindex/ParseBench-2-results@497e243f` (`results/ocria_1/`) |
| RealDocBench | `Extend-AI/RealDoc-Bench@08dde9d2` |
| olmOCR-bench | `allenai/olmOCR-bench@54a96a6f`, scorer `olmocr==0.4.27` |
| Models | each by Hugging Face commit, in the config and in `src/docparse/models/adapters/` |
| Serving | vLLM 0.34.0 |

### Reproduce the board before changing anything

Before any change, OCRia-1's published outputs were re-scored with the harness's own command. The result equals the
board on all six dimensions to two decimals (85.24 overall;
[`2026-11-24-ocria1-baseline.md`](docs/results/2026-11-24-ocria1-baseline.md)). The same readings passed through this
parser with every correction off scored 85.23 ([round trip](docs/results/2026-11-24-m0-round-trip.md)). A fresh
OCRia-1 run on our own GPU landed within 0.5 of the published score on every dimension, charts 0.44 lower
([own run](docs/results/2026-11-25-ocria1-own-run.md)). Every later number is a difference from this baseline.

A loss table then split OCRia-1's lost points by error type and dimension, recomputed page by page with the
harness's own scoring policy ([`2026-11-24-ocria1-loss-table.md`](docs/results/2026-11-24-ocria1-loss-table.md)).
Charts lost the most (22.34 dimension points), and that table set the order of work.

### A held-out fold, split by source document

ParseBench 2 has no hidden test split. Pages from one document, or forms from one template, share their quirks, so
[`src/evalkit/splits.py`](src/evalkit/splits.py) assigns each source document (each template, for forms) to a fold
by a seeded hash, with the seed chosen so that every subset's check share is between 15% and 25%: 3,412 development
cases and 905 check cases ([`splits_data/v1.json`](src/evalkit/splits_data/v1.json), seed `docparse-v2-split-35`).
Settings are chosen on development pages. The check fold is scored on every run and used to find misses, explain
losses and report.

### The parser cannot see labels

ParseBench 2 file names leak labels (`blank__…`, `filled__…` forms), so routing reads page content only. This is
enforced by tests:

- [`tests/guards/test_invariance.py`](tests/guards/test_invariance.py) copies 50 benchmark PDFs under random names in a
  flat folder and requires identical result records; it also checks that a page parsed alone equals the same page
  inside a 200-page run. (It needs the downloaded data and skips without it.)
- [`src/evalkit/guards.py`](src/evalkit/guards.py), tested in
  [`tests/guards/test_answer_keys.py`](tests/guards/test_answer_keys.py): every ParseBench run parses each page inside
  `forbid_answer_keys()`, which raises if any answer-key file is opened.
- [`tests/test_import_rules.py`](tests/test_import_rules.py): `docparse` never imports `evalkit`, and only
  `docparse/bench` imports the harness.

### Outside benchmarks catch overfitting

ParseBench 2 alone was not enough. The first version, OCRia-1 plus PDF corrections (`configs/own_best.yaml`), scored
87.86 on all cases and 87.62 on the check fold, already above 87.13. On two benchmarks it was never tuned on it
changed nothing ([`2026-11-25-outside-benchmarks.md`](docs/results/2026-11-25-outside-benchmarks.md)):

| | OCRia-1 alone | own_best |
|---|---:|---:|
| RealDocBench, field values found (loose) | 91.21 | 91.33 |
| olmOCR-bench, headers and footers kept | 76.05 | 75.99 |

Its form rules keyed on typed-in text stored as an extra content stream, which is how ParseBench's synthetic forms
were filled; that pattern appears on 0 of RealDocBench's 581 real forms. The pipeline was then rebuilt around general
readers (Chandra-OCR-2 with OCRia-1) and fixes that also pay outside
([`2026-11-26-general-perception-upgrade.md`](docs/results/2026-11-26-general-perception-upgrade.md)). From then on,
kept changes were also replayed on RealDocBench and olmOCR-bench.

How the two outside benchmarks are scored:

- **RealDocBench** (581 one-page forms, 1,356 questions). Its own scorer asks a paid Gemini model, so it is not run.
  [`evalkit/external/forms_outside.py`](src/evalkit/external/forms_outside.py) scores deterministically whether each
  gold field value appears in the markdown (numbers by value, dates by date; "loose" forgives spacing and
  punctuation). Check-box states, choices and empty fields cannot be judged by presence and are not scored.
- **olmOCR-bench** (1,403 pages, 8,413 tests). The pinned `olmocr==0.4.27` scorer runs unchanged, in its own venv.
  Running headers and footers are removed (`strip_furniture=true`), since this benchmark grades their omission.

### Page-level paired comparisons

A change is judged on development pages as pages up and pages down per subset, not only as a mean, and then replayed
on both outside benchmarks. `fold_eval score` saves every page's score (`scores.json`); `evalkit paired` gives a
paired bootstrap per dimension and fold, and `evalkit pages` lists the pages whose score differs between two runs.

### Ablations measured page by page

The clearest example is the final step. frontier_v3 had added a Qwen3.5-122B-A10B re-read of cut-off or low-recall
tables. Until the last GPU session, 48 development pages lacked its calls, so it had only been measured on check.
With every call run, turning it off changed 14 of the 3,782 non-layout pages: **9 scored higher without it, 4 lower,
1 the same**. Examples: `dense_table_260` 0.06 → 0.52, `dense_table_387` 0.26 → 0.91, and on the other side
`blank__singapore--01_Form14A--p3__blank` 0.94 → 0.82. RealDocBench did not move, and olmOCR-bench passed 2 more table
tests (table_tests 91.59 → 91.78). mixed_v5 turns it off, which also removes the 122B model from the pipeline. Two
other candidate edits were measured the same way and not taken (mixed_v5 write-up §3).

### Cached model calls, CPU replay

- A model call is a content-addressed value: its key hashes the model revision and dtype, runtime, prompt, sampling
  parameters (sample index and seed included) and the hashes of its input images
  ([`models/calls.py`](src/docparse/models/calls.py)). Where a page came from is metadata, not part of the key.
- Reported scores come from `ReplayClient`, which raises on any cache miss
  ([`models/client.py`](src/docparse/models/client.py)). So any change re-scores the benchmark on a CPU with no GPU,
  and a model call is paid for once.
- GPU work is planned: `fold_eval plan` and `ext_eval plan` run the pipeline against the cache and write a manifest
  of only the missing calls; [`serve/run_manifest.py`](serve/run_manifest.py) executes a manifest resumably on any
  GPU and imports the answers into the cache.
- For the final fill-in, the page images, strips and crops were rebuilt from the PDFs on a Linux VM and every image's
  hash was checked against the laptop's, so the answers landed under the keys the laptop computes.

## Score history

Overall scores at each milestone. "Check" is the 905-case held-out fold; "all" is all 4,317 cases.

| Date | Config (commit) | What changed | PB2 check | PB2 all | RealDocBench | olmOCR-bench |
|---|---|---|---:|---:|---:|---:|
| 2026-11-24 | OCRia-1 published outputs (`10abe1b`) | Baseline, re-scored | 85.34 | 85.24 | 91.21 | 83.67 |
| 2026-11-25 | `own_best` (`95136e9`) | Own OCRia-1 run plus PDF corrections | 87.62 | 87.86 | 91.33 | — |
| 2026-11-26 | `hybrid_v2` (`7f620ac`) | Chandra-OCR-2 primary, OCRia-1 fallback and chart fusion, general fixes, PP-DocLayoutV3 | 86.82 | | 93.34 | 85.14 |
| 2026-11-27 | `frontier_v3` (`1e7e312`) | Tier 2 with Qwen3.5 (122B charts and tables, 27B forms), check-box ink, table geometry routing | 87.94 | | 93.75 | 84.92 |
| 2026-11-27 | `fable_v4` (`6234238`, branch `fable-push90`) | Qwen3.8-27B charts (three voted reads), `caption: value` form rewrite, reader selector | 88.63 | 89.27 | 94.42 | 84.91 |
| 2026-11-28 | `mixed_v4` (`210895a`) | Merge of frontier_v3 and fable_v4 | 88.91 | 89.45 | 94.42 | 84.96 |
| 2026-11-29 | `mixed_v5` (`69b519a`) | 122B table re-read off | 88.95 | 89.48 | **94.42** | **84.98** |
| 2026-12-02 | **`open90_v6`** (branch `open90-v6`) | Audit removals scored; form rewrites run again; header cells printed over several lines; denser line-chart tables | **89.02** | **89.45** | not re-run | not re-run |

- The baseline's outside scores are our own plain OCRia-1 runs (there are no published OCRia-1 outputs for those
  benchmarks); olmOCR-bench is with headers and footers removed.
- `own_best` was measured on olmOCR-bench only with headers and footers kept: 75.99 against 76.05 for OCRia-1 under
  the same setting.
- `hybrid_v2` traded ParseBench score for outside gains: it dropped the ParseBench-specific form rules.
- frontier_v3's Tier-2 reads were only ever run on check, so it has no all-cases number; none is recorded for
  hybrid_v2 either.
- mixed_v4's all-cases number is from after the last GPU fill-in (mixed_v5 write-up).
- open90_v6 is the first score after the audit's removals. A scan jury and two visual arbiters were run with it and
  left off: none was a clear gain on the development fold by itself (overall +0.05, +0.07 and +0.05, each interval
  including zero).

Sources: [`2026-11-25-own-run-with-corrections.md`](docs/results/2026-11-25-own-run-with-corrections.md),
[`2026-11-26-general-perception-upgrade.md`](docs/results/2026-11-26-general-perception-upgrade.md),
[`2026-11-27-frontier-v3-two-tier-routing.md`](docs/results/2026-11-27-frontier-v3-two-tier-routing.md),
[`2026-11-28-mixed-v4.md`](docs/results/2026-11-28-mixed-v4.md),
[`2026-11-29-mixed-v5.md`](docs/results/2026-11-29-mixed-v5.md),
[`2026-12-02-open90-v6-colab-results.md`](docs/results/2026-12-02-open90-v6-colab-results.md).

## Newer open models, tested and not adopted

On 3 and 4 December, six open-weight models released in late 2026 were tested against open90_v6 on the development
fold. Each was given the pages where it should help most, with go and kill lines fixed before the run. None is
adopted.

| Gate | Model | Tried as | Against open90_v6 on the same pages | Verdict |
|---|---|---|---|---|
| 1 | `granite-vision-5.0-4b` | table reader | scanned complex headers +2.04 (76.79 against 74.75; 41 pages up, 25 down); uneven tables −28.61 | Kill (line 78) |
| 1 | `granite-docling-v2-2b` | table and scan reader | −14.65 to −24.23 on three slices | Kill |
| 1 | `FireRed-OCR` | table and scan reader | −12.41 and −18.84 | Kill |
| 1 | `altslate/indic-ocr-0.9b` | Indic and handwritten text | −34.90 on 52 pages | Kill |
| 1 | `MinerU2.5-Pro-2605` (published outputs) | table and scan reader | −7.65 to −35.81 on three slices | Kill |
| 2 | `Inkling-2-Mini` | chart agent that measures the drawing with tools | targeted charts −11.19, control charts −18.05 | Kill |
| 3A | `Inkling-2-Mini` | ranker between our table and `granite-vision`'s | +2.90 on 82 pages (7 up, 0 down); 77.65 against a go line of 81 | Kill |
| 3B | `Inkling-2-Mini` | header rewrite with the table body frozen | targets +1.32 (9 up, 1 down), controls +0.00; about +0.04 overall at full scale | Not adopted |

- **No reader replaces the two in the pipeline.** Five readers lose to Chandra-OCR-2 and OCRia-1 on every slice
  but one. The exception, `granite-vision` on scanned complex headers, is under its kill line and loses 28.6 points
  on other tables.
- **The agent steps do not pay for a fourth model.** With `Inkling-2-Mini` the chart agent ran out of turns on 61
  of 94 charts and lowered every chart group. The table ranker never hurt a page but changed only 7 of 82, and
  the header rewrite is worth about +0.04 overall for another 20 GB model on every table page.
- **One change with no new call passes, barely.** With the scan jury (measured on 2 December, off), putting
  Chandra-OCR-2's bold, italic and heading marks back on the words the jury takes from OCRia-1 gives +0.08 overall
  on the development fold (95% interval +0.00 to +0.16). It is a prototype, was not scored on check and is not in
  open90_v6.
- **So the stack stays at three models:** Chandra-OCR-2, OCRia-1 and Qwen3.8-27B, with the two small layout
  detectors. Since the audit a change is kept only when it clearly improves the development fold, and nothing
  above does.

Write-ups: [readiness audit](docs/results/2026-12-03-gate0-readiness.md),
[Gate 1 bake-off](docs/results/2026-12-03-gate1-bakeoff.md),
[Gates 2 and 3](docs/results/2026-12-04-gate23-inkling.md),
[replays without a GPU](docs/results/2026-12-04-free-signals-audit.md). The gate scripts and their tests are on
the branch `open91-gates` under `scripts/gates/`; this branch carries the write-ups only.

## Compute and cost

Models in the final config:

| Model | Role | Revision |
|---|---|---|
| `datalab-to/chandra-ocr-2` (4B, BF16) | Page reader | `af93b47` |
| `llamaindex/OCRia-1` (4B, BF16) | Page reader; attention pass for layout | `dae83aa` |
| `Qwen/Qwen3.8-27B-FP8` | Tier 2: charts and forms | `c3a462c` |
| `docling-project/docling-layout-heron` | Layout regions | `8f39ad3` |
| `PaddlePaddle/PP-DocLayoutV3_safetensors` | Layout arbiter; chart boxes for Tier 2 | `e4f489d` |
| `Qwen/Qwen3.5-122B-A10B-FP8` | Table re-read (frontier_v3, mixed_v4; off in mixed_v5) | `a099dee` |

The vision-language models are served with vLLM 0.34.0 (`page_runtime: vllm-0.34.0`); the layout detectors can also
run locally on CPU or Apple MPS ([`serve/local_detector.py`](serve/local_detector.py)). Runners in
[`serve/`](serve/): Modal (`modal_ocria.py`, `modal_vlm.py`, `modal_attention.py`, `modal_frontier_pilot.py`), Google
Colab (`colab_hf_chandra.py`, `colab_frontier_pilot.py`, `run_colab_pilot.py`, `colab_boot.py`, two notebooks), and
the resumable manifest runner `run_manifest.py`. The budget was $30 a month of Modal credit, 200 Colab compute
units and free Kaggle GPUs, plus a rented CloudRift VM for the last fill-in.

GPU sessions with a cost recorded in `docs/results/` (not a complete total):

| Session | Hardware | Calls | Cost |
|---|---|---:|---:|
| Own OCRia-1 run, all pages ([doc](docs/results/2026-11-25-ocria1-own-run.md)) | Modal, 1x A100-40GB, 4.26 GPU hours | 4,247 | about $8.94 |
| OCRia-1 attention passes for layout ([doc](docs/results/2026-11-25-own-run-with-corrections.md)) | Modal, A10G | 524 | about $1.20 |
| Chandra-OCR-2 and pilots ([doc](docs/results/2026-11-26-general-perception-upgrade.md)) | Google Colab | | 23.02 compute units |
| frontier_v3 Tier 2 ([doc](docs/results/2026-11-27-frontier-v3-two-tier-routing.md)) | Modal, H100 and B200 | 1,304 | $5.63 (inside the monthly credit) |
| Last fill-in for mixed_v4/v5 ([doc](docs/results/2026-11-29-mixed-v5.md)) | CloudRift VM, 2x RTX PRO 6000 | 549 | about $7.90 over three rentals |
| open90_v6: form rewrites, jury and arbiter calls ([doc](docs/results/2026-12-02-open90-v6-colab-results.md)) | CloudRift VM, 1x RTX PRO 6000 | 2,368 | about $8.95 over two rentals |
| Gate 1 bake-off, four readers ([doc](docs/results/2026-12-03-gate1-bakeoff.md)) | Google Colab, L4 | 1,708 | 2.13 compute units |
| Gates 2 and 3, Inkling-2-Mini ([doc](docs/results/2026-12-04-gate23-inkling.md)) | CloudRift VM, 1x RTX PRO 6000 (one failed start on an L40S) | 94 chart episodes, 248 table jobs | about $1.48, three failed starts included |

The last fill-in ran 382 Qwen3.8-27B calls (chart reads with their extra samples, form rewrites), 162 Qwen3.5-122B
table strips, 3 Qwen3.8 follow-ups and 2 Qwen3.8 RealDocBench form rewrites. Qwen3.8 ran one vLLM server per GPU
and the 122B ran tensor-parallel over both; no call failed. The final, complete rental took 45 minutes ($2.97); the
two earlier ones ended on serving faults.

## Model licences

"Open weights" here means the weights can be downloaded. It does not mean every model is open source. Checked on
2026-12-02 against each model card's licence tag and, where that is not a standard licence, the licence file
([audit](docs/results/2026-12-02-open90-charts-and-plan.md), §5).

| Model | Role | Licence | Open source |
|---|---|---|---|
| `datalab-to/chandra-ocr-2` | Page reader | Modified OpenRAIL-M. Outside personal or research use, not for an entity with over $2M revenue or funding; not for a product that competes with Datalab | **No** |
| `llamaindex/OCRia-1` | Page reader; attention pass for layout | Modified OpenRAIL-M ("OCRia-1 Model and Code License"). The same $2M limits; not for a service that competes with LlamaParse or LlamaCloud. Research use, including benchmarking and publishing results, is exempt | **No** |
| `Qwen/Qwen3.8-27B-FP8` | Tier 2: charts and forms | Apache-2.0 | Yes |
| `docling-project/docling-layout-heron` | Layout regions | Apache-2.0 | Yes |
| `PaddlePaddle/PP-DocLayoutV3_safetensors` | Layout arbiter; chart boxes | Apache-2.0 | Yes |

**Both page readers restrict commercial use, and every score here rests on them.** Both licences allow research
use that includes benchmarking and publishing, which is what this repository does. A product built on this
pipeline would not be fully open source and would need its own licence review.

The project-owned source code is licensed under [Apache-2.0](LICENSE). Third-party model code, weights,
datasets, and benchmark materials remain under their respective terms.

## Reproduce

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/). Downloaded data, the model-call cache, run outputs and
the score ledger all live under `$DOCPARSE_DATA` (default `~/.cache/docparse-v2`), never in the repo
([`src/evalkit/paths.py`](src/evalkit/paths.py)).

```bash
uv sync                      # installs the eval and dev groups, including the pinned ParseBench harness
uv run pytest -q             # unit tests; tests marked `data` skip without the downloaded data
```

**Baseline, no GPU.** Downloads the pinned dataset and published outputs and scores them with the harness:

```bash
uv run python -m evalkit fetch gt
uv run python -m evalkit score-published --pipeline ocria_1 --run-id published-ocria_1-baseline   # 85.24
uv run python -m evalkit losses --run-id published-ocria_1-baseline                                 # loss table
```

**Final config on ParseBench 2.** `fold_eval score` replays the cache, writes result records, runs the harness's
scorer and prints the six dimensions. Layout cases run with the config as is; every other subset with `layout=none`,
as the leaderboard run does. Run folders go to `$DOCPARSE_DATA/runs/fable90/<name>`.

```bash
# open90_v6 (after the audit): 89.45 on all cases, with layout from the second run
uv run python -m evalkit.fold_eval score --config configs/open90_v6.yaml --fold all --name v6-final-all
uv run python -m evalkit.fold_eval score --config configs/open90_v6.yaml --fold all --subsets layout \
  --set tier2_charts=false --set tier2_forms=false --name v6-final-all-lay

# mixed_v5 (before the audit; its removed rules are no longer in the code, so this does not give 89.48 again)
MD=text,headings,strikeout,underline,tables,complex_table_headers,financial_tables,insurance_filing_tables,dense_tables,charts,forms,fillable_forms
uv run python -m evalkit.fold_eval score --config configs/mixed_v5.yaml --fold check --subsets $MD --name mx-chk-v5
uv run python -m evalkit.fold_eval score --config configs/mixed_v5.yaml --fold all --subsets $MD --name mx-all-v5-md
uv run python -m evalkit.fold_eval score --config configs/mixed_v5.yaml --fold all --subsets layout \
  --set tier2_charts=false --set tier2_forms=false --name mx-all-lay
```

Layout is scored with the Tier-2 reads off (layout items do not depend on them). The check fold's layout run is
`mx-chk-lay-final` from [`2026-11-28-mixed-v4.md`](docs/results/2026-11-28-mixed-v4.md) §6.

**Outside benchmarks.** `ext_eval write` stores the markdown per document (`layout=none`; olmOCR-bench also
`strip_furniture=true`), and `ext_eval score` scores it where the benchmark's scorer is installed. olmOCR-bench data
comes from `uv run python -m evalkit.external.olmocr_bench fetch`, and its scorer venv is set up as described at the
top of [`olmocr_bench.py`](src/evalkit/external/olmocr_bench.py). RealDocBench is read from
`$DOCPARSE_DATA/external/realdocbench/qa-08dde9d/`.

```bash
uv run python -m evalkit.ext_eval write --bench realdoc --config configs/mixed_v5.yaml --name mx-notab-rd
uv run python -m evalkit.ext_eval write --bench olmocr --config configs/mixed_v5.yaml --name mx-notab-olm
uv run python -m evalkit.ext_eval score --bench realdoc --name mx-notab-rd --name mx-rd-final
uv run python -m evalkit.ext_eval score --bench olmocr --name mx-notab-olm
```

**The model-call cache is not in this repo.** On a fresh machine every score command above stops at the first cache
miss. To fill the cache, `plan` writes a manifest of the missing calls for any config and fold, which a runner in
`serve/` executes on a GPU before `import_results` stores the answers:

```bash
uv run python -m evalkit.fold_eval plan --config configs/mixed_v5.yaml --fold check --name mx-chk-v5
uv run python -m evalkit.ext_eval plan --bench realdoc --config configs/mixed_v5.yaml --name mx-notab-rd
uv run python -m docparse cache plan --manifest <manifest dir> --cache $DOCPARSE_DATA/cache   # new calls and cost
```

## Repository layout

| Path | Contents |
|---|---|
| [`src/docparse/`](src/docparse/) | The parser. `pipeline.py` (the page flow above), `pdf/` (rendering, text layer, drawings, overlay text, upright detection), `models/` (call keys, cache, replay client, manifests, one adapter per model), `fixes/` (every correction, the reader selector and PDF verification), `core/` (config, IR), `base/` (OCRia-1 answer parsing), `write/` (markdown and layout writers, lint), `bench/` (result records for the harness). |
| [`src/evalkit/`](src/evalkit/) | Measurement. `pins.py`, `fetch.py`, `splits.py` and `splits_data/`, `score.py` (harness driver), `fold_eval.py` (any config on a fold), `ext_eval.py` and `external/` (RealDocBench, olmOCR-bench), `losses.py`, `paired.py`, `ledger.py`, `guards.py` (answer-key guard), `pilot150.py` (a fixed 150-page pilot across all three benchmarks). |
| [`serve/`](serve/) | GPU runners (Modal, Colab), the resumable manifest runner, executors and the local layout detector. |
| [`configs/`](configs/) | One YAML per measured configuration. `open90_v6.yaml` is final (scored after the removals); `open90_v6_jury.yaml` and `open90_v6_full.yaml` add the scan jury and the visual arbiters, which were measured and left off; `mixed_v5.yaml` was final before the audit (`69b519a`); the others are the history (`ocria_own`, `own_best`, `hybrid_v2`, `frontier_v3`, `mixed_v4`, stand-in configs for single-dimension work). |
| [`tests/`](tests/) | 725 tests: unit tests per fix, guards (rename invariance, answer keys, import rules), pins, evalkit. |
| [`docs/`](docs/) | Research, design, plan and every result write-up (below). |

## Removed after the audit

An audit on 2026-11-30 found rules that fit ParseBench's answers or conventions rather than the page. They were
removed from the code the same day. The code was scored again on 2026-12-02 as open90_v6 ([Results](#results)):

- **A benchmark answer in the form prompt.** The `caption: value` example was a real field and value from a
  development page (`3.99 Plant, machinery and motor vehicles: £27,525`, `forms/filled__uk--26_SA800--p5__typed`).
  It is now an invented one (prompt `qwen/form-kv-v3`), and every form rewrite was run again for open90_v6.
- **`acro_clean`.** Filled empty Yes/No table cells with unchecked boxes from a page-level box count, deleted printed
  row numbers and US SSN masks, and moved IRS wording. Dev forms +0.08, check 0.00.
- **The row-number merge in `acroform`.** Joined row-number cells into their labels and built labels such as `2b`
  from the markdown alone. The check-box states and field values read from the widgets stay.
- **`extend`.** Stretched a header cell over every remaining column from the table's shape alone; its check gain was
  under half its development gain (+0.07 against +0.25).
- **`sign`.** Joined a column of lone currency signs onto the amounts, the ground truth's style; its example came
  from a development page.
- **`list_marker`.** Stripped bold from list markers with a copy of the scorer's own list-marker pattern. Dev +0.07,
  check 0.00.
- **`tier2_chart_options.table_figures`.** Once a chart was detected anywhere on the page, every figure holding a
  table took the chart model's estimates. Dev charts +0.32, never measured on check.
- **The small-table form trigger.** Three one- or two-row tables sent a page to the form rewrite, which turned report
  tables into `caption: value` lines (one financial page went from 1.00 to 0.00 on tables).

Kept: sampling dense line charts at their labelled ticks (chart prompt `v2b`), `leaf`, and the removal of blank
markers that the form rewrite writes into data grids (`clear_grid_blanks`). Also fixed: the scorer's file glob
skipped a case whose name holds `[82]` (one check layout page), and a chart read voted with extra samples now counts
those calls in the page's cost. Not changed: 14 check pages render pixel-identical to development pages (the same
documents under two names), which a split by file name cannot see.

## Limitations and integrity notes

- **Self-run, not a leaderboard submission.** Scores come from the official scorer at pinned versions, run here.
- **No hidden test split.** The check fold is held out by source document, but it comes from the same benchmark,
  and it was scored on every run and looked at to explain losses, so it is not a pristine test set. The 89.45
  all-cases number includes the development pages that were tuned on; 89.02 on check is the cleaner number.
- **The outside benchmarks were not run after the audit.** The RealDocBench and olmOCR-bench scores are mixed_v5's.
- **One check page was scored inside the development fold.** `text/text_simple__1colmit.test` matched the file
  pattern of the development page `text_simple__1colmit` when the development view was built, so the 89.55 run
  holds 396 text pages where the fold has 395. One text page can move the development overall by at most 0.04.
- **Development used the answer keys** of the development fold, by design (spec §2): rules and thresholds were
  chosen by looking at scored pages.
- **The outside benchmarks are not fully untouched.** From 2026-11-26 on, a fixed 150-page pilot with 60
  olmOCR-bench pages and 30 hard RealDocBench pages (`src/evalkit/splits_data/pilot150.json`) was used to choose
  between readers and models, and changes were replayed on both benchmarks before they were kept.
- **RealDocBench is scored by a deterministic stand-in** (value presence), not its official model-based scorer, and
  leaves check boxes, choices and empty fields unscored.
- **Form corrections tuned on ParseBench's synthetic forms did not transfer.** The first version's form rules found
  no typed-in overlay text on any of RealDocBench's real forms; on real documents they do nothing. Those rules are
  not in the final config.
- **olmOCR-bench gains are small.** 84.98 against 83.67 for OCRia-1 with the same header and footer removal; the
  scorer's own interval is about ±0.9.
- **One unstable check page.** `forms/filled__mexico--05_SRE_OP-7--p1__typed` writes different text in different
  runs of the same config (0.73, 0.70, 0.74); it is left out of page-level comparisons.
- **Run-to-run variation.** Our own OCRia-1 run differed from the published one by up to 0.44 on a dimension
  (charts), which is under 0.1 overall.
- **Measured on single pages.** ParseBench 2 cases are single pages; nothing joins tables or headers across pages.
- **Licences were not a selection criterion** (spec §2), and the two page readers are not open source: see
  [Model licences](#model-licences).
- **Downloaded data is untrusted.** It lives outside the repo and is only ever read; the olmOCR-bench scorer runs
  with `python -I` in its own venv.

## Further reading

- Benchmark mechanics, leaderboard, scoring traps, integrity constraints:
  [`docs/research/2026-11-23-parsebench2-research.md`](docs/research/2026-11-23-parsebench2-research.md)
- Design (goals, anti-goals, approach chosen): [`docs/superpowers/specs/2026-11-24-docparse-v2-design.md`](docs/superpowers/specs/2026-11-24-docparse-v2-design.md);
  detailed architecture plan: [`docs/research/2026-11-24-fable-architecture-plan.md`](docs/research/2026-11-24-fable-architecture-plan.md);
  second opinion: [`docs/research/2026-11-24-gemini-neon-review.md`](docs/research/2026-11-24-gemini-neon-review.md)
- What could pass 91 with open weights, three reports of 2026-12-03:
  [`fable-break91-ideas`](docs/research/2026-12-03-fable-break91-ideas.md),
  [`opus-break91-ideas`](docs/research/2026-12-03-opus-break91-ideas.md),
  [`neon-sota-approaches`](docs/research/2026-12-03-neon-sota-approaches.md)
- Implementation plan for M0 and M1: [`docs/superpowers/plans/2026-11-24-docparse-v2-m0-m1.md`](docs/superpowers/plans/2026-11-24-docparse-v2-m0-m1.md)
- Results, newest first:

| Date | Write-up | Topic |
|---|---|---|
| 2026-12-04 | [free-signals-audit](docs/results/2026-12-04-free-signals-audit.md) | Gate 3 replay without a GPU; the scan jury's formatting carry-over |
| 2026-12-04 | [gate23-inkling](docs/results/2026-12-04-gate23-inkling.md) | Inkling-2-Mini as chart agent, table ranker and header rewriter |
| 2026-12-03 | [gate1-bakeoff](docs/results/2026-12-03-gate1-bakeoff.md), [gate0-readiness](docs/results/2026-12-03-gate0-readiness.md) | Five newer readers against open90_v6; CPU readiness audit |
| 2026-12-02 | [open90-v6-colab-results](docs/results/2026-12-02-open90-v6-colab-results.md) | Final config after the audit; jury and arbiter ablations; GPU run |
| 2026-12-02 | [open90-v6-merge-and-jury](docs/results/2026-12-02-open90-v6-merge-and-jury.md), [visual-arbiters-design](docs/results/2026-12-02-visual-arbiters-design.md) | Scan jury; table and chart arbiters |
| 2026-12-02 | [open90-tables](docs/results/2026-12-02-open90-tables.md), [open90-charts-and-plan](docs/results/2026-12-02-open90-charts-and-plan.md) | Header cells over several lines; denser line-chart tables; licence audit |
| 2026-11-29 | [mixed-v5](docs/results/2026-11-29-mixed-v5.md) | Final config before the audit; 122B re-read ablation; GPU fill-in |
| 2026-11-28 | [mixed-v4](docs/results/2026-11-28-mixed-v4.md) | Merge of frontier_v3 and fable_v4; what came from where |
| 2026-11-27 | [frontier-v3-two-tier-routing](docs/results/2026-11-27-frontier-v3-two-tier-routing.md) | Tier-2 Qwen3.5 routing, check-box ink |
| 2026-11-26 | [general-perception-upgrade](docs/results/2026-11-26-general-perception-upgrade.md) | Chandra-OCR-2 hybrid; Pilot-150 ablations |
| 2026-11-25 | [outside-benchmarks](docs/results/2026-11-25-outside-benchmarks.md) | RealDocBench and olmOCR-bench test of the first version |
| 2026-11-25 | [unseen-statements](docs/results/2026-11-25-unseen-statements.md) | 51 private statement pages, counts only |
| 2026-11-25 | [own-run-with-corrections](docs/results/2026-11-25-own-run-with-corrections.md) | First version, 87.86 |
| 2026-11-25 | [ocria1-own-run](docs/results/2026-11-25-ocria1-own-run.md) | Own OCRia-1 run reproduces the published score |
| 2026-11-25 | [charts](docs/results/2026-11-25-charts-fix.md), [tables](docs/results/2026-11-25-tables-fix.md), [forms](docs/results/2026-11-25-forms-fix.md), [formatting](docs/results/2026-11-25-formatting-fix.md), [text](docs/results/2026-11-25-text-fix.md) | Per-dimension corrections, kept and rejected |
| 2026-11-25 | [layout-swap](docs/results/2026-11-25-layout-swap.md), [layout-kdl](docs/results/2026-11-25-layout-kdl.md) | Layout rebuild and second detector |
| 2026-11-25 | [forms-findings](docs/results/2026-11-25-forms-findings.md), [forms-neon-integration](docs/results/2026-11-25-forms-neon-integration.md), [combined-standin](docs/results/2026-11-25-combined-standin.md) | Forms analysis; combined stand-in result |
| 2026-11-24 | [ocria1-baseline](docs/results/2026-11-24-ocria1-baseline.md), [ocria1-loss-table](docs/results/2026-11-24-ocria1-loss-table.md), [m0-round-trip](docs/results/2026-11-24-m0-round-trip.md), [ocria1-pilot](docs/results/2026-11-24-ocria1-pilot.md) | Baseline reproduced, loss table, round trip, pilot |
