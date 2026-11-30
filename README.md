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

Final config: [`configs/mixed_v5.yaml`](configs/mixed_v5.yaml), commit `69b519a`, written up in
[`docs/results/2026-11-29-mixed-v5.md`](docs/results/2026-11-29-mixed-v5.md). On 2026-11-30 the benchmark-fit rules
an audit found were removed from the code ([list](#removed-after-the-audit)); the scores below are those of `69b519a`,
and the code has not been re-scored since.

| Benchmark | OCRia-1 alone | docparse v2 (mixed_v5) |
|---|---:|---:|
| ParseBench 2, all 4,317 cases | 85.24 | **89.48** |
| ParseBench 2, held-out check fold (905 cases, split by source document) | 85.34 | **88.95** |
| RealDocBench, 581 real forms (field values found, loose) | 91.21 | **94.42** |
| olmOCR-bench, 1,403 pages (headers and footers removed) | 83.67 | **84.98** |

**These are self-run scores, not an official leaderboard submission.** ParseBench 2 is scored with the harness's own
scorer at pinned versions of the harness, dataset and published outputs (see [Evaluation](#evaluation-method)). The
all-cases number includes the 3,412 development cases that settings were chosen on; the check fold's 905 cases come
from source documents held out of that tuning.

For context, `leaderboard-v2.csv` at the pinned harness commit `6e4479a` has LlamaParse Agentic Plus first at
**90.95** and Claude Opus 5.5 second at **87.13**. Of the board's rows, only OCRia-1's was re-scored here; the others
are as published.

### Per dimension

| Dimension | OCRia-1, all cases | mixed_v5, all cases | OCRia-1, check | mixed_v5, check | Claude Opus 5.5 (board) | LlamaParse Agentic Plus (board) |
|---|---:|---:|---:|---:|---:|---:|
| Text | 87.87 | 88.53 | 88.63 | 90.26 | 92.62 | 90.26 |
| Formatting | 91.58 | 92.83 | 91.23 | 92.91 | 89.37 | 93.59 |
| Tables | 86.28 | 90.08 | 90.05 | 90.73 | 94.20 | 94.72 |
| Charts | 77.66 | 88.30 | 78.53 | 86.04 | 74.24 | 92.65 |
| Layout | 85.96 | 90.56 | 81.51 | 86.75 | 89.17 | 88.23 |
| Forms | 82.10 | 86.58 | 82.10 | 87.04 | 83.18 | 86.24 |
| **Overall** | **85.24** | **89.48** | **85.34** | **88.95** | **87.13** | **90.95** |

Sources: OCRia-1 rows from [`2026-11-24-ocria1-baseline.md`](docs/results/2026-11-24-ocria1-baseline.md); mixed_v5
all cases from [`2026-11-29-mixed-v5.md`](docs/results/2026-11-29-mixed-v5.md) §1.1; mixed_v5 check from the same
file §1.2 (text, tables, layout) and [`2026-11-28-mixed-v4.md`](docs/results/2026-11-28-mixed-v4.md) §1.1 for the
subsets that did not change; board rows from the design spec §1.

The overall score is the unweighted mean of the six dimensions. The largest gain is in charts: 77.66 to 88.30 on
all cases. The check fold and the development fold differ before any change (OCRia-1 scores 90.05 on check tables),
so gains are read as paired differences on the same pages, not as gaps between folds. Layout is the dimension
furthest apart between folds: 90.56 on all cases and 86.75 on check, as it was for OCRia-1 (85.96 and 81.51).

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
| 2026-11-29 | **`mixed_v5`** (`69b519a`) | 122B table re-read off | **88.95** | **89.48** | **94.42** | **84.98** |

- The baseline's outside scores are our own plain OCRia-1 runs (there are no published OCRia-1 outputs for those
  benchmarks); olmOCR-bench is with headers and footers removed.
- `own_best` was measured on olmOCR-bench only with headers and footers kept: 75.99 against 76.05 for OCRia-1 under
  the same setting.
- `hybrid_v2` traded ParseBench score for outside gains: it dropped the ParseBench-specific form rules.
- frontier_v3's Tier-2 reads were only ever run on check, so it has no all-cases number; none is recorded for
  hybrid_v2 either.
- mixed_v4's all-cases number is from after the last GPU fill-in (mixed_v5 write-up).

Sources: [`2026-11-25-own-run-with-corrections.md`](docs/results/2026-11-25-own-run-with-corrections.md),
[`2026-11-26-general-perception-upgrade.md`](docs/results/2026-11-26-general-perception-upgrade.md),
[`2026-11-27-frontier-v3-two-tier-routing.md`](docs/results/2026-11-27-frontier-v3-two-tier-routing.md),
[`2026-11-28-mixed-v4.md`](docs/results/2026-11-28-mixed-v4.md),
[`2026-11-29-mixed-v5.md`](docs/results/2026-11-29-mixed-v5.md).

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

The last fill-in ran 382 Qwen3.8-27B calls (chart reads with their extra samples, form rewrites), 162 Qwen3.5-122B
table strips, 3 Qwen3.8 follow-ups and 2 Qwen3.8 RealDocBench form rewrites. Qwen3.8 ran one vLLM server per GPU
and the 122B ran tensor-parallel over both; no call failed. The final, complete rental took 45 minutes ($2.97); the
two earlier ones ended on serving faults.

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
| [`configs/`](configs/) | One YAML per measured configuration. `mixed_v5.yaml` is final (measured at `69b519a`, before the removals); the others are the history (`ocria_own`, `own_best`, `hybrid_v2`, `frontier_v3`, `mixed_v4`, stand-in configs for single-dimension work). |
| [`tests/`](tests/) | 653 tests: unit tests per fix, guards (rename invariance, answer keys, import rules), pins, evalkit. |
| [`docs/`](docs/) | Research, design, plan and every result write-up (below). |

## Removed after the audit

An audit on 2026-11-30 found rules that fit ParseBench's answers or conventions rather than the page. They were
removed from the code the same day, without re-scoring:

- **A benchmark answer in the form prompt.** The `caption: value` example was a real field and value from a
  development page (`3.99 Plant, machinery and motor vehicles: £27,525`, `forms/filled__uk--26_SA800--p5__typed`).
  It is now an invented one (prompt `qwen/form-kv-v3`), so every form rewrite has to run again before the next score.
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
  and it was scored on every run and looked at to explain losses, so it is not a pristine test set. The 89.48
  all-cases number includes the development pages that were tuned on; 88.95 on check is the cleaner number.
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
- **Licences were not a selection criterion** (spec §2). From the research notes: Chandra-OCR-2's licence has a
  non-compete clause; Docling Heron, PP-DocLayoutV3 and Qwen3.8-27B are Apache-2.0. Check each model card before any
  use beyond research. This repository has no licence file.
- **Downloaded data is untrusted.** It lives outside the repo and is only ever read; the olmOCR-bench scorer runs
  with `python -I` in its own venv.

## Further reading

- Benchmark mechanics, leaderboard, scoring traps, integrity constraints:
  [`docs/research/2026-11-23-parsebench2-research.md`](docs/research/2026-11-23-parsebench2-research.md)
- Design (goals, anti-goals, approach chosen): [`docs/superpowers/specs/2026-11-24-docparse-v2-design.md`](docs/superpowers/specs/2026-11-24-docparse-v2-design.md);
  detailed architecture plan: [`docs/research/2026-11-24-fable-architecture-plan.md`](docs/research/2026-11-24-fable-architecture-plan.md);
  second opinion: [`docs/research/2026-11-24-gemini-neon-review.md`](docs/research/2026-11-24-gemini-neon-review.md)
- Implementation plan for M0 and M1: [`docs/superpowers/plans/2026-11-24-docparse-v2-m0-m1.md`](docs/superpowers/plans/2026-11-24-docparse-v2-m0-m1.md)
- Results, newest first:

| Date | Write-up | Topic |
|---|---|---|
| 2026-11-29 | [mixed-v5](docs/results/2026-11-29-mixed-v5.md) | Final config; 122B re-read ablation; GPU fill-in |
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
