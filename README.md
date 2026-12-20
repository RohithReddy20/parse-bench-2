# docparse v2

docparse v2 turns document pages into Markdown (text, tables, charts, form fields and layout boxes) using only
open-weight models. Two small page readers, Chandra-OCR-2 and OCRia-1 (4B each), read every page. The PDF itself
(its text layer, fonts, drawn lines and form widgets) checks their readings and corrects what they get wrong. One
larger model, Qwen3.8-27B, re-reads chart pages and rewrites form pages. Nothing is trained or fine-tuned.

On **ParseBench 2** it scores **89.45** on all 4,317 pages, up from 85.24 for OCRia-1 alone. On **OmniParseBench**
it scores **90.77** on all 2,937 pages: ahead of chandra-ocr-2 (90.42), tied with LlamaParse (90.77) and behind
Reducto (91.09). Every model call is cached, so the whole of ParseBench 2 re-scores on a laptop CPU from stored
answers.

The project started from OCRia-1 (LlamaIndex's open 4B document model, 85.24 on the ParseBench 2 board) and from
[docparse v1](https://github.com/RohithReddy20/docparse), which scored 80.60 on ParseBench v1.

## Results

The final config is [`configs/open90_v6.yaml`](configs/open90_v6.yaml) on `main`. Every score below is of that
config and the code as it stands, unless it says otherwise.

### ParseBench 2: 89.45

[ParseBench 2](https://github.com/run-llama/ParseBench) is LlamaIndex's benchmark of 4,317 single pages from 2,645
documents, scored in six equally weighted categories: text, formatting, tables, charts, layout and forms. docparse
scores **89.45 on all 4,317 pages** (scored on 2026-12-02,
[write-up](docs/results/2026-12-02-open90-v6-colab-results.md)). For comparison, the pinned leaderboard
(`leaderboard-v2.csv` at harness commit `6e4479a`) has LlamaParse Agentic Plus first at 90.95 and Claude Opus 5.5
second at 87.13.

| Category | OCRia-1 alone | **docparse** | Claude Opus 5.5 | LlamaParse Agentic Plus |
|---|---:|---:|---:|---:|
| Text | 87.87 | 88.59 | 92.62 | 90.26 |
| Formatting | 91.58 | 92.83 | 89.37 | 93.59 |
| Tables | 86.28 | 90.01 | 94.20 | 94.72 |
| Charts | 77.66 | 88.33 | 74.24 | 92.65 |
| Layout | 85.96 | 90.55 | 89.17 | 88.23 |
| Forms | 82.10 | 86.42 | 83.18 | 86.24 |
| **Overall** | **85.24** | **89.45** | **87.13** | **90.95** |

The overall score is the plain average of the six categories. Charts gained the most, from 77.66 to 88.33.

These are scores we ran ourselves, not a leaderboard submission. They come from the harness's own scorer at pinned
versions of the harness, dataset and published outputs (see [How it is measured](#how-it-is-measured)). Of the
board's rows only OCRia-1's was re-scored here; the others are as published.

The 4,317 pages include the 3,412 tuning pages that settings were chosen on. The other 905, the held-back pages,
are whole source documents kept out of tuning, so they check that a gain is real. The gain held up there: 89.02,
against 85.34 for OCRia-1 alone.

open90_v6 is the earlier config mixed_v5 after an audit. The audit took out rules that fit the benchmark rather than
the page ([list](#removed-after-the-audit)), every form rewrite was run again with the corrected prompt, and two
checked CPU changes were added: header cells printed over several lines, and a row for every drawn year of a line
chart. mixed_v5 scored 89.48 with those rules; the code without them scores 89.45.

Sources: OCRia-1 from [`2026-11-24-ocria1-baseline.md`](docs/results/2026-11-24-ocria1-baseline.md); docparse
from [`2026-12-02-open90-v6-colab-results.md`](docs/results/2026-12-02-open90-v6-colab-results.md) §1; mixed_v5
from [`2026-11-29-mixed-v5.md`](docs/results/2026-11-29-mixed-v5.md) §1; board rows from the
[design spec](docs/superpowers/specs/2026-11-24-docparse-v2-design.md) §1.

### OmniParseBench: 90.77

OmniParseBench is Datalab's benchmark of 2,937 pages (2,149 one-page PDFs and 788 PNGs) with 16,288 tests in three
equally weighted categories: text, tables and layout. docparse scores **90.77 on all 2,937 pages** with the same
config, used as written, graded with the benchmark's own scorer (version 1.8.0, the one behind its published
numbers) on 2026-12-12 ([write-up](docs/results/2026-12-12-opb-full.md)). The other rows are the published results
on the same pages. No leaderboard submission was made.

| System | All pages | Text | Tables | Layout |
|---|---:|---:|---:|---:|
| Reducto | 91.09 | 86.05 | 91.44 | 95.80 |
| **docparse** | **90.77** | 87.33 | 91.90 | 93.09 |
| LlamaParse | 90.77 | 89.40 | 92.93 | 89.97 |
| chandra-ocr-2 | 90.42 | 87.86 | 87.99 | 95.42 |
| dots.mocr | 88.20 | 83.09 | 89.01 | 92.51 |
| MinerU2.5-Pro | 87.38 | 78.01 | 92.46 | 91.68 |

docparse and LlamaParse both round to 90.77 (90.774943 and 90.765242 before rounding).

Some of these pages come from document sets this parser was built or checked on: ParseBench, olmOCR-bench and
RealDocBench. Scores on those known sources run high, like an exam you've already seen, so the 1,672 pages from new
sources are the honest test. The lead over chandra-ocr-2, the parser's own first reader, held there: 89.09 against
88.65.

### Real forms and old scans: RealDocBench and olmOCR-bench

On RealDocBench's 581 real forms, docparse finds 94.42% of the answer values (loose match), against 91.21% for
OCRia-1 alone. On olmOCR-bench's 1,403 pages, with running headers and footers removed, it scores 84.98, against
83.67. Both were last run on mixed_v5, before the audit, and have not been run on the code as it stands
([mixed_v5 write-up](docs/results/2026-11-29-mixed-v5.md)).

## How a page is parsed

```mermaid
flowchart TD
    A["PDF page"] --> B["Render at 300 DPI with pypdfium2,<br/>read text layer, fonts, drawn lines, form widgets"]
    B --> C["Turn upright if printed sideways or upside down"]
    C --> D["Chandra-OCR-2 reads the page image"]
    C --> E["OCRia-1 reads the page image"]
    D --> F{"Pick a reading,<br/>checked against the PDF text layer"}
    E --> F
    F -->|"Chandra-OCR-2 kept"| G["Larger model, Qwen3.8-27B-FP8:<br/>chart re-read or form rewrite,<br/>at most one per page, guarded"]
    F -->|"OCRia-1 kept"| H["Larger model's form rewrite, guarded,<br/>text-layer fallback for a cut-off read"]
    G --> I["Word fusion with the other reading<br/>(pages without a larger-model answer)"]
    H --> I
    I --> J["PDF corrections: form widgets and check-box ink,<br/>respelling, strikeout and underline,<br/>table grids, chart values from vector drawings"]
    C --> K["Layout: Docling Heron and PP-DocLayoutV3 boxes,<br/>OCRia-1 attention, boxes tightened to PDF words"]
    E --> K
    J --> L["Markdown and layout items"]
    K --> L
```

The code is [`src/docparse/pipeline.py`](src/docparse/pipeline.py) (`parse`). Each step is a config switch, so it
can be measured on its own.

1. **Render and read the PDF.** [`src/docparse/pdf/`](src/docparse/pdf/) renders each page at 300 DPI. It extracts
   the text layer's words with their fonts, the drawn paths and the AcroForm widgets (pypdfium2; pypdf for content
   streams that carry typed-in text). A page printed sideways or upside down is turned upright before any model
   reads it (`upright_read`), and its layout boxes are turned back afterwards. An image file such as a PNG is read
   as one page.
2. **Two page readers.** Chandra-OCR-2 (`datalab-to/chandra-ocr-2`) and OCRia-1 (`llamaindex/OCRia-1`), both 4B
   and BF16, read every page image. Chandra-OCR-2's reading is the default. OCRia-1's is used when:
   - Chandra-OCR-2's answer was cut off at the token limit, is empty, or repeats itself in a loop;
   - on a page with a healthy text layer, Chandra-OCR-2's reading has too few of the layer's words, has no table
     where the layer is laid out as one, or has tables whose cells do not line up with the layer, and OCRia-1's
     reading fixes that problem ([`fixes/verify.py`](src/docparse/fixes/verify.py));
   - the reader selector finds that OCRia-1's reading agrees better with the text layer (an F1 match on words and
     on numbers), skipping pages with formulas. On pages routed by table geometry OCRia-1 has to win by at least
     0.05 ([`fixes/select.py`](src/docparse/fixes/select.py)).

   On a page where Chandra-OCR-2 drew a chart as a figure, OCRia-1's chart tables, with values measured from the
   PDF's vector drawing, are merged in.
3. **The larger model (Qwen3.8-27B-FP8).** It is called at most once per page
   ([`models/adapters/qwen_tier2.py`](src/docparse/models/adapters/qwen_tier2.py)):
   - **Charts:** when Chandra-OCR-2 drew a chart figure, or PP-DocLayoutV3 found a chart box with confidence of at
     least 0.40. The model gets the page, chart crops zoomed to 2048 px, the PDF's vector measurements as a hint,
     and the draft tables. It reads in thinking mode; a read that runs out of tokens or writes no table is read
     again without thinking. Three separate reads are voted cell by cell
     ([`fixes/chart_vote.py`](src/docparse/fixes/chart_vote.py)). With no usable table the page keeps its own
     reading.
   - **Forms:** when the page looks like a form (a `Form` block, four or more check boxes, three or more AcroForm
     widgets, or a check box or runs of blanks in the draft). The draft is rewritten as `caption: value` lines. The
     rewrite is kept only if it holds at least 93% of the draft's words and keeps every data grid; the model may
     also answer that the page is not a form. Blank-field markers it writes into a data grid's empty cells are
     removed.
   - **Tables:** a Qwen3.5-122B-A10B-FP8 re-read of cut-off or low-recall tables, in three overlapping strips, is in
     the code (`tier2_tables`) and has been **off** since mixed_v5 ([why](#switching-one-step-off-page-by-page)).
4. **Word fusion.** Where the text layer sides with the other reader's plain words, the kept reading takes them
   (`select_options.fuse_words`).
5. **PDF corrections** ([`src/docparse/fixes/`](src/docparse/fixes/)): AcroForm values, and check-box states read
   from the ink inside each box (`forms_acro.py`, `forms_ink.py`); words respelled from the text layer (`text.py`);
   strikeouts and underlines from lines drawn through or under words, and bold removed where the PDF font is regular
   (`formatting.py`); table grids rebuilt against the layer's word positions (`tables.py`); chart values measured
   from vector bars, lines and markers against the tick-label axes (`charts.py`). On OCRia-1 pages, a cut-off or
   looping read that holds under half of the layer's words is replaced by the layer's text (a read with formulas is
   kept unless it holds under a fifth of them).
6. **Layout** ([`fixes/layout.py`](src/docparse/fixes/layout.py),
   [`fixes/layout_refine.py`](src/docparse/fixes/layout_refine.py)): Docling Heron regions, plus OCRia-1's attention
   over its own answer, place the text. PP-DocLayoutV3 settles disagreements between boxes, adds missed ones and
   keeps pictures. Boxes are tightened to the PDF words they hold, words no box covers get their own items, and
   blank boxes are dropped. The output follows the harness's default layout format, so it is scored the way the
   board's entries are.

Nothing at parse time reads a file name, folder, case id or answer key; the [guards](#the-parser-cannot-see-labels)
test this.

## How it is measured

The question behind every measurement here: is a gain a better parser, or a fit to one benchmark's documents and
scorer?

### Pinned versions

Every outside version is fixed and moved only at planned milestones. ParseBench 2's are in
[`src/evalkit/pins.py`](src/evalkit/pins.py); each outside benchmark pins its own in its harness file under
[`src/evalkit/external/`](src/evalkit/external/).

| What | Pin |
|---|---|
| Harness | `run-llama/ParseBench@6e4479a` (also pinned in `pyproject.toml`) |
| Dataset | `llamaindex/ParseBench-2@2e954075` |
| Published outputs | `llamaindex/ParseBench-2-results@497e243f` (`results/ocria_1/`) |
| RealDocBench | `Extend-AI/RealDoc-Bench@08dde9d2` |
| olmOCR-bench | `allenai/olmOCR-bench@54a96a6f`, scorer `olmocr==0.4.27` |
| OmniParseBench | `datalab-to/omni_parse_bench@c7afc687`, scorer 1.8.0 |
| Models | each by Hugging Face commit, in the config and in `src/docparse/models/adapters/` |
| Serving | vLLM 0.34.0 |

### Reproduce the board before changing anything

Before any change, OCRia-1's published outputs were re-scored with the harness's own command. The result matches
the board on all six categories to two decimals (85.24 overall;
[`2026-11-24-ocria1-baseline.md`](docs/results/2026-11-24-ocria1-baseline.md)). The same readings passed through
this parser with every correction off scored 85.23 ([round trip](docs/results/2026-11-24-m0-round-trip.md)). A
fresh OCRia-1 run on our own GPU landed within 0.5 of the published score in every category; charts came out 0.44
lower ([own run](docs/results/2026-11-25-ocria1-own-run.md)). Every later number is a change from this baseline.

A loss table then split OCRia-1's lost points by error type and category, recomputed page by page with the
harness's own scoring rules ([`2026-11-24-ocria1-loss-table.md`](docs/results/2026-11-24-ocria1-loss-table.md)).
Charts lost the most (22.34 points), and that table set the order of work.

### Held-back pages, split by source document

ParseBench 2 has no hidden test set. Pages from one document, or forms from one template, share their quirks. So
[`src/evalkit/splits.py`](src/evalkit/splits.py) puts each source document (each template, for forms) on one side
or the other by a seeded hash. The seed was chosen so that every subset has between 15% and 25% of its pages held
back. That gives 3,412 tuning pages and 905 held-back pages
([`splits_data/v1.json`](src/evalkit/splits_data/v1.json), seed `docparse-v2-split-35`). Settings are chosen on
tuning pages. The held-back pages are scored on every run and used to find misses, explain losses and report.

### The parser cannot see labels

ParseBench 2 file names give away labels (`blank__…`, `filled__…` forms), so routing reads page content only.
Tests enforce this:

- [`tests/guards/test_invariance.py`](tests/guards/test_invariance.py) copies 50 benchmark PDFs under random names
  into one flat folder and requires identical result records. It also checks that a page parsed alone equals the
  same page inside a 200-page run. (It needs the downloaded data and is skipped without it.)
- [`src/evalkit/guards.py`](src/evalkit/guards.py), tested in
  [`tests/guards/test_answer_keys.py`](tests/guards/test_answer_keys.py): every ParseBench run parses each page
  inside `forbid_answer_keys()`, which raises an error if any answer-key file is opened.
- [`tests/test_import_rules.py`](tests/test_import_rules.py): `docparse` never imports `evalkit`, and only
  `docparse/bench` imports the harness.

### Outside benchmarks catch overfitting

ParseBench 2 alone was not enough. The first version, OCRia-1 plus PDF corrections (`configs/own_best.yaml`), scored
87.86 on all ParseBench 2 pages (87.62 on the held-back pages), already above Claude Opus 5.5's 87.13. On two
benchmarks it was never tuned on, it changed nothing
([`2026-11-25-outside-benchmarks.md`](docs/results/2026-11-25-outside-benchmarks.md)): on RealDocBench it found
91.33% of the answer values against 91.21% for OCRia-1 alone, and on olmOCR-bench, with headers and footers kept,
it scored 75.99 against 76.05.

Its form rules keyed on typed-in text stored as an extra content stream, which is how ParseBench's synthetic forms
were filled; that pattern appears on 0 of RealDocBench's 581 real forms. The pipeline was then rebuilt around
general readers (Chandra-OCR-2 with OCRia-1) and fixes that also help outside
([`2026-11-26-general-perception-upgrade.md`](docs/results/2026-11-26-general-perception-upgrade.md)). From then on,
kept changes were also replayed on RealDocBench and olmOCR-bench.

How the outside benchmarks are scored:

- **RealDocBench** (581 one-page forms, 1,356 questions). Its own scorer asks a paid Gemini model, so it is not
  run. [`evalkit/external/forms_outside.py`](src/evalkit/external/forms_outside.py) checks, the same way every time,
  whether each correct field value appears in the Markdown (numbers by value, dates by date; "loose" forgives
  spacing and punctuation). Check-box states, choices and empty fields cannot be judged this way and are not scored.
- **olmOCR-bench** (1,403 pages, 8,413 tests). The pinned `olmocr==0.4.27` scorer runs unchanged, in its own venv.
  Running headers and footers are removed (`strip_furniture=true`), since this benchmark rewards leaving them out.
- **OmniParseBench** (2,937 pages, 16,288 tests). Graded with its own scorer, version 1.8.0, in its own venv
  ([`evalkit/external/omni_parse_bench.py`](src/evalkit/external/omni_parse_bench.py)). The config is used as
  written and the parser has no OmniParseBench-specific rule. Each page is asked only for the outputs its tests
  read, as the benchmark does, so a page without layout tests runs with `layout=none`, which changes no word of the
  Markdown. Scores are reported on all pages and on pages from new sources.

### Page-by-page comparisons

A change is judged on tuning pages by how many pages go up and how many go down in each subset, not only by the
average, and is then replayed on the outside benchmarks. `fold_eval score` saves every page's score
(`scores.json`). `evalkit paired` scores the same pages before and after and gives a likely range for the change in
each category, and `evalkit pages` lists the pages whose score differs between two runs.

### Switching one step off, page by page

The clearest example is the last step before the audit. frontier_v3 had added a Qwen3.5-122B-A10B re-read of
cut-off or low-recall tables. Until the last GPU session, 48 tuning pages lacked its calls, so it had only been
measured on the held-back pages. With every call run, turning it off changed 14 of the 3,782 non-layout pages:
**9 scored higher without it, 4 lower, 1 the same**. For example, `dense_table_260` went from 0.06 to 0.52 and
`dense_table_387` from 0.26 to 0.91; on the other side, `blank__singapore--01_Form14A--p3__blank` went from 0.94 to
0.82. RealDocBench did not move, and olmOCR-bench passed 2 more table tests (table_tests 91.59 → 91.78). mixed_v5
turns it off, which also takes the 122B model out of the pipeline. Two other candidate edits were measured the same
way and not taken (mixed_v5 write-up §3).

### Cached model calls, CPU replay

- Each model call is stored under a key made from its content: a hash of the model revision and dtype, the
  runtime, the prompt, the sampling settings (sample index and seed included) and the hashes of its input images
  ([`models/calls.py`](src/docparse/models/calls.py)). Where a page came from is stored alongside, not in the key.
- Reported scores come from `ReplayClient`, which raises an error on any cache miss
  ([`models/client.py`](src/docparse/models/client.py)). So any change re-scores the benchmark on a CPU with no
  GPU, and each model call is paid for once.
- GPU work is planned ahead: `fold_eval plan` and `ext_eval plan` run the pipeline against the cache and write a
  manifest of only the missing calls. [`serve/run_manifest.py`](serve/run_manifest.py) runs a manifest on any GPU,
  can resume after a stop, and imports the answers into the cache.
- For the last ParseBench 2 fill-in, the page images, strips and crops were rebuilt from the PDFs on a Linux VM, and
  every image's hash was checked against the laptop's, so the answers landed under the keys the laptop computes.

## Score history

Overall ParseBench 2 scores at each step, on all 4,317 pages, with the 905 held-back pages as a check, and the two
outside benchmarks.

| Date | Config (commit) | What changed | All pages | Held-back | RealDocBench | olmOCR-bench |
|---|---|---|---:|---:|---:|---:|
| 2026-11-24 | OCRia-1 published outputs (`10abe1b`) | Baseline, re-scored | 85.24 | 85.34 | 91.21 | 83.67 |
| 2026-11-25 | `own_best` (`95136e9`) | Own OCRia-1 run plus PDF corrections | 87.86 | 87.62 | 91.33 | — |
| 2026-11-26 | `hybrid_v2` (`7f620ac`) | Chandra-OCR-2 first, OCRia-1 as fallback and for charts, general fixes, PP-DocLayoutV3 | | 86.82 | 93.34 | 85.14 |
| 2026-11-27 | `frontier_v3` (`1e7e312`) | Second-tier Qwen3.5 models (122B for charts and tables, 27B for forms), check-box ink, routing by table geometry | | 87.94 | 93.75 | 84.92 |
| 2026-11-27 | `fable_v4` (`6234238`, branch `fable-push90`) | Qwen3.8-27B charts (three voted reads), `caption: value` form rewrite, reader selector | 89.27 | 88.63 | 94.42 | 84.91 |
| 2026-11-28 | `mixed_v4` (`210895a`) | Merge of frontier_v3 and fable_v4 | 89.45 | 88.91 | 94.42 | 84.96 |
| 2026-11-29 | `mixed_v5` (`69b519a`) | 122B table re-read off | 89.48 | 88.95 | **94.42** | **84.98** |
| 2026-12-02 | **`open90_v6`** (branch `open90-v6`, now on `main`) | Audit removals scored; form rewrites run again; header cells printed over several lines; denser line-chart tables | **89.45** | **89.02** | not re-run | not re-run |

- The baseline's outside scores are our own plain OCRia-1 runs (there are no published OCRia-1 outputs for those
  benchmarks); its olmOCR-bench score is with headers and footers removed.
- `own_best` was measured on olmOCR-bench only with headers and footers kept: 75.99 against 76.05 for OCRia-1 the
  same way.
- `hybrid_v2` gave up ParseBench score for outside gains: it dropped the ParseBench-specific form rules.
- frontier_v3's second-tier reads were only ever run on the held-back pages, so it has no all-pages score; none is
  recorded for hybrid_v2 either.
- mixed_v4's all-pages score is from after the last GPU fill-in (mixed_v5 write-up).
- open90_v6 is the first score after the audit's removals. Three add-ons were run with it and left off, because
  none was a clear gain on the tuning pages by itself. One is a scan jury: on a scanned page without a table, two
  more readers decide whether OCRia-1's reading replaces Chandra-OCR-2's. The other two are visual checkers for
  tables and for charts, each a model that picks between two readings. They moved the overall score by +0.05, +0.07
  and +0.05, and for each the likely range included zero.
- On 2026-12-12 the same open90_v6 config, unchanged, scored 90.77 on all 2,937 OmniParseBench pages
  ([write-up](docs/results/2026-12-12-opb-full.md)).

Sources: [`2026-11-25-own-run-with-corrections.md`](docs/results/2026-11-25-own-run-with-corrections.md),
[`2026-11-26-general-perception-upgrade.md`](docs/results/2026-11-26-general-perception-upgrade.md),
[`2026-11-27-frontier-v3-two-tier-routing.md`](docs/results/2026-11-27-frontier-v3-two-tier-routing.md),
[`2026-11-28-mixed-v4.md`](docs/results/2026-11-28-mixed-v4.md),
[`2026-11-29-mixed-v5.md`](docs/results/2026-11-29-mixed-v5.md),
[`2026-12-02-open90-v6-colab-results.md`](docs/results/2026-12-02-open90-v6-colab-results.md),
[`2026-12-02-open90-v6-merge-and-jury.md`](docs/results/2026-12-02-open90-v6-merge-and-jury.md).

## Newer open models, tested and not adopted

On 3 and 4 December, six open-weight models released in late 2026 were tested against open90_v6 on the tuning
pages, in three rounds called gates. Each model was given the pages where it should help most. The score it had to
reach to be kept, and the score below which it would be dropped, were fixed before the run. None is adopted.

| Gate | Model | Tried as | Against open90_v6, same pages | Outcome |
|---|---|---|---|---|
| 1 | `granite-vision-5.0-4b` | table reader | scanned complex headers +2.04 (76.79 against 74.75; 41 pages up, 25 down); uneven tables −28.61 | Dropped (below its floor of 78) |
| 1 | `granite-docling-v2-2b` | table and scan reader | −14.65 to −24.23 on three groups of pages | Dropped |
| 1 | `FireRed-OCR` | table and scan reader | −12.41 and −18.84 | Dropped |
| 1 | `altslate/indic-ocr-0.9b` | Indic and handwritten text | −34.90 on 52 pages | Dropped |
| 1 | `MinerU2.5-Pro-2605` (published outputs) | table and scan reader | −7.65 to −35.81 on three groups of pages | Dropped |
| 2 | `Inkling-2-Mini` | chart agent that measures the drawing with tools | targeted charts −11.19, control charts −18.05 | Dropped |
| 3A | `Inkling-2-Mini` | picks between our table and `granite-vision`'s | +2.90 on 82 pages (7 up, 0 down); 77.65, short of the 81 target | Dropped |
| 3B | `Inkling-2-Mini` | header rewrite with the table body frozen | targets +1.32 (9 up, 1 down), controls +0.00; about +0.04 overall at full scale | Not adopted |

- **No reader replaces the two in the pipeline.** Five readers lose to Chandra-OCR-2 and OCRia-1 on every group of
  pages but one. The exception, `granite-vision` on scanned complex headers, is below its floor and loses 28.6
  points on other tables.
- **The agent steps do not pay for a fourth model.** With `Inkling-2-Mini` the chart agent ran out of turns on 61
  of 94 charts and lowered every chart group. The table picker never hurt a page but changed only 7 of 82, and the
  header rewrite is worth about +0.04 overall for another 20 GB model on every table page.
- **One change with no new model call passes, barely.** With the scan jury on (measured on 2 December, left off),
  putting Chandra-OCR-2's bold, italic and heading marks back on the words the jury takes from OCRia-1 gives +0.08
  overall on the tuning pages (likely range +0.00 to +0.16). It is a prototype, was not scored on the held-back
  pages and is not in open90_v6.
- **So the stack stays at three models:** Chandra-OCR-2, OCRia-1 and Qwen3.8-27B, with the two small layout
  detectors. Since the audit a change is kept only when it clearly improves the tuning pages, and nothing above
  does.

Write-ups: [readiness audit](docs/results/2026-12-03-gate0-readiness.md),
[Gate 1 bake-off](docs/results/2026-12-03-gate1-bakeoff.md),
[Gates 2 and 3](docs/results/2026-12-04-gate23-inkling.md),
[replays without a GPU](docs/results/2026-12-04-free-signals-audit.md). The gate scripts and their tests are on the
branch `open91-gates` under `scripts/gates/`; `main` carries the write-ups only.

## Compute and cost

Models in the final config:

| Model | Role | Revision |
|---|---|---|
| `datalab-to/chandra-ocr-2` (4B, BF16) | Page reader | `af93b47` |
| `llamaindex/OCRia-1` (4B, BF16) | Page reader; attention pass for layout | `dae83aa` |
| `Qwen/Qwen3.8-27B-FP8` | Larger model: charts and forms | `c3a462c` |
| `docling-project/docling-layout-heron` | Layout regions | `8f39ad3` |
| `PaddlePaddle/PP-DocLayoutV3_safetensors` | Layout: settles between boxes; chart boxes for the larger model | `e4f489d` |
| `Qwen/Qwen3.5-122B-A10B-FP8` | Table re-read (frontier_v3, mixed_v4; off since mixed_v5) | `a099dee` |

The vision-language models are served with vLLM 0.34.0 (`page_runtime: vllm-0.34.0`); the layout detectors can
also run locally on CPU or Apple MPS ([`serve/local_detector.py`](serve/local_detector.py)). Runners in
[`serve/`](serve/): Modal (`modal_ocria.py`, `modal_vlm.py`, `modal_attention.py`, `modal_frontier_pilot.py`),
Google Colab (`colab_hf_chandra.py`, `colab_frontier_pilot.py`, `run_colab_pilot.py`, `colab_boot.py`, two
notebooks), the manifest runner `run_manifest.py`, which can resume after a stop, and `run_opb_gpu.py`, which runs
OmniParseBench on one rented GPU. The budget was $30 a month of Modal credit, 200 Colab compute units and free Kaggle
GPUs, plus rented CloudRift VMs for the last ParseBench 2 fill-in and the OmniParseBench run.

GPU sessions with a cost recorded in `docs/results/` (not a complete total):

| Session | Hardware | Calls | Cost |
|---|---|---:|---:|
| Own OCRia-1 run, all pages ([doc](docs/results/2026-11-25-ocria1-own-run.md)) | Modal, 1x A100-40GB, 4.26 GPU hours | 4,247 | about $8.94 |
| OCRia-1 attention passes for layout ([doc](docs/results/2026-11-25-own-run-with-corrections.md)) | Modal, A10G | 524 | about $1.20 |
| Chandra-OCR-2 and pilots ([doc](docs/results/2026-11-26-general-perception-upgrade.md)) | Google Colab | | 23.02 compute units |
| frontier_v3 second-tier reads ([doc](docs/results/2026-11-27-frontier-v3-two-tier-routing.md)) | Modal, H100 and B200 | 1,304 | $5.63 (inside the monthly credit) |
| Last fill-in for mixed_v4/v5 ([doc](docs/results/2026-11-29-mixed-v5.md)) | CloudRift VM, 2x RTX PRO 6000 | 549 | about $7.90 over three rentals |
| open90_v6: form rewrites, jury and checker calls ([doc](docs/results/2026-12-02-open90-v6-colab-results.md)) | CloudRift VM, 1x RTX PRO 6000 | 2,368 | about $8.95 over two rentals |
| Gate 1 bake-off, four readers ([doc](docs/results/2026-12-03-gate1-bakeoff.md)) | Google Colab, L4 | 1,708 | 2.13 compute units |
| Gates 2 and 3, Inkling-2-Mini ([doc](docs/results/2026-12-04-gate23-inkling.md)) | CloudRift VM, 1x RTX PRO 6000 (one failed start on an L40S) | 94 chart episodes, 248 table jobs | about $1.48, three failed starts included |
| OmniParseBench, all 2,937 pages ([doc](docs/results/2026-12-12-opb-full.md)) | CloudRift VM, 2x RTX 5090, about 5 h 54 min (two L40S starts ended before any model ran) | 10,640 new answers | about $7.80, failed starts included, pilot not included |

The last ParseBench 2 fill-in ran 382 Qwen3.8-27B calls (chart reads with their extra samples, form rewrites), 162
Qwen3.5-122B table strips, 3 Qwen3.8 follow-ups and 2 Qwen3.8 RealDocBench form rewrites. Qwen3.8 ran one vLLM
server per GPU and the 122B ran split across both; no call failed. The final, complete rental took 45 minutes
($2.97); the two earlier ones ended on serving faults.

## Model licences

"Open weights" here means the weights can be downloaded. It does not mean every model is open source. Checked on
2026-12-02 against each model card's licence tag and, where that is not a standard licence, the licence file
([audit](docs/results/2026-12-02-open90-charts-and-plan.md), §5).

| Model | Role | Licence | Open source |
|---|---|---|---|
| `datalab-to/chandra-ocr-2` | Page reader | Modified OpenRAIL-M. Outside personal or research use, not for an entity with over $2M revenue or funding; not for a product that competes with Datalab | **No** |
| `llamaindex/OCRia-1` | Page reader; attention pass for layout | Modified OpenRAIL-M ("OCRia-1 Model and Code License"). The same $2M limits; not for a service that competes with LlamaParse or LlamaCloud. Research use, including benchmarking and publishing results, is exempt | **No** |
| `Qwen/Qwen3.8-27B-FP8` | Larger model: charts and forms | Apache-2.0 | Yes |
| `docling-project/docling-layout-heron` | Layout regions | Apache-2.0 | Yes |
| `PaddlePaddle/PP-DocLayoutV3_safetensors` | Layout: settles between boxes; chart boxes | Apache-2.0 | Yes |

**Both page readers restrict commercial use, and every score here rests on them.** Both licences allow research
use that includes benchmarking and publishing, which is what this repository does. A product built on this
pipeline would not be fully open source and would need its own licence review.

The project's own source code is licensed under [Apache-2.0](LICENSE). Third-party model code, weights, datasets
and benchmark materials remain under their own terms.

## Reproduce

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/). Downloaded data, the model-call cache, run outputs
and the score ledger all live under `$DOCPARSE_DATA` (default `~/.cache/docparse-v2`), never in the repo
([`src/evalkit/paths.py`](src/evalkit/paths.py)).

```bash
uv sync                      # installs the eval and dev groups, including the pinned ParseBench harness
uv run pytest -q             # unit tests; tests marked `data` are skipped without the downloaded data
```

**Baseline, no GPU.** Downloads the pinned dataset and published outputs and scores them with the harness:

```bash
uv run python -m evalkit fetch gt
uv run python -m evalkit score-published --pipeline ocria_1 --run-id published-ocria_1-baseline   # 85.24
uv run python -m evalkit losses --run-id published-ocria_1-baseline                                 # loss table
```

**Final config on ParseBench 2.** `fold_eval score` replays the cache, writes result records, runs the harness's
scorer and prints the six categories. Layout pages run with the config as is; every other subset runs with
`layout=none`, as the leaderboard run does. Run folders go to `$DOCPARSE_DATA/runs/fable90/<name>`.

```bash
# open90_v6 (after the audit): 89.45 on all pages, with layout from the second run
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

Layout is scored with the larger model's reads off (`tier2_charts=false`, `tier2_forms=false`); layout items do not
depend on them. `--fold check` is the held-back pages. Their layout run is `mx-chk-lay-final` from
[`2026-11-28-mixed-v4.md`](docs/results/2026-11-28-mixed-v4.md) §6.

**RealDocBench and olmOCR-bench.** `ext_eval write` stores the Markdown per document (`layout=none`; olmOCR-bench
also `strip_furniture=true`), and `ext_eval score` scores it where the benchmark's scorer is installed. olmOCR-bench
data comes from `uv run python -m evalkit.external.olmocr_bench fetch`, and its scorer venv is set up as described
at the top of [`olmocr_bench.py`](src/evalkit/external/olmocr_bench.py). RealDocBench is read from
`$DOCPARSE_DATA/external/realdocbench/qa-08dde9d/`.

```bash
uv run python -m evalkit.ext_eval write --bench realdoc --config configs/mixed_v5.yaml --name mx-notab-rd
uv run python -m evalkit.ext_eval write --bench olmocr --config configs/mixed_v5.yaml --name mx-notab-olm
uv run python -m evalkit.ext_eval score --bench realdoc --name mx-notab-rd --name mx-rd-final
uv run python -m evalkit.ext_eval score --bench olmocr --name mx-notab-olm
```

**OmniParseBench.** `fetch` downloads the dataset files and sets up the scorer venvs.
[`serve/run_opb_gpu.py`](serve/run_opb_gpu.py) runs the whole loop on one rented GPU (plan the missing calls, run
them, import the answers, write the outputs) and brings back `outputs.json` and the answers. Without `--launch` it
is a dry run that only prints the call counts, time and cost; nothing is rented. The Mac then grades the saved
outputs with the benchmark's own scorer, on one thread.

```bash
uv run python -m evalkit.external.omni_parse_bench fetch --all
uv run --no-sync python -m serve.run_opb_gpu --target cloudrift --all     # dry run: calls, time and cost
OMP_NUM_THREADS=1 uv run --no-sync python -m evalkit.external.omni_parse_bench grade \
  --name opb-gpu-all --scorer 1.8.0                                         # 90.77 on all 2,937 pages
```

Reusing earlier answers (`--seed`), recovery after a disconnect and the cost estimate are in the
[pilot notes](docs/results/2026-12-12-opb-pilot.md).

**The model-call cache is not in this repo.** On a fresh machine every score command above stops at the first cache
miss. To fill the cache, `plan` writes a manifest of the missing calls for any config and page set; a runner in
`serve/` runs it on a GPU, and `import_results` then stores the answers:

```bash
uv run python -m evalkit.fold_eval plan --config configs/mixed_v5.yaml --fold check --name mx-chk-v5
uv run python -m evalkit.ext_eval plan --bench realdoc --config configs/mixed_v5.yaml --name mx-notab-rd
uv run python -m docparse cache plan --manifest <manifest dir> --cache $DOCPARSE_DATA/cache   # new calls and cost
```

## Repository layout

- [`src/docparse/`](src/docparse/): the parser. `pipeline.py` (the page flow above), `pdf/` (rendering, text layer,
  drawings, overlay text, upright detection), `models/` (call keys, cache, replay client, manifests, one adapter per
  model), `fixes/` (every correction, the reader selector and PDF checks), `core/` (config, internal document
  format), `base/` (OCRia-1 answer parsing), `write/` (Markdown and layout writers, lint), `bench/` (result records
  for the harness).
- [`src/evalkit/`](src/evalkit/): measurement. `pins.py`, `fetch.py`, `splits.py` and `splits_data/`, `score.py`
  (runs the harness), `fold_eval.py` (any config on a page set), `ext_eval.py` and `external/` (RealDocBench,
  olmOCR-bench, and OmniParseBench in `omni_parse_bench.py` and `opb_side.py`), `losses.py`, `paired.py`,
  `ledger.py`, `guards.py` (answer-key guard), `pilot150.py` (a fixed 150-page pilot across ParseBench 2,
  RealDocBench and olmOCR-bench).
- [`serve/`](serve/): GPU runners (Modal, Colab, and `run_opb_gpu.py` for OmniParseBench on a rented GPU), the
  manifest runner, executors and the local layout detector.
- [`configs/`](configs/): one YAML per measured configuration. `open90_v6.yaml` is final (scored after the
  removals). `open90_v6_jury.yaml` and `open90_v6_full.yaml` add the scan jury and the two visual checkers, which
  were measured and left off. `mixed_v5.yaml` was final before the audit (`69b519a`). The others are the history
  (`ocria_own`, `own_best`, `hybrid_v2`, `frontier_v3`, `mixed_v4`, and configs that ran on OCRia-1's published
  outputs for single-category work).
- [`tests/`](tests/): 772 tests: unit tests per fix, guards (rename invariance, answer keys, import rules), pins,
  evalkit.
- [`docs/`](docs/): research, design, plan and every result write-up (below).

## Removed after the audit

An audit on 2026-11-30 found rules that fit ParseBench's answers or conventions rather than the page. They were
removed from the code the same day. The code was scored again on 2026-12-02 as open90_v6 ([Results](#results)):

- **A benchmark answer in the form prompt.** The `caption: value` example was a real field and value from a tuning
  page (`3.99 Plant, machinery and motor vehicles: £27,525`, `forms/filled__uk--26_SA800--p5__typed`). It is now an
  invented one (prompt `qwen/form-kv-v3`), and every form rewrite was run again for open90_v6.
- **`acro_clean`.** Filled empty Yes/No table cells with unchecked boxes from a page-level box count, deleted
  printed row numbers and US SSN masks, and moved IRS wording. Forms on tuning pages +0.08, on held-back pages 0.00.
- **The row-number merge in `acroform`.** Joined row-number cells into their labels and built labels such as `2b`
  from the Markdown alone. The check-box states and field values read from the widgets stay.
- **`extend`.** Stretched a header cell over every remaining column from the table's shape alone. Its gain on the
  held-back pages was under half its gain on the tuning pages (+0.07 against +0.25).
- **`sign`.** Joined a column of lone currency signs onto the amounts, the answer key's style; its example came from
  a tuning page.
- **`list_marker`.** Stripped bold from list markers with a copy of the scorer's own list-marker pattern. Tuning
  pages +0.07, held-back pages 0.00.
- **`tier2_chart_options.table_figures`.** Once a chart was found anywhere on the page, every figure holding a
  table took the chart model's estimates. Charts on tuning pages +0.32; never measured on the held-back pages.
- **The small-table form trigger.** Three one- or two-row tables sent a page to the form rewrite, which turned
  report tables into `caption: value` lines (one financial page went from 1.00 to 0.00 on tables).

Kept: sampling dense line charts at their labelled ticks (chart prompt `v2b`), `leaf`, and the removal of blank
markers that the form rewrite writes into data grids (`clear_grid_blanks`). Also fixed: the scorer's file glob
skipped a case whose name holds `[82]` (one held-back layout page), and a chart read voted with extra samples now
counts those calls in the page's cost. Not changed: 14 held-back pages render pixel-identical to tuning pages (the
same documents under two names), which a split by file name cannot see.

## Limitations and integrity notes

- **Self-run, not a leaderboard submission.** Scores come from each benchmark's official scorer at pinned versions,
  run here.
- **No hidden test set on ParseBench 2.** The held-back pages are kept out by source document, but they come from the
  same benchmark, and they were scored on every run and looked at to explain losses, so they are not a clean test
  set. The 89.45 all-pages score includes the tuning pages.
- **OmniParseBench's known and new sources say which document sets this pipeline was built or checked on.** They
  cannot say what the underlying models saw in training.
- **RealDocBench and olmOCR-bench were not run after the audit.** Their scores are mixed_v5's.
- **One held-back page was scored with the tuning pages.** `text/text_simple__1colmit.test` matched the file
  pattern of the tuning page `text_simple__1colmit` when the tuning-page view was built, so the tuning-page run
  behind 89.55 holds 396 text pages where the set has 395. One text page can move the tuning-page overall score by
  at most 0.04.
- **Tuning used the answer keys** of the tuning pages, by design (spec §2): rules and thresholds were chosen by
  looking at scored pages.
- **The outside benchmarks are not fully untouched.** From 2026-11-26 on, a fixed 150-page pilot with 60
  olmOCR-bench pages and 30 hard RealDocBench pages (`src/evalkit/splits_data/pilot150.json`) was used to choose
  between readers and models, and changes were replayed on both benchmarks before they were kept.
- **RealDocBench is scored by our own simple check** (is each answer value present?), not by its official
  model-based scorer, and check boxes, choices and empty fields are left unscored.
- **Form corrections tuned on ParseBench's synthetic forms did not transfer.** The first version's form rules found
  no typed-in overlay text on any of RealDocBench's real forms; on real documents they do nothing. Those rules are
  not in the final config.
- **olmOCR-bench gains are small.** 84.98 against 83.67 for OCRia-1 with the same header and footer removal; the
  scorer's own likely range is about ±0.9.
- **One unstable held-back page.** `forms/filled__mexico--05_SRE_OP-7--p1__typed` writes different text in
  different runs of the same config (0.73, 0.70, 0.74); it is left out of page-by-page comparisons.
- **Run-to-run variation.** Our own OCRia-1 run differed from the published one by up to 0.44 in one category
  (charts), which is under 0.1 overall.
- **Measured on single pages.** ParseBench 2 cases are single pages; nothing joins tables or headers across pages.
- **Licences were not a selection criterion** (spec §2), and the two page readers are not open source: see
  [Model licences](#model-licences).
- **Downloaded data is untrusted.** It lives outside the repo and is only ever read; the olmOCR-bench scorer runs
  with `python -I` in its own venv.

## Further reading

- Benchmark mechanics, leaderboard, scoring traps, integrity constraints:
  [`docs/research/2026-11-23-parsebench2-research.md`](docs/research/2026-11-23-parsebench2-research.md)
- Design (goals, non-goals, chosen approach):
  [`docs/superpowers/specs/2026-11-24-docparse-v2-design.md`](docs/superpowers/specs/2026-11-24-docparse-v2-design.md);
  detailed architecture plan:
  [`docs/research/2026-11-24-fable-architecture-plan.md`](docs/research/2026-11-24-fable-architecture-plan.md);
  second opinion: [`docs/research/2026-11-24-gemini-neon-review.md`](docs/research/2026-11-24-gemini-neon-review.md)
- What could pass 91 on ParseBench 2 with open weights, three reports of 2026-12-03:
  [`fable-break91-ideas`](docs/research/2026-12-03-fable-break91-ideas.md),
  [`opus-break91-ideas`](docs/research/2026-12-03-opus-break91-ideas.md),
  [`neon-sota-approaches`](docs/research/2026-12-03-neon-sota-approaches.md)
- Implementation plan for the first two milestones (M0 and M1):
  [`docs/superpowers/plans/2026-11-24-docparse-v2-m0-m1.md`](docs/superpowers/plans/2026-11-24-docparse-v2-m0-m1.md)

Result write-ups, newest first:

- 2026-12-12: [opb-full](docs/results/2026-12-12-opb-full.md), [opb-pilot](docs/results/2026-12-12-opb-pilot.md).
  OmniParseBench on all 2,937 pages; the 200-page pilot, cost estimate and recovery notes.
- 2026-12-04: [opb-plan](docs/results/2026-12-04-opb-plan.md). OmniParseBench run plan, other systems' scores and
  GPU cost.
- 2026-12-04: [free-signals-audit](docs/results/2026-12-04-free-signals-audit.md). Gate 3 replayed without a GPU;
  carrying the scan jury's formatting over.
- 2026-12-04: [gate23-inkling](docs/results/2026-12-04-gate23-inkling.md). Inkling-2-Mini as chart agent, table
  picker and header rewriter.
- 2026-12-03: [gate1-bakeoff](docs/results/2026-12-03-gate1-bakeoff.md),
  [gate0-readiness](docs/results/2026-12-03-gate0-readiness.md). Five newer readers against open90_v6; CPU
  readiness audit.
- 2026-12-02: [open90-v6-colab-results](docs/results/2026-12-02-open90-v6-colab-results.md). Final config after the
  audit; scan jury and visual checkers switched on one at a time; GPU run.
- 2026-12-02: [open90-v6-merge-and-jury](docs/results/2026-12-02-open90-v6-merge-and-jury.md),
  [visual-arbiters-design](docs/results/2026-12-02-visual-arbiters-design.md). Scan jury; table and chart checkers.
- 2026-12-02: [open90-tables](docs/results/2026-12-02-open90-tables.md),
  [open90-charts-and-plan](docs/results/2026-12-02-open90-charts-and-plan.md). Header cells over several lines;
  denser line-chart tables; licence audit.
- 2026-11-29: [mixed-v5](docs/results/2026-11-29-mixed-v5.md). Final config before the audit; the 122B table
  re-read switched off; GPU fill-in.
- 2026-11-28: [mixed-v4](docs/results/2026-11-28-mixed-v4.md). Merge of frontier_v3 and fable_v4; what came from
  where.
- 2026-11-27: [frontier-v3-two-tier-routing](docs/results/2026-11-27-frontier-v3-two-tier-routing.md). Second-tier
  Qwen3.5 models, check-box ink.
- 2026-11-26: [general-perception-upgrade](docs/results/2026-11-26-general-perception-upgrade.md). Chandra-OCR-2
  hybrid; 150-page pilot tests.
- 2026-11-25: [outside-benchmarks](docs/results/2026-11-25-outside-benchmarks.md). RealDocBench and olmOCR-bench
  test of the first version.
- 2026-11-25: [unseen-statements](docs/results/2026-11-25-unseen-statements.md). 51 private statement pages, counts
  only.
- 2026-11-25: [own-run-with-corrections](docs/results/2026-11-25-own-run-with-corrections.md). First version,
  87.86.
- 2026-11-25: [ocria1-own-run](docs/results/2026-11-25-ocria1-own-run.md). Own OCRia-1 run reproduces the
  published score.
- 2026-11-25: [charts](docs/results/2026-11-25-charts-fix.md), [tables](docs/results/2026-11-25-tables-fix.md),
  [forms](docs/results/2026-11-25-forms-fix.md), [formatting](docs/results/2026-11-25-formatting-fix.md),
  [text](docs/results/2026-11-25-text-fix.md). Corrections for each category, kept and rejected.
- 2026-11-25: [layout-swap](docs/results/2026-11-25-layout-swap.md), [layout-kdl](docs/results/2026-11-25-layout-kdl.md).
  Layout rebuild and a second detector.
- 2026-11-25: [forms-findings](docs/results/2026-11-25-forms-findings.md),
  [forms-neon-integration](docs/results/2026-11-25-forms-neon-integration.md),
  [combined-standin](docs/results/2026-11-25-combined-standin.md). Forms analysis; all kept corrections together on
  OCRia-1's published readings.
- 2026-11-24: [ocria1-baseline](docs/results/2026-11-24-ocria1-baseline.md),
  [ocria1-loss-table](docs/results/2026-11-24-ocria1-loss-table.md),
  [m0-round-trip](docs/results/2026-11-24-m0-round-trip.md), [ocria1-pilot](docs/results/2026-11-24-ocria1-pilot.md).
  Baseline reproduced, loss table, round trip, pilot.
