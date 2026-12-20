# OCRia-1 baseline, re-scored (M0, Task 4)

**What this means.** Scoring OCRia-1's published outputs with the benchmark's own scorer gives exactly the
leaderboard score, 85.24 overall, with every dimension equal to two decimals. So our scoring setup matches the
leaderboard. The 80/20 split into tuning pages and held-back pages is fixed here, before any change, and the two
groups already differ by several points in tables and layout, so gains are judged on the same pages scored
before and after.

Date: 2026-11-24. OCRia-1's published ParseBench 2 outputs, scored here with the benchmark's own scorer. No GPU.

Versions: benchmark code `run-llama/ParseBench@6e4479a`, dataset `llamaindex/ParseBench-2@2e954075`,
published outputs `llamaindex/ParseBench-2-results@497e243f` (`results/ocria_1/`).
Recorded as run `published-ocria_1-baseline`, code `7e972ef`.

Command: `uv run python -m evalkit score-published --pipeline ocria_1` (splits the 13 published JSONL files
into pages and runs `parse-bench evaluation run --next ... --next_only`, the same command the leaderboard uses
to re-score).

## Result: the leaderboard score is reproduced exactly

| | Overall | Text | Formatting | Tables | Charts | Layout | Forms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Leaderboard | 85.24 | 87.87 | 91.58 | 86.28 | 77.66 | 85.96 | 82.10 |
| This run, all pages | 85.24 | 87.87 | 91.58 | 86.28 | 77.66 | 85.96 | 82.10 |
| Tuning pages (80%) | 85.23 | 87.66 | 91.68 | 85.32 | 77.47 | 87.18 | 82.10 |
| Held-back pages (20%) | 85.34 | 88.63 | 91.23 | 90.05 | 78.53 | 81.51 | 82.10 |

The test it had to pass (plan Task 4): overall within 0.1 and every dimension within 0.5 of the leaderboard.
It passed, with every value equal to two decimals. All 4,317 pages were scored, and no page was left out of an
average.

The tuning pages (used to choose settings) and the held-back pages (never used to choose settings) are the
80/20 split of `src/evalkit/splits_data/v1.json`, made by source document with seed `docparse-v2-split-35`. The
held-back group is small, so its tables (90.05) and layout (81.51) already differ from the tuning pages by
several points before anything was changed. Gains will be judged on the tuning pages and on the same pages
scored before and after, not on the raw gap between the two groups.

## Per subset

| Dimension | Subset | Metric | Weight | Pages | Score | Pages at 0 | Pages at 1 |
|---|---|---|---:|---:|---:|---:|---:|
| text | text | text_next | 1 | 508 | 87.87 | 13 | 203 |
| formatting | text | formatting_v2 | 0.75 | 508 | 91.38 | 5 | 88 |
| formatting | headings | formatting_v2 | 0.125 | 100 | 97.09 | 0 | 59 |
| formatting | strikeout | formatting_v2 | 0.0625 | 128 | 77.75 | 21 | 66 |
| formatting | underline | formatting_v2 | 0.0625 | 125 | 96.89 | 1 | 97 |
| tables | tables | table_next | 0.5 | 500 | 89.75 | 12 | 294 |
| tables | complex_table_headers | table_next | 0.125 | 149 | 73.20 | 11 | 31 |
| tables | financial_tables | table_next | 0.125 | 319 | 90.03 | 12 | 186 |
| tables | insurance_filing_tables | table_next | 0.125 | 412 | 83.99 | 10 | 173 |
| tables | dense_tables | table_next | 0.125 | 373 | 84.06 | 8 | 142 |
| charts | charts | chart_next | 1 | 568 | 77.66 | 7 | 188 |
| layout | layout | layout_grounding_pass_rate | 1 | 535 | 85.96 | 2 | 52 |
| forms | forms | forms_v2 | 0.875 | 500 | 80.60 | 1 | 68 |
| forms | fillable_forms | forms_v2 | 0.125 | 100 | 92.60 | 0 | 29 |
