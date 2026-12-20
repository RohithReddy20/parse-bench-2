# Free-signals audit: Gate 3 replay and the scan jury's formatting carry-over

**What this means.** This audit reused saved answers, with no GPU, to see whether any Gate 3 or scan-jury idea
deserved more GPU money. None did: loosening the header check lowered the gain, a full header-rewrite run would
add only about +0.04 overall, and most of the ranker's votes were cut off. The scan jury with formatting copied
over from Chandra was the one change that cleared zero on the tuning pages (+0.08 overall), by a hair. The advice
was to ship `open90_v6` to main as it is.

Date: 2026-12-04. Branch `open91-gates`. No GPU, no model call, tuning pages only, one scorer worker (peak 204 MB
in one process). No file under `src/` was changed. Baseline: `open90_v6`. The `scripts/gates/` files named here are on branch `open91-gates`, not on `main`.

## Verdict

| Signal | Result (tuning pages) | Verdict |
|---|---|---|
| Gate 3B, looser header check | every loosening lowers the gain (+2.99 strict, +2.24 loosened) | **Dropped.** The check is not too strict |
| Gate 3B at full scale | about +0.25 tables, +0.04 overall, for about 1.85 USD and a new model | **Dropped** |
| Gate 3A, ranker | 102 of 164 votes were cut off at the token limit; nothing more can be read without a GPU | **Dropped on free data** |
| Scan jury with formatting carry-over | overall +0.08 (likely range +0.00 to +0.16); formatting loss gone | **Passes, barely** |

**Nothing here justifies more GPU spend. Ship `open90_v6` to main as it is.** The jury with the carry-over is
the one change that clears zero on the tuning pages, by a hair, and it costs no GPU; it is a follow-up behind an
option, not a reason to hold the merge. It has not been tried on the held-back pages or on outside documents.

## 1. Gate 3B: the header check (`scripts/gates/gate3_replay.py`)

All 158 saved header answers were run through `check_header_tree` again; with no rule changed the replay gives
the run's status on 166 of 166 tables. The 57 refusals (43 on targets, 14 on controls), by clause (a table
can fail more than one):

| Refusals | Clause | Kind |
|---:|---|---|
| 22 | no header label could be located in the text layer | cannot verify |
| 15 | header words gone or invented (13 gone, 9 invented, 7 both) | 7 are spelling only (`volume¹` / `volume1`, `uw category` / `uwcategory`); 8 are real |
| 11 | the model says the table has no header (0 header rows) | nothing to write |
| 6 | a header row covers another number of columns than the body | real |
| 4 | a split is not at a repeated header, or outside the body | real |
| 3 | uneven body rows; header reaching into the body; label not over its columns | real |

Two generic loosenings were replayed and scored without the ranker's veto (the new rewrites were never ranked),
against the same no-veto variant of the run:

| Variant | Tables rewritten | Targets (40 pages) | Change | Pages up / down | Controls |
|---|---:|---:|---:|---:|---:|
| `open90_v6` | | 72.71 | | | 99.08 |
| run, with the veto | 22 | 74.02 | +1.32 | 9 / 1 | +0.00 |
| run, no veto | 48 | 75.70 | +2.99 | 13 / 1 | +0.01 |
| words compared loosely | 51 | 75.59 | +2.89 | 13 / 2 | +0.01 |
| unlocatable headers allowed | 56 | 74.30 | +1.59 | 13 / 3 | +0.01 |
| both | 62 | 74.94 | +2.24 | 14 / 3 | +0.01 |

- **The strict check earns its keep.** Each loosening lets in rewrites that lose points; of the 22
  unlocatable headers, 14 change nothing and the other 8 cost 1.4 points.
- **Scale.** The 40 targets are the 40 worst of the 274 tuning pages with a header error. The no-veto gain is
  +0.09 points over all 1,398 tuning table pages, a quarter of those pages' header loss. The same quarter on all
  274 pages is about +0.25 on tables, **+0.04 overall**; a perfect header repair is +1.0 on tables, +0.17 overall.
- **Cost of a full run** (estimate from the run's 38 request-seconds per table at 48 in flight): about 3,400
  born-digital tables in ParseBench 2, 45 minutes plus a 10-minute boot on the RTX PRO 6000, **about 1.85 USD**.

## 2. Gate 3A: the 65 "none" rows

| Units | What happened |
|---:|---|
| 40 | neither order gave an answer |
| 22 | one order gave an answer (13 for ours, 9 for the other reading) |
| 3 | the two orders disagreed |
| 17 | both orders agreed (the run's 10 "ours" and 7 "other") |

- **It is a token limit, not indecision.** 102 of the 164 votes have no answer, and all 102 stopped at the
  1,500-token limit. Only 3 units are true order flips.
- **Where the ranker did answer twice, it was right every time:** 17 of 17 units. A single answer is right on
  9 of 15 pages, so trusting it is worse: +2.72 (12 up, 3 down) against the run's +2.90 (7 up, 0 down).
- The saved data cannot say how the ranker does on the 62 units it never finished. That needs a rerun with a
  higher limit (about 0.50 USD), and the 17 finished units are likely the easy ones.

## 3. Scan jury with formatting carry-over (`scripts/gates/gate_jury_fmt.py`)

On the 33 tuning pages where the jury takes OCRia-1's reading, `carry` aligns its words with Chandra-2's
(`difflib`, reading order) and gives each paired word Chandra's bold, italic, underline and strikethrough, and
each line Chandra's heading level when most of its words sit in one. Words, order and line breaks are OCRia-1's,
unchanged on all 33 pages; 10,677 of 11,163 words found a partner. The 121 tuning cases in the jury's scope, rescored:

| Against `open90_v6` | Text (99 cases) | Pages up / down | Formatting (96 cases) | Pages up / down | All tuning: text | All tuning: formatting | All tuning: overall |
|---|---:|---:|---:|---:|---:|---:|---:|
| jury as run | +1.99 | 22 / 6 | −0.93 | 9 / 16 | +0.50 | −0.17 | +0.055 (−0.02 to +0.14) |
| **jury with carry-over** | +2.00 | 22 / 6 | −0.14 | 9 / 7 | +0.50 | −0.03 | **+0.079 (+0.00 to +0.16)** |

- **The formatting loss is recovered:** +0.79 on the scoped text cases against the jury as run (16 up, 5 down,
  likely range +0.04 to +1.84). Text is untouched. Headings, strikeout, underline and layout cases do not move.
- The "jury as run" row reproduces the recorded ablation (text +0.50, 22 / 6; formatting 9 / 16).
- **Still open:** the 40 held-back cases were not scored, no outside document was tried, and the prototype works on
  the two finished pages; it is not in the pipeline.
