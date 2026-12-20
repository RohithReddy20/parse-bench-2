# Visual arbiters for tables and charts: design, trigger coverage and cost

**What this means.** This is a design, not a result. It plans two arbiters, one for tables and one for charts:
each is a model that looks at the page and picks between two readings (for charts, up to three), asked only where
the readings disagree. Measured offline on the tuning pages, the table trigger keeps +1.28 of the +2.12 table
points a perfect pick would gain, and the chart trigger keeps +1.45 of +1.56 chart points; the 1,546 calls would
cost about $3.50, for an expected +0.25 overall on the tuning pages. This note does not record how the arbiters did
once run.

Date: 2026-12-02. Branch `open90-arbiters`, cut from `open90-charts-scans-plan` (`d79a3dd`). No GPU was used.
Every number below is a CPU replay of the model-call cache on ParseBench 2, measured on the **tuning pages** only;
held-back pages were counted from the readings alone (no reference opened). RealDocBench and olmOCR-bench were not
run (they are kept for milestones).

New, self-contained code (nothing else is touched, so the branch merges into `open90-v6` without conflicts):

- `src/docparse/models/adapters/qwen_arbiter.py`: the Qwen3.8-27B-FP8 arbiter requests and answer parsing.
- `src/docparse/fixes/arbiter.py`: the two triggers and the two arbiters (pure functions over a model client).
- `tests/fixes/test_arbiter.py`: 42 tests.

**Result (tuning pages, offline).** "Possible gain" is the oracle: what a perfect pick between the readings
would add, page by page.

| | Tuning pages it fires on | Possible gain kept | ParseBench 2 pages (tuning + held-back) | First-pass calls |
|---|---:|---:|---:|---:|
| tables (`min_share` 0.25, form-step pages skipped) | 247 table pages (+127 pages of other subsets) | **+1.28 of +2.12 table points (60%)** | 476 | 952 |
| charts (the reads disagree on structure) | 168 chart pages | **+1.45 of +1.56 chart points (93%)** | 259 chart slots | 594 |
| **total** | | | | **1,546** |

- **Cost:** about 4.6M output tokens, about 90 minutes on one RTX PRO 6000 at the pilot's measured 873 tokens/s,
  plus 20 minutes setup: **about $3.50** on CloudRift ($1.95/h).
- **Expected effect**, if the arbiters keep the share the pilot kept (54% of the possible gain on its table pages,
  §5): about +0.7 table points and +0.8 chart points on the tuning pages, **about +0.25 overall on the tuning
  pages**.
- The 2026-11-27 pilot's answers are **not** in `~/.cache/docparse-v2/cache` (§1), so its accuracy could not be
  re-measured page by page.

## 1. The 2026-11-27 pilot, and what changes

**How it was run.** A standalone script on one rented RTX PRO 6000 (`run_pilot.py`; recovered from the session
transcript to `~/.cache/docparse-v2/runs/fable90/arb-design/pilot_2026-11-27_src/`). Qwen3.8-27B-FP8 with thinking,
temperature 0.6, seed 1. The page was rendered at 1,800 px, and the prompt held both pipelines' **whole page
transcriptions** (`hyb-dev` and `cb-dev`, up to 26,000 characters each), with "check the places where the two
transcriptions differ" and a JSON answer `{"better": 1|2|0, "confidence": 1-5}`. `max_tokens` was 6,000 for page
pairs. 849 calls: 378 tuning pages in both orders, plus 93 word-level calls on scanned text.

**Why 205 of 849 answers were cut off.** The model had to find the differences itself, so its thinking grew with
the length of the page. Pair answers had a median of 2,234 output tokens, and the cut-offs sat on long table pages:
36 of 69 scanned complex-header pages, 29 of 64 insurance pages, 14 of 31 born-digital `tables` pages (text: 37 of
111). With a cut-off in either order the page got no decision, so only 225 of 378 pages were decided.

**Its answers are not in the cache.** The pilot did not go through the model-call cache (no `arbiter` prompt id is
in `~/.cache/docparse-v2/cache/index.sqlite`), and its `out.jsonl` lived in a session scratchpad that has since been
cleared. Its accuracy cannot be re-checked page by page; what survives is the write-up's summary (82% right where
the two pipelines' scores differ and both orders agreed; `fable-v4.md` §6) and its per-class table, quoted in §5.

**What changes here.**

| | 2026-11-27 pilot | this design |
|---|---|---|
| what is shown | two whole-page transcriptions | only the tables (compact HTML: styling and attributes stripped, `rowspan`/`colspan` kept, one row per line), or the chart tables |
| differences | the model finds them | computed beforehand and listed (at most 12 lines: table counts, shapes, merged cells, rows only one reading has, rows that differ, with both versions quoted) |
| images | page at 1,800 px | page at 2,048 px plus a zoomed crop of the tables (Chandra's `Table` layout boxes) or the chart crop the chart reader saw |
| answer | JSON with a confidence | one closing line `ANSWER: A` / `B` / (`C`) / `SAME`; the last such line counts |
| token limit | 6,000 | 16,384 with thinking |
| no answer line (cut off, malformed) | page undecided | asked again in the same order without thinking (at most 1,024 tokens) |
| decision | both orders agree | every cyclic order agrees (A/B and B/A; three rotations for three chart candidates); SAME, a split vote or no answer keeps what the pipeline would keep without the arbiter |
| cache | none | content-addressed `ModelCall`s (`qwen/arbiter-table-v1`, `qwen/arbiter-chart-v1`): pixels of each image, the prompt text (so the candidates in their shown order), model revision and sampling, seed 0 |

On the 476 pages the table trigger fires on, the table prompt is 7,878 characters at the median (90th percentile
18,741; largest 32,730), against two transcriptions of up to 26,000 characters each in the pilot.

## 2. The arbiters

**Tables (`arbitrate_tables`).** Input: the page image, Chandra-OCR-2's and OCRia-1's readings at the point where
the pipeline chooses between them, and an optional crop (`table_crop`, from Chandra's `data-label="Table"` blocks;
none when the tables cover more than 60% of the page). It returns `choice` 0 (Chandra), 1 (OCRia) or None (keep the
pipeline's choice), the call keys still missing (`pending`, for planning) and the answers used.

**Charts (`arbitrate_charts`).** Input: one chart slot's reads (the first read and the usable extra samples, exactly
what `fuse_reads` gets today) and the images of that slot's chart call (`call_images(call, blobs)`, so the arbiter
sees the page and zoomed crop the reader saw). Reads are grouped by structure (same cells, same labels both ways);
each group's first read is a candidate, identical candidates are shown once, at most three. Without a disagreement,
or without a unanimous pick, the result is exactly `fuse_reads(reads)`, today's output. When every order picks
another group, the vote is taken around that read instead (`fuse_reads` with it first). An option `value_spread`
also asks when all reads share one structure but their values spread; it is off (§4).

## 3. The table trigger

**Signal.** `table_disagreement(chandra_md, ocria_md)` parses both readings' HTML tables (two or more rows and
columns), matches each table pair's rows by content, and counts the grid positions that differ after cell
normalisation (tags, entities, emphasis marks, dash variants, whitespace and case removed). A table only one reading
has counts in full. It fires when **at least 0.25 of the positions differ and at least 3 do**. A different
number of tables, rows or columns, and differently merged cells, are reported but fire only through that share: two
readings that agree on nearly every cell are near-identical, however they mark up a header.

**What was measured.** Fable's forced-reader replays of mixed_v5 (`tier2_forms=false`) give each tuning table
page's score with Chandra forced, with OCRia forced, and as the pipeline chooses. The oracle (the better forced
reader on each page, against the pipeline's page) is **+2.12** on the tuning pages' tables score (1,377 pages). The
trigger was computed on the two readings at the pipeline's own decision point, captured by replaying
`open90_charts` over all 4,317 cases (`select.prefer_alternative` and `verify.secondary_improves` record their two
inputs). 1,157 of the 1,377 tuning table pages reach a decision point; the other 220 hold 0.12 of the 2.12 and are
out of reach (the pipeline never compares two readings there).

The possible gain is concentrated: the 100 tuning pages with the largest oracle gain hold 91% of it. The trigger
cannot see the scores, only how much the readings disagree:

| `min_share` (form-step pages skipped) | Tuning table pages | Possible gain kept | ParseBench 2 pages (tuning + held-back) | Calls (2 orders) |
|---:|---:|---:|---:|---:|
| 0.10 | 419 | +1.53 (72%) | 724 | 1,448 |
| 0.15 | 334 | +1.49 (70%) | 603 | 1,206 |
| 0.20 | 284 | +1.33 (63%) | 528 | 1,056 |
| **0.25** | **247** | **+1.28 (60%)** | **476** | **952** |
| 0.30 | 225 | +1.15 (54%) | 441 | 882 |
| 0.40 | 190 | +1.00 (47%) | 387 | 774 |
| 0.50 | 168 | +0.98 (46%) | 349 | 698 |

Other triggers measured on the same pages (form step off): any difference in table, row or column counts fires on
415 tuning table pages (80%) and 974 ParseBench 2 pages; merged-cell differences alone (cells otherwise equal) fire
on 138 tuning pages holding 5% of the possible gain, which is why spans do not fire on their own. A differing
header cell is common (571 tuning pages) and is no sharper.

**Chosen: `min_share` 0.25, at least 3 cells, and no arbitration on pages that the form step of the second, larger
model (Qwen3.8-27B) takes.** It fires on 247 tuning table pages and 127 tuning pages of other subsets (layout 55,
forms 23, text 15, strikeout 12, charts 10, underline 7, headings 5), and holds +1.28 of the +2.12 (60%). It
catches 48 of the 100 largest-gain pages, which hold 58% of the possible gain. By subset: `tables` +0.52 of +0.83
(64 pages), insurance +0.37 of +0.43 (95), financial +0.20 of +0.36 (40), complex headers +0.16 of +0.41 (19),
dense +0.03 of +0.09 (29). Complex-header pages are under-covered because there the readings usually differ in a
few header cells only.

- **Why skip form-step pages.** The form rewrite already reads those pages from the image and replaces the page
  with its own transcription. In the replay with the form step on (`capture_forms.json`), 397 of the 2,112
  table-bearing cases are form-step pages; skipping them removes about 330 arbitrated pages for 0.04 of possible gain.
- **Why 0.25.** It keeps ParseBench 2 inside the 250 to 500 page budget (476 pages). 600 calls (300 pages) would
  need a share of 0.5 or more and give up 14 more percentage points of the possible gain; 0.15 holds 70% for 127
  more pages.

## 4. The chart trigger

**Signal.** `chart_disagreement(reads)` groups a slot's usable reads by structure; it fires when there are two or
three groups. These are exactly the slots where today's vote cannot align the reads and the first read stands
unvoted.

**What was measured** (`eval_charts.py`, the scorer's `chart_next` on the reads alone, as in the 2026-12-02 charts
write-up; 463 tuning chart pages with chart reads from the larger model):

| | Pages | Slots | Calls (one per order) | Chart points (tuning) |
|---|---:|---:|---:|---:|
| best of the three reads, on the pages the trigger fires on | | | | +1.56 |
| the arbiter's candidates, best per slot (its oracle) | 168 tuning | 197 | 451 | **+1.45 (93%)** |
| charts subset, held-back pages (counted from the reads only) | 28 | 31 | 68 | |
| other ParseBench 2 subsets with the larger model's chart reads, tuning + held-back | | 31 | 75 | |

The arbiter's candidates hold 93% of the possible gain on pages where the reads disagree on structure (the missing
7% is a second read inside a group that would have scored better than the group's first read). Best-of-3 over all
463 pages is +2.25, but the extra +0.69 sits on pages where the three reads agree in structure and differ only in
value noise; no arbiter that looks at the chart can be expected to pick the lucky noise.

`value_spread` (all reads share one structure, but more than a quarter of the numeric cells spread over 2% of the
value range; the candidates are then the raw reads) adds 19 tuning and 1 held-back slots and 58 calls for +0.03
chart points. It stays off.

## 5. Calls and cost (ParseBench 2 only)

| | Pages / slots | First-pass calls |
|---|---:|---:|
| tables: tuning pages | 374 cases (247 table pages, 127 others) | 748 |
| tables: held-back pages | 104 cases (counted from the readings) | 208 |
| tables: unique ParseBench 2 pages | 476 | 952 |
| charts: tuning chart subset | 197 slots on 168 pages | 451 |
| charts: held-back chart subset | 31 slots on 28 pages | 68 |
| charts: other subsets (tuning 23, held-back 8 slots) | 31 slots | 75 |
| **total** | | **1,546** |

A chart slot with three distinct structures is asked in three rotations (82 of 276 triggered slots, counted before
removing pages that appear in two subsets).
Plain retries come on top, one per answer without an answer line, each at most 1,024 tokens.

- **Tokens.** The pilot's page-pair answers had a median of 2,234 output tokens with whole pages to compare; 3,000
  per call is used here, so 1,546 calls are about 4.6M output tokens. Prompts are small: the table prompt has a
  median of 7,878 characters (90th percentile 18,741) and the chart prompt 3,776 (9,560), plus one or two images
  at up to 2,048 px.
- **Time.** The pilot's own queue ran 873 output tokens/s on one RTX PRO 6000 (722 calls in 2,891 s at 32
  concurrent requests): about 90 minutes, plus 15 to 20 minutes from rent to serving.
- **Cost.** One RTX PRO 6000 on CloudRift at $1.95/h: **about $3.50** (two GPUs at $3.90/h finish in about 65
  minutes for about $4.20). Under the usual watchdog the rental ends when finished, failed, 15 minutes idle, or at
  twice the estimate ($7).

**Expected effect.** The pilot's per-class results (`fable-v4.md` §6) give the share of the possible gain it
actually got on its table pages: summed over its page classes, its choice moved the score 375 page-points against
an oracle of 693, that is 54%. Applied here: tables +1.28 x 0.54 = +0.69 tuning table points, charts +1.45 x 0.54 =
+0.78 tuning chart points, together +0.25 overall on the tuning pages.

## 6. Wiring for `open90-v6` (Fable)

Options live in existing dictionaries: `select_options.arbiter` (not validated, no config change) and
`tier2_chart_options.arbiter` (add `"arbiter"` to `TIER2_CHART_OPTIONS` in `core/config.py`).

```yaml
select_options:
  arbiter: {model: q38, min_share: 0.25, min_cells: 3}
tier2_chart_options:
  arbiter: {model: q38}
```

**Tables**, in `pipeline.parse`, right after the `prefer_alternative` block (after `selected_alt = True`, before
`if use_chandra and ch_ok and ch_read is not None and use_form_route ...`). `sec_md_cached` is set at this point
exactly when the two readings were compared (verify or select), which is where the trigger was measured:

```python
        arb_opts = config.select_options.get("arbiter")
        if arb_opts and sec_md_cached is not None and read is not None and read.finish_reason != "length":
            ch_md = full_ch_md or ch_read.markdown
            form_page = config.tier2_forms and _is_form_page(
                ch_read.raw_answer, ch_md, pdf_bytes, index, config.tier2_form_options
            )
            if not form_page:
                from docparse.fixes.arbiter import arbitrate_tables, table_crop

                crop = table_crop(rp.image, ch_read.raw_answer)
                arb = arbitrate_tables(rp.image, ch_md, sec_md_cached, client, arb_opts, crop=crop, meta=meta)
                if arb.pending:
                    pending += arb.pending
                    continue
                if arb.choice is not None:
                    ch_ok, selected_alt = arb.choice == 0, arb.choice == 1
```

**Charts**, in the larger model's chart loop: number the slots, and send a slot with peers through the arbiter instead of
`fuse_reads` (unchanged when the option is off):

```python
                    arb_wait: list[str] = []
                    for k, ((r, x), others) in enumerate(zip(t2_reads, extra_reads, strict=True)):
                        ...
                        if peers:
                            ...
                            reads_k = [x.markdown, *(o.markdown for _, o in peers)]
                            if opts.get("arbiter"):
                                from docparse.fixes.arbiter import arbitrate_charts, call_images

                                arb = arbitrate_charts(
                                    call_images(*t2_calls[k]), reads_k, client, opts["arbiter"], meta=meta
                                )
                                arb_wait += arb.pending
                                voted += arb.used
                                x = replace(x, markdown=arb.markdown)
                            else:
                                x = replace(x, markdown=fuse_reads(reads_k))
                            voted += [o_r for o_r, _ in peers]
                        t2_good.append((r, x))
                    if arb_wait:
                        pending += list(dict.fromkeys(arb_wait))
                        continue
```

Both snippets were applied to a scratch copy of `pipeline.py` (then reverted; this branch does not change it) and
planned on 8 tuning pages with `fold_eval plan`: the 3 triggered table pages asked for 6 `qwen/arbiter-table-v1`
calls, the 2 triggered chart pages for 17 `qwen/arbiter-chart-v1` calls, and the 3 pages without a disagreement
were written as before.

`t2_calls[k]` holds the images of slot `k` whether or not its read came from the plain re-read (same images, other
sampling). Planning (`fold_eval plan`) writes both orders of every triggered page in one pass; a second plan after
the answers are in picks up the few plain retries.

**Order of work.** Plan with the arbiter on, run the calls (one Qwen3.8 server), replay the tuning pages, compare
against the same config without the arbiter by source document, and keep each arbiter only if the tuning pages
gain; then the held-back pages, then the outside benchmarks at the next milestone.

## 7. Reproduce

Scripts and captured inputs are in `~/.cache/docparse-v2/runs/fable90/arb-design/` (outside the repository):

```bash
D=~/.cache/docparse-v2/runs/fable90/arb-design
# the two readings at every decision point and every chart slot's reads, all 4,317 cases (no scoring)
uv run python $D/capture.py $D/capture_all.json --fold all --workers 8
uv run python $D/capture.py $D/capture_forms.json --forms --ids $D/tables_any.ids --workers 8
# dev table headroom per trigger (Fable's forced-reader scores, copied to $D/tables_diag/), PB2 page counts
uv run python $D/feat_tables.py
uv run python $D/rules_final.py
# chart trigger counts and dev headroom (2026-12-02 dump of the three Tier-2 reads, $D/chart_reads/)
uv run python $D/eval_charts.py
uv run pytest -q tests/fixes/test_arbiter.py
```
