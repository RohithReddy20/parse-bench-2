# Gates 2 and 3 with Inkling-2-Mini against `open90_v6`

**What this means.** Both gates tried Inkling-2-Mini on the tuning pages only. The chart measurement agent was
dropped: it made charts worse everywhere (−11.19 on the targeted chart pages). The table ranker raised scanned
complex headers from 74.75 to 77.65 without hurting a page, but missed its target by 0.35 points. The header
rewrite gave a small, safe gain (+1.32 on target pages, controls unchanged); nothing here was checked on outside
documents.

Date: 2026-12-04. Tuning pages only. Baseline: `open90_v6` (`runs/fable90/v6-final-dev`). Model:
`thinkingmachines/Inkling-2-Mini` at `fcd43a4`, one `vllm serve` for both gates. Scorers:
`scripts/gates/gate2_score_local.py` and `scripts/gates/gate3_score_local.py`, one worker, one variant per call.
The `scripts/gates/` files named here are on branch `open91-gates`, not on `main`.

## Result

| Gate | Pages group | Pages | Variant | Score | `open90_v6` | Change | Pages up / down | Target | Verdict |
|---|---|---:|---|---:|---:|---:|---:|---|---|
| 2 | Targeted charts | 48 | hybrid measurement agent | 68.30 | 79.49 | −11.19 | 6 / 29 | keep at +4.5, drop under +2.0 | **Dropped** |
| 2 | Control charts | 20 | hybrid measurement agent | 81.65 | 99.70 | −18.05 | 0 / 14 | lose at most 1.0 | **fails** |
| 3 A | Scanned complex headers | 82 | render-back ranker | 77.65 | 74.75 | +2.90 | 7 / 0 | keep at 81, drop under 78 | **Dropped** |
| 3 B | Header rewrite, targets | 40 | accepted rewrites | 74.02 | 72.71 | +1.32 | 9 / 1 | none set | lead |
| 3 B | Header rewrite, controls | 40 | accepted rewrites | 99.08 | 99.08 | +0.00 | 0 / 0 | within 1.0 | holds |

**Gate 2 is dropped: the chart agent makes charts worse everywhere.** Gate 3 group A misses its target by 0.35
points but never hurts a page. Gate 3 group B is a small, safe gain. All numbers are on the tuning pages; nothing
here was checked on outside documents.

## Gate 2: hybrid chart measurement agent

68 pages, 94 chart crops, one episode per crop (at most 6 model turns), plus a fallback read per crop.

| Group | Pages | `open90_v6` | Hybrid | Fallback only | Measured only |
|---|---:|---:|---:|---:|---:|
| 3D | 10 | 61.49 | 55.64 (−5.86) | 55.64 (−5.86) | 61.49 (0.00) |
| Multi-chart | 10 | 76.55 | 67.62 (−8.93) | 62.82 (−13.72) | 76.55 (0.00) |
| Raster | 12 | 84.06 | 77.37 (−6.69) | 77.37 (−6.69) | 84.06 (0.00) |
| Vector line | 16 | 89.15 | 69.85 (−19.30) | 68.77 (−20.38) | 85.83 (−3.32) |
| **Targeted** | 48 | 79.49 | 68.30 (−11.19) | 66.94 (−12.55) | 78.38 (−1.11) |
| **Control** | 20 | 99.70 | 81.65 (−18.05) | 81.65 (−18.05) | 99.70 (0.00) |

- **The agent rarely finishes.** Of 94 episodes, 61 ended without submitting an answer, 21 were rejected by
  the check, 2 were unmeasurable and 10 were accepted. 81 episodes used all 6 turns (mean 5.77). Accepted
  crops by group: 3D 0 of 11, raster 0 of 12, multi-chart 6 of 26, vector line 3 of 19, control 1 of 26.
  On the targeted 2D crops that is 9 of 57 (16%) against the 50% it had to reach.
- **The fallback read is the damage.** With so few accepted measurements the hybrid is almost the fallback
  read (76 of 85 merged crops), and the fallback read alone loses 12.55 points on targeted pages and 18.05 on
  controls.
- **Accepted measurements do not help either.** Pages built only from accepted measurements (3 pages change)
  lose 3.32 points on vector lines: 1 page up, 1 down.
- Scorer checks: `baseline` and `roundtrip` reproduce the baseline in every group.

## Gate 3: tables

### Group A: render-back ranker on scanned complex headers (82 pages)

The ranker sees our table and the `granite-vision-5.0-4b` table rendered back, in both orders, and a unit
takes the other reading only when both orders choose it.

| Variant | Score | Change | Pages up / down |
|---|---:|---:|---:|
| `open90_v6` | 74.75 | | |
| ranker | 77.65 | +2.90 | 7 / 0 |
| always the other reading | 76.79 | +2.04 | 41 / 25 |
| the better reading on every page (needs a perfect selector) | 88.57 | +13.82 | |

- The ranker chose the other reading 7 times, ours 10 times and neither 65 times. All 7 switches were right.
- It is precise but timid: on 34 pages the other reading was better and the ranker kept ours; on 25 pages
  ours was better and it kept ours. It beats "always the other reading" by 0.86 points with 0 pages down
  instead of 25.
- Against the blueprint's targets for this group (keep at 81, drop under 78), 77.65 is dropped.

### Group B: frozen-body header rewrite (40 targets, 40 controls, 166 tables)

| Variant | Targets | Change | Pages up / down | Controls | Change |
|---|---:|---:|---:|---:|---:|
| `open90_v6` | 72.71 | | | 99.08 | |
| accepted rewrites (22 tables on 15 pages) | 74.02 | +1.32 | 9 / 1 | 99.08 | +0.00 |
| plus the rewrites the ranker rolled back (48 tables on 30 pages) | 75.70 | +2.99 | 13 / 1 | 99.09 | +0.01 |

- Episodes: 22 accepted, 26 rolled back by the ranker, 57 rejected by the structure check, 53 unchanged,
  4 looped, 4 with no answer.
- The ranker's veto costs points here: dropping it gives +2.99 instead of +1.32, with the same single page
  down and the controls still unchanged.
- No keep or drop target was set for group B. The controls stay well inside the 1.0-point limit.

## The GPU run

One CloudRift RTX PRO 6000 Blackwell (96 GB, 2.00 USD/h), rented 27.6 min, terminated by the launcher before
any scoring; `rift instance list` was empty afterwards.

| Step | Time |
|---|---:|
| Rent to ssh | 0.8 min |
| Driver install to GPU ready | 1.2 min |
| Libraries, vLLM nightly, weights (20.2 GB in 177 s), crops | 3.5 min |
| Server load to ready | 250 s |
| Gate 2 inference (94 episodes, 94 of 94 answered) | 710 s |
| Gate 3 inference (82 rank units and 166 header tables, 248 of 248 answered) | 302 s |

- Stack: vLLM `0.35.0rc1.dev209`, transformers 5.25.1, torch 2.14.0+cu132, driver 595.112.07. The first flag
  set started: FP8 KV cache and the DSpark speculative config. The probe parsed a tool call and returned the
  reasoning field. Limits were the big-card ones: `--max-num-seqs 80`, 48 in flight per gate.
- **The card was mostly idle.** Mean GPU utilisation in inference was 30% in Gate 2 and 64% in Gate 3; the
  vLLM engine process sat at about 110% of one CPU core. Throughput was bound by that one core, not the GPU.
- **Cost.** This run 0.92 USD. Three failed starts before it cost 0.56 USD, so the total is 1.48 USD against
  the 1.30 USD budget.

| Failed start | Card | Rented | Cost | Cause | Fix |
|---|---|---:|---:|---|---|
| 3 Dec | L40S | 13.6 min | 0.15 USD | the VM gave the GPU no BAR0; driver would not load | `51c5499` (PCI rescan, then a reboot with `pci=realloc`); not exercised, the RTX PRO 6000 node did not need it |
| 4 Dec, first | RTX PRO 6000 | 3.4 min | 0.11 USD | runner imports Pillow before its own install step; the new venv had none | `0f70a71` |
| 4 Dec, second | RTX PRO 6000 | 8.9 min | 0.30 USD | FlashInfer's first-run build: `ld: cannot find -lcudart` (pip's CUDA runtime has no `lib64` and no plain `.so` names) | `67d1458` |

## What to take from it

- **Drop the chart measurement agent in this form.** Both of its parts lose points, and 6 turns are not
  enough for Inkling-2-Mini to reach a submission.
- **Keep the ranker as a guard, not as a selector.** It has not yet hurt a page, but it leaves most of the
  13.8-point possible gain on group A unused.
- **The header rewrite is the only clean gain**, and it is larger without the ranker's veto.
