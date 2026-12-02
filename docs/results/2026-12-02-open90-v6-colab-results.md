# open90_v6: the ParseBench-only GPU run and its dev ablations

Date: 2026-12-02 (run 19:42 to 23:33 IST). Branch `open90-v6`. ParseBench 2 only; RealDocBench and olmOCR-bench
were not run (milestone gates). No check page was opened to design anything: the three additions and their
thresholds were fixed before the run (`docs/results/2026-12-02-open90-v6-merge-and-jury.md`).

**`configs/open90_v6.yaml` scores 89.45 on ParseBench 2 (all 4,317 cases; dev 89.55, check 89.02). None of the
three GPU additions is a clear gain on dev by itself, so none is in the scored config: the scan jury is +0.05
overall, the table arbiter +0.07 and the chart arbiter +0.05, each with a 95% interval that includes zero.**
The three together are +0.17 on dev (interval +0.03 to +0.33). That bundle is not scored on check: the calls it
needs for check-only table pages were not run (section 5).

## 1. Final scores

`open90_v6.yaml`, every model call answered from the cache. Layout cases are scored with the Tier-2 reads off, as
in every earlier write-up.

| | dev (3,412) | check (905) | all (4,317) |
|---|---|---|---|
| text | 88.11 | 90.26 | 88.59 |
| formatting | 92.80 | 92.91 | 92.83 |
| tables | 89.83 | 90.85 | 90.01 |
| charts | 88.82 | 86.04 | 88.33 |
| layout | 91.60 | 86.74 | 90.55 |
| forms | 86.15 | 87.32 | 86.42 |
| **overall** | **89.55** | **89.02** | **89.45** |

How the table was assembled (`v6-final-all`, `v6-final-all-lay`, `v6-one`):

- The non-layout cases come from one run over the whole benchmark, the layout cases from a run with
  `tier2_charts=false` and `tier2_forms=false`.
- One form case in the whole-benchmark run asked for a call that no plan had listed. Run by itself, twice, it
  used the cached call and scored the same both times; that run supplies its score. The cause was not found.
- Separate runs of the check fold and the dev fold agree with the whole-benchmark run on all 3,782 non-layout
  cases.

## 2. Dev ablations

Paired bootstrap over the 3,412 dev cases (1,000 resamples inside each subset). "Up / down" counts cases whose
score moved. Base is `open90_v6.yaml` at 89.55.

| Change against base | Dimension | Delta | 95% interval | Up / down |
|---|---|---|---|---|
| scan jury (`open90_v6_jury.yaml`) | text | +0.50 | +0.07 to +0.96 | 22 / 6 |
| | formatting | −0.18 | −0.42 to +0.01 | 9 / 16 |
| | **overall** | **+0.05** | −0.02 to +0.13 | |
| table arbiter alone | tables | +0.30 | −0.27 to +0.86 | 46 / 30 |
| | text | −0.17 | −0.46 to 0.00 | 1 / 4 |
| | formatting | +0.11 | −0.03 to +0.29 | 3 / 5 |
| | charts | +0.13 | −0.01 to +0.39 | 2 / 1 |
| | forms | +0.05 | −0.05 to +0.17 | 4 / 3 |
| | **overall** | **+0.07** | −0.04 to +0.19 | |
| chart arbiter alone (3,406 cases) | charts | +0.29 | −0.13 to +0.75 | 20 / 12 |
| | tables | +0.01 | 0.00 to +0.03 | 2 / 0 |
| | **overall** | **+0.05** | −0.02 to +0.13 | |
| all three (`open90_v6_full.yaml`, 3,410 cases) | text | +0.33 | −0.18 to +0.81 | 23 / 11 |
| | formatting | −0.07 | −0.35 to +0.22 | 13 / 21 |
| | tables | +0.31 | −0.25 to +0.84 | 48 / 30 |
| | charts | +0.42 | −0.07 to +0.97 | 22 / 13 |
| | forms | +0.05 | −0.04 to +0.17 | 4 / 3 |
| | **overall** | **+0.17** | +0.03 to +0.33 | |
| `wide_blocks_geo: false` (2,990 non-layout cases) | tables | 0.00 | 0.00 to +0.01 | 1 / 1 |
| | **overall** | **0.00** | | |

- **Layout** is unchanged by the jury and by the table arbiter (0 of 420 dev layout cases moved). The chart
  arbiter does not run on layout cases.
- **Jury.** The text gain is real (22 up, 6 down) and matches the stand-in estimate of the earlier write-up
  (+0.63 text, −0.15 formatting). Formatting loses on the same pages, so the overall gain is not clear.
- **Chart arbiter.** Six dev chart cases are left out of its row: their arbiter calls were never planned, because
  the chart reads they follow were still running when the last plan was made.
- **`wide_blocks_geo: false`** needed 9 extra calls (7 form rewrites, 2 chart reads) and changes two table cases
  in opposite directions. It stays `true`.

**Decision.** The rule was fixed before the run: keep a component only if it clearly improves dev. No component
does, so `open90_v6.yaml` is unchanged and is the scored config. The bundle of all three is a clear dev gain
(+0.17); adopting it would need the 158 table-arbiter calls of check-only pages and the arbiter calls of the six
dev chart cases, about 25 minutes of one 96 GB GPU.

## 3. Calls run

| Model | Prompt | Planned | Answered |
|---|---|---|---|
| LightOnOCR-3-4B | juror | 163 | 163 (162 usable, 1 cut off) |
| dots.mocr | juror | 163 | 163 (162 usable, 1 cut off) |
| Qwen3.8-27B-FP8 | `form-kv-v3` | 644 | 644 |
| Qwen3.8-27B-FP8 | `chart-v2b` | 6 | 6 |
| Qwen3.8-27B-FP8 | `arbiter-table-v1` | 960 | 802 |
| Qwen3.8-27B-FP8 | `arbiter-chart-v1` | 590 | 590 |
| **Total** | | **2,526** | **2,368** |

- The combined manifest held 2,444 calls. Seven fill-in plans on the Mac, made while the Qwen3.8 server was up,
  added 82: plain retries behind cut-off answers, form rewrites behind jurors, and the 9 calls of the
  `wide_blocks_geo` test.
- The 158 unanswered calls are table-arbiter calls of pages only check cases use. They were held back until the
  dev result was in and then not run.
- No call failed. 62 Qwen3.8 answers stopped at the token limit; the plain retries the pipeline then asks for
  were run as fill-ins.
- Output tokens: LightOnOCR 170,520, dots.mocr 233,597, Qwen3.8 7,686,112.
- Arbiter picks: table A 396, B 367, same 6, none 33; chart A 247, B 231, C 64, same 28, none 20.

**Inputs.** The VM rebuilt every image input from the dataset PDFs (`llamaindex/ParseBench-2` at `2e95407`)
instead of receiving it from the Mac. Of 2,074 images, 1,704 came out pixel-identical to the Mac's; 370 (4 juror,
366 Qwen3.8) differ in a few pixels on Linux and were used under the Mac's key. Five more images for fill-in calls
were uploaded from the Mac.

## 4. Where it ran and what it cost

| | |
|---|---|
| Colab compute units spent | 0 |
| CloudRift, first rental | about 25 minutes, about $0.87, no call run |
| CloudRift, second rental | 19:42:30 to 23:33:22 IST, 3 h 51 min at $2.10/h, $8.08 |
| **Total** | **about $8.95** |

- **Colab could not supply the GPU.** The account is not entitled to H100, and the G4 (RTX PRO 6000) request
  returned "Service Unavailable" three times. The run moved to CloudRift, one RTX PRO 6000 (96 GB),
  `rtxpro6000-7-72-750-xam.1`. No second 96 GB machine was available.
- **Timeline of the second rental (IST).** Rented 19:42; LightOnOCR 19:49 to 19:53; dots.mocr 19:55 to 20:03;
  Qwen3.8 ready 20:04; last answer 23:21; terminated 23:33. `rift instance list` showed no instance afterwards.
- **Serving.** vLLM 0.34.0 with the flags of the manifest write-up. Qwen3.8 ran 56 to 72 requests at a time with
  the KV cache full and no preemption, 500 to 1,300 output tokens per second.

## 5. What went wrong

- **First rental wasted.** The inputs were being uploaded over a link that gave about 25 KB/s. The rental was
  stopped after about 25 minutes with nothing run; the second one rebuilt the inputs on the VM.
- **Ten minutes under-used at the start of Qwen3.8.** The first bundle was a 10-call shape test, which left 3 to
  10 requests in flight, and my first attempt to pool the rest killed the queue. Full load began at 20:14.
- **A queue restart at 21:09** to put the dev-needed calls first dropped the requests then in flight (about 3
  minutes of work).
- **Twelve idle minutes at the end.** The queue was empty at 23:21 and the VM was terminated at 23:33; I was
  running a re-plan for the three-way config that did not need the GPU.
- **Estimates were too low.** I gave 22:15 and about $5.60 from the form-rewrite rate; the arbiter calls are about
  3,800 thinking tokens each with two images and ran at 7 to 10 calls a minute.
- **Six dev chart cases have no chart-arbiter calls**, and the bundle's check-only table calls were not run, so
  `open90_v6_full.yaml` cannot be scored on check without another GPU session.
- **One Colab sign-in lost its saved token.** Running the Colab CLI with a null keyring backend made it delete the
  token file of the `~/.colab-docextract` sign-in. The default sign-in, which holds the compute units, is intact.

## 6. Reproduce

```bash
# final scores (CPU, cache replay)
uv run python -m evalkit.fold_eval score --config configs/open90_v6.yaml --fold all --name v6-final-all
uv run python -m evalkit.fold_eval score --config configs/open90_v6.yaml --fold all --subsets layout \
  --set tier2_charts=false --set tier2_forms=false --name v6-final-all-lay

# dev ablations: the same two runs with --fold dev and one of
#   --config configs/open90_v6_jury.yaml
#   --set 'select_options.arbiter={model: q38, min_share: 0.25, min_cells: 3}'
#   --set 'tier2_chart_options.arbiter={model: q38}'
#   --config configs/open90_v6_full.yaml
#   --set tier2_form_options.wide_blocks_geo=false
```

The manifests are under `~/.cache/docparse-v2/runs/fable90/v6-gpu-manifest/` (`manifest_<model>` and
`fill1` to `fill7`); the answers are in the model-call cache.
