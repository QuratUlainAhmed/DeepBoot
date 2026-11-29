# DeepBoot: Reproduction, Limitations and Our Improvements

Operating Systems project report. Forked from the original DeepBoot repository
(<https://github.com/chenzq-98/DeepBoot>, Chen et al., *IEEE TPDS* 34(9), 2023).
All results come from the authors' discrete-time simulator on the
16-node × 4-GPU cluster used in the paper.

---

## 1. What we did (overview)

| Phase | Work | Where |
|---|---|---|
| 1. Reproduction | Ran DeepBoot, AFS and Pollux on the paper's workloads (E01–E08) | `experiment/results/team_experiments/` |
| 2. Paper comparison | Compared every result with the paper's figures | `docs/DEEPBOOT_PAPER_AND_EXPERIMENT_COMPARISON.md` |
| 3. Investigations | E02 configuration audit, AISS ablation, ATS-I vs RANDOM (3 seeds), Pollux overhead | `docs/*.md` |
| 4. Limitations | Found 5 limitations (R1–R5) in the original system | §3 below |
| 5. Improvement v1 | Size/progress-aware ATS-I reclaiming + measured AFE cost profiles | branch `ourimplementation` |
| 6. Review of v1 | Team review found mixed results (imagenet-157 effect, restarts not reduced) | team doc, branch `audit/size-aware-review` |
| 7. Improvement v2 (this report) | Root-cause analysis, restart-cost-aware DP (R1), fixes, 6 new runs | branch `improve/size-aware-v2` |

## 2. Reproduction results (summary)

The simulator reproduces DeepBoot's own headline numbers closely.

| Metric (small workload) | Paper | Ours | Verdict |
|---|---:|---:|---|
| DeepBoot avg training JCT | ≈0.66 h (Fig. 9) | 0.652 h (E08) | Agrees within graph-reading error |
| DeepBoot makespan | ≈18 h (Fig. 11b) | 18.13 h | Agrees |
| Small → middle JCT increase | ≈+17% | +17.0% (E01→E04) | Agrees |
| ATS-I vs RANDOM (training JCT) | ≈8% better | 5.1% better (3/3 seeds) | Same direction |
| AFE on P95 JCT | ≈1.73× | 1.03× | **Not reproduced** |
| AFS avg training JCT | ≈0.93 h | 0.74–0.80 h | Disagrees (ARYL=1, settings unknown) |
| Pollux makespan | ≈26 h | 19.6 h | Not comparable: decision latency is not simulated |

Full details, per-experiment tables and threats to validity are in
`docs/DEEPBOOT_PAPER_AND_EXPERIMENT_COMPARISON.md` and `docs/experiment_comparison.md`.

## 3. Limitations we found in the original system

| # | Limitation | Evidence |
|---|---|---|
| R1 | ATS-T (the DP training allocator) uses a **constant 10 s restart penalty** for every application, although modelled restart costs range from 1 s to 103 s | `dp.py` `allocate_elastic`: `delay = 10` |
| R2 | Scheduler decision latency is not charged to simulated time | `simulator.py` only logs `optimize_time` |
| R3 | ATS-I protection times are static | Paper Fig. 13; our AISS ablation |
| R4 | The "random" inference baseline is hash-ordered first-fit, not random | `infer_scheduler.py` `random_allocate` |
| R5 | Homogeneous GPUs only | Paper's own future work |
| L-A | When inference reclaims GPUs, ATS-I ignores how costly the victim training job is to interrupt | `infer_scheduler.py` `_schedule_training_gpu`: unweighted sum of speedups |
| L-B | Restart costs are fixed repository constants, not tied to hardware/network | `applications.py` `FIRST_DELAY`/`NEXT_DELAY`/`APPLICATIONS_DELAY` |

Improvement v1 addressed **L-A** and **L-B**. Improvement v2 adds **R1**.

## 4. Improvement v1 (branch `ourimplementation`)

**A. Size/progress-aware ATS-I reclaiming (L-A).** When inference reclaims a
GPU, each training job's speedup is multiplied by a protection weight:

```text
P_i = (0.4·C_i + 0.3·R_i + 0.3·E_i) / 1.0        (each term max-normalised)
weight_i = 1 + strength · P_i                     (strength 0.5 → max 1.5×)
C = restart cost × GPUs held,  R = previous restarts,  E = accumulated run time
```

**B. Measured AFE cost profiles (L-B).** `--cost-profile file.json` replaces the
repository delay constants with measured per-application restart costs and
records the predicted delay of every rescale in `jobinfo.log`.
`experiment/analyze_cost_calibration.py` compares predictions against held-out
testbed measurements (MAE/RMSE). No measured profile exists yet, so this is
infrastructure only.

Both features are **off by default**.

## 5. Review of v1 (team review document)

| Claim in review | Our check |
|---|---|
| Feature off is identical to unmodified `main` (0 of 3,360 jobs differ) | **Confirmed again** on a second Linux machine. Our `off` run gives exactly the same numbers (mean 2,339 s, P95 7,092 s, 1,818 restarts) |
| Training P95 5–14% lower, inference unchanged | Confirmed by the review runs |
| Total restarts not reduced; ImageNet total JCT +3% to +7%; imagenet-157 gets ≈20% fewer GPUs | Confirmed; root cause analysed below |
| E08 does not reproduce | E08 was produced on **Windows** (`C:\Users\HP\miniconda3`); every other run is Linux/WSL. Platform difference is the most likely cause (not proven) |
| `calculate_real_rescale_time` is dead code in our diff | **Correction:** it already exists unused in the original upstream code |

### Root cause: protection is applied in the wrong place

DeepBoot has two allocators. ATS-I runs between training rounds when inference
arrives. ATS-T, the DP knapsack in `dp.py`, re-allocates **all** training GPUs
every 60 s. v1 only weights ATS-I. ATS-T stays unweighted and still applies its
own penalty with a constant `delay = 10` s, `factor = (age − restarts·10)/(age + 10)`.
So:

1. Every 60 s, ATS-T can undo what ATS-I protected. This is consistent with total restarts not falling.
2. Protection is relative (max-normalised), so it is zero-sum between equally large jobs.
   Protecting imagenet-156 shifts reclaims onto imagenet-157.
3. imagenet-157's restarts then rise (165 → 300). ATS-T's restart penalty grows with
   restart count, so ATS-T is less willing to give it GPUs back. This is consistent
   with its average GPUs falling from 23.6 to 19.1.

## 6. Improvement v2 (branch `improve/size-aware-v2`)

| Change | File | Default behaviour changed? |
|---|---|---|
| **R1:** `--restart_cost_aware_dp 1`. ATS-T's penalty uses each job's modelled restart cost: past loss = restarts × app restart cost; upcoming loss = the exact AFE-aware delay the simulator would charge for moving to *w* GPUs | `dp.py`, `simulator.py` | No (flag off by default) |
| Size-aware restart cost now reads the job's own delay fields, so a loaded cost profile also drives protection. Before, it ignored the profile | `simulator.py` | No (identical without a profile) |
| Ablation: size-aware **without the restart-count term** (`--size_aware_beta 0`), to test cause 3 above | CLI only | – |
| Unit test for R1; all 9 tests pass | `tests/test_restart_cost_aware_dp.py` | – |

## 7. Results (small.csv, DeepBoot, AFE 1, AISS 1, 16×4 GPUs)

Each run took 27–28 min. The simulator is deterministic: the baseline matches
the review's baseline bit-for-bit.
Rows marked † are from the team review runs (same code and settings).

| Run | Train mean (s) | Train P95 (s) | Train max (s) | Infer mean (s) | Restarts | Rescale delay (s) | ImageNet total JCT (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original DeepBoot (off) | 2,339 | 7,092 | 39,600 | 7.81 | 1,818 | 23,152 | 133,431 |
| v1 size-aware, strength 0.5 † | 2,301 (−1.6%) | 6,081 (−14.3%) | 38,396 | 7.82 | 1,846 (+1.5%) | – | 140,750 (+5.5%) |
| **v2 size-aware, no restart-count term** | **2,279 (−2.5%)** | **6,360 (−10.3%)** | 39,306 | 7.78 | 1,867 (+2.7%) | 24,660 (+6.5%) | 140,575 (+5.4%) |
| v2 R1 restart-cost-aware DP | 2,345 (+0.3%) | 6,027 (−15.0%) | 43,874 (+10.8%) | 7.93 | 2,404 (+32.2%) | 28,820 (+24.5%) | 144,845 (+8.6%) |
| v2 R1 + size-aware | 2,403 (+2.8%) | 6,084 (−14.2%) | 43,705 (+10.4%) | 7.94 | 2,485 (+36.7%) | 30,314 (+30.9%) | 150,807 (+13.0%) |

ImageNet jobs (the four longest jobs; they dominate total JCT):

| Run | imagenet-126 JCT / restarts / avg GPUs | imagenet-156 | imagenet-157 |
|---|---|---|---|
| off | 33,327 / 164 / 22.4 | 39,600 / 387 / 18.9 | 31,352 / 165 / 23.6 |
| v1 s0.5 † | – | 37,917 / 299 / 19.1 | 38,396 / 300 / 19.1 |
| v2 no restart-count | 34,194 / 151 / 21.6 | 39,306 / 368 / 18.4 | 36,267 / 229 / 19.8 |
| v2 R1 | **43,874 / 468 / 17.0** | 39,631 / 367 / 18.7 | 31,895 / 227 / 23.6 |
| v2 R1 + size-aware | 43,705 / 440 / 17.3 | 39,624 / 336 / 18.8 | 37,987 / 296 / 19.5 |

### What the results show

1. **Best overall variant: size-aware without the restart-count term.** It has the lowest
   mean JCT of all runs (−2.5%), P95 −10.3%, no change in inference latency, and restarts
   within 3%. Compared with v1, imagenet-157's slowdown shrinks from +7,044 s to +4,915 s
   (restarts 300 → 229). **The restart-count term causes about 30% of the imagenet-157
   effect.** The rest comes from the zero-sum relative weighting (cause 2).
2. **R1 alone gives the best P95 (−15%) but is not an overall improvement under AFE.**
   With AFE on, the modelled restart costs (1–5 s) are *smaller* than the constant 10 s.
   R1 therefore weakens the DP penalty, and DP rescales more often: +32% restarts,
   +25% rescale delay, and imagenet-126 thrashes (468 restarts, +32% JCT). So the
   original constant `delay = 10` acts as an accidental stabiliser. A correct cost
   model alone is not enough: R1 needs a minimum dwell time or hysteresis. Under
   AFE 0 (costs 18–103 s, above 10 s), R1 would make the penalty *stronger*. That
   case is untested.
3. **R1 + size-aware is worse than either alone.** The two mechanisms don't combine well.
4. **Inference is never harmed.** Every variant keeps inference mean latency between 7.78 and 7.94 s.
5. **The P95 gain is robust; the mean gain is small.** Every variant lowers P95 by 10–15%.
   Mean changes stay within ±3%.

### Honest conclusion

> Size-aware ATS-I protection, with the restart-count term removed, lowered training
> mean JCT by 2.5% and P95 JCT by 10.3% on the small workload without affecting
> inference latency or default behaviour. Making DeepBoot's DP allocator use real
> restart costs (R1) cut P95 by 15% but increased restarts by 32% under AFE. This
> shows that the original constant penalty also acts as a stabiliser, and that a
> cost-aware penalty needs hysteresis. Results come from one deterministic trace and
> describe what happened in that trace; they do not prove cause and effect.

## 8. What was (and was not) rerun

| Rerun | Why |
|---|---|
| 4 × small.csv (above) | Needed to test the root-cause hypothesis and R1; ≈28 min each, run in parallel |
| **Not rerun:** E01–E08 | Reproduction results are complete; the baseline was re-verified exactly |
| **Not rerun:** middle.csv / large.csv | 3–7+ h each; not needed to support the conclusions above (listed as future work) |

## 9. How to run it

From the `improve/size-aware-v2` checkout, using the `pollux` environment:

```bash
# Original DeepBoot
python simulator.py --workload ./experiment/workload/small.csv --AFE 1 --AISS 1 --ARYL 0 \
  --log_file 0 --min-nodes 16 --num-gpus 4 --policy dp --output out/off
# Best v2 variant
python simulator.py ... --size_aware_scheduling 1 --size_aware_beta 0 --output out/v2
# R1
python simulator.py ... --restart_cost_aware_dp 1 --output out/r1
# Compare (first directory is the baseline)
python experiment/results/size_aware_review/analyze_v2.py out/off out/v2 out/r1
```

Batch script: `experiment/results/size_aware_review/runs/run_v2.sh`. Summary
CSVs: `experiment/results/size_aware_review/summary.csv` and `imagenet.csv`; raw run outputs under `runs/`.

## 10. Remaining limitations and future work

- Single trace, single deterministic run per setting. Not yet tested on middle.csv.
- Add hysteresis or a minimum dwell time to R1, and test R1 under AFE 0 (one run, compared with E01).
- Replace max-normalised weights with absolute ones, or add a fairness term, to remove the zero-sum shift between equally large jobs.
- No measured cost profile exists yet, so improvement B is untested in simulation.
- R2 (decision latency), R3 (adaptive protection), R4 (true random baseline) not implemented.
