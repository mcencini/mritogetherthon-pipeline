# Day 4 · QC track (notebook §2.3 and §8.1)

Which volumes of the damaged placenta scan to drop, and which check finds which fault.
Scripts run in the container from `~/team`, with `OMP_NUM_THREADS=1`. Every output goes to
`~/data/zebra-placenta/day4_output/` (outside the repository). Only summary numbers are listed here.

| Step | Script | Time |
|---|---|---|
| 1 | `step1_default_qc.py`: damage, BIDS, DTIPlayground with its default protocol | ~4 min |
| 2 | `noisy_volume.py`: background noise per volume (§8.1) | seconds |
| 3 | `step2_tuned_qc.py`: tuned protocol, sets `flagged`, scores it | ~2.5 min |
| 4 | `slice_dropout.py`: slice-intensity dropout rule (extra check) | seconds |
| 5 | `step3_reveal_table.py`: reveals the planted faults, builds the table below | seconds |

## Decisions, made before scoring

- **INTERLACE_Check rotation threshold, 0.5° → 1.5°.** Intact volumes sit at 0.5–0.9°: that is
  registration jitter between odd and even slices that are 8 mm apart. 1.5° at 150 mm from the centre
  is about 4 mm, one voxel.
- **Translation threshold kept at 4 mm.** That is one voxel.
- **SLICE_Check kept at its defaults.**
- **Noisy volume:** the background σ is 1.4826 × MAD outside the dilated body. A volume is flagged
  when it is above 1.5× the scan median. Noise in a magnitude image does not depend on b.
- **Final `flagged` = tuned SLICE/INTERLACE exclusions + noisy volumes** = `[4, 7, 10, 20, 52, 55, 58, 93, 95]`.

## Result

The planted faults were:
- volume 4, a dropout at b 20, TE 117
- volume 79, a dropout at b 500, TE 161
- volume 58, motion during the volume at b 300, TE 117
- volume 20, noise at b 30, TE 205

| Check | Dropped | Planted found (of 4) | Intact dropped | Planted found |
|---|---|---|---|---|
| DTIPlayground default (SLICE + INTERLACE) | 23 | 3 | 20 | 4, 58, 79 |
| DTIPlayground tuned (rotation 1.5°) | 8 | 2 | 6 | 4, 58 |
| Background noise (σ > 1.5× median) | 1 | 1 | 0 | 20 |
| Slice intensity (< 0.65× shell) | 11 | 1 | 10 | 4 |
| **Our `flagged` (tuned + noise)** | **9** | **3** | **6** | 4, 20, 58 |

## What we learned

1. **The noise check is the cheapest win.** The noisy volume is 4.1× the median background σ, and
   every correlation-based check missed it (§2.2 Q3, §2.3 Q2).
2. **SLICE_Check found the interleaved-motion volume, and INTERLACE_Check did not.** Shifting every
   other slice breaks the correlation between neighbouring slices. INTERLACE_Check flagged volumes 93
   and 95 (8° and 2.3°) instead. Both are intact, and both are at b 1000, where the signal is lowest.
3. **Tuning cost us dropout 79.** The default caught it only by luck: INTERLACE_Check flagged it at
   0.53° rotation, just over the 0.5° default. Its hole is local, at b 500 where the signal is weak,
   so no slice-wide check sees it. A check on smaller regions would. We did not add one after the
   reveal, because that would be tuning on the answer.
4. **Volumes 7, 10, 52 and 55 are "false alarms" that we would defend.** Volumes 4, 7 and 10 share the
   same dropout slices across the three TEs. ZEBRA reads the three TEs out after **one** diffusion
   preparation (Hutter 2018), so this is one real event in the original scan. Volume 4 also carries
   the planted dropout. Volumes 52 and 55 are the same case. The slice-intensity rule finds only these
   TE triplets, which confirms them.
5. **Dropping volumes is costly with 3 directions.** Dropping one volume leaves 2 directions in its
   shell, which biases MD where diffusion is anisotropic (SLR Q3). Slice-level exclusion or a robust
   fit would lose less.

## Pipeline QC flags (Day 5, task 11)

`pipeline_flags.py --run OUT` is stage 6 of `run_pipeline.sh`. It says when a run went wrong, and why: it adds a
`qc` block to `analysis/metrics.json` (and writes `analysis/qc.json`). Every check keeps its measured value, its
limit and a status: `pass`, `flag`, `not_applicable` or `missing`. It never stops the run.

| Check | Value | Flag when |
|---|---|---|
| `motion` | largest d95 displacement registration **found**, in voxels (before the still guard sets identity) | > 1 voxel |
| `rejected` | fraction of volumes rejected by `motion_correct.py` | > 20 % |
| `fit_coverage` | finite ADC fits / mask voxels | < 90 % |
| `mask_size` | mask voxels / image voxels | outside 2–60 % |
| `snr` | `snr_b0` from `analyze.py` | < 10 |
| `b0_consistency` | max \|b0_i / mean − 1\| in static tissue (or the mask); needs ≥ 2 b = 0 volumes | > 2 % |
| `static_bias` | phantom only: max \|S(b)/S(0) − 1\| in static tissue over every b > 0 | > 5 % |

The limits are engineering choices for this pipeline, not literature constants. R² is not used: static tissue has a
flat curve, where R² is undefined. `static_bias` is `not_applicable` on real data (no known static tissue).

**Test** (`test_pipeline_flags.py`, 10 cases, all pass): quiet on the clean run (main + problem 3 follow-up +
problem 5 fix) and on 4 identical b = 0 volumes; each flag fires on its own broken case: Day 3 breathing (motion,
9.1 voxels), 12 of 52 volumes rejected, a 4-voxel mask, one of 4 b = 0 volumes +3 %, +10 % on one b > 0 volume,
and a missing `transforms.npz` (motion + rejected `missing`). Noise ×6 (SNR 2.6) flags `snr`, `fit_coverage` (28 %)
and `static_bias` together: the fits fail and the noise floor biases S(b)/S(0). Without phantom labels,
`static_bias` is `not_applicable`.

Not tested: thresholds on real placenta scans (they need calibrating per SNR and use), and the clean run sits close to
the `static_bias` limit (0.0485 against 0.05) because of problem 1.
