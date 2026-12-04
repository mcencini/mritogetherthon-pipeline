# Day 3 · Classical motion correction (workstream 2, Josh)

Registration plus rejection of kicked volumes, for the post-processing stage
([`stages/postprocessing`](../../stages/postprocessing): `dwi.nii.gz`, `bvals`, `bvecs` in,
corrected `dwi.nii.gz` + `bvecs` out). Classical only: image registration and simple
statistics, no learning.

## Method

1. **Flag dropouts.** For each volume, the mean signal in the object minus the background
   noise floor, divided by the median of the volumes with the same b-value (and echo time,
   for ZEBRA data). Below 0.65 is flagged (Verdera 2026). Without the floor subtraction,
   noise lifts every mean and hides the drop at SNR 10.
2. **Register** every volume rigidly (2D for the phantom, 3D for ZEBRA) to the first
   b = 0 volume, with Mattes mutual information, smoothed coarse-to-fine (SimpleITK).
3. **Residual test** after registration: volumes whose residual is a robust outlier
   (z > 3.5) are flagged too. Phantom: residual against a direction-aware IVIM
   prediction; ZEBRA: against the median of the volume's (b, TE) group.
4. **Reject** flagged volumes, never a b = 0 volume or a whole b-value; rotate `bvecs`
   by each volume's in-plane rotation.
5. **Still-series guard** (Day 5, pipeline review problem 5). With no motion, registration
   still finds small fake shifts, and resampling with them changed every volume by 1–4 %.
   If the largest 95th-percentile displacement over the mask is below 0.25 voxel
   (0.94 mm) for every volume, all volumes are copied unchanged (`--still-threshold`,
   0 = off). Volumes flagged by the signal-drop test are left out of this decision (they
   are rejected anyway). Tested 4 Dec:

   | Run | d95 median / max | Guard | Result |
   |---|---|---|---|
   | Still phantom (4 Dec pipeline) | 0.11 / 0.63 mm | on | output = input exactly; rejected none, as before |
   | Full pipeline with noise (SNR 25) + denoising | 0.16 / 0.61 mm | on | output = denoised input exactly; guard off would change 1.1 % mean, 3.8 % max |
   | Still phantom, one volume darkened to 30 % | 0.10 / 0.51 mm | on | that volume rejected, the other 51 unchanged |
   | Day 2 breathing + kicks, no noise | 2.66 / 33.95 mm | off | NRMSE 0.0531, SSIM 0.987, rejected 26, 46 (unchanged) |
   | Same, SNR 20 (seed 42) | 2.80 / 34.92 mm | off | rejected 26, 46 (unchanged) |

   The threshold is our choice, tested on these runs only. Known limits (from an external
   review, 4 Dec): one real twitch above 0.94 mm switches the guard off and every volume is
   resampled as before; real motion that stays below 0.94 mm throughout is not corrected.
   Deciding per volume instead (copy only volumes below 0.94 mm) was slightly worse on the
   breathing run (NRMSE 0.0531 → 0.0548; SNR 20: 0.0699 → 0.0718), so correcting small real
   motion does help. Untested: SNR 10. `--interp bspline` is also available: NRMSE 0.0498
   without noise, but at SNR 20 it falsely rejected volumes 50 and 51, so linear stays the
   default.

Also tried (in `motion_correct.py`): registering each volume to its own IVIM-model
prediction, iterated (Q7's recommendation; `--method model`). On this phantom it is as
accurate as registering to b = 0 and 5x slower, so b = 0 is the default. A B-spline step
for the local kick motion halved the error on kicked volumes but doubled it on all the
others, so it is not used.

## Results

### Day 2 phantom (one slice, 52 volumes, breathing + 3 fetal kicks)

Truth: the organisers' `dvf.mat` gives the true motion of every volume (looked up at its
readout time from the `raw.mrd` timestamps), and Kazuki's `day3/shared/truth.nii.gz` is the
motion-free image. Kicks hit volumes 6, 16, 26, 36, 46; only **26** (b = 150, y) and **46**
(b = 750, in-plane diagonal) lose their signal. 6 and 36 are z-gradient volumes, which do
not see in-plane motion, and 16 is at low b.

| Noise | Breathing error after | NRMSE vs truth (before → after) | SSIM (before → after) | Rejected |
|---|---|---|---|---|
| none | 2.25 → **0.15 mm** | 0.211 → **0.053** | 0.85 → **0.99** | 26, 46 |
| SNR 20 (shared noise recipe) | 0.26 mm | 0.217 → **0.070** | 0.84 → **0.97** | 26, 46 |
| SNR 10 | 0.42 mm | 0.231 → **0.100** | 0.81 → **0.94** | 26, 46 |

Rejection is exact at every noise level: over 4 noise seeds per SNR, 0 of 8 ruined volumes
missed and 0 false rejections. Full tables: [`results/scores.md`](results/scores.md). For
scale, the motion-free noisy images score NRMSE 0.048 (SNR 20) and 0.095 (SNR 10), so what
is left after correction is mostly noise.

### Sabian's `motion_snr20` (Hannover-based, known f; 12 moved volumes, 3 dropouts)

Scored with `team05_pipeline/t5_shared.py score` (median f error, lower is better):

| Variant | Volumes kept | Image NRMSE | f error | ADC error | T2* error |
|---|---|---|---|---|---|
| raw | 102 | 0.168 | 11.2% | 9.1% | 4.4% |
| registration + rejection (`zebra_motion.py`) | 99 | 0.128 | 10.6% | 9.2% | 4.5% |
| MP-PCA only | 102 | 0.107 | 7.1% | 5.7% | 2.9% |
| **MP-PCA + registration + rejection** | 94 | **0.084** | **6.6%** | **4.9%** | 3.0% |
| MP-PCA + `t5_motion.correct` | 69 | 0.433 | 50.5% | 29.7% | 15.9% |

On its own the method catches exactly the 3 dropouts (35, 54, 81) with no false
rejections. After MP-PCA it also rejects 4 of the moved volumes and one clean one: MP-PCA
mixes information across volumes, so running it before registration smears the
misaligned ones. Whether motion correction should come first is the next test.

## For Day 4

- **Pipeline output:** [`output/`](output) holds `dwi.nii.gz`, `bvals`, `bvecs` with the
  rejected volumes removed (50 of 52), and `rejected_volumes.txt` (original indices and the
  reason). `output/all_volumes/` keeps all 52, corrected, for comparison.
- **Frame:** the output is aligned to volume 0, which was acquired 3 s into the breathing
  cycle, so it sits **4.39 mm along −y** (1.2 pixels) from the phantom's rest position. To
  compare maps with truth maps in the rest frame, shift them by that amount (as
  `score_images.py` does), or compare relative quantities.
- **Input:** the outputs here use the full-motion run *with* the 2 dummy TRs
  (`day2/simulation/runs/motion_dummy_trs`, made by `simulate_motion_dummy_trs.jl`,
  reconstructed with `reconstruct.py --no-ghost-correction`, the same way as the shared
  truth). The pipeline's `day2/reconstruction/output/` still holds the earlier run without
  dummy TRs, whose volume 0 is 1.6x brighter.

## Limitations

- The phantom has no molecular diffusion (only in-plane flow), so its z-gradient volumes
  do not decay; any model fitted to it has to be direction-aware.
- All tests use white Rician noise. Real scan noise is correlated (Argya); this matters
  more for denoising than for registration, but the drop and residual thresholds have not
  been tested on correlated noise.
- Rigid registration cannot follow the local kick deformation: kicked volumes that are
  kept still carry about 1.5 mm of error.

## Run it (in the container)

```bash
cd ~/team/day3/motion
julia simulate_motion_dummy_trs.jl                 # once, about 15 min
cd ../../day2/reconstruction && python reconstruct.py --raw ../simulation/runs/motion_dummy_trs/raw.mrd \
    --seq-dir ../simulation/runs/motion_dummy_trs --out runs/motion_dummy_trs --no-ghost-correction
cd ../../day3/motion
sh run_all.sh        # phantom: truth, pipeline output, noisy runs, results/scores.md (about 25 min)
sh run_zebra.sh      # motion_snr20 comparison (about 35 min; needs t5_shared.py make first)
```

| File | What it does |
|---|---|
| `motion_correct.py` | the stage script for the single-slice phantom (`--method b0` default, `model`, `model+bspline`, `none`) |
| `zebra_motion.py` | the same method for 3D, multi-echo ZEBRA data (`--denoise mppca` optional) |
| `truth.py` | true motion per volume from `dvf.mat` and the `raw.mrd` timestamps |
| `make_noisy_motion.py` | Rician noise with the `day3/shared` recipe (seed 42) and extra seeds |
| `score_motion.py`, `score_images.py`, `summarise_noise.py` | displacement error, image NRMSE/SSIM (shared `score.py`), noise robustness |
| `figure_motion_snr20.py` | per-volume comparison figure (written next to the data, not into the repo) |
| `simulate_motion_dummy_trs.jl` | the full-motion run with dummy TRs |
