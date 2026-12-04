# Day 5 · Problem 4: noise in the simulation, denoising in the pipeline

**The problem.** KomaMRI simulates without noise, so the pipeline's images held none: the σ = 0.33 and SNR 91 that
`analyze.py` reported were ghosts and ringing, and the post-processing stage had no denoising (a TODO).

**The fix.**

| Where | Change |
|---|---|
| [`day2/simulation/add_noise.py`](../../day2/simulation/add_noise.py) | new: adds complex Gaussian noise (σ per channel, fixed seed) to every k-space sample of `raw_clean.mrd`, writes `raw.mrd`. σ = 0 copies the file. |
| [`run_pipeline.sh`](../../run_pipeline.sh) | the simulation writes `raw_clean.mrd`, kept as a ground truth; a `noise` stage adds `NOISE_SIGMA` (default 107); a `denoising` stage runs before motion correction |
| [`day3/denoising/denoise_dwi.py`](../../day3/denoising/denoise_dwi.py) | the Day 3 step (genpca, σ from the air), unchanged; run with `--no-correction` because `analyze.py` corrects the noise floor |
| [`check_noise.py`](check_noise.py) | new: checks the added noise, and scores denoising against the noise-free run |

```bash
sh ~/team/run_pipeline.sh                       # with noise (SNR 25 at b = 0)
NOISE_SIGMA=0 sh ~/team/run_pipeline.sh OUT     # noise-free: denoising is skipped (test "static tissue = b0")
```

## Why noise is added after the simulation

- A scanner's thermal noise is white complex Gaussian on the received signal (Gudbjartsson & Patz 1995), so it
  can be added to the simulated k-space afterwards. No 10–15 min re-simulation to change it.
- The noise-free `raw_clean.mrd` stays. Reconstructed, it is a **ground truth**: `noisy − clean` is the noise
  alone (ghosts cancel), and denoising can be scored against it. The background histogram cannot do that on this
  phantom, because its background holds ghosts (problem 1).

## Calibration: σ = 107 gives SNR 25

The image σ is not the k-space σ: the reconstruction's FFT scaling, kx interpolation and zero-filling change it.
Measured on the phantom run (`check_noise.py noise`, image σ = robust std of `noisy − clean` in the object):

| k-space σ | image σ | SNR at b = 0 |
|---|---|---|
| 1 | 0.0113 | 2685 |
| **107** | **1.20** | **25.1** |

SNR 20–30 at b = 0 is the target the Day 5 problem list sets; the Hannover scan has about 49 in the placenta at
b = 0 (Day 3), so 25 is on the cautious side.

## Checks on the noise (σ = 107, seed 5)

| Check | Result | Expected |
|---|---|---|
| SNR at b = 0 | 25.1 | 25 |
| Air (dark in every clean volume): σ from ⟨M²⟩/2 | 1.15 | 1.20 |
| Air: mean / σ | 1.237 | 1.253 (Rayleigh) |
| Air: Kolmogorov–Smirnov D against Rayleigh | 0.027 | small |
| Noise correlation between neighbours, x (readout) | 0.02 | 0 for white noise |
| Noise correlation between neighbours, y (phase encoding) | 0.155 | 0 for white noise |

The y correlation comes from the reconstruction (zero-filling 48 of 64 lines). Correlated noise breaks MP-PCA's
noise model (Mordhorst et al. 2026, preprint), which is why genpca with a measured σ is used below.

## Choosing the denoising step

Each variant ran on the noisy run's reconstruction, through motion correction and `analyze.py`, and was scored
against the same chain on the noise-free run (analysis without floor correction: there is no noise there).
RMSE is over the object, all volumes; map errors are medians over the voxels both runs fitted.

**Seed 5, all variants:**

| Variant | RMSE | RMSE b = 0 | \|ADC err\| | \|D err\| | \|f err\| |
|---|---|---|---|---|---|
| no denoising | 1.234 | 1.241 | 1.74e-5 | 2.66e-5 | 0.029 |
| motion corr. → genpca (σ auto) | 0.962 | 0.679 | 1.64e-5 | 2.01e-5 | 0.017 |
| motion corr. → genpca (σ known) | 0.957 | 0.695 | 1.61e-5 | 1.95e-5 | 0.017 |
| motion corr. → MP-PCA | 0.989 | 0.842 | 1.60e-5 | 2.17e-5 | 0.021 |
| **genpca (σ auto) → motion corr.** | **0.912** | **0.672** | **1.45e-5** | **1.80e-5** | **0.015** |
| genpca (σ known) → motion corr. | 0.909 | 0.700 | 1.44e-5 | 1.86e-5 | 0.017 |
| MP-PCA → motion corr. | 0.960 | 0.819 | 1.53e-5 | 2.18e-5 | 0.020 |

**Seeds 6 and 7, genpca (σ auto):**

| Seed | Variant | RMSE | \|ADC err\| | \|D err\| | \|f err\| |
|---|---|---|---|---|---|
| 6 | no denoising | 1.247 | 1.76e-5 | 2.47e-5 | 0.031 |
| 6 | after motion corr. | 0.952 | 1.40e-5 | 1.93e-5 | 0.016 |
| 6 | before motion corr. | 0.941 | 1.32e-5 | 1.96e-5 | 0.016 |
| 7 | no denoising | 1.231 | 1.76e-5 | 2.73e-5 | 0.029 |
| 7 | after motion corr. | 0.948 | 1.61e-5 | 2.22e-5 | 0.017 |
| 7 | before motion corr. | 0.929 | 1.47e-5 | 1.82e-5 | 0.015 |

What we chose, and why:
- **Denoise.** RMSE falls by about 25 % and the error of f by about 45 % on every seed (Reischauer & Gutzeit 2017
  report 75–99 % on real data, with segmented IVIM fits).
- **Before motion correction.** Lower RMSE and ADC error on all three seeds (D: two of three). Resampling mixes
  the noise between neighbouring voxels, so denoising sees less independent noise after it. The Day 5 literature
  review recommended "after"; this test does not support that on our data.
- **genpca, σ from the air.** MP-PCA estimated σ = 0.78 against a true 1.20 (−35 %), so it removed less noise:
  the correlated noise breaks its model. The air estimate (1.36 before motion correction, +13 %; 1.27 after, +6 %;
  ghosts in the air push it up) did as well as the true σ.
- **No floor correction in the denoising step**, since `analyze.py` already does it.
- **Noise-free runs skip denoising** (`--sigma 0`): on noise-free data the air estimate finds σ = 0.69 (ghosts),
  and genpca would smooth real structure.

## The full pipeline with the fix

`sh run_pipeline.sh` from scratch (4 Dec, team container), exit 0. The simulation is deterministic: the clean
reconstruction is identical to the one of the unchanged pipeline, and the scores equal the seed-5 row above.

| Stage | Wall time | Peak memory |
|---|---|---|
| 1. Sequence | 71.1 s | 747 MB |
| 2. Simulation | 533.6 s | 3123 MB |
| 2b. Noise (new) | 7.0 s | 82 MB |
| 3. Reconstruction | 18.6 s | 98 MB |
| 4a. Denoising (new) | 3.9 s | 127 MB |
| 4b. Post-processing (motion) | 14.6 s | 220 MB |
| 5. Analysis | 1.7 s | 102 MB |

The fix adds 11 s. Against the noise-free run: RMSE 0.91 (1.23 without denoising), median |ADC error|
1.45e-5 mm²/s, |f error| 0.015. In `metrics.json`: `sigma_background` 1.37 and `snr_b0` 21.9.

Still **37 % negative ADC** and median fit R² 0.32, as before: on this phantom the true ADC of static tissue is 0,
and the negative values come from b > 0 volumes being brighter than b = 0 (problems 1 and 2), not from noise.

## Limits

- One phantom, one slice, SNR 25 only. The gain will differ at other SNRs and on real scans.
- The noise is single-coil, white in k-space. Real scans add coil combination and parallel imaging, which change
  the noise model (Day 3: non-central χ, correlated noise in the Hannover scan).
- `sigma_background` in `metrics.json` (1.37) is not the added image σ (1.20): `analyze.py` measures it after
  denoising, over a background that still holds ghosts. The problem list's check "sigma_background matches the σ
  we added" therefore waits for problem 1; `check_noise.py noise` is the check that holds now.
- The ghosts (problem 1) are still in the data; the noise checks above avoid them by using `noisy − clean`.
