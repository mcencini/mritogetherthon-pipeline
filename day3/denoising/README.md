# Day 3 · Workstream 3: classical denoising (PCA denoising + noise-floor correction)

Data: the Hannover ZEBRA placenta scan (100 × 100 × 40, 4 mm, 102 volumes = 12 b-values × 3 directions × 3 TEs).
Literature behind each choice: [LITERATURE.md](LITERATURE.md). AI-assisted (Claude); not yet checked by a person.

## Where things are

| What | Where (in the container) | In git? |
|---|---|---|
| Analysis code (Hannover) | `~/team/day3/denoising/mppca_hannover.py` | yes |
| Pipeline step (`stages/postprocessing`, 2D or 3D) | `~/team/day3/denoising/denoise_dwi.py` | yes |
| Organisers' notebook, TODOs filled, `res1` fixed, draft answers, section 7a summary | `~/team/day3/process-055T/process_data_filled.ipynb` (outputs cleared) | yes |
| Denoised data, fits, summaries (`*_summary.json`), logs, figures | `~/data/zebra-placenta/day3_denoising/` | **no**: patient data stays outside `~/team` |
| The same notebook, run, with its plots | `~/data/zebra-placenta/day3_denoising/process_data_filled_executed.ipynb` | no |

## Run it

```bash
cd ~/team/day3/denoising
export OMP_NUM_THREADS=1                  # one BLAS thread per worker, or the parallel fits slow down ~10x
python mppca_hannover.py all              # ~12 min: denoise, compare, validate, validate2c
# pipeline step on any dwi.nii.gz (one slice -> 9x9x1 patches, several slices -> 5x5x5):
python denoise_dwi.py --dwi IN/dwi.nii.gz --bvals IN/bvals --bvecs IN/bvecs --out OUT [--sigma auto|0|<value>]
```

`--sigma 0` (or no noise in the air) copies the data unchanged: use it for noise-free simulations. On the Day 2
phantom, `auto` finds σ = 1.3 in the air even without added noise (reconstruction ringing, not noise).

## What we found

**Noise of the scan** (air inside the field of view, 97,829 voxels):
- σ = **9.2** from differences of consecutive volumes (robust to the coil count and to spatial correlation).
  The second moment gives 11.1, because it assumes one coil: E[M²] = 2Lσ² overestimates σ by √L.
- The air's mean (the noise floor) is 14.0; a Rician floor at σ = 9.2 would be 11.5. So the data behave like
  **non-central χ with L ≈ 1.4** (mean/std of the air 2.4; Rician 1.9). Every correction here uses that model.
- Neighbouring air voxels correlate (0.25–0.47): **spatially correlated noise**.
- Placenta SNR ≈ 49 at b = 0, ≈ 2 at b = 1000, TE = 205 ms: the floor matters.

**Denoising on the real scan**
- Plain **MP-PCA fails**: it estimates σ = 1.8 and removes noise with std 1.2 (Henriques et al. 2023: correlated noise).
- **genpca** with the measured σ works: residual std 5.2, residual maps show no anatomy. It keeps a median of
  **43 of 102** components per patch (10th–90th percentile 36–48), against ~21 on the synthetic data below: the
  extra components are motion between the 12 series and signal the one-compartment synthetic data lack. That also
  explains why the residual is below σ.

**Validation, synthetic placenta with known T2\* and ADC** (σ = 9.2, Rician; median |error| over 9,771 voxels):

| Variant | T2\* indep. | ADC indep. | T2\* correlated | ADC correlated | ADC bias (corr.) |
|---|---|---|---|---|---|
| V0 raw, Rician σ = 1/20 (notebook default) | 2.27 % | 2.89 % | 2.30 % | 2.91 % | +2.36 % |
| V1 raw, least squares | 2.21 | 2.17 | 2.24 | 2.15 | −0.65 % |
| V2 raw, noise-floor model in the fit | 1.99 | 2.18 | 2.01 | 2.15 | +0.02 % |
| V3 raw, M² correction (no denoising) | 2.22 | 2.10 | 2.24 | 2.08 | +0.16 % |
| V4 MP-PCA | 1.52 | 1.57 | **2.03** | **1.99** | −0.63 % |
| V5 genpca | 1.42 | 1.54 | 1.48 | 1.54 | −0.64 % |
| **V6 genpca + correction** | **1.42** | **1.43** | **1.48** | **1.46** | **+0.03 %** |

- **Correction removes the bias, denoising adds the precision**, V6 does both. V3 (correction only) shows that the
  order question is about bias, not precision: without denoising the error stays ~2.1 %.
- MP-PCA works with independent noise and fails with correlated noise; genpca works with both.
- Noise floor at b ≥ 500: 0.53 σ → 0.04 σ after correction. SSIM at b ≥ 500 (slice 11): 0.78 noisy → 0.80 MP-PCA
  → 0.86 genpca → 0.90 genpca + correction: no over-smoothing.
- The notebook's default over-corrects (+2.4 % ADC): SNR = 20 assumes too much noise.

**Validation, two compartments** (T2\*-IVIM truth from the real scan, correlated noise, 2,369 voxels on 3 slices):
the gains are small. f: median |error| 0.0137 (V1) → 0.0132 (V6); D_p 7.4 → 7.3 %; D_t 3.0 → 2.9 %. The worst
T2\*_p errors shrink most (90th percentile 51 % → 40 %). Two-compartment precision is limited by the model and the
b-values more than by noise.

**Real scan** (medians): T2\* 138 ms (V1, V5, V6) vs 133 ms with the noise-floor model (V2); ADC 0.0041–0.0044;
f on slice 11: 0.43, its spread narrowing slightly with denoising (IQR 0.194 → 0.187). V2 and V6 agree on synthetic
data but differ by ~3 % in T2\* on the real scan: unexplained so far (model misfit, motion?).

**Recommendation:** genpca with the measured σ → non-central-χ first-moment correction → least squares (V6). If the
analysis fits a noise-floor model itself (as V2), skip the correction: never correct twice. Denoise before motion
correction (Cieslak et al. 2024), but check with Josh: motion raises the rank PCA has to keep.

## Fixes in the organisers' notebook (`process_data_filled.ipynb`)

1. `fit_voxel`: grid search then L-BFGS-B leaves **T2\* on its grid point** (133.3 ms everywhere) unless the
   parameters are scaled (T2\* ~100, ADC ~0.001: the T2\* gradient falls below the tolerance). Scaled, as `fit_2c` is.
2. Section 6, `res1` (organisers' code): the same problem left T2\* at its start value, 150.0 ms. Now `fit_voxel(y)`:
   T2\* = 130.0 ms, RSS 0.164 → BIC −186.8 (two compartments: −284.6).

## Limits

- The one-compartment synthetic data are exactly low-rank, which favours PCA; the two-compartment test is more realistic.
- Synthetic noise is Rician (L = 1); the real scan is ~L = 1.4. The correlated noise is a Gaussian-smoothed model.
- σ is assumed constant over the field of view (no g-factor map available).
- Motion between the 12 b-value series is not corrected (Josh's workstream).
- Outside the placenta, the synthetic "truth" is the denoised real image, so it still holds some noise there.
