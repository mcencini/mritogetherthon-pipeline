# Day 3: Postprocessing and 0.55 T Model Comparison

## Files
- `postprocess.py`: Stage 4 script. Reads `dwi.nii.gz`, `bvals`, `bvecs` and writes corrected `dwi.nii.gz` (`128 x 64 x 1 x 7`, `float32`). Translations do not change `bvecs`.
- `moco-phantom/moco_phantom_Reb.ipynb`, `moco_helpers.py`: Rebekka's motion correction tests (MI vs. phase correlation).
- `ivim-denoise-fit/ivim_denoise_fit_Reb.ipynb`: Rebekka's denoising tests on a 0.55 T placenta slice — main routes masked Gaussian and PCA across b-values (Marchenko–Pastur threshold, 9 and 3 components), with NLM and TV as an extra comparison — and a segmented IVIM fit.
- `process-055T/process_data_Reb.ipynb`, `process_data_ZS.ipynb`: T2*-ADC and T2*-IVIM fits, 4-model comparison, CRLB checks, and noise tests on 0.55 T ZEBRA data. `process_data.ipynb` beside them is the organisers' exercise notebook with our path fixes and anonymisation (see its README).
- `figures/postprocess_overview.png`: Stage 4 before/after plot from `./run_pipeline.sh`.

## Methods: Chosen vs. Rejected (`postprocess.py`)

### Motion Correction
| Method | Status | Reason |
|---|---|---|
| 2-pass gradient-magnitude phase correlation (`grad-pc`, `upsample=20`, `min_conf=0.02`) | Chosen (default) | Uses normalized edge maps so signal drop at high b-values does not skew shifts. Combines Rebekka's `pc_dy` with `grad_mag`. Checked for the ~10 % amplitude bias intensity PC showed (next row): on the pipeline phantom, volume 1 (breathing only, no kick) recovers 4.41 mm against ~4.5 mm prescribed, about 2 % low. |
| Intensity phase correlation (`--moco-method pc`) | CLI option | Expected to be more sensitive to contrast changes on real data, where the boundary to amniotic fluid flips polarity with b. Our phantom test did not show this: in `moco_phantom_Reb` intensity PC coped with the changing contrast (max error 0.70 mm vs. 0.83 mm for MI), because the phantom's outer edge keeps its polarity against a zero background. It did underestimate the breathing amplitude by ~10 % (−4.4 vs. −5 mm at the peak). |
| SimpleITK Mattes MI (`--moco-method mi`) | CLI option | Scattered more (±0.5 mm) in `moco_phantom_Reb`, but without bias. |
| Non-rigid warping | Rejected | Can distort IVIM/ADC decay curves on 7-volume 2D data. |

### Denoising and Noise Estimation
| Method | Status | Reason |
|---|---|---|
| Non-Local Means (`nlm`, `patch_size=3`, `patch_distance=4`, `h = 0.8 * sigma_bg / S_max`) | Chosen (default) | Scaled by background Rayleigh noise (`median(std_bg) / 0.655`) inside the b = 0 mask. Leaves air untouched for Stage 5 QC. Keeps 99.4% edge signal with <0.1% mean-curve bias. `sigma_bg` is the median over all volumes, so the higher background of the b = 0/low-b volumes (EPI ghosts scale with the signal: 39–46 vs. ~29 on the Day 4 ZEBRA scan) does not set `h`. |
| Chambolle TV (`--denoise tv`) | CLI option | Changed the mean signal curve by 3.8 %, the most of all methods (`ivim_denoise_fit_Reb`): its fixed weight acts relatively more strongly on the weak high-b images, pulling them down and biasing D upwards. It also smooths borders more (95.2% edge retention). |
| Masked Gaussian (`--denoise masked-gauss`) | CLI option | Blurs internal septa more than NLM; in `ivim_denoise_fit_Reb` it removed anatomy at b = 0. |
| MP-PCA | Rejected | On the 0.55 T scan (`process_data_ZS`, 102 volumes) it reported SNR 179.7 (rank 70/102) against a fit-residual SNR of ~21.9: a 5×5×3 patch (75 voxels) is too small for 102 volumes. On the 7-volume pipeline data the Marchenko–Pastur fit has only 7 eigenvalues. We used NLM, which needs no rank assumption. |

Findings from `ivim_denoise_fit_Reb` (0.55 T placenta slice, 19 b-values):

- **Denoising cannot remove most of this noise.** σ_thermal ≈ 20 against σ_effective ≈ 30: the
  difference is image-to-image fluctuation, which no in-image filter can remove. That is why NLM's
  gain was small (σ_B 29.8 → 27.2).
- **PCA with 3 components erased real regional differences in D**, so fewer components is not safer.
- **In simulation the parameters are recovered reliably in the order f > D ≫ D\*.**

## Stage 4 Live Run (`./run_pipeline.sh`)
- Output: `128 x 64 x 1 x 7`, 2,967 mask voxels (`moco = grad-pc`, `denoise = nlm`).
- Recovered `dy` shifts (`b = 0, 15, 30, 120, 180, 250, 350`): `+0.00, +4.41, +1.97, +1.69, +4.97, +0.00, +5.34 mm` (`dx = +0.09 mm` on vol 4). Matches the simulated breathing cycle (`0, 4.5, 1.7, 1.7, 4.5, 0, 4.5 mm`) plus kicks on vols 2, 4, and 6.

![Stage 4 postprocessing overview](figures/postprocess_overview.png)

## 0.55 T ZEBRA Model Comparison (`process_data_ZS.ipynb`, Slice 11, n = 833)

| Model | Runtime | Med `f` (IQR) | Med `T2*` (ms) | Med `Dt` (`mm^2/s`) | Med RSS | BIC wins (%) | AICc wins (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1c T2*-ADC (`k=2`) | - | - | 150.0 (mean) | 0.00491 | 0.2122 | 9.5% | 6.5% |
| 3p Shared-T2* IVIM (`k=3`, `Dp=0.02875`) | 16.8 s | 0.282 (0.217) | 160.3 (43.2) | 0.00230 (5.7e-4) | 0.0686 | 33.6% | 25.6% |
| 4p Dual-T2* (`k=4`) | 28.9 s | 0.291 (0.206) | 190.2 / 154.7 | 0.00225 (5.6e-4) | 0.0654 | 6.4% | 7.8% |
| 5p Full T2*-IVIM (`k=5`) | ~65 s | 0.401 (0.188) | 200.2 / 149.3 | 0.00190 (6.4e-4) | 0.0491 | 50.5% | 60.1% |

- 90.5% of voxels reject 1c T2*-ADC. `4p` has poor `T2*,p` identifiability (84.3% CRLB SE). `5p` has `f`-`Dp` collinearity (median `df = +0.083`). `3p` runs ~4x faster, beats `5p` in 45.4% of voxels by BIC, and gives tighter CRLB SEs (`T2*` 8.3%, `Dt` 11.4%, `f` 14.1%).
- Rim vs. core (Mann-Whitney U, BH-FDR, Cliff's delta): uniform `Dt` (`0.00225` vs. `0.00228`, `q = 0.878`), higher core `f` (`0.307` vs. `0.266`, `q = 1.33e-3`, `delta = -0.133`), longer rim `T2*` (`164.6` vs. `155.8 ms`, `q = 9.94e-9`, `delta = +0.237`).
- **What `f` means here.** `f` is defined at TE_min = 117 ms. With T2*_p ≈ 200 ms against
  T2*_t ≈ 149 ms the blood signal decays more slowly, so `f` is the signal fraction at 117 ms, not
  the volume fraction. Extrapolated to TE = 0, the 5p value would be ≈ 0.35 rather than 0.40.
- **Optimiser scaling.** In `process_data_Reb`, L-BFGS-B left T2* stuck at its starting value until
  the parameters were rescaled (×100 for T2*, ×0.001 for ADC): their natural scales differ by 10⁵.
