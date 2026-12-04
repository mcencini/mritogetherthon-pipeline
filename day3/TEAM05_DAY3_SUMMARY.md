# Team 05 · Day 3 summary: cleaning placenta T2*-IVIM data before the fit

**One line.** The real scan's noise is spatially correlated and sits above the Rician floor, which fools the standard denoiser (MP-PCA). PCA with the noise level measured in the air (genpca), then a noise-floor correction, then a least-squares fit, halves the perfusion-fraction (f) error on a known-truth placenta: **14.5 % → 7.7 %**. Josh's registration + rejection handles motion. The ML denoisers we tried did not beat this classical recipe.

**Credit where it started: Argya.** He ran the organiser notebook end to end and first found that this scan's noise is spatially correlated and non-central χ, that plain MP-PCA misjudges σ on it (Henriques 2023), and that genpca with a measured σ plus a noise-floor correction works (his variant V6, notebook §7a). Our final recipe is his V6, confirmed on the 2-compartment known-truth test and applied to the whole placenta.

Team: Argya (organiser notebook, noise analysis, genpca + floor-correction recipe), Sabian (shared test sets and scorer, confirmation tests, whole-placenta run), Josh (motion correction), Kazuki (Nottingham + Hannover real-data analysis), Benedictus, Jordan. AI assistants: Claude, GPT/Codex, Gemini/Antigravity.

## 1. How we tested (known truth)
The real scan has no ground truth, so we built a synthetic placenta from it (`team05_pipeline/t5_synth.py`, `t5_shared.py`): the real b0 and the real 1-compartment maps shape a 2-compartment T2*-IVIM image with **known** f, T2*p, Dp, T2*t, Dt. Four test sets: white Rician noise at SNR 20 and 10, SNR 20 + known motion (12 moved volumes, 3 dropouts), and **realistic noise** (non-central χ, neighbour correlation 0.30/0.16, as measured in the scan's air). One scorer for everyone (`t5_shared.py score`): median error of each parameter against the truth.

## 2. Results

**White Rician noise, SNR 20** (median f error): raw 11.0 % · MP-PCA **6.9 %** · Patch2Self 12.9 % · MLP denoiser 11.4–15.2 % (7 activations).

**Realistic noise (correlated, non-central χ), SNR 20**

| Method | f error | f bias |
|---|---|---|
| raw, notebook default (Rician fit) | 14.5 % | +12.4 % |
| MP-PCA / genpca | 12.4 % | +11 % |
| no floor correction, least squares | 19.5–21 % | |
| **genpca + floor correction + least squares** | **7.7 %** | −6.4 % |

Also with the recipe: ADC 4.8 %, Dt 6.9 %, T2*t 3.5 %. Never correct twice: floor correction plus a Rician-likelihood fit pushes f down by 13 % (SNR 20) to 29 % (SNR 10).

**Motion (SNR 20 + known motion), Josh** (`day3/motion/`): MP-PCA 7.1 % → MP-PCA + registration to b0 + dropout rejection **6.6 %**; 3/3 dropouts caught, 0 false rejections. Our model-based registration (`t5_motion.py`) failed this test: its 1-compartment target image cannot follow 2-compartment data, so it rejected all b ≥ 300 volumes and moved unmoved ones (repro `t5_motiondiag.py`). It is marked do-not-use.

**Real Hannover scan, whole placenta (9,771 voxels), medians** (`t5_final.py`)

| | notebook default | Team 05 recipe |
|---|---|---|
| f | 0.372 | 0.397 |
| T2*t (ms) / Dt (mm²/s) | 155 / 0.00197 | 158 / 0.00182 |
| T2*p (ms) / Dp (mm²/s) | 187 / 0.0250 | 180 / 0.0226 |
| median RSS, 2-compartment | 0.0526 | 0.0484 |
| Dp at a fit bound | 15.1 % | 12.5 % |
| voxels preferring 2-compartment (BIC) | 89 % | 89 % |

Measured noise: σ = 5.1, b0 SNR ≈ 50–90 (two air regions), so the notebook default SNR = 20 is too pessimistic.

## 3. Answer to the notebook's overall challenge
Use the **two-compartment T2*-IVIM model** (it wins in ~89 % of voxels). Trust: **T2*t and Dt good** (3–7 % error on known truth), **f moderate** (7–12 %; read regions, not single voxels), **T2*p and Dp low** (Dp on a bound in 12–15 % of voxels). Full answer: `team05_notebook/process_data_team05.ipynb`, section 7b.

## 4. What the literature says
- MP-PCA fails on spatially correlated noise and PCA with an a-priori σ fixes it: Henriques et al. 2023, *Imaging Neuroscience* 1, doi:10.1162/imag_a_00049. Our scan shows the same: MP-PCA's own σ was ~3× too low.
- Self-supervised (J-invariant) denoisers such as Patch2Self assume spatially independent noise and degrade when it is correlated (Wu 2025, Replace2Self). This explains why our ML denoisers did not help here.
- Neither MP-PCA nor Patch2Self removes the noise floor, so a bias correction is needed (Xie 2026). Our "never correct twice" result and the test of denoising against IVIM f at low b were not found in our review (Q8): new.
- Register to the model prediction (Q7) is the common recommendation, but on our test a wrong-model prediction made it worse; registering to b0 with a residual test (Josh) was robust.

## 5. Limits
No ground truth on the real scan (errors come from the synthetic placenta); the synthetic noise model is our measurement-based approximation; b-vectors are rotated only in Josh's phantom pipeline (the model is direction-averaged); the literature review is AI-assisted and not yet fully human-checked.

## 6. Data use
Patient data and everything derived from it (synthetic sets, maps, figures) stay in `~/data`, never in this repository. Code only here.
