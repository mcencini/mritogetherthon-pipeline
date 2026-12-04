# Nottingham: exploratory denoising and IVIM analysis

## Data and mask

- Single slice, 19 b-values, single TE (61.45 ms). Diffusion directions were already averaged in the supplied data.
- Working array shape: 256 × 256 × 1 × 19.
- The evaluation mask contains 405 voxels and follows the supplied image’s nonzero b=0 region, requiring finite signals across all measurements.
- This is a nonzero-signal support mask, not an independently verified anatomical placenta segmentation.
- The background is zero-filled, so it cannot provide an independent estimate of the original background noise level.
- The supplied header spacing is incorrect. The dataset documentation specifies 1.56 × 1.56 × 6 mm. Current figures use pixel coordinates; the header has not been corrected in this analysis.

## Denoising

MP-PCA was applied using DIPY with patch radius (2, 2, 0), SVD, and float64 calculations. These settings produced finite noise estimates for all masked voxels after an initial eigendecomposition-based attempt produced non-finite estimates.

The median MP-PCA-estimated sigma was approximately 2.846 in image intensity units. This is an algorithm-derived estimate, not an independent background measurement. Its accuracy has not been established.

Direction averaging, spatial noise correlation, and zero-filled background within boundary patches may affect MP-PCA assumptions. No additional noise-floor subtraction was performed. Background-calibrated genpca has not yet been evaluated.

## Fitting

Before and after denoising were fitted using the same settings.

### IVIM

Each voxel was normalised by its own b=0 signal from the corresponding dataset. Bounded least squares was used for:

S(b) = (1 − f) exp(−bD) + f exp(−bD*)

Here D* is the full decay coefficient of the fast component.

Bounds:
- f: 0–1
- D: 0.000001–0.005 mm²/s
- D*: 0.005–1.0 mm²/s

Voxel fits used a common starting point from the before-denoising mean-signal fit. Sensitivity to initialisation has not been systematically tested.

Single TE prevents T2* estimation.

### High-b ADC

ADC was estimated separately by fitting log(S) = intercept − b × ADC over b ≥ 200 s/mm², with a free intercept. Negative estimates were retained and flagged rather than clipped. This ADC differs from D estimated by the full IVIM model.

## Preliminary results and limitations

- All 405 IVIM fits reported convergence before and after denoising. Convergence does not establish parameter accuracy or uniqueness.
- Before and after denoising, 53/405 D* estimates (13.1%) were within 1% of the allowed parameter range from the upper bound. Treat these estimates cautiously.
- High-b ADC was negative in 16/405 voxels before and after denoising. These are fitting diagnostics, not physically negative diffusion.
- Median ADC: 0.0016112 before and 0.0016029 mm²/s after denoising.
- Visual map changes and mean-signal IVIM parameter changes were small. No improvement in estimation accuracy has been demonstrated because no ground truth is available.

## Saved outputs

- ivim_maps_before_after.png
- ivim_results.npz
- adc_maps_before_after.png
- adc_results.npz

Real-data outputs should remain outside the public code repository.