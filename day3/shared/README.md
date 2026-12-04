# Shared Day 3 simulation data

Source: flow_only_dummy_trs, commit a0e6f88d60ce9c579cea244f75db9c96246d0053.
Shape: 64 x 64 x 1 x 52. Matching bvals and bvecs are included.

Mask: mean b0 > 10% of its maximum; 696 voxels.
Rician noise: sqrt((truth + sigma*n1)^2 + (sigma*n2)^2).
n1 and n2 are independent standard-normal arrays.
NumPy default_rng seed: 42. The same noise pattern is reused at both SNRs.
Sigma: mean b0 in mask / SNR.
SNR 20: sigma approximately 1.510229.
SNR 10: sigma approximately 3.020459.

score.py supports command-line NRMSE and single-slice masked SSIM scoring.
Validated against the clean reference and both noisy datasets.
IVIM error scoring is not yet implemented.

Run from the repository root:

```bash
python day3/shared/score.py \
  --input day3/shared/noisy_snr20.nii.gz \
  --truth day3/shared/truth.nii.gz \
  --mask day3/shared/mask.nii.gz \
  --bvals day3/shared/bvals
```
SSIM uses a 7-pixel window, the reference range per volume, and averages
the local SSIM map within the mask.
NRMSE is sqrt(sum(error^2) / sum(truth^2)) within the mask.

Unprocessed noisy-data baselines:
SNR 20: NRMSE 0.047872; b<=200 NRMSE 0.046573; mean SSIM 0.985526.
SNR 10: NRMSE 0.095323; b<=200 NRMSE 0.092871; mean SSIM 0.945427.

IVIM scoring is pending agreement on handling unreliable reference fits.
