# Day 4 — Image quality and directional ADC

## Team pipeline

Run the fitter in the TogetherThon environment from the repository root:

```bash
python day4/fit_adc.py --input-dir PATH_TO_DAY3_OUTPUT --output-dir PATH_TO_DAY4_OUTPUT
```

The input folder contains the corrected DWI as `dwi.nii.gz`, with its matching `bvals` and `bvecs`. The fitter checks the volume counts and x-axis encoding, then fits `S = S0 exp(-b ADCx)` in signal space using both baseline volumes.

- `adc.nii.gz` uses the DWI voxel grid and units of mm²/s. Voxels outside the fit are NaN.
- `metrics.json` reports coverage, residuals, estimates at the fit bounds and ADC sensitivity to leaving out one nonzero b-value. The default fit mask is 20% of the 99th percentile of positive mean b = 0 signal. It is a signal mask.

The team data are simulated with a 2D placenta phantom and one diffusion axis. The ADC map describes apparent attenuation along x. It does not provide a full diffusion tensor or independently known tissue diffusivity. The [Day 5 example results](results) use the continuous flow-plus-breathing protocol.

## Hannover tutorial

Open [the QC and segmentation notebook](qc-segmentation/qc_segmentation.ipynb) in TogetherThon. Set its input location to the unpacked workshop Hannover ZEBRA teaching scan. The notebook retains the team's original QC thresholds and segmentation function, completes their evaluation, and saves the optional candidate separately.

On the same teaching scan, the teammate MD mask scored Dice 0.625 and HD95 20.0 mm. The optional candidate uses a conservative seed and expands it by one feature-gated voxel. It scored Dice 0.707 and HD95 12.0 mm. The reference volume was 625 mL, compared with 824 mL and 683 mL for the two estimates. The candidate settings were chosen on this scan, so those scores are in-sample. The Hannover segmentation is a tutorial exercise; the single-TE team acquisition uses the signal mask above.
