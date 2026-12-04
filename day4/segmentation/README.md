# Day 4: exploratory placenta segmentation

## Status

Documented baseline on the Hannover scan.
Not accepted for downstream placenta-only measurements.

The current MD mask passes our provisional automatic checks
(segmentation_ok=True), despite reference Dice of 0.319.
Stability and geometric checks do not establish segmentation accuracy.

## Final QC

Excluded volumes, zero-based:
[4, 7, 10, 20, 52, 55, 58, 93, 95]

Retained: 93/102 volumes across all echo times.
Reference placenta volume: 625.344 mL.

The expert mask is used only for evaluation.
No expert mask or manually selected seed is used for segmentation.

## Final-QC results

| Method | Volume (mL) | Dice | Mean surface distance (mm) | HD95 (mm) |
|---|---:|---:|---:|---:|
| MD, range 0.003-0.006 | 620.992 | 0.319 | 7.810 | 20.785 |
| MSK, range 0.4-0.8 | 1554.496 | 0.502 | 14.071 | 56.851 |
| No diffusion map | 1982.080 | 0.455 | 20.199 | 65.238 |

Surface distances are symmetric and measured in physical millimetres.
HD95 is the 95th percentile of pooled bidirectional surface distances.

MD has a similar volume to the reference but poor overlap.
MSK has higher Dice but substantial oversegmentation.
No method is established as a reliable placenta mask.

## Additional trials

Lowering the MD lower bound to 0.002 mm^2/s:
- Volume: 1722.8 mL
- Dice: 0.504
- Mean surface distance: 16.43 mm
- HD95: 60.65 mm

Overlap increased, but oversegmentation and surface errors increased.

Sabian's suggested filter was tested by retaining only MSK-mask voxels
whose smoothed MD was 0.0013-0.0024 mm^2/s.
No additional cleanup was applied.

| Method | Volume (mL) | Dice | Mean surface distance (mm) | HD95 (mm) |
|---|---:|---:|---:|---:|
| MSK plus MD filter | 148.224 | 0.064 | 15.612 | 32.249 |

Extra tissue: 123.5 mL.
Missed placenta: 600.6 mL.
This filter was not selected.

These are exploratory comparisons on one scan, not independent validation.

## Segmentation function

segment.py exports segment(f, body, ...), returning a Boolean 3D mask.
Requires NumPy and SciPy. Feature reconstruction is not included.

Inputs:
- s0: smoothed b=0 signal at the shortest TE.
- t2_ratio: longest-TE b=0 signal divided by shortest-TE signal,
  using the smoothed signals.
- md: smoothed tensor MD, in mm^2/s.
- body: Boolean body mask on the same grid.

Preprocessing:
- Tensor MD uses the retained shortest-TE series, 117 ms.
- MD includes low b-values, with nonzero b-values from 20 upwards.
- MSK uses retained b=0 and b>=200 volumes at 117 ms.
- Gaussian smoothing sigma: 1 voxel, corresponding to 4 mm.
- MSK is clipped to [-3/7, 3] before smoothing.

Default segmentation:
- Erode body by 1 iteration.
- s0 threshold: 0.25 times its 95th percentile inside body.
- T2-ratio range: 0.4-0.7.
- MD range: 0.003-0.006 mm^2/s.
- Binary opening, largest connected component, closing, hole filling.
- Restrict the final mask to the eroded body.

For MSK, replace the md feature with smoothed MSK
and set md_range=(0.4, 0.8).

For no diffusion map, use a constant zero map
and disable range filtering with infinite bounds.

The team pipeline supports segment_fn=.
Matching feature definitions and preprocessing is necessary.

## Provisional acceptance rule

The reference-free rule requires:
- A nonempty mask.
- Exactly one 3D connected component.
- No voxels outside body.
- Body fraction between 0.01 and 0.50.
- Dice agreement >=0.80 with every comparison variant.

Final-QC MD-mask agreements:
- DTIPlayground default-QC MD: 0.821
- All volumes, no QC: 0.866
- Before added faults: 0.866

All checks passed. Body fraction: 0.0782.

However, reference overlap and visual review remain poor.
The rule can accept a stable but incorrect mask.
It is exploratory and not validated for automatic acceptance.
The team pipeline's acceptance rule is a separate implementation.

## Files

- segment.py: automatic candidate segmentation function.
- settings.json: parameters and final QC list.
- comparison.csv: three-method final-QC comparison.
- comparison_with_trial.csv: comparison including the rejected MD filter.
- qc_result.json: automatic checks and separate reference evaluation.
- README.md: methods, results, and limitations.

Patient-derived figures and scan arrays remain outside the repository.
Figures are shared separately in Slack.
