# Optional KMeans segmentation trial

Same final QC list as the baseline: 93/102 volumes retained.
The published threshold baseline is unchanged.

## Result

| Volume (mL) | Dice | Mean surface distance (mm) | HD95 (mm) |
|---:|---:|---:|---:|
| 1308.416 | 0.525 | 11.069 | 32.012 |

- Extra tissue: 800.6 mL.
- Missed placenta: 117.5 mL.
- Precision: 38.8%.
- Recall: 81.2%.

Overlap improves, but substantial oversegmentation remains.
This is an exploratory candidate, not an accepted placenta mask.
Reference-free stability checks have not yet been run for KMeans.
The existing qc_result.json applies to the MD threshold baseline only.

## Automatic method

- Input: the same precomputed s0, T2-ratio and MD maps, plus body.
- Keep bright voxels inside the eroded body, as in the baseline.
- RobustScaler, then KMeans with 4 clusters, n_init=10, random_state=0.
- Eligible cluster centers: T2 ratio 0.4-0.7 and positive MD.
- Target: T2 ratio 0.55; s0 and MD at the input candidates' medians.
- Select the eligible center nearest the target in scaled feature space.
- Apply the baseline opening, largest-component, closing and hole-filling steps.
- No expert mask, manual seed or manual cluster selection is used.
- The expert mask is used only for evaluation.

The exported function exactly reproduced the notebook trial mask.
This does not establish generalization to other scans.

## Files

- segment_kmeans.py: segment_kmeans(f, body, ...) returning a Boolean mask.
- comparison_kmeans.csv: baseline methods and the KMeans trial.
- Requires NumPy, SciPy and scikit-learn.
- Patient-derived figures remain local and are shared separately in Slack.
