# Post-processing (day 3)

`postprocess.py` corrects the reconstructed images for motion, as the
[`stages/postprocessing`](../../stages/postprocessing) contract asks.

```sh
python postprocess.py                  # reads ../../day2/reconstruction/results, writes results/
python postprocess.py --in-dir DIR --out-dir DIR [--denoise]
```

1. **Target:** the b = 0 volumes, aligned to the first and averaged.
2. **Rigid:** every volume is shifted onto the target (phase cross-correlation, sub-voxel). This handles the breathing.
3. **Non-rigid, only where needed:** a volume whose residual after step 2 is clearly above that of its neighbours in b (local motion, e.g. a kick) is corrected with TV-L1 optical flow. The residual is compared with neighbours in b, not one fixed level, because the contrast changes with b.
4. **Denoising (optional, `--denoise`):** MP-PCA. Off by default: on the phantom it changes the images by about 1 %.

Translations and in-plane warps do not rotate the diffusion directions, so `bvals` and `bvecs` are copied unchanged.

| Writes | |
|---|---|
| `dwi.nii.gz`, `bvals`, `bvecs` | the corrected images, same grid and volume order |
| `motion.tsv` | estimated motion and residuals per volume, and which volumes went non-rigid |
| `qc.png` | a column of voxels across volumes before and after, mean images, motion and residuals |

On the team's day-2 images: breathing up to 5.25 mm along y, corrected rigidly; no volume needed non-rigid correction.
