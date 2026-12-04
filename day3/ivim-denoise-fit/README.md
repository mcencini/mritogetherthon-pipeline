## Placenta diffusion: noise, denoising and parameter mapping

One anonymised 2D slice of placental diffusion MRI (19 b-values up to 500 s/mm²,
one echo time, directions averaged): look at the data, estimate its noise and denoise
it, then fit the mono-exponential and IVIM signal equations and map the parameters.

### In the environment

1. **The data** is downloaded separately. Unpack it in `~/data/placenta-dwi`, outside
   `~/team` (elsewhere, set `DATA_DIR` in the notebook's first cell).
2. **The notebook.** Open `ivim_denoise_fit.ipynb` in your team's copy,
   `~/team/day3/ivim-denoise-fit`, in the *Python 3* kernel. It says what to find out,
   and you decide how.

Everything it needs is in the environment.

## Completed denoising and IVIM run

Open `ivim_denoise_fit_completed.ipynb` for the fully executed version. Reusable algorithms are in `denoise_fit_helpers.py`. The completed setup uses `../Nottingham` if present, then `~/data/day3/Nottingham`. Results are in `../results/Nottingham`.

Both Gaussian and non-local-means denoising operate spatially within the mask and keep the b-value axis separate. Noise is estimated inside tissue because background is zeroed. The 405 voxels are fitted on raw and both denoised datasets with segmented high-b initialisation and constrained joint IVIM refinement. All fits converged. Tissue-derived noise estimates are proxies; no ground truth exists for this real slice, so parameter changes are not accuracy measurements.

## Day 2 phantom joint NLM

Section 5 of [the executed notebook](ivim_denoise_fit_completed.ipynb) uses the original
five-slice [flow-only reconstruction](inputs/flow_only) from commit
[`b393484`](https://github.com/qiyuan04/mritogetherthon-pipeline/commit/b393484aca0407d64fafcc93bf0069080342ac0c)
and the existing [selective motion-correction outputs](../results/day2_dwi_selective_moco).
Joint NLM uses a shared noise scale estimated from the two b0 repeats and spatial weights
shared across all seven volumes.

Run from the repository root with:

```sh
python day3/ivim-denoise-fit/day2_phantom_denoise.py
```

The [results folder](../results/day2_dwi_denoise) contains the denoised NIfTIs, gradient tables,
diagnostic figures, and per-volume metrics.
