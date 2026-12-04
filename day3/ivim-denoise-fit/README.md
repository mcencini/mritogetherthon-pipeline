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
