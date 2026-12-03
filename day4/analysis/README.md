# Analysis (day 4)

`analyse.py` fits the diffusion parameters and measures image quality, as the
[`stages/analysis`](../../stages/analysis) contract asks.

```sh
python analyse.py                      # reads ../../day3/postprocessing/results, writes results/
python analyse.py --in-dir DIR --out-dir DIR
```

| Writes | |
|---|---|
| `adc.nii.gz` | ADC (mm²/s), mono-exponential, b ≤ 1000; NaN outside the mask or where the fit failed; noise-driven negative values set to 0 |
| `ivim_f.nii.gz`, `ivim_d.nii.gz`, `s0.nii.gz` | segmented IVIM: perfusion fraction and tissue diffusivity (from b ≥ 200), and the fitted S0 |
| `metrics.json` | SNR of b = 0, N/2 ghost-to-signal ratio, b = 0 repeatability, fit summaries, max motion (if the day-3 stage wrote `motion.tsv`) |
| `qc.png` | mask, ADC and f maps, mean signal decay with fits |

On the day-2 phantom, the decay comes almost only from the flowing blood in the
intervillous space (the static tissue barely decays), so ADC and f are high in
the lobules and near zero elsewhere.
