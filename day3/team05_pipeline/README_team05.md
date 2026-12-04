# Team 05 Day 3 pipeline (code only, no data)

## Setup
1. Put this folder at `~/team/day3/team05_pipeline/`, next to the organiser's `process-055T/`. `t5_core.py` imports its `helpers.py`.
2. Unzip your own organiser Hannover data so you have `~/data/zebra-placenta/scan/...`. The data must not go into `~/team` or onto GitHub.
3. Make the shared test sets. This takes about 1.5 minutes. The seeds are fixed, so everyone gets identical sets:
   ```
   cd ~/team/day3/team05_pipeline && python t5_shared.py make
   ```
   The sets are written to `~/data/zebra-placenta/team05_output/shared/`:
   - `snr20`, `snr10`: noise only.
   - `motion_snr20`: noise plus 12 moved volumes and 3 dropouts. Which volumes are listed in `info.json`. Don't let your method read that file.
   - `clean`: the noise-free truth.
   - `truth_2c`: the true f, T2*p, Dp, T2*t and Dt maps.
   - `grad.txt`: the gradient table (gx gy gz b TE).

## Score your method
Your method's output must be a 4D NIfTI with the same shape as the input (100×100×40×102):
```
python t5_shared.py score <your_output.nii.gz> --set motion_snr20 --label josh_<variant> [--keep keep.txt]
```
- If you reject volumes, pass `--keep keep.txt`: one line per volume, 1 = kept, 0 = rejected.
- Each run adds one row to `shared/scores.csv`. A run takes about 2 minutes.
- The main number is **`f_medAbsErr%`**, the median f error. Lower is better.
- Baseline (raw noisy SNR 20): f error 11.0%, ADC error 8.6%, T2* error 4.0%.

## Files
- `t5_core.py`: loading, the organiser TODOs (vol_index, signal models, fit_voxel, RSS/BIC) and a fast parallel 1-compartment / 2-compartment fit.
- `t5_synth.py`: builds the synthetic known-truth data and holds the scoring function.
- `t5_shared.py`: `make` and `score` commands.
- `t5_denoise.py`: MP-PCA, Patch2Self (DIPY) and a Patch2Self-MLP with a choice of activation.
- `t5_motion.py`: a classical baseline. It fits the model, predicts each volume, flags volumes by residual and signal drop, rigidly registers each volume to its prediction (SimpleITK), repeats twice, then rejects outliers.
- `t5_run.py`: runs the comparisons.
