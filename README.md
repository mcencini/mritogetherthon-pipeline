# Team 13 · Placenta diffusion MRI pipeline

Run from the TogetherThon environment with `bash run_pipeline.sh`. The runner creates
`outputs/final` by default. Pass an output directory as the first argument to write
elsewhere. It uses the organiser phantom files from `~/material/data/phantoms` when
available and downloads missing files from [the workshop’s Zenodo record](https://zenodo.org/records/24591782).
It uses the environment’s Python packages and Julia project at `/opt/julia/env`.

## Final results

### 1. Sequence

The team’s [multi-b spin-echo EPI design](day1/pulseq/level2_advanced.py) runs at TE 56 ms
and TR 2 s. The protocol is a single 3 mm slice with a 128 × 64 matrix, 6/8 partial
Fourier, and b-values of 0, 0, 50, 200 and 500 s/mm² along readout. The pipeline
variant acquires imaging echoes only. It writes `sequence.seq`, `bvals` and `bvecs`.

![Pulseq readout and ADC trajectory](figures/final/sequence.png)

### 2. Simulation

The team’s [Day 2 simulation](day2/simulation/day2_dwi_epi_simulation.ipynb) is run
headlessly with KomaMRI. It combines the organisers’ outer tissue with the flowing
intervillous-space phantom and recentres it along y. The ISMRMRD output `raw.mrd`
contains 48 imaging lines per volume, with zero-based volume and line counters.

![Raw EPI echo magnitudes at b = 0 and b = 500](figures/final/simulation.png)

### 3. Reconstruction

Based on the [organisers’ Day 2 reconstruction routines](day2/reconstruction/epi_recon.py).
A stage adapter reads the raw counters, uses the Pulseq ADC trajectory to regrid
alternating readouts, zero fills missing phase-encode lines and applies a centred
inverse FFT. It writes magnitude `dwi.nii.gz` in b-table order.

![Reconstructed b = 0 and b = 500 volumes](figures/final/reconstruction.png)

### 4. Post-processing

Adapted from the team’s [motion correction](day3/moco-phantom/moco_phantom.ipynb)
and [denoising](day3/ivim-denoise-fit/ivim_denoise_fit.ipynb) exercises. Phase correlation
proposes a translation to the first b = 0 image. A shift is accepted if it is
0.25–3 pixels and lowers the normalised foreground residual by more than 5%.
Foreground Gaussian smoothing excludes background samples. This run uses the
flow-only phantom, so there is no imposed bulk breathing or kick motion. The
stage writes corrected `dwi.nii.gz` with the original diffusion directions.

![Before and after post-processing with the difference image](figures/final/postprocessing.png)

### 5. Analysis

Based on the team’s [mono-exponential ADC work](day1/placenta_b_optimisation.ipynb)
and [diffusion fitting exercise](day3/ivim-denoise-fit/ivim_denoise_fit.ipynb).
A bounded nonlinear least-squares fit estimates directional ADC in the
foreground. It writes `adc.nii.gz` in mm²/s with NaN outside the fitted region,
and `metrics.json` with fit coverage, residual and attenuation summaries.
These outputs describe a single simulated slice and one diffusion direction.

![Directional ADC map and mean diffusion signal](figures/final/analysis.png)

## Progress

### Day 1: sequence ([`day1/pulseq/level2_advanced.py`](day1/pulseq/level2_advanced.py))

Diffusion-weighted spin-echo EPI built with pypulseq, milestones 1–4 pass `check_seq.py`:

- **EPI readout:** the ADC is sized over the ADC window (flat top + sampled ramp parts) instead
  of the whole RO trapezoid, so the phase-encoding half blips stay outside the ADC.
  Readout bandwidth 1920 Hz/pixel, ADC window on the 10 µs gradient raster, so each line
  covers the full kx range.
- **TE/TR timing:** the navigator duration (`dNav`) is now included in the TE and TR calculation.
- **Multiple b-values:** `b_values` takes a list; `diffGrads[i]` holds the diffusion gradients
  for the i-th sorted b-value, all with the timing of the largest b (same TE), and b = 0 gets
  a delay of the same length. The sequence loops over the b-values (label `ECO` = b index).
  Milestones 5 and 6 (up to 16 b-values, b ≤ 2000 s/mm², TE 56 ms) build the sequence,
  but `check_seq.py` still assumes a single b-value per run and reports failures there.

**Refocusing pulse:** sinc vs. SLR 180°: pulse shape, Bloch-simulated profiles and the
resulting spin-echo slice profile.

![Refocusing pulses](day1/pulseq/figures/Refocusing_pulses_fig1.png)

**Sequence diagram of one slice:** 90° excitation, navigator echoes, 180° refocusing with
crushers, then the blipped EPI echo train with ramp sampling.

![Spin-echo EPI sequence diagram](day1/pulseq/figures/SE_EPI_fig1.png)

**k-space:** kx and ky at the ADC samples (ky steps only between lines) and the
k-space trajectory with partial Fourier.

![k-space trajectory](day1/pulseq/figures/SE_EPI_fig4.png)

### Day 1: b-value optimisation ([`day1/placenta_b_optimisation.ipynb`](day1/placenta_b_optimisation.ipynb))

- **Signals:** the ADC model and Rician noise simulate 5000 voxels at our 16 b-values.
- **Baseline fit:** `fit_adc` is a vectorised non-linear least-squares fit of
  S = S0·exp(−bD), with the same results as `curve_fit` per voxel but about 80× faster.
  With all b-values at SNR 30: RMSE ≈ 8·10⁻⁵ mm²/s, correlation 0.995.
- **Protocol plot:** `plot_protocols` shows the full protocol against the b-values
  TADRED selects (and random or evenly spaced subsets) on one b-axis.
- **Next:** run TADRED, then compare its subset with random and evenly spaced subsets.
