# MRI TogetherThon 2026 · Team 18: a placenta diffusion MRI pipeline

Our end-to-end pipeline for placenta diffusion MRI, from the Pulseq sequence to the ADC map, built in the
[MRI TogetherThon](https://mritogether.esmrmb.org/26m/) environment. Each stage follows its contract in
[`stages/`](stages) and reads the files the stage before it wrote. **All five stages are Team 18's own code**,
built from the hands-on notebooks; none is taken from another team.

```bash
bash run_pipeline.sh          # in the TogetherThon environment, from the repository's root
```

It reads the organisers' placenta phantoms from `~/material/data/phantoms`; the organisers' material does not carry
them, so when they are missing the script downloads them (340 MB, with a size check) from the organisers' Zenodo
record, as it does `phantom-utils` (fetal kicks) the first time. Nothing else is needed.

| Step | Day | Our code | Writes |
|---|---|---|---|
| 1 Sequence | 1 | [`day1/sequence/make_sequence.py`](day1/sequence/make_sequence.py) | `sequence.seq`, `bvals`, `bvecs` |
| 2 Simulation | 2 | [`day2/simulation/simulate_stage.jl`](day2/simulation/simulate_stage.jl) | `raw.mrd` |
| 3 Reconstruction | 2 | [`day2/reconstruction/recon_stage.py`](day2/reconstruction/recon_stage.py) + [`export_stage.jl`](day2/reconstruction/export_stage.jl) | `dwi.nii.gz` |
| 4 Post-processing | 3 | [`day3/postprocessing/postprocess_stage.py`](day3/postprocessing/postprocess_stage.py) | `dwi.nii.gz`, motion-corrected |
| 5 Analysis | 4 | [`day4/analysis/analysis_stage.py`](day4/analysis/analysis_stage.py) | `adc.nii.gz`, `metrics.json`; with enough b-values the IVIM maps `f.nii.gz`, `dstar.nii.gz`, `d.nii.gz` |
| Contract check | 5 | [`tests/check_contracts.py`](tests/check_contracts.py) | reads every stage's files back, against `stages/` |

Each stage writes into its own `output/` folder, and can also run on its own (`python3 <stage> [IN [OUT]]`,
`julia <stage> [IN [OUT]]`).

**Runtime**: see "Day 5 · run the way the organisers will" below (1182 s on a fresh clone of this repository with an
empty home folder, 456 s of it downloading the phantoms from Zenodo and about 650 s the simulation of the eight
volumes; 713 s and 724 s with the phantoms already in place; the container peaks at 2.9 to 3.8 GB).

## 1 · Sequence

A spin-echo EPI from our filled-in day 1 level 1 notebook: TE 47 ms, TR 8 s, 128 × 64 matrix with 48 of the
64 lines (partial Fourier 0.75), ramp sampling, one 3 mm slice, diffusion along x. **Eight b-values, chosen with
TADRED** in our filled-in day 1 protocol notebook
([`day1/placenta_b_optimisation_team18.ipynb`](day1/placenta_b_optimisation_team18.ipynb),
[page](day1/placenta_b_optimisation_team18.html)):

| b (s/mm²) | 0 | 5, 20, 50, 70 | 200, 250, 600 |
|---|---|---|---|
| for | S0; the reference of the reconstruction and the motion correction | the blood signal: IVIM f, D\* | the tissue: D and the ADC |

- **Candidates**: 16 b-values our sequence can play, 0–600 s/mm² (at TE 47 ms the level 1 gradient limit of 90 mT/m
  reaches 608), taken from the organisers' two placenta protocols (day 3 and day 4 data).
- **Choice**: TADRED, with the organisers' settings, trained on 5000 simulated placenta voxels (IVIM f 0.05–0.5,
  D\* 0.01–0.1, D 0.5–3 × 10⁻³ mm²/s, SNR 30), kept 7 of the 15 b > 0; b = 0 is always acquired. The choice meets our
  analysis stage's IVIM condition (four b-values between 0 and 200, two at or above).
- **Check**, on 1000 fresh voxels with our analysis stage's own fit: mean IVIM error 0.66 of each parameter's range,
  against 0.73 for the evenly spaced 0, 5, 100, …, 600, a median of 0.92 for random sets (best 0.68), and 0.48 for all
  16; the evenly spaced set, with more high b-values, estimates D better (0.35 against 0.46 × 10⁻³ mm²/s).

The b = 0 volume is our b = 0 export; every other volume is our b = 500 export with its two diffusion gradients
scaled by √(b/500), the level 1 notebook's own rule (same timing, b ∝ G²). The stage joins the eight volumes into
one `sequence.seq` and labels every readout with its volume (`REP`) and k-space line (`LIN`), so that the
simulation writes the counters the contract asks for; it checks the k-space, the timing, the labels and each
volume's b-value, measured on the written file from its diffusion gradients (Stejskal–Tanner).

![Sequence](docs/1_sequence.png)

## 2 · Simulation

KomaMRI on the organisers' 2D placenta phantom (intervillous space and outer tissue), with the maternal blood
flow, the mother's breathing and the fetal kicks. The acquisition starts at the peak of the second kick, so the
eight volumes, one TR (8 s) apart, see the placenta in different places, as in a real scan. One acquisition per k-space
line; `idx.repetition` is the volume and `idx.kspace_encode_step_1` the line.

![Simulation](docs/2_simulation.png)

## 3 · Reconstruction

The day 2 reconstruction (Lyu pipeline) on our own echoes: the readout delay and the even–odd phase error are
fitted on the b = 0 volume by minimum image entropy and applied to every volume, the ramp samples are regridded
onto the Cartesian kx grid, and the partial Fourier is filled with zeros, as the contract asks. Without the fit,
a 3 µs hardware delay leaves N/2 ghosts at 86 % of the signal; with it, 4 %. As b rises, the flow jets of the
spiral arteries darken (to 38 % of their b = 0 signal at b = 600, median): the blood's pseudo-diffusion.

![Reconstruction](docs/3_reconstruction.png)

## 4 · Post-processing

Motion correction, with the tools of the day 3 hands-on: a rigid shift from the phase cross-correlation (the
breathing), then TV-L1 optical flow between the filled, smoothed outlines of the placenta (the kicks). Outlines
rather than intensities, because the diffusion weighting darkens the flow jets, which optical flow on intensities
takes for motion. Checked against the phantom's true motion
([`check_moco.py`](day3/postprocessing/check_moco.py), which compares the first two volumes, one TR apart): the
b = 5 volume sits 6.41 mm from the b = 0 volume on average, 0.77 mm after correction (on our earlier two-volume run,
the b = 500 volume at the same instant: 0.69 mm). No denoising: the simulation is noise-free.

![Post-processing](docs/4_postprocessing.png)

## 5 · Analysis

The ADC map, the IVIM maps and the image quality metrics. With our eight b-values the stage fits a
mono-exponential ADC over b ≥ 200 s/mm² (200, 250, 600), tries a PCA denoising across the b-values (it keeps all 8
components: the simulation is noise-free), and, with four b-values between 0 and 200, fits IVIM maps (f, D\*, D)
with a segmented fit. `metrics.json` holds the noise level (from the background, or from neighbouring voxels when
the background is blank), the SNR and the N/2 ghost-to-signal ratio at each b-value, the ADC's median and spread,
and the IVIM medians.

What the maps mean in this phantom, whose tissue has no Brownian diffusion (object voxels split by their own
b = 600 / b = 0 signal):

| Voxels | S / S0 at b = 5, 20, 50, 70, 200, 250, 600 (median) | ADC (10⁻³ mm²/s) | IVIM f | IVIM D\* (mm²/s) |
|---|---|---|---|---|
| flow jets (S600 / S0 < 0.8): 603, 24 % | 0.93, 0.87, 0.81, 0.75, 0.58, 0.55, 0.38 | 0.71 | 0.40 | 0.046; at a bound of the fit in 43 % |
| the rest: 1 870 | 1.00 to 1.02 | 0.00 | 0.002 | undefined (f ≈ 0) |

The ADC is near zero in the tissue (median over the object 1.4 × 10⁻⁵ mm²/s), as it should be, and the f map
shows where the blood flows. D\* and D are not what IVIM means by them here: the jets keep losing signal above
b = 200 (0.58 to 0.38), from the flowing blood's dephasing rather than from diffusion, so D (0.69 × 10⁻³ mm²/s in
the jets) measures that dephasing, and the object-wide D\* median in `metrics.json` (0.66) comes from tissue voxels
whose D\* is undefined. On the day 3 placenta data (19 b-values, converted to the contract's format outside this
repository) the same stage gives ADC 0.0016 mm²/s and IVIM f 0.41.

![Analysis](docs/5_analysis.png)

## Day 4 · QC and segmentation (hands-on, on the shared scan, outside the pipeline)

The hands-on notebook of day 4, filled in with our answers and two go-further cells: [`day4/qc-segmentation/qc_segmentation_team18.ipynb`](day4/qc-segmentation/qc_segmentation_team18.ipynb)
(no images of the scan in it; the shared scan is the organisers', so it is not run by `run_pipeline.sh`). The
rules are fully automatic: the experts' mask is used only to evaluate, never to choose a threshold.

| What | Result |
|---|---|
| Volumes flagged by DTIPlayground | default settings: 3 of the 4 damaged volumes, plus 20 intact ones; tuned: 2 of 4 (4 dropout, 58 motion; missed 79, a dropout, and 20, the noisy volume), plus 6 intact ones (4 / 2 / 2 on TE117 / 161 / 205) |
| Noisy volume found from the background (new, no false alarm) | volume 20: background sigma 4.37 x its shell, robust z 337; 40 of 40 random seeds caught; with the tuned QC, 3 of the 4 damaged volumes |
| `segment` (ranges read off the maps) | 12 086 voxels = 774 ml, one piece; Dice 0.618 against the experts' 625 ml, MSD 6.5 mm, HD95 16.5 mm |
| `segment_v2` (ranges re-estimated on the scan + MSK, an additional mask) | 711 ml; worst-case stability 0.832 to 0.861; Dice 0.634, MSD 6.0 mm, HD95 15.0 mm (for information) |
| Stability of `segment` (other MD, no QC, smoothing, parameters) | Dice 0.965 (DTIPlayground MD) and 0.898 (no QC) |
| What the QC changed | mask 939 to 774 ml; dropping the same volumes from the undamaged copy gives the same mask (Dice 1.000), dropping only the intact b1000 volumes 93 and 95 gives 752 ml: the choice of volumes moves the mask, not the faults |
| MSK instead of MD | 754 ml, Dice 0.649; no diffusion map 1 275 ml, Dice 0.556 |

![Noise outside the body, every volume](docs/day4_noise_qc.png)

Two cautions we measured: the stability check cannot see a stable but wrong mask (a shifted t2 range gives Dice 0.134 and
still passes), and dipy's MSDKI rounds the b-values to the nearest 100 (b750 becomes 800; use `bmag=0` for a
low-b protocol).

## How each stage was checked

| Stage | How we checked it | Number |
|---|---|---|
| 1 Sequence | the stage reads back its k-space, timing and labels, and measures each volume's b-value from its diffusion gradients; `check_contracts.py` checks `bvals` / `bvecs` (unit directions, one per volume) | 8 volumes, 48 lines each, first ADC at 0.037 s, 8.037 s, …, 56.037 s; b from the gradients 0.0, 5.0, …, 600.0 s/mm² |
| 2 Simulation | every volume holds every line once, `idx.repetition` from 0 | 384 acquisitions = 8 volumes x 48 lines |
| 3 Reconstruction | N/2 ghosts with and without the fitted readout delay | ghost 86 % to 4 % of the signal |
| 4 Post-processing | against the phantom's true motion ([`check_moco.py`](day3/postprocessing/check_moco.py)), on the first two volumes | 6.41 mm to 0.77 mm (b = 5; b = 500 on the two-volume run: 0.69 mm) |
| 5 Analysis | finite, same grid as `dwi.nii.gz`, ADC in mm2/s with NaN where there is no fit; a noise-free phantom gives near-zero tissue ADC, as it should, and IVIM f only where the blood flows | ADC median 1.4e-5 mm2/s; IVIM f 0.40 in the flow jets, 0.002 elsewhere; ghost-to-signal 0.029 at b = 600 |
| Whole pipeline | `bash run_pipeline.sh` ends with `tests/check_contracts.py --strict`: any file that breaks its stage's contract makes the pipeline exit 1 | 26 checks, all passed |

The filled hands-on notebooks are in the repository, each with an `.html` page next to it
([day 1 level 1](day1/pulseq/notebooks/level1_beginner_team18.html), [day 1 protocol (TADRED)](day1/placenta_b_optimisation_team18.html), [day 3 motion](day3/moco-phantom/moco_phantom_team18.html),
[day 3 process](day3/process-055T/process_data_team18.html), [day 3 IVIM](day3/ivim-denoise-fit/ivim_denoise_fit_team18.html),
[day 4 QC and segmentation](day4/qc-segmentation/qc_segmentation_team18.html)).

## Day 5 · run the way the organisers will

We ran `run_pipeline.sh` as the Profile workflow does: a fresh clone, an empty home folder, `sync-material`, the
runner's user and `--entrypoint bash` on the `:latest` image. The first try stopped at stage 2 (the phantoms were not in
`~/material`), which is why the script now downloads them; one of our test downloads then lost its Zenodo
connection after 45 min, which is why it now retries and resumes a dropped or stalled download. The first row is
the final check of the submitted code: a fresh clone of this repository's `main` from GitHub, without the phantoms.
For the other two, we copied the phantoms into the clone beforehand and the script skipped the download.

| Exit status | Wall time | Peak memory | In it |
|---|---|---|---|
| 0 | 1182 s | 3.8 GB (the container's `memory.peak`) | the final check, `main` at e154d6b: phantom download 456 s (Zenodo, about 0.75 MB/s to our machine), sequence 6 s, simulation 649 s, reconstruction 26 s, post-processing 3 s, analysis 40 s, contract check 2 s (26 checks passed) |
| 0 | 713 s | 3.8 GB | sequence 7 s, simulation 629 s (eight volumes), reconstruction 30 s, post-processing 4 s, analysis 39 s, contract check 5 s (26 checks passed) |
| 0 | 724 s | 2.9 GB | a second run, with the download fix: sequence 6 s, simulation 642 s, reconstruction 28 s, post-processing 2 s, analysis 43 s, contract check 2 s (26 checks passed; same `metrics.json`) |

## What is where

- `day1` to `day4`: our code for each stage, its output, and the hands-on notebooks we filled in
  (`day1/pulseq/notebooks/level1_beginner_team18.ipynb`, `day1/placenta_b_optimisation_team18.ipynb` (TADRED, the
  b-values), `day3/moco-phantom/moco_phantom_team18.ipynb`,
  `day3/process-055T/process_data_team18.ipynb`, `day3/ivim-denoise-fit/ivim_denoise_fit_team18.ipynb`, the last two
  without the images of the shared scan; day 4:
  `day4/qc-segmentation/qc_segmentation_team18.ipynb`). Next to each filled notebook is an `.html` page of it,
  to read in a browser.
- `day2/simulation/tasks_1_2_simulate.jl`, `task_4_hw_delay.jl` and `day2/reconstruction/recon_team18.py`: the
  day 2 tasks (two phantom configurations × two b-values, a 3 µs hardware delay and its N/2 ghosts).
- `docs/make_figures.py` draws the figures above from the stages' outputs, after `run_pipeline.sh`.

## Limits

- The phantom has no Brownian diffusion, so the ADC of the tissue is near zero; a tissue diffusivity in the
  phantom would give a realistic one.
- The simulation is noise-free: `noise_sigma` measures the reconstruction's background, not thermal noise.
- TADRED chose the eight b-values for a placenta-like IVIM model with noise (SNR 30); the phantom has neither
  Brownian diffusion nor noise, so in it the IVIM maps mean little beyond f marking the flow jets. The choice among
  neighbouring b-values is not unique: with twice the training voxels TADRED changes 2 of the 7.
