# Team 10: placenta diffusion MRI pipeline

`./run_pipeline.sh` runs everything, without anyone stepping in, in about a minute on one RTX 5090 workstation (the GPU is used by the
simulation only; it falls back to the CPU). Outputs go to `$OUT` (default `~/pipeline_out`): `sequence.seq`, `bvals`, `bvecs`, `raw.mrd`,
`dwi.nii.gz`, `adc.nii.gz`, `metrics.json` and the further maps. Screenshots of every step are in `figures/`.

| Stage | Developed by us | Code |
|---|---|---|
| sequence | yes | `day1/sequence/make_sequence.py` (the workshop's SE-EPI, extended to 10 b-values in one file) |
| simulation | yes | `day2/simulation/simulate.jl` (KomaMRI, headless) |
| reconstruction | yes | `day2/reconstruction/recon_numpy.py` (no BART: exact-trajectory least squares) |
| post-processing | yes | `day3/postprocess.py` |
| analysis | yes | `day4/analyze.py` (mono / IVIM / Gamma-mixed, BIC, flow analysis) |
| in vivo (optional) | yes | `day4/invivo_fits.py`, `day4/qc_without_tools.py` |

## 1. Sequence
Spin-echo EPI (Pulseq), TE 70 ms, 128 × 64, FOV 240 × 120 mm, partial Fourier 0.75 (48 lines), no navigators, one slice, TR 2 s.
Fourteen volumes in one file: b = 0, 10, 25, 50, 100, 200, 350, 500, 750, 1000 s/mm² with the usual two-lobe waveform, plus **four flow-compensated
volumes at b = 10, 25, 50, 100** (a bipolar pair on each side of the 180°, mirror-symmetric, so that the effective gradient is +,−,−,+ and its zeroth and
first moments are zero to machine precision, checked on the exported waveforms in `diffusion_waveforms.npz`). Diffusion alternates between x (readout) and y (phase
encoding). The low b-values are dense because the placenta signal falls very fast there (flow, IVIM); the high ones give the tissue diffusion.
Every line carries a `LIN` label, so that the raw data counters are `repetition` = volume and `kspace_encode_step_1` = line.

![sequence](figures/1_sequence.png)

## 2. Simulation (KomaMRI 0.15)
The 2D placenta phantom of the organisers (`ivs.phantom`: intervillous space with the periodic maternal flow, plus `outer.phantom`),
672 acquisitions (14 volumes × 48 lines). The peak signal falls with b.

![simulation](figures/2_simulation.png)

## 3. Reconstruction
BART is not installed in our environment, so each volume is reconstructed by regularised least squares (LSQR) against the exact k-space
trajectory of the sequence, which handles the ramp sampling, the bipolar readout and the partial Fourier (minimum-norm = zero filling).

![reconstruction](figures/3_reconstruction.png)

## 4. Post-processing
Translation-only motion correction (registered on edge maps, a shift is accepted only if it improves the correlation; none was needed for this
motion-free simulation) and joint non-local-means denoising over the volumes.

![post-processing](figures/4_postprocessing.png)

## 5. Analysis
`adc.nii.gz` is the mono-exponential ADC on b ≥ 200 s/mm² (flow-insensitive), in mm²/s. The classic models (IVIM f, D, D\*, Gamma-mixed, best model by BIC)
use the ten non-compensated volumes. The flow-compensated volumes add a flow analysis (`flow_*.nii.gz`): the signal recovered by compensation at equal b,
the loss that compensation does not remove, and a joint fit of a velocity-correlation model (OU velocity with a Gamma-distributed speed variance: τ, f, D, speed).
Median over 2754 voxels: ADC 0.06×10⁻³ mm²/s, IVIM f 0.75, D\* 0.47 mm²/s with D\* at its bound (1 mm²/s) in 48 % of the voxels.

![analysis](figures/5_analysis.png)

### Flow compensation, in the simulated placenta
In the phantom the ROI-mean signal falls to 0.39 of its b = 0 value at b = 10 with the usual waveform, but to 0.54 with the flow-compensated one, and the two curves
separate further with b (0.28 against 0.53 at b = 100): **compensating the first moment gives back the coherent part of the loss**, the part that no diffusion model
can explain. The rest, a 46 % loss at b = 10 that does not grow with b, is dephasing by velocity changes (a flow with finite correlation time) and by the fastest spins.

![flow](figures/7_flow_compensation.png)

*Check against the phantom's true flow (from `ivs.phantom`): rms velocity 7–14 mm/s per component, velocity autocorrelation 0.44 at 20 ms, i.e. τ ≈ 20–25 ms.
The joint fit gives τ ≈ 90 ms and rms speed ≈ 30 mm/s (fit RMSE 0.074 of S/S0): it has the right order of magnitude but overestimates both, because one correlation
time cannot describe a flow whose speed and correlation time vary together (τ = ℓ/v). The maps are therefore a qualitative flow indicator, not a calibrated measurement.*

## 6. In vivo placenta data (optional last step of `run_pipeline.sh`)
The same analysis ideas applied to the two in vivo datasets of the TogetherThon; the step runs when the data is present (`~/data/...` or `~/inVivo/...`) and is skipped otherwise.
The data is not in this repository (it is the organisers' download), so the jury sees the results below, not a rerun.

**Nottingham, one slice, 19 b-values up to 500 s/mm²** (`day4/invivo_fits.py`): mono-exponential, IVIM and Gamma-mixed fits in every voxel. IVIM is preferred (AIC) in 316 of 405 voxels
(Gamma 77, mono 12). The ROI-mean residual is 53.8 for the mono-exponential, 15.3 for IVIM. **D\* is at its bound (200×10⁻³ mm²/s) in 63–64 % of the voxels**: the signal drops 15 % between
b = 0 and b = 1, which no diffusion coefficient explains, the same behaviour as in the simulated flow above. D\* is therefore not identifiable with this protocol (b = 1, 3, 9 are the only low b-values).

![nottingham](figures/8_invivo_nottingham.png)

**Hannover, ZEBRA at 0.55 T, 12 b-values up to 1000 × 3 directions × 3 echo times** (the third protocol column, 117 / 161 / 205, behaves as TE: the b = 0 signal falls exponentially with it; to be
confirmed against the scanner protocol): T2\*–ADC and a two-compartment T2\*–IVIM model in the 9771 voxels of the experts' placenta mask, by least squares (`day4/invivo_fits.py`).
Medians over the mask (the maps below): T2\* 163 ms, one-compartment ADC 3.15×10⁻³ mm²/s, two-compartment f 0.44, D 1.7×10⁻³, D\* 21×10⁻³ mm²/s; the residual falls from 0.065 to 0.036 with the second compartment.
The Day 3 notebook (`day3/process-055T`), which fits a Rician likelihood at an assumed SNR of 20, gives T2\* 139 ms and ADC 4.4×10⁻³ mm²/s: **the absolute values depend on the objective and on the noise model**,
the conclusions (the second compartment is needed, ADC is inflated by perfusion) do not.

![hannover](figures/9_invivo_hannover_maps.png)

**Volume QC and segmentation of the Hannover scan** (`day4/qc_without_tools.py`; DTIPlayground, MRIQC and QSIRecon are not used): four faults were planted in a copy of the scan; checks that use only
the redundancy inside the scan (background noise, odd/even-slice motion, dropout against the b-neighbours of the same direction) found 3 of 4 with no false alarm (the b = 500 dropout lies under the
noise). The b = 120 shells are 10–20 % darker than their b-neighbours in two directions, a real anomaly of the scan. Segmentation from s0, the T2 ratio and MD/MSK maps: Dice 0.65 with the plain recipe
and 0.73 when its thresholds are tuned **against the experts' mask** (so optimistic); the mask is 44 % too large (901 against 625 ml) and the volume QC changes the Dice by less than 0.01. The segmentation is
not good enough to replace the experts' mask.

![qc](figures/10_invivo_volume_qc.png)
![segmentation](figures/11_invivo_segmentation.png)

## Theory: flow versus diffusion
IVIM's D\* is not a diffusion coefficient where blood flows. For a fixed gradient-waveform shape, `Λ = c(σ_v, τ)·b`, so **no set of b-values can separate
the blood speed σ_v from its velocity correlation time τ** (the Fisher information is exactly singular). Adding flow-compensated waveforms at the same
b-values makes both identifiable (built into the sequence above) (Cramér–Rao relative sd of τ ≈ 0.35 for τ = 30–100 ms at SNR 30). Derivation, table and limits in
[`theory/flow_vs_diffusion.md`](theory/flow_vs_diffusion.md); code in `theory/crlb_flow.py`.

![crlb](figures/6_flow_crlb.png)

## Limits
- The simulation has flow but no breathing or fetal motion, so the motion correction has nothing to correct.
- No navigators and no even/odd phase correction: the Koma readout has no gradient delay.
- The reconstruction replaces BART for speed of integration, not for quality; the image contains the phantom's spin granularity.

---

# MRI TogetherThon 2026: the pipeline

The open-source, end-to-end pipeline for placenta diffusion MRI that the
[MRI TogetherThon](https://mritogether.esmrmb.org/26m/) builds, from the
sequence to the analysis. This repository holds the contract of each stage
and every team's pipeline, in the team's pull request. The hands-on
notebooks and data are in the
[environment's repository](https://github.com/mcencini/mritogetherthon).

Everything runs in the TogetherThon's environment: set it up first, as that
repository explains.

## Stages

Every team builds the same five stages, one a day on days 1 to 4, and joins
them end to end on day 5. Each stage reads files by name from the stages before
it and writes files by name for the stages after it: its contract, in its
folder's README.

| Stage | Day | Reads | Writes |
|---|---|---|---|
| [`sequence`](stages/sequence) | 1 | | `sequence.seq`, `bvals`, `bvecs` |
| [`simulation`](stages/simulation) | 2 | `sequence.seq`, `bvals`, `bvecs`, a phantom | `raw.mrd` |
| [`reconstruction`](stages/reconstruction) | 2 | `raw.mrd`, `sequence.seq`, `bvals`, `bvecs` | `dwi.nii.gz` |
| [`postprocessing`](stages/postprocessing) | 3 | `dwi.nii.gz`, `bvals`, `bvecs` | `dwi.nii.gz` |
| [`analysis`](stages/analysis) | 4 | `dwi.nii.gz`, `bvals`, `bvecs` | `adc.nii.gz`, `metrics.json` |

The contracts are a draft until the speakers confirm them.

## Teams

Each team works in its own fork of this repository, in a folder for each day,
`day1` to `day4`, at its root, and sends its work as a pull request from the
fork's `main` to its own branch here, `team-NN`. The teams' pull requests never
meet. [Working as a team](https://github.com/mcencini/mritogetherthon/blob/main/docs/teams.md)
explains how a team sets it up.

Every team's work is public, in its pull request: a team that did not build a
stage takes another team's. In the environment, `team use 12 day2/simulation`
copies that folder of team 12's pull request to `~/team`, with a `SOURCE.md`
naming its authors.

## Final submission

By the end of day 5, each team's pull request to its branch, `team-NN`, is its
final pipeline. At its root:

- **`run_pipeline.sh`** runs the whole pipeline, from the sequence to the
  analysis, in the environment, without anyone stepping in. It may read the
  organisers' material from `~/material`, and downloads anything else from a
  public, permanent address.
- **`README.md`** shows a screenshot of the result of each step, for the
  organisers and the tutors to assess.

The pull request's description has a checklist: tick each stage your team
developed itself. A stage not ticked comes from another team, or from the
organisers' material; the README says which.

## Evaluation

The organisers and the tutors assess each pipeline from its README and its
code. Runtime and peak memory, measured by running `run_pipeline.sh`, break
ties. Every team may submit; only teams that developed all five stages
themselves qualify for the prizes.

## For organisers

Create the teams' branches once the teams are numbered, from the state of
`main` the TogetherThon starts from:

```bash
for n in $(seq -w 1 50); do git push origin main:refs/heads/team-$n; done
```

Teams are not given write access to this repository: they send pull requests
from their forks.

To measure a team's pipeline: *Actions → Profile → Run workflow*, with the
number of its pull request. It runs `run_pipeline.sh` in the environment, on the
same kind of GitHub runner for every team, and reports its exit status, wall
time and peak memory in the run's summary.
