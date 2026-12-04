# MRI TogetherThon — Team 03

## Run the pipeline

In the TogetherThon environment, run from the team repository:

```bash
cd ~/team
bash run_pipeline.sh
```

Results are written to `output/`. A default run overwrites any existing contents of that folder. To preserve previous results, run `bash run_pipeline.sh path/to/new-output` with a different empty folder. The default simulation includes flow, breathing and kicks. The phantom files are read from the organisers' material or downloaded if absent.

| Stage | Script called | Result in the run directory |
|---|---|---|
| Sequence | `day1/export_sequence.py` | `sequence/sequence.seq`, `sequence/bvals`, `sequence/bvecs` |
| Simulation | `day2/simulation/simulate_dwi.jl` | `simulation/raw.mrd` |
| Reconstruction | `day2/reconstruction/export_raw_to_koma.jl`, `day2/reconstruction/reconstruct_dwi.py` | `recon/all_motion/dwi.nii.gz` |
| Motion correction | `day3/day2-motion-correction/moco.py` | `postprocessing/corrected.nii.gz` |
| Denoising | `day3/ivim-denoise-fit/denoise.py` | `postprocessing/denoised/dwi.nii.gz` |
| Analysis | `day4/fit_adc.py` | `analysis/adc.nii.gz`, `analysis/metrics.json` |

## 1. Sequence

### Design choices

We use single-shot spin-echo EPI with x-direction diffusion encoding to estimate directional ADC. A 5 ms SLR refocusing pulse provides a flatter profile than the sinc alternative while keeping peak B1 below 20 µT; a wider refocusing slice improves coverage of the excited slice. Ramp sampling and 6/8 partial Fourier shorten the readout, while three navigators support ghost correction. We simulate one slice at z = 0 to match the 2D phantom and reduce unnecessary computation, retaining support for 1–5 slices.

### B-value selection

We started with a densely sampled candidate protocol of 22 b-values from 0 to 2000 s/mm². Using the supplied TADRED optimiser and simulated diffusion signals, we explored smaller protocols intended to retain information relevant to ADC estimation. We selected seven acquisitions: **0, 5, 200, 500, 600, 700 and 1100 s/mm²**, balancing protocol coverage with a shorter acquisition and simulation time.

### Protocol

| Parameter | Current choice |
|---|---|
| Field of view | 240 × 120 mm |
| Reconstruction matrix | 128 × 64 |
| Nominal in-plane pixel size | 1.875 × 1.875 mm |
| Slice thickness / simulation slice count | 3 mm / 1 |
| Diffusion direction | x; b-vector (1, 0, 0) for nonzero b-values |
| Final b-values (s/mm²) | 0, 5, 200, 500, 600, 700, 1100 |
| TE | 52.92 ms (minimum common TE on the 20 µs search grid) |
| TR | 8 s per volume |
| Gradient / slew limits | 90 mT/m / 130 T/m/s |

We keep the same TE across b-values so that changing diffusion weighting does not also change TE-dependent signal weighting. The exporter searches for the minimum common TE that reaches the maximum b-value within the gradient and timing limits. Seven volumes at TR = 8 s give a total sequence duration of 56 s.

### Export and validation

The exporter writes a combined `sequence.seq`, matching `bvals` and `bvecs`, and individual sequence files for inspection. `REP`, `SLC` and `NAV` labels preserve volume, slice and navigator identity downstream. The ideal sequence remains the reconstruction reference; the optional hardware timing error is introduced separately during simulation.

We check event timing, gradient limits, k-space coverage, echo timing, waveform-derived diffusion weighting and acquisition labels. The selected seven-volume, single-slice sequence passed these checks.

![1. Sequence, b = 500 s/mm²: readout and diffusion gradient](readme_figures/sequence_b500.png)

*Readout-axis gradient for a single-slice b = 500 s/mm² acquisition; TE = 52.92 ms. The early oscillations are navigator readouts, followed by diffusion gradients and the EPI imaging train.*

## 2. Simulation

We use KomaMRI to simulate the complete sequence continuously on the supplied placenta phantom, combining blood flow, breathing and three localised fetal kicks. A continuous motion clock preserves the evolution of motion across diffusion volumes. Flow-only and flow-plus-breathing simulations provide comparison datasets for separating the effects of the different motions.

The three kicks are localised Gaussian displacements in the negative y direction, each lasting 0.4 s with a spatial width of 30 mm. Their peak times are set on the continuous scan clock:

| Kick | Peak time | Peak displacement | x centre | Intended volume (zero-based) | b-value |
|---|---:|---:|---:|---:|---:|
| 1 | 8.2234 s | 8 mm | −60 mm | 1 | 5 s/mm² |
| 2 | 24.0684 s | 7 mm | +50 mm | 3 | 500 s/mm² |
| 3 | 40.1234 s | 9 mm | 0 mm | 5 | 700 s/mm² |

Their effects depend on when the displacement changes during diffusion encoding and readout, as well as on their location and amplitude. We intend to produce one more strongly corrupted volume and two milder ones; this ordering must be confirmed from matched reconstructions rather than assumed from peak amplitude.

We also introduce a **3 µs hardware timing error**. The simulator samples the delayed acquisition, but the exported raw data retain the **ideal sequence's trajectory**. This deliberately creates the mismatch responsible for EPI Nyquist ghosting, allowing us to evaluate correction during reconstruction.

![2. Simulation: all seven b-values, flow-only reference and all-motion acquisition](readme_figures/simulation_comparison.png)

*Top: flow-only reference. Bottom: all motion with 3 µs hardware delay. No ghost or motion correction; each column shares an intensity scale.*

## 3. Reconstruction

We reconstruct the simulated EPI echoes into diffusion-weighted images, correcting readout ghosting and ramp sampling before forming a 4D dataset for postprocessing.

1. **Validate inputs.** Check the geometry, b-values, sample counts and finite signals, and sort/deduplicate gradient timestamps.
2. **Estimate ghost correction from navigators.** For each volume and slice, compare the average of the two positive-polarity navigators with the negative-polarity navigator. Estimate the readout delay and constant even–odd phase error from their complex-signal agreement.
3. **Correct phase and ramp sampling.** Apply the polarity-dependent phase correction to the imaging echoes, calculate delay-adjusted k-space coordinates, and interpolate the complex samples onto a uniform kx grid, accounting for alternating readout direction.
4. **Assemble k-space.** Place each imaging echo at its physical ky position. Missing partial-Fourier lines are zero-filled; we do not apply homodyne or POCS reconstruction.
5. **Form images.** Apply BART's two-dimensional inverse Fourier transform and take the magnitude.
6. **Export and verify.** Stack images in x–y–slice–volume order and save `dwi.nii.gz`, matching `bvals` and `bvecs`, and `reconstruction.json`. Read back the NIfTI to verify the saved data and spatial metadata; record navigator-fit parameters and quality indicators in the JSON.

![3. Reconstruction: images before and after navigator ghost correction](readme_figures/reconstruction_comparison.png)

*All-motion acquisition before (top) and after (bottom) navigator ghost correction. Simulated delay: 3 µs; estimated: ~3.14 µs. Each column shares an intensity scale.*

## 4. Postprocessing

We align the reconstructed diffusion volumes and then denoise them before fitting ADC. Both steps operate on the reconstructed magnitude images.

### Motion correction

We first rigidly register each diffusion-weighted image to the b = 0 reference. We then fit a monoexponential signal model to the aligned images and predict a target at each b-value. Each observed image is registered to its predicted target using rigid and local nonlinear registration. We refit the signal model to the corrected images and repeat this process for five iterations, refining the motion estimates and predicted signals together. The b = 0 image remains the fixed reference.

### Denoising

After motion correction, we apply spatial non-local means with weights shared across b-values, so similar patches contribute to denoising while using the aligned volumes together. Because this protocol has only one b = 0 acquisition, filtering strength is estimated from neighbouring pixels in a relatively uniform b = 0 region.

![4. Postprocessing: before and after motion correction and denoising](readme_figures/postprocessing_comparison.png)

*All-motion images before (top) and after (bottom) iterative motion correction and denoising. Each column shares an intensity scale.*

## 5. Analysis

We fit a monoexponential model to the motion-corrected and denoised signal at all seven b-values:

$$S(b) = S_0 e^{-b\,ADC_x}.$$

The fit estimates both baseline signal and directional apparent ADC along x. We use a b = 0 signal threshold to define the fit region, constrain ADC to 0–0.01 mm²/s, and save the map as `adc.nii.gz`, with unfit voxels set to NaN. The accompanying `metrics.json` summarises fit coverage, signal residuals, estimates at the fit bounds and sensitivity to leaving out each nonzero b-value.

### Fit region and quality control

We define the ADC fit region from the b = 0 image, using 20% of the 99th percentile of its positive signal as the threshold. We check input geometry and diffusion metadata, then report fit coverage, residuals, values at the fitting bounds and sensitivity to removing individual b-values.

### Example analysis metrics

| Metric | Example value | Meaning |
|---|---:|---|
| Fitted voxels | 2,874 / 2,874 | Coverage within the b = 0 signal mask |
| Median ADC | 0.0000402 mm²/s | Median directional apparent ADC in the fit mask |
| Median / 95th-percentile signal RMSE | 2.84% / 14.35% of fitted S₀ | Agreement between fitted and measured signals |
| Near lower / upper ADC bound | 27.24% / 0% | Fraction of fits near the allowed limits |
| Median leave-one-b-out ADC range | 0.0000309 mm²/s | Sensitivity of fitted ADC to removing one nonzero b-value |

![5. Analysis: directional ADC map](readme_figures/adc_map.png)

*Directional apparent ADC after iterative motion correction and denoising. Black indicates voxels outside the fit region; the colour scale is capped at 5 × 10⁻³ mm²/s.*
