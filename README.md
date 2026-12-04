# Team 8 · Placenta diffusion MRI

This is Team 8's solution for the MRI TogetherThon. During the week we implemented:

## Table of contents

- [A.](#a-pulseq-diffusion-spin-echo-epi-sequence) Pulseq diffusion spin-echo EPI sequence
- [B.](#b-optimising-b-values) B-value optimisation
- [C.](#c-phantom-simulation-and-fat-experiment) Phantom simulation and fat experiment
- [D.](#d-epi-reconstruction-and-gradient-delay-correction) EPI reconstruction and gradient-delay correction
- [E.](#e-motion-correction-and-diffusion-modelling) Motion correction and diffusion modelling
- [F.](#f-real-data-reconstruction-motion-correction-and-qc) Real-data reconstruction, motion correction and QC
- [UI.](#user-interface) User Interface
- [G.](#g-how-to-run-the-pipeline) How to run the pipeline

## A. Pulseq diffusion spin-echo EPI sequence

We extended the workshop's 2D slice-selective spin-echo EPI sequence with ramp sampling, partial Fourier and navigators. The compiler supports multiple diffusion directions, four optional fat preparations—CHESS, SPIR, SPAIR and STIR—and a common minimum TE across the requested encodings. The default automated pipeline uses a fixed TE instead. See the [sequence notebook](day1/pulseq/notebooks/level1_beginner.ipynb), [compiler notebook](day1/pulseq/notebooks/solution.ipynb) and [compiler guide](day1/pulseq/tools/README_sequence_compiler.md).

![Pulseq RF and gradient waveforms for b=500](images/day1_sequence.png)

**Figure.** The exported sequence shows the RF pulses, slice-selection and diffusion gradients, followed by the alternating EPI readout and ADC samples.

![Fat-preparation RF waveforms](day2/simulation/fat_suppression_study/fat_methods_rf_profiles.png)

**Figure.** The plots compare the exported fat-preparation RF shapes and frequency offsets. STIR uses slice-selective broadband inversion; the other preparations are frequency-selective. These are research prototypes, not scanner-validated sequences.

![Simulated spectral response of fat preparations](day2/simulation/fat_suppression_study/fat_methods_spectral_response.png)

**Figure.** The simulated pre-excitation longitudinal response varies with frequency and preparation. The curves assume uniform B0/B1 and illustrative T1 values; they are not a clinical ranking.

## B. Optimising b-values

We trained TADRED on synthetic Rician-noisy monoexponential signals and compared selected measurements with evenly spaced and random alternatives on independent test data. The [optimisation notebook](day1/placenta_b_optimisation.ipynb) explores the Day 3 candidate grid and known versus fitted baseline signal; the [Hannover example](day1/placenta_b_optimisation_hannover.ipynb) uses a different grid. The automated simulation uses the latter candidate set and adds b=0 to the selected measurements.

![B-value candidates and held-out ADC errors](images/day1_bvalue_optimisation.png)

**Figure.** The left panel compares candidate and selected measurements; the right compares estimation errors. The choice depends on the candidate set, signal model, noise and whether baseline amplitude is known.

## C. Phantom simulation and fat experiment

In the [simulation notebook](day2/simulation/day2_dwi_epi_simulation.ipynb), we simulated the compiled sequences in KomaMRI using the organiser's IVS and outer-tissue phantom, saving complex ISMRMRD raw data. The default pipeline uses the original phantom. For a separate fat-suppression experiment, we added a synthetic layer outside the projected phantom boundary and simulated the same b=0 acquisition with no preparation, CHESS, SPIR, SPAIR and STIR. The layer is illustrative rather than an anatomical maternal-fat segmentation.

![Original phantom and synthetic fat layer](day2/simulation/fat_suppression_study/phantom_interface_geometry.png)

**Figure.** The phantom outline and added layer define the geometry used in the fat experiment; the default pipeline does not automatically add this fat.

![Reconstructed images for the fat-preparation experiment](day2/simulation/fat_suppression_study/all_methods_reconstruction.png)

**Figure.** Each column uses a different preparation, with the original phantom above and the added-fat phantom below. Panels use a common scale; EPI chemical shift displaces fat signal from its physical position.

| Preparation | Added-fat signal relative to no preparation | Original-phantom signal relative to no preparation |
| --- | ---: | ---: |
| None | 1.000 | 1.000 |
| CHESS | 0.064 | 0.999 |
| SPIR | 0.020 | 0.996 |
| SPAIR | 0.085 | 0.991 |
| STIR | 0.142 | 0.722 |

These are L2 norms of complex zero-filled images for one noiseless, single-slice simulation at 1.5 T; they are not SNR or proof of clinical performance. STIR also reduces water-like signal. Pulse power, SAR, field variation and multislice behavior need separate validation. The [fat study folder](day2/simulation/fat_suppression_study/) contains its sequences, raw files and reproduction scripts.

## D. EPI reconstruction and gradient-delay correction

In the [reconstruction notebook](day2/reconstruction/day2_dwi_epi_reconstruction.ipynb) and [simulated-data reconstruction script](day2/simulation/ReconstructionSimulatedData.py), we explore EPI reconstruction. For the gradient-delay experiment, we simulated a delayed acquisition but reconstructed its samples using the nominal trajectory. Three b=0 navigators estimate the even–odd phase difference; a weighted linear fit is applied with opposite signs to the two readout polarities. The fit is an approximate phase correction, not a direct measurement of the physical delay.

![Navigator phase fit and residuals](images/day2_navigator_fit.png)

**Figure.** The left panel shows fitted navigator phase points and the line; the right shows their residuals and weighted RMSE.

![Images before and after navigator correction](images/day2_ghost_correction.png)

**Figure.** The delayed images before and after correction are compared with the nominal simulation. The N/2 ghost is reduced in this example; POCS addresses the missing partial-Fourier edge.

Ramp-sampled complex data can be interpolated with a compact Kaiser–Bessel kernel or a global sinc kernel with a regularised pseudoinverse. Both can be selected in the Day 2 code and pipeline.

![Kaiser–Bessel and full-sinc comparison](pipeline/figures/15_interpolation_comparison.png)

**Figure.** The same original b=0 and 500 raw datasets were reconstructed with both interpolators and 24 POCS iterations. The magnitude differences are 6.97% and 5.53% of the corresponding Kaiser–Bessel L2 norms; neither image is ground truth.

![Flow-only b=0 and b=500 signal comparison](images/day2_signal_attenuation.png)

**Figure.** The example ROI has b=500 magnitude about 0.607 times its b=0 value. Its flow status has not been verified, and signal magnitude alone is not an SNR measurement.

## E. Motion correction and diffusion modelling

The [phantom motion notebook](day3/moco-phantom/moco_phantom.ipynb) combines rigid phase-correlation registration for breathing with TV-L1 optical flow for selected kick frames. The [IVIM notebook](day3/ivim-denoise-fit/ivim_denoise_fit.ipynb) denoises and fits diffusion signals, and the [T2*–ADC notebook](day3/process-055T/process_data.ipynb) models the organiser's multi-echo placenta scan. These notebook experiments are distinct from the default single-echo simulated pipeline.

![Phantom motion-correction errors](images/day3_motion_correction.png)

**Figure.** Image errors are shown before and after correction, with kick windows marked. In this phantom test, the selective method identified all nine kick frames and reduced mean kick-frame RMSE from 0.1216 to 0.0306.

![IVIM maps from measured placental data](images/day3_ivim_maps.png)

**Figure.** The maps compare IVIM parameters after different denoising choices. The pseudodiffusion estimate was sensitive to fitting bounds in this example.

![Joint T2-star and ADC maps](images/day3_zebra_maps.png)

**Figure.** The example shows T2* and ADC fits on the measured multi-echo scan. This notebook used the expert placenta mask; the automated real-data path below uses its own exploratory segmentation instead.

The default simulated pipeline additionally saves a **signed two-point apparent attenuation map** and a separate **non-negative multi-b fit**. Negative signed values indicate that the higher-b magnitude exceeded b=0; they are a diagnostic, not negative physical diffusivity. The KomaMRI Bloch simulation here does not model Brownian diffusion, so neither map is a validated tissue ADC.

![Signed and non-negative ADC diagnostics](pipeline/figures/14_signed_adc.png)

**Figure.** The signal ratio, signed two-point map and constrained multi-b fit make signal increases visible rather than silently clipping them to zero.

## F. Real-data reconstruction, motion correction and QC

The `realdata` mode first compiles and simulates the sequence, then processes **two independent organiser datasets**. It reconstructs a real multicoil **brain** EPI/DWI excerpt using navigators, GRAPPA and partial Fourier. It separately loads the already-reconstructed multi-echo **placenta** scan for motion correction and analysis; the brain reconstruction does not produce the placenta images.

![Real brain reconstruction](pipeline/figures/16_real_brain.png)

**Figure.** The organiser's b=0 and b=1000 brain data are shown with full-band GRAPPA and with the partial-Fourier exercise. The full-band image is a comparison reference, not ground truth.

For the placenta scan, the pipeline adapts the [Day 4 QC notebook](day4/qc-segmentation/qc_segmentation.ipynb). It estimates 3D translations within each matching b/TE shell, accepts only bounded shifts that improve a correlation check, and runs DTIPlayground QC, QSIRecon-derived MD, reference-free segmentation and the T2*–ADC fit. It does not correct rotations, non-rigid motion or shifts between different b/TE shells. The input scan was already preprocessed, so the additional translations need inspection.

![Within-shell motion estimates](pipeline/figures/17_real_motion.png)

**Figure.** Estimated per-volume translations and the resulting image change show what the registration step attempted; an improved correlation alone does not prove anatomical alignment.

![Real placenta mask and T2-star and ADC maps](pipeline/figures/18_real_placenta.png)

**Figure.** The example shows the automatically generated mask and fitted maps. On 102 volumes, QC flagged 24; the mask's optional post-hoc expert comparison gave Dice 0.693 and HD95 16.49 mm. The mask and maps are exploratory and need review even when the internal stability check passes.

The real placenta data are distributed separately from this repository. An expert mask, when available, is used only for post-hoc evaluation, not to construct the automated mask or fit its maps. Further details and intermediate plots are saved in each pipeline run.

## User Interface

The following narrated recordings demonstrate the notebook interfaces. Click a preview to open the video on GitHub.

### Sequence configuration

https://github.com/user-attachments/assets/bac83d64-a913-47a6-a012-3425cf0fc1aa


The sequence compiler UI exposes the geometry, diffusion, timing and fat-preparation settings. Open it from the [Day 1 compiler notebook](day1/pulseq/notebooks/solution.ipynb).

### Mask feature selection


https://github.com/user-attachments/assets/a476c665-19b2-4954-93d3-6a8f9763b798


The mask interface lets the user draw contours across slices and use the selected values to define feature ranges. It is in the [Day 4 QC and segmentation notebook](day4/qc-segmentation/qc_segmentation.ipynb).

## G. How to run the pipeline

Run the pipeline from the team repository in the TogetherThon environment:

```bash
# Compile and simulate new acquisitions, then reconstruct and analyse them.
bash run_pipeline.sh --mode simulate

# Reconstruct and analyse the saved b=0 and b=500 phantom acquisitions.
bash run_pipeline.sh --mode replay

# Simulate first, then process the separate organiser brain and placenta datasets.
bash run_pipeline.sh --mode realdata --real-root /path/to/zebra-placenta
```

`simulate` is the default when `--mode` is omitted. The real-data mode needs the organiser's already-reconstructed multi-echo placenta scan locally. Its brain reconstruction and placenta analysis use **different datasets**. Run `bash run_pipeline.sh --help` for the modes, `bash pipeline/run_simulated.sh --help` for simulation and real-data options, or `python phantom_pipeline.py --help` for replay options.

### Pipeline flags

The following flags apply to `simulate` and `realdata` unless otherwise stated:

| Flag | Purpose and default |
| --- | --- |
| `--mode MODE` | Choose `simulate`, `replay` or `realdata`; default `simulate`. |
| `--output DIR` | Write a simulation or real-data run to a **new** directory; default `outputs/run_TIMESTAMP`. |
| `--config JSON` | Select the Day 1 sequence configuration. |
| `--candidates FILE` | Supply candidate b-values in a text file. |
| `--keep N` | Number of TADRED-selected measurements; default 3. |
| `--snr NUMBER` | Training-simulation SNR for b-value optimisation; default 30. |
| `--seed N` | Optimisation random seed; default 42. |
| `--threads N` | CPU threads for optimisation and real-data QC; default 2. KomaMRI uses one thread. |
| `--fat METHOD` | Select `none`, `chess`, `spir`, `spair` or `stir`; default `none`. |
| `--directions MODE` | Use `single` or `six` directions from the config; default `single`. |
| `--motion MODE` | Simulate the phantom with `flow` or `static` motion; default `flow`. |
| `--phantom-dir DIR` | Directory containing the organiser's IVS and outer phantoms; default `~/material/data/phantoms`. |
| `--te-ms NUMBER` | Fixed sequence TE in milliseconds; default 60. |
| `--interpolation MODE` | Select `kaiser` or `sinc` for simulated-data reconstruction; default `kaiser`. Also available in `replay` mode. |
| `--pocs N` | Number of partial-Fourier POCS iterations in `simulate` mode; default 24. |
| `--mask-threshold F` | Fraction of b=0's 99th percentile used for the simulated signal mask; default 0.1. |
| `--real-root DIR` | `realdata` mode: root of the organiser's multi-echo placenta scan; auto-detected when possible. |
| `--brain-input FILE` | `realdata` mode: compatible raw brain EPI/DWI `.npz`; defaults to the bundled Day 2 excerpt. |
| `--qc-protocol FILE` | `realdata` mode: optional DTIPlayground protocol YAML. |
| `--max-fit-voxels N` | `realdata` mode: limit fitting for testing; default 0 fits all valid mask voxels. |
| `--max-shift-voxels N` | `realdata` mode: maximum accepted translation per voxel axis; default 2. |
| `--output-dir DIR` | `replay` mode only: output directory; default `outputs/phantom/`. |
| `--help` / `-h` | Show the root launcher's mode help. |

The simulated reconstruction's interpolation, POCS and signal-mask options do not change the real brain reconstruction or the real placenta QC. The replay mode accepts `--output-dir` and `--interpolation`.

### Sequence configuration file

The sequence parameters are defined in [`day1/pulseq/configs/placenta_dti.json`](day1/pulseq/configs/placenta_dti.json). This JSON controls the Pulseq sequence; **it is not currently a configuration file for the whole pipeline**. Optimisation, simulation, reconstruction and real-data settings come from the flags above and their defaults in `pipeline/run_simulated.sh`; some model and training settings are defined in the Python scripts.

| JSON section | Examples of settings |
| --- | --- |
| `geometry` | Field of view, matrix size, slice thickness, number and spacing of slices. |
| `timing` | TE in ms, TR in seconds and repetitions. |
| `readout` | Ramp sampling, partial Fourier fraction and number of navigators. |
| `fat_suppression` | Preparation method, field strength, pulse parameters and inversion time. |
| `diffusion` | Nominal b-values and diffusion-direction vectors. |
| `output` | Output directory and prefix for the **standalone** sequence compiler. |

Copy the JSON, edit the desired values, and pass the copy to the pipeline:

```bash
cp day1/pulseq/configs/placenta_dti.json /tmp/my_sequence.json
# Edit /tmp/my_sequence.json, for example its geometry or readout settings.
bash run_pipeline.sh --mode simulate --config /tmp/my_sequence.json \
  --fat chess --te-ms 60 --directions six --output /tmp/my-run
```

**Pipeline overrides:** In `simulate` and `realdata` modes, the pipeline replaces the JSON's b-values with the optimised values (and adds b=0), forces one slice, sets TE from `--te-ms` (60 ms by default), sets the fat method from `--fat` (`none` by default), and sets its own output directory and prefix. `--directions single` uses only the first direction; `--directions six` uses the directions listed in the JSON. These defaults apply even when the corresponding flag is omitted. Other sequence settings, such as the field of view, matrix size, TR and ramp sampling, come from the JSON.

Every new simulation or real-data run writes the input sequence config after pipeline overrides to `02_sequence/config_used.json`. The `02_sequence/pipeline_manifest.json` records the validated config with compiler defaults, the compiled encodings and actual TE. The optimisation settings and selected b-values are saved in `01_optimisation/optimisation.json`. The replay mode uses previously saved sequences and raw data and does not read `--config`.

To use the JSON directly without the pipeline overrides, run the standalone compiler in the workshop environment:

```bash
python day1/pulseq/tools/compile_sequence.py /tmp/my_sequence.json
```

In that standalone compiler, setting `"te_ms": "min"` calculates a common minimum TE for the requested encodings. The automated pipeline instead uses a fixed numeric TE from `--te-ms`. For the full sequence schema, fat-suppression details and the notebook interface, see the [sequence compiler guide](day1/pulseq/tools/README_sequence_compiler.md).

The pipeline reads `ivs.phantom` and `outer.phantom` from `~/material/data/phantoms` or `--phantom-dir`; if missing, it downloads them from [Zenodo record 24591782](https://zenodo.org/records/24591782). The real-data mode searches `~/data/zebra-placenta`, `~/Hannover/scan` and `~/material/data/zebra-placenta`, or uses `--real-root`. The placenta scan is already reconstructed and must be supplied locally. The workshop environment provides the required Python packages, KomaMRI, BART, DTIPlayground and QSIRecon.

In replay mode, results go to `outputs/phantom/` by default and include `sequence.seq`, `bvals`, `bvecs`, `raw.mrd`, reconstructed NIfTI images, a signed two-point ADC map and metrics. Simulation and real-data modes require a new output directory and save their respective intermediate data, metrics and figures there. `--max-fit-voxels` is intended for testing; its default fits all valid mask voxels.
