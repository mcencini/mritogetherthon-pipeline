# Day 2 — Simulation and reconstruction

This guide covers our complete Day 2 workflow: simulate the Day 1 sequence with placenta motion, export the raw measurements, reconstruct the diffusion images, and hand off the NIfTI data. It also records the separate hardware-delay ghost experiment and its correction.

```text
Day 1: sequence.seq + bvals + bvecs
    ↓ simulate_dwi.jl — one continuous scan per motion configuration
Day 2: simulation/<raw folder>/*.mrd
    ↓ export_raw_to_koma.jl — convert raw measurements to reconstruction inputs
Day 2: reconstruction/koma_exports/<configuration>/
    ↓ reconstruct_dwi.py — ramp regridding + BART inverse FFT
Day 2: reconstruction/outputs/<configuration>/
       dwi.nii.gz + bvals + bvecs + reconstruction.json
```

## Run the end-to-end pipeline

Use the **Docker/JupyterLab terminal**, where the workshop Julia environment, Python dependencies, BART executable, and phantom files are available. All commands below start from the team repository:

```bash
cd ~/team
```

The scripts are [simulate_dwi.jl](simulation/simulate_dwi.jl), [export_raw_to_koma.jl](reconstruction/export_raw_to_koma.jl), and [reconstruct_dwi.py](reconstruction/reconstruct_dwi.py). The [simulation notebook](simulation/day2_dwi_epi_simulation.ipynb) and [reconstruction notebook](reconstruction/day2_dwi_epi_reconstruction.ipynb) contain the interactive experiments.

### Choose a motion configuration

| Name | Motion |
|---|---|
| `flow_only` | Blood flow only |
| `flow_breathing` | Blood flow + breathing |
| `all_motion` | Blood flow + breathing + three fetal kicks |

Each configuration includes **the full seven-volume sequence**, not a single b-value. The simulator uses direct motion evaluation on one continuous clock, with no motion compilation. It uses one CPU thread, following the notebook's workaround for motion restricted to a spin range.

### Run just one configuration

```bash
# 1. Simulate the full flow-only sequence, with a progress display.
julia --project=/opt/julia/env day2/simulation/simulate_dwi.jl \
    --dataset flow_only --progress

# 2. Export its saved raw data into the reconstruction folder.
julia --project=/opt/julia/env day2/reconstruction/export_raw_to_koma.jl \
    --dataset flow_only

# 3. Reconstruct all its volumes and slices into a NIfTI image.
python day2/reconstruction/reconstruct_dwi.py --datasets flow_only
```

Replace `flow_only` in all three commands with `flow_breathing` or `all_motion` to choose another configuration. These are separate commands: wait for each stage to finish successfully before starting the next. If the raw data already exists, start at export; if the TSV exports already exist, start at reconstruction.

### Run all three configurations

```bash
julia --project=/opt/julia/env day2/simulation/simulate_dwi.jl \
    --dataset all --progress

julia --project=/opt/julia/env day2/reconstruction/export_raw_to_koma.jl \
    --dataset all

python day2/reconstruction/reconstruct_dwi.py
```

All three scripts default to all configurations when the selection option is omitted. **Julia uses `--dataset` (singular) and accepts `all`; Python uses `--datasets` (plural) and does not accept `all`.** `all_motion` means one configuration; `all` means all three.

Python can also reconstruct selected configurations in one call:

```bash
python day2/reconstruction/reconstruct_dwi.py \
    --datasets flow_only all_motion
```

### Default file locations

| Configuration | Combined raw file, relative to `day2/simulation/` | Export folder, relative to `day2/reconstruction/` | NIfTI, relative to `day2/reconstruction/` |
|---|---|---|---|
| `flow_only` | `raw_flow_only_single_file/flow_only.mrd` | `koma_exports/flow_only/` | `outputs/flow_only/dwi.nii.gz` |
| `flow_breathing` | `raw_breathing/flow_breathing.mrd` | `koma_exports/flow_breathing/` | `outputs/flow_breathing/dwi.nii.gz` |
| `all_motion` | `raw_all_motion/all_motion.mrd` | `koma_exports/all_motion/` | `outputs/all_motion/dwi.nii.gz` |

Each simulation folder also receives `bvals`, `bvecs`, and `simulation.toml`. Each reconstruction output folder receives `bvals`, `bvecs`, and `reconstruction.json` alongside the image.

### Why the Koma export step is required

**Our Python reconstruction script requires the Koma export TSV format; it does not read `.mrd` files directly.** The Julia exporter pairs the complex imaging echoes with ADC timing/coordinates, the readout gradient waveform, and acquisition geometry. Sequence `REP` and `SLC` labels preserve volume identity and spatial slice order. Navigator echoes are excluded from these imaging exports.

**The exports go into the reconstruction folder**, by default `~/team/day2/reconstruction/koma_exports/` (plural). The original raw data remains in the simulation folder. Each configuration has this structure:

```text
reconstruction/koma_exports/<configuration>/
├── bvals
├── bvecs
├── export.toml
└── volume_00/ ... volume_06/
    └── slice_0/ ... slice_4/
        ├── adc.tsv
        ├── gx.tsv
        └── geometry.tsv
```

### Choose custom output paths for a new run

Each `--output-dir` is a **root directory**, not a filename. The scripts create configuration subfolders below it. Use paths accessible inside Docker; a macOS host path only works if mounted into the container.

```bash
# Save raw data under a new simulation root.
julia --project=/opt/julia/env day2/simulation/simulate_dwi.jl \
    --dataset flow_only --progress \
    --output-dir "$HOME/team/day2/simulation/run_02"

# Read that root and write exports into the reconstruction folder.
julia --project=/opt/julia/env day2/reconstruction/export_raw_to_koma.jl \
    --dataset flow_only \
    --raw-dir "$HOME/team/day2/simulation/run_02" \
    --output-dir "$HOME/team/day2/reconstruction/koma_exports_run_02"

# Read those exports and choose a new reconstruction output root.
python day2/reconstruction/reconstruct_dwi.py \
    --datasets flow_only \
    --exports-dir "$HOME/team/day2/reconstruction/koma_exports_run_02" \
    --output-dir "$HOME/team/day2/reconstruction/outputs_run_02"
```

The raw file is now `simulation/run_02/raw_flow_only_single_file/flow_only.mrd`; the NIfTI is `reconstruction/outputs_run_02/flow_only/dwi.nii.gz`, both relative to `day2/`.

**Match paths between stages:** the simulator's `--output-dir` becomes the exporter's `--raw-dir`; the exporter's `--output-dir` becomes Python's `--exports-dir`. Pass the roots containing configuration folders, not a `flow_only` subfolder. To run all configurations at these paths, use `--dataset all` in Julia and omit `--datasets` in Python.

To export an explicit raw file instead of using `--raw-dir`:

```bash
julia --project=/opt/julia/env day2/reconstruction/export_raw_to_koma.jl \
    --dataset flow_only \
    --raw-file "$HOME/team/day2/simulation/raw_flow_only_single_file/flow_only.mrd"
```

`--raw-file` requires one specific configuration; it cannot be combined with `--dataset all`.

### Existing outputs and command options

Existing outputs are protected by default. Append **`--overwrite`** to the stage you intentionally want to rerun, or choose a new output root. Exporting preserves the original `.mrd`; reconstruction preserves its input TSVs.

| Option | Applies to | Purpose |
|---|---|---|
| `--dataset NAME` | Julia simulation/export | One configuration or `all`; default `all` |
| `--datasets NAME [NAME ...]` | Python reconstruction | One or more configuration names; default all three |
| `--team-dir PATH` | All scripts | Repository root; default `~/team` |
| `--output-dir PATH` | All scripts | Output root for that stage; see default locations above |
| `--progress` | Simulation | Enable KomaMRI progress display; off by default |
| `--phantom-dir PATH` | Simulation | Folder containing `ivs.phantom` and `outer.phantom` |
| `--raw-dir PATH` | Export | Root containing the raw configuration folders |
| `--raw-file PATH` | Export | One explicit combined `.mrd`, with a specific `--dataset` |
| `--exports-dir PATH` | Reconstruction | Root containing the Koma export configuration folders |
| `--sequence PATH`, `--bvals PATH`, `--bvecs PATH` | Julia simulation/export | Override the Day 1 inputs |
| `--check-only` | Julia simulation/export | Validate inputs without running simulation/export |
| `--overwrite` | All scripts | Replace existing outputs for the selected configurations |
| `--help` | All scripts | List the available options |

By default, all stages use `day1/sequence.seq`, `day1/bvals`, and `day1/bvecs`. **Keep these matched to the raw data and exports.** Diffusion encoding is set by the sequence gradients; editing b-value/vector text files alone does not change the acquisition. Python currently reads these files from the selected repository's `day1/` directory and has no separate overrides for them.

```bash
julia --project=/opt/julia/env day2/simulation/simulate_dwi.jl --help
julia --project=/opt/julia/env day2/reconstruction/export_raw_to_koma.jl --help
python day2/reconstruction/reconstruct_dwi.py --help
```

The batch scripts cover the three full-sequence flow/motion configurations. The hardware-delay experiment and ghost correction below are separate notebook experiments.

## Sequence and phantom

- Seven diffusion volumes, in acquisition order: **0, 0, 400, 500, 600, 700, 800 s/mm²**.
- Diffusion encoding along **x** for nonzero b-values.
- Five prescribed slices, TE **50.5 ms**, and TR **8 s** per volume. The combined sequence lasts **56 s**.
- The phantom combines the intervillous-space (`ivs`) and surrounding (`outer`) components. Its spins lie at **z = 0**, so the central slice contains the meaningful phantom signal.

## Simulation experiments

### 1. Flow only

We simulated blood flow without breathing or fetal kicks in two ways:

- **Separate acquisitions:** seven individual sequence simulations, saved in `simulation/raw_flow_only/`. Each `.mrd` contains one diffusion volume. Volume numbering preserves the two separate b=0 acquisitions.
- **Full acquisition:** the combined seven-volume sequence simulated continuously, saved as `simulation/raw_flow_only_single_file/flow_only.mrd`.

These datasets provide a reference for examining diffusion/flow-related signal attenuation and the effects of additional motion. The separately simulated volumes restart the simulation clock for each acquisition; the full-sequence simulation uses one continuous clock.

### 2. Flow + breathing

We simulated the full seven-volume sequence with blood flow and periodic breathing. Breathing uses the notebook's settings of **12 breaths/minute** and **5 mm translation amplitude** along negative y.

The motion evolves continuously across all volumes. The raw dataset is saved as `simulation/raw_breathing/flow_breathing.mrd`.

### 3. Flow + breathing + fetal kicks

We added three local Gaussian deformations to flow and breathing, using the following settings:

| Parameter | Values |
|---|---|
| Kick peak times from scan start | 11.40, 25.72, 43.20 s |
| Peak displacement amplitudes | 8, 7, 9 mm |
| Kick x centres | −60, 50, 0 mm |
| Kick y centre | Mean phantom y position |
| Direction | Negative y |
| Gaussian width (`SIGMA`) | 30 mm |
| Duration of each kick | 0.4 s |

Each kick rises from zero to its peak and returns to zero. The kicks occur once on the full scan clock; they are not repeated for every volume. These are prescribed experimental deformations rather than a validated physiological motion model.

The combined dataset is saved as `simulation/raw_all_motion/all_motion.mrd`.

**Timing note:** for the current sequence, central-slice echoes in zero-based volumes 1, 3, and 5 occur at approximately 9.65, 25.65, and 41.65 s. Of the configured kicks, the second overlaps its corresponding central-slice acquisition. The first and third should not be described as overlapping those central-slice acquisitions.

![Flow, breathing, and fetal-kick reconstruction comparison](simulation/figures/simulation_kick_comparison.png)

**Figure:** Central-slice images reconstructed using KomaMRI's built-in direct reconstruction. Top row: volume 0, b = 0 s/mm². Bottom row: volume 3, b = 500 s/mm². Columns: flow only, flow + breathing, and flow + breathing + kicks. Volume indices are zero-based, and all panels use the same intensity scale. Compare the bottom-middle and bottom-right panels to see the effect of the kick overlapping volume 3.

### 4. Artificial N/2 ghost experiment

We used **b=0 and flow only** for both cases, keeping phantom and sequence settings matched:

- `simulation/raw_flow_ghost_b0/b0_flow_ideal.mrd`: ideal acquisition.
- `simulation/raw_flow_ghost_b0/b0_flow_hwdelay_3us.mrd`: acquisition with an emulated **3 µs hardware timing error**.

The supplied `make_hw_delay_seq.py` tool creates the delayed sequence by moving ADC sampling 3 µs earlier. We simulate that sequence, then package its signal with the **ideal sequence's trajectory** using `signal_to_raw_data(signal_delayed, seq_ideal)`. This leaves a timing mismatch for reconstruction to detect and correct.

The delayed sequence is retained as `simulation/raw_flow_ghost_b0/b0_hwdelay_3us.seq`. Both raw cases should be reconstructed using the ideal sequence. Compare the ideal image, the uncorrected timing-error image, and a corrected reconstruction of the same timing-error data.

![Ideal and timing-error b0 reconstructions showing an N/2 ghost](simulation/figures/simulation_ghost_comparison.png)

**Figure:** Flow-only, b = 0 s/mm², central slice (SLC = 2), reconstructed with KomaMRI's built-in direct method. Left: ideal acquisition. Right: acquisition with a 3 µs timing error, reconstructed using the ideal trajectory without ghost correction. Both panels share the same intensity scale. The displaced signal at the top and bottom of the right panel shows the N/2 ghost wrapping across the image boundary.

## Reconstruction method and outputs

### 1. Check one image and prepare the trajectory

We initially loaded **flow only, volume 0, central slice 2**, with b = 0 s/mm². Its imaging echoes have shape **48 lines × 144 samples**, with a target image matrix of **128 × 64**.

We sorted the exported gradient timestamps and removed exact duplicates, keeping each gradient amplitude paired with its timestamp. This addressed the tiny backward steps/duplicate timestamps at gradient block boundaries that triggered the trajectory coverage check. This cleanup does not replace the requirement that the waveform cover every ADC sample time.

For the ideal flow/motion acquisitions, we calculated the nominal readout trajectory using `epi.adc_trajectory(..., delay_us=0)`.

### 2. Regrid and reconstruct

1. Use `epi.regrid` to interpolate the complex samples onto a uniform Cartesian k-space grid. This accounts for ramp sampling and alternating readout direction.
2. Place each acquired line at its recorded phase-encoding index. The sequence acquires **48 of 64 lines**, so the missing partial-Fourier edge remains **zero-filled**.
3. Apply the two-dimensional inverse Fourier transform with BART: `bart(["fft", "-iu", "3"], kspace)`.
4. Take the magnitude to obtain an image.

This is the method used for our exported flow/motion datasets. The workshop also demonstrates homodyne/POCS and parallel imaging, but those are not applied by our batch script. The script does not perform motion correction, ghost calibration, or per-volume intensity normalization; motion-related changes and relative diffusion signal intensities are retained.

### 3. Assemble the complete diffusion dataset

We repeat the reconstruction for all five spatial slices and seven diffusion volumes, placing the images in **(x, y, slice, volume)** order. The script uses the sequence definitions for dimensions and spacing and checks exported geometry and b-values against the Day 1 inputs.

| Property | Current protocol |
|---|---|
| Image array shape | 128 × 64 × 5 × 7 |
| b-values, in volume order | 0, 0, 400, 500, 600, 700, 800 s/mm² |
| Nonzero diffusion direction | x |
| In-plane voxel spacing | 1.875 × 1.875 mm |
| Slice-centre spacing | 9 mm |
| Excited slice thickness | 3 mm |
| Slice centres | −18, −9, 0, 9, 18 mm |
| Volume interval | 8 s |

The phantom spins lie at z = 0, so **the central slice contains the meaningful anatomy**. The output retains all five prescribed slices. The affine describes the synthetic phantom coordinates, not patient anatomical registration.

Each reconstructed configuration produces:

- `dwi.nii.gz`: four-dimensional magnitude image.
- `bvals`: seven b-values in image-volume order.
- `bvecs`: corresponding 3 × 7 diffusion directions.
- `reconstruction.json`: geometry, method, input provenance, and verification information.

The script reloads the saved NIfTI to check its data and affine, checks finite values, and verifies that the saved b-value/vector files match the Day 1 metadata.

## Ghost-correction experiment and result

We used **flow only, b = 0 s/mm², central slice 2** to compare an ideal acquisition with an acquisition containing an injected **3 µs timing error**. The delayed simulation was exported with the ideal trajectory, preserving the hardware-like mismatch that produces an N/2 ghost.

The notebook loaded the two exports from `reconstruction/koma_exports/flow_ghost_b0/ideal/slice_2/` and `reconstruction/koma_exports/flow_ghost_b0/timing_error/slice_2/`, then:

1. Reconstructed the ideal and timing-error data with zero assumed delay and phase error.
2. Used `epi.fit_b0` on the ghosted b=0 imaging echoes to estimate the delay and constant even–odd phase error by minimizing image entropy.
3. Applied the fitted phase correction with `epi.correct_native` and recalculated the trajectory using the fitted delay at the original ADC sample times.
4. Regridded and applied the same BART inverse FFT with zero-filled partial Fourier.
5. Compared all three magnitude images using a shared intensity scale.

The saved notebook output reports:

| Quantity | Result |
|---|---|
| Injected timing error | 3 µs |
| Estimated readout delay | **3.312 µs** |
| Estimated constant even–odd phase error | **0.0015 rad** |

![Ideal, ghosted, and corrected b0 reconstructions](reconstruction/figures/team_ghost_correction.png)

**Figure:** Saved output from our reconstruction notebook. Left: ideal acquisition. Middle: injected 3 µs timing error without correction, with a prominent half-FOV ghost wrapping across the upper/lower image boundaries. Right: reconstruction after fitted timing/phase correction. The ghost is substantially reduced and the main object more closely resembles the ideal reference. All panels show the same slice with the same intensity scale. The fitted delay is close to, but not exactly, the injected delay; this figure demonstrates qualitative improvement, not perfect recovery or a quantified ghost-reduction percentage.

**This correction is a separate notebook experiment.** `reconstruct_dwi.py` supports the three ideal-readout flow/motion configurations described above and does not perform the hardware-delay ghost correction.