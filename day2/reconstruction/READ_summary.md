# Day 2 — Reconstruction summary

We reconstructed our KomaMRI placenta simulations into four-dimensional diffusion images for the next pipeline stage. We first inspected one volume and slice in the [reconstruction notebook](day2_dwi_epi_reconstruction.ipynb), then processed the full protocols using [reconstruct_dwi.py](reconstruct_dwi.py). A separate notebook experiment tested correction of an artificial EPI Nyquist ghost.

## Inputs and reconstruction steps

### 1. Export the simulated raw measurements

Our Python reconstruction pipeline requires the **Koma export format**; it does not read the simulated `.mrd` files directly. [export_raw_to_koma.jl](export_raw_to_koma.jl) reads a combined raw file and its matching sequence, then exports the imaging echoes for every volume and slice. Sequence `REP` and `SLC` labels preserve volume identity and spatial slice ordering; navigator echoes are excluded from the imaging exports.

The original raw files remain under `day2/simulation/`. Exported reconstruction inputs are written here:

```text
day2/reconstruction/koma_exports/
├── flow_only/
├── flow_breathing/
└── all_motion/
    ├── bvals
    ├── bvecs
    ├── export.toml
    └── volume_00/ ... volume_06/
        └── slice_0/ ... slice_4/
            ├── adc.tsv
            ├── gx.tsv
            └── geometry.tsv
```

Each configuration has the same directory structure. The TSVs contain the complex ADC samples, sample timing/coordinates, readout gradient waveform, and acquisition geometry. The reconstruction script also reads `day1/sequence.seq`, `day1/bvals`, and `day1/bvecs`; these must match the simulated and exported data.

### 2. Check one image and prepare the trajectory

We initially loaded **flow only, volume 0, central slice 2**, with b = 0 s/mm². Its imaging echoes have shape **48 lines × 144 samples**, with a target image matrix of **128 × 64**.

We sorted the exported gradient timestamps and removed exact duplicates, keeping each gradient amplitude paired with its timestamp. This addressed the tiny backward steps/duplicate timestamps at gradient block boundaries that triggered the trajectory coverage check. This cleanup does not replace the requirement that the waveform cover every ADC sample time.

For the ideal flow/motion acquisitions, we calculated the nominal readout trajectory using `epi.adc_trajectory(..., delay_us=0)`.

### 3. Regrid and reconstruct

1. Use `epi.regrid` to interpolate the complex samples onto a uniform Cartesian k-space grid. This accounts for ramp sampling and alternating readout direction.
2. Place each acquired line at its recorded phase-encoding index. The sequence acquires **48 of 64 lines**, so the missing partial-Fourier edge remains **zero-filled**.
3. Apply the two-dimensional inverse Fourier transform with BART: `bart(["fft", "-iu", "3"], kspace)`.
4. Take the magnitude to obtain an image.

This is the method used for our exported flow/motion datasets. The workshop also demonstrates homodyne/POCS and parallel imaging, but those are not applied by our batch script. The script does not perform motion correction, ghost calibration, or per-volume intensity normalization; motion-related changes and relative diffusion signal intensities are retained.

### 4. Assemble the complete diffusion dataset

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

The notebook loaded the two exports from `koma_exports/flow_ghost_b0/ideal/slice_2/` and `koma_exports/flow_ghost_b0/timing_error/slice_2/`, then:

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

![Ideal, ghosted, and corrected b0 reconstructions](figures/team_ghost_correction.png)

**Figure:** Saved output from our reconstruction notebook. Left: ideal acquisition. Middle: injected 3 µs timing error without correction, with a prominent half-FOV ghost wrapping across the upper/lower image boundaries. Right: reconstruction after fitted timing/phase correction. The ghost is substantially reduced and the main object more closely resembles the ideal reference. All panels show the same slice with the same intensity scale. The fitted delay is close to, but not exactly, the injected delay; this figure demonstrates qualitative improvement, not perfect recovery or a quantified ghost-reduction percentage.

**This correction is a separate notebook experiment.** `reconstruct_dwi.py` supports the three ideal-readout flow/motion configurations below and does not perform the hardware-delay ghost correction.

## Run the reconstruction script

Run these commands in the **Docker/JupyterLab terminal**, using the workshop environment containing Python dependencies and the BART executable. Start in the repository:

```bash
cd ~/team
```

Export the selected raw data to `koma_exports` first if needed. For example:

```bash
julia --project=/opt/julia/env day2/reconstruction/export_raw_to_koma.jl \
    --dataset flow_only
```

If those exports already exist and should be replaced, append `--overwrite` to the export command. Otherwise, reuse them and proceed directly to reconstruction.

### Reconstruct one configuration

```bash
python day2/reconstruction/reconstruct_dwi.py --datasets flow_only
```

Replace `flow_only` with `flow_breathing` or `all_motion` to choose another configuration. This processes every volume and slice in that configuration.

Default input: `~/team/day2/reconstruction/koma_exports/flow_only/`.

Default output: `~/team/day2/reconstruction/outputs/flow_only/`, containing `dwi.nii.gz`, `bvals`, `bvecs`, and `reconstruction.json`.

### Reconstruct several or all configurations

Choose two by listing their names after `--datasets`:

```bash
python day2/reconstruction/reconstruct_dwi.py \
    --datasets flow_only all_motion
```

To reconstruct all three, omit `--datasets`:

```bash
python day2/reconstruction/reconstruct_dwi.py
```

Or list all three explicitly:

```bash
python day2/reconstruction/reconstruct_dwi.py \
    --datasets flow_only flow_breathing all_motion
```

**Python uses `--datasets` (plural), and does not accept `--datasets all`.** The Julia simulation/export scripts use `--dataset` (singular) and do accept `all`.

### Specify the input and output folders

`--exports-dir` is the root containing configuration folders, not the `flow_only` folder itself. `--output-dir` is also a root: the script creates a subfolder for each selected configuration.

```bash
python day2/reconstruction/reconstruct_dwi.py \
    --datasets flow_only \
    --exports-dir "$HOME/team/day2/reconstruction/koma_exports_run_02" \
    --output-dir "$HOME/team/day2/reconstruction/outputs_run_02"
```

This reads `koma_exports_run_02/flow_only/volume_XX/slice_N/` and writes `outputs_run_02/flow_only/dwi.nii.gz` plus its sidecars. Use the directory supplied to the Julia export script's `--output-dir` as Python's `--exports-dir`.

Use paths accessible inside Docker. The script creates missing output directories, but all required input exports must already exist.

### Replace an existing reconstruction

Existing reconstruction outputs are protected by default. To deliberately replace them:

```bash
python day2/reconstruction/reconstruct_dwi.py \
    --datasets flow_only \
    --overwrite
```

Alternatively, use a new `--output-dir`. Reconstruction reads the input TSVs without modifying them.

### Command options

| Option | Meaning | Default |
|---|---|---|
| `--datasets NAME [NAME ...]` | Select one or more of `flow_only`, `flow_breathing`, `all_motion` | All three |
| `--team-dir PATH` | Repository root used to locate helpers and Day 1 metadata | `~/team` |
| `--exports-dir PATH` | Root containing the exported configuration folders | `TEAM/day2/reconstruction/koma_exports` |
| `--output-dir PATH` | Output root; creates one subfolder per configuration | `TEAM/day2/reconstruction/outputs` |
| `--overwrite` | Replace existing outputs for selected configurations | Off |
| `--help` | Show usage without reconstructing | — |

For another repository location, use `--team-dir /path/to/team`. The script currently reads `sequence.seq`, `bvals`, and `bvecs` from that repository's `day1/` folder; it has no separate command-line overrides for those three files.

```bash
python day2/reconstruction/reconstruct_dwi.py --help
```

The script prints completion for each volume and the final saved output directory. Hand off each configuration's NIfTI together with its matching `bvals` and `bvecs` to the next pipeline stage.
