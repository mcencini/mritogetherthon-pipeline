# Day 2 — MRI simulation

We used KomaMRI to simulate our Day 1 diffusion-weighted spin-echo EPI sequence on the supplied placenta phantom. We inspected sequences, raw data, and preliminary reconstructed images in KomaUI.

## Sequence and phantom

- Seven diffusion volumes, in acquisition order: **0, 0, 400, 500, 600, 700, 800 s/mm²**.
- Diffusion encoding along **x** for nonzero b-values.
- Five prescribed slices, TE **50.5 ms**, and TR **8 s** per volume. The combined sequence lasts **56 s**.
- The phantom combines the intervillous-space (`ivs`) and surrounding (`outer`) components. Its spins lie at **z = 0**, so the central slice contains the meaningful phantom signal.

## Simulation experiments

### 1. Flow only

We simulated blood flow without breathing or fetal kicks in two ways:

- **Separate acquisitions:** seven individual sequence simulations, saved in `raw_flow_only/`. Each `.mrd` contains one diffusion volume. Volume numbering preserves the two separate b=0 acquisitions.
- **Full acquisition:** the combined seven-volume sequence simulated continuously, saved as `raw_flow_only_single_file/flow_only.mrd`.

These datasets provide a reference for examining diffusion/flow-related signal attenuation and the effects of additional motion. The separately simulated volumes restart the simulation clock for each acquisition; the full-sequence simulation uses one continuous clock.

### 2. Flow + breathing

We simulated the full seven-volume sequence with blood flow and periodic breathing. Breathing uses the notebook's settings of **12 breaths/minute** and **5 mm translation amplitude** along negative y.

The motion evolves continuously across all volumes. The raw dataset is saved as `raw_breathing/flow_breathing.mrd`.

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

The combined dataset is saved as `raw_all_motion/all_motion.mrd`.

**Timing note:** for the current sequence, central-slice echoes in zero-based volumes 1, 3, and 5 occur at approximately 9.65, 25.65, and 41.65 s. Of the configured kicks, the second overlaps its corresponding central-slice acquisition. The first and third should not be described as overlapping those central-slice acquisitions.

![Flow, breathing, and fetal-kick reconstruction comparison](figures/simulation_kick_comparison.png)

**Figure:** Central-slice images reconstructed using KomaMRI's built-in direct reconstruction. Top row: volume 0, b = 0 s/mm². Bottom row: volume 3, b = 500 s/mm². Columns: flow only, flow + breathing, and flow + breathing + kicks. Volume indices are zero-based, and all panels use the same intensity scale. Compare the bottom-middle and bottom-right panels to see the effect of the kick overlapping volume 3.

### 4. Artificial N/2 ghost experiment

We used **b=0 and flow only** for both cases, keeping phantom and sequence settings matched:

- `raw_flow_ghost_b0/b0_flow_ideal.mrd`: ideal acquisition.
- `raw_flow_ghost_b0/b0_flow_hwdelay_3us.mrd`: acquisition with an emulated **3 µs hardware timing error**.

The supplied `make_hw_delay_seq.py` tool creates the delayed sequence by moving ADC sampling 3 µs earlier. We simulate that sequence, then package its signal with the **ideal sequence's trajectory** using `signal_to_raw_data(signal_delayed, seq_ideal)`. This leaves a timing mismatch for reconstruction to detect and correct.

The delayed sequence is retained as `raw_flow_ghost_b0/b0_hwdelay_3us.seq`. Both raw cases should be reconstructed using the ideal sequence. Compare the ideal image, the uncorrected timing-error image, and a corrected reconstruction of the same timing-error data.

![Ideal and timing-error b0 reconstructions showing an N/2 ghost](figures/simulation_ghost_comparison.png)

**Figure:** Flow-only, b = 0 s/mm², central slice (SLC = 2), reconstructed with KomaMRI's built-in direct method. Left: ideal acquisition. Right: acquisition with a 3 µs timing error, reconstructed using the ideal trajectory without ghost correction. Both panels share the same intensity scale. The displaced signal at the top and bottom of the right panel shows the N/2 ghost wrapping across the image boundary.

## Run the simulation and export scripts

Run these commands in the **Docker/JupyterLab terminal**, where the Julia environment and phantom files are available. Start from the team repository:

```bash
cd ~/team
```

`simulate_dwi.jl` reads `day1/sequence.seq`, `day1/bvals`, and `day1/bvecs` by default. It simulates the full combined sequence using **direct motion evaluation**, with one continuous clock across all seven volumes. Motion compilation is not used. The sequence gradients determine the diffusion encoding; editing the b-value or b-vector text files alone does not change the sequence.

### Choose one motion configuration

Both scripts accept the same `--dataset` choices:

| Value | What runs |
|---|---|
| `flow_only` | Blood flow only |
| `flow_breathing` | Blood flow + breathing |
| `all_motion` | Blood flow + breathing + the three configured kicks |
| `all` | Each of the three configurations, in turn |

For example, simulate **only flow only**, then export its saved raw file:

```bash
julia --project=/opt/julia/env day2/simulation/simulate_dwi.jl --dataset flow_only

julia --project=/opt/julia/env day2/reconstruction/export_raw_to_koma.jl --dataset flow_only
```

Replace `flow_only` with `flow_breathing` or `all_motion` to choose another configuration. Each choice includes all seven b-value volumes; `--dataset` selects motion, not a single b-value. `all_motion` is one configuration, whereas `all` runs all three.

### Simulate and export all three

```bash
julia --project=/opt/julia/env day2/simulation/simulate_dwi.jl --dataset all

julia --project=/opt/julia/env day2/reconstruction/export_raw_to_koma.jl --dataset all
```

Omitting `--dataset` also defaults to `all`. Simulation and export are independent: if the raw files already exist, run only the export command.

### Why the Koma export step is required

Our Python reconstruction pipeline reads the **Koma export format**, rather than loading the simulated `.mrd` raw files directly. Before reconstruction, run `export_raw_to_koma.jl` to convert the saved raw data into `adc.tsv`, `gx.tsv`, and `geometry.tsv` for every volume and slice. These files provide the complex signal samples, gradient waveform, and acquisition geometry required by the reconstruction script.

**These exports go into the reconstruction folder:** by default, `~/team/day2/reconstruction/koma_exports/`, with separate subfolders for `flow_only`, `flow_breathing`, and `all_motion`. The original `.mrd` files remain in `~/team/day2/simulation/`. The folder is named **`koma_exports`** (plural).

The handoff is therefore:

```text
Simulation → day2/simulation/<raw folder>/*.mrd
Export     → day2/reconstruction/koma_exports/<configuration>/
Reconstruct the exported data → dwi.nii.gz + matching bvals and bvecs
```

If you choose a custom export `--output-dir`, pass that same directory to `reconstruct_dwi.py` using `--exports-dir` so reconstruction reads the correct exports.

### Output locations and custom paths

Simulation saves one combined `.mrd` per configuration. By default, the root folder is `~/team/day2/simulation/`:

| Configuration | Raw file relative to the simulation output root |
|---|---|
| `flow_only` | `raw_flow_only_single_file/flow_only.mrd` |
| `flow_breathing` | `raw_breathing/flow_breathing.mrd` |
| `all_motion` | `raw_all_motion/all_motion.mrd` |

Each raw folder also contains `bvals`, `bvecs`, and `simulation.toml` recording the settings. These scripts generate the combined acquisitions, not the older separate-volume `raw_flow_only/` dataset or the hardware-delay experiment.

**`--output-dir` specifies a root directory, not a filename.** The scripts create their configuration subfolders inside it. Use a path accessible inside Docker; a host-only macOS path will not work unless mounted into the container.

For example, save a new run in a separate location and export it into a separate `koma_exports` root:

```bash
# Simulate into a custom raw-data root.
julia --project=/opt/julia/env day2/simulation/simulate_dwi.jl \
    --dataset flow_only \
    --output-dir "$HOME/team/day2/simulation/run_02"

# Read that same raw-data root and choose where the TSV exports go.
julia --project=/opt/julia/env day2/reconstruction/export_raw_to_koma.jl \
    --dataset flow_only \
    --raw-dir "$HOME/team/day2/simulation/run_02" \
    --output-dir "$HOME/team/day2/reconstruction/koma_exports_run_02"
```

This produces:

```text
~/team/day2/simulation/run_02/
└── raw_flow_only_single_file/
    ├── flow_only.mrd
    ├── bvals
    ├── bvecs
    └── simulation.toml

~/team/day2/reconstruction/koma_exports_run_02/
└── flow_only/
    ├── bvals
    ├── bvecs
    ├── export.toml
    └── volume_00/ ... volume_06/
        └── slice_0/ ... slice_4/
            ├── adc.tsv
            ├── gx.tsv
            └── geometry.tsv
```

To use custom paths for **all three**, change `--dataset flow_only` to `--dataset all` in both commands. The exporter’s `--raw-dir` must match the simulator’s `--output-dir`; it should point to the root containing the raw configuration folders, not to an individual `.mrd`.

Without path overrides, the exporter reads `~/team/day2/simulation/` and writes `~/team/day2/reconstruction/koma_exports/`, using the subfolders `flow_only`, `flow_breathing`, and `all_motion`. Each export includes all seven volumes and all five prescribed slices, with navigators excluded from the imaging TSVs.

For a single raw file in another location, use `--raw-file /path/to/file.mrd` with one specific `--dataset` instead of `--raw-dir`.

### Existing outputs and alternate inputs

Existing outputs are preserved by default. Append **`--overwrite`** to a command only when you want to replace that stage's outputs for the selected configuration(s). Alternatively, choose a new `--output-dir` as above. Exporting does not modify the input `.mrd` files.

Both scripts accept `--sequence`, `--bvals`, and `--bvecs` to override the Day 1 inputs. Supply matching files to both stages, and export using the same sequence that produced the raw data. The simulator also accepts `--phantom-dir` for a directory containing `ivs.phantom` and `outer.phantom`. Use `--team-dir` if the repository is not at `~/team`.

To list all supported options:

```bash
julia --project=/opt/julia/env day2/simulation/simulate_dwi.jl --help
julia --project=/opt/julia/env day2/reconstruction/export_raw_to_koma.jl --help
```

## Reconstruction handoff

The `.mrd` files contain raw measurements. Reconstruct each full protocol into a separate `dwi.nii.gz`, preserving the seven-volume order above, and supply the matching Day 1 `bvals` and `bvecs`.

For quality checks, compare the same central slice with identical intensity limits. Compare matching b-values between motion configurations, and measure signal attenuation in a consistent region. KomaUI previews provide an initial visual check; quantitative motion and ghost-correction comparisons remain part of reconstruction and post-processing.
