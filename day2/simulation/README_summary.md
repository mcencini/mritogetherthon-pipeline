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

## Reconstruction handoff

The `.mrd` files contain raw measurements. Reconstruct each full protocol into a separate `dwi.nii.gz`, preserving the seven-volume order above, and supply the matching Day 1 `bvals` and `bvecs`.

For quality checks, compare the same central slice with identical intensity limits. Compare matching b-values between motion configurations, and measure signal attenuation in a consistent region. KomaUI previews provide an initial visual check; quantitative motion and ghost-correction comparisons remain part of reconstruction and post-processing.
