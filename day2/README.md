# Day 2: simulation and reconstruction

Our Day 1 sequence simulated with KomaMRI on the placenta phantom of the hands-on, and reconstructed
with our own EPI reconstruction: ramp-sampling regridding, navigator-based Nyquist ghost correction,
and seam-damped POCS partial Fourier reconstruction (`--pf zero-fill` retained as an option).

| File | |
|---|---|
| `simulation/simulate.jl` | **stage 2**: `sequence.seq` → `raw.mrd`, without KomaUI (~3 min with full motion) |
| `reconstruction/recon.py` | **stage 3**: `raw.mrd` + `sequence.seq` → `dwi.nii.gz` (~5 s) |
| `simulation/day2_dwi_epi_simulation.ipynb` | the hands-on's Tasks 1–4, with our sequence |
| `reconstruction/day2_dwi_epi_reconstruction.ipynb` | the hands-on's reconstruction notebook (BART), as given |
| `figures/` | the images below |

```bash
# stage 2 (julia environment of the image)
julia --project=/opt/julia/env day2/simulation/simulate.jl --seq output/sequence.seq --bvals output/bvals \
      --out output/raw.mrd [--motion full|flow|flow_breathing|flow_kicks] [--b0 100]
# stage 3
python day2/reconstruction/recon.py --raw output/raw.mrd --seq output/sequence.seq \
       --bvals output/bvals --bvecs output/bvecs --out output/dwi.nii.gz \
       [--pf damped-pocs|zero-fill] [--png overview.png] [--no-nav]
```

## Simulation

**Phantom.** The 2D placenta of the hands-on (Zenodo record 24591782, after Hutchinson et al. 2025):
50 000 spins in the intervillous space (IVS) carrying periodic maternal blood flow, and 15 295 spins of
static outer tissue (T1 = 1.51 s). `simulate.jl` downloads the phantom and the hands-on's
`phantom-utils` the way its `setup.jl` does, if they are not there yet.

**Motion (pipeline default: `full`).**

- *Flow* in the IVS, as in the phantom.
- *Breathing*, 12/min, 5 mm along −y, periodic. Our volumes are acquired 3 s apart, so each one sees
  a different phase of the breath: shifts of about 0, 4.5, 1.7, 1.7, 4.5, 0 and 4.5 mm for volumes 0–6.
- *Three fetal kicks* (Gaussian, 7–9 mm, 0.4 s). The hands-on's kick times (0.8, 2.1 and 4.3 s) fall
  between our volumes, which are acquired in ~70 ms every 3 s, so they would have no effect. We place
  each kick on the centre of a volume, computed from the ADC times of the sequence: volumes 2, 4 and 6
  (b = 30, 180, 350).
- Optional linear *B0* off-resonance on the outer tissue (`--b0`, ±100 Hz at the edges in the
  notebook), about 5 pixels (9 mm) of EPI shift along y at the edges.

The whole 21 s sequence is simulated in one run, so every volume sees its own motion state.
KomaMRI runs on one thread: motion on a spin range fails with several threads in this version
(JuliaHealth/KomaMRI.jl#980, also forced by the hands-on's `setup.jl`). `run_pipeline.sh` starts
Julia with `--threads=auto`, but KomaMRI still simulates on one thread, as its log reports.

**`raw.mrd`.** One acquisition per ADC readout: 7 volumes × (3 navigators + 48 lines) × 140 samples,
one coil. KomaMRI fills `idx.repetition` from the sequence's `REP` label and flags the navigators
`ACQ_IS_NAVIGATION_DATA` from its `NAV` label. `simulate.jl` fills `idx.kspace_encode_step_1` from
the ky of the sequence (lines 0–47; 48–63 are the partial-Fourier edge) and checks that every volume
holds each line once. **The navigators stay in the file**, flagged, at line 32 (ky = 0): the
reconstruction uses them, and readers that only want image lines skip that flag.

### Simulated datasets (hands-on Task 2 and 4)

All with the 7 b-values of Day 1; simulated on an Apple M-series CPU, one thread.

| File | Motion | Simulation time |
|---|---|---|
| `flow_only_7vol.mrd` | flow | 45 s |
| `flow_breathing_7vol.mrd` | flow + breathing | 50 s |
| `flow_kicks_7vol.mrd` | flow + kicks on volumes 2, 4, 6 | not recorded |
| `full_motion_7vol.mrd` | flow + breathing + kicks (pipeline default) | 169 s |
| `full_motion_b0_7vol.mrd` | full motion + B0 ±100 Hz on the outer tissue | 172 s |
| `flow_only_hwdelay3us_7vol.mrd` | flow, sequence with every ADC 3 µs early (hardware delay), counters of the ideal sequence | 48 s |

The raw files are not in the repository (`raw_exports/` is ignored); `simulate.jl` makes them again.

### Signal attenuation in high-flow regions (Task 3)

As in KomaMRI's diffusion tutorial, without an image: three groups of spins simulated alone, and the
magnitude of the k-space centre (kx = 0 on the ky = 0 imaging line) of each volume, E(b) = |S(b)| / |S(0)|.
Flow speed per IVS spin from its flow path.

| b [s/mm²] | 0 | 15 | 30 | 120 | 180 | 250 | 350 |
|---|---|---|---|---|---|---|---|
| IVS, fastest 5 % | 1.0 | 0.34 | 0.25 | 0.15 | 0.085 | 0.052 | 0.027 |
| IVS, slowest 20 % | 1.0 | 0.82 | 0.82 | 0.80 | 0.78 | 0.77 | 0.76 |
| outer tissue (static) | 1.0 | 0.86 | 0.86 | 0.86 | 0.86 | 0.86 | 0.86 |

Fast-flowing blood loses two thirds of its signal already at b = 15 and almost all of it by b = 350,
the pseudo-diffusion of IVIM; slow spins lose about 10 % beyond the common drop.

**Finding: our sequence has no steady state in volume 0.** The static tissue should stay at 1.0, but
drops to 0.86 after the first volume and then stays constant. That is 1 − exp(−TR/T1) = 0.863 for
TR = 3 s and T1 = 1.51 s: volume 0 starts from full magnetisation, the others from partial recovery,
so the b = 0 volume is ~16 % too bright. Uncorrected, the static tissue would show an IVIM perfusion
fraction of ~0.14 and a mono-exponential ADC of ~0.2 × 10⁻³ mm²/s. The fix, one dummy volume (RF and
gradients without ADC) before volume 0 in `day1/build_sequence.py`, is tested but not in the
submitted pipeline: adding it changes every downstream number, and we chose to document the
artefact rather than re-run and re-check the whole chain on the last day. The phantom
models flow but no Brownian diffusion, so in this phantom all attenuation comes from flow.

## Reconstruction

`recon.py`, per volume (`idx.repetition`):

1. **Ramp-sampling correction.** The k-space position of every sample comes from the trajectory of
   `sequence.seq` (pypulseq); each line is interpolated (cubic) onto a uniform kx grid of 128 points.
2. **Nyquist ghost correction from the volume's own 3 navigators.** In hybrid space (x, line), the phase
   difference between the reverse readouts (navigators 1 and 3, averaged, which cancels changes linear
   in time) and the forward one is fitted as φ₀ + φ₁·x and removed from the reverse imaging lines.
3. **Partial Fourier (`6/8`, 48 of 64 lines) by 10-iteration seam-damped POCS (`--pf damped-pocs`, default):**
   lines are placed by `idx.kspace_encode_step_1`, each volume's own smooth image phase is estimated from the
   symmetric central band (`ky` lines `17..47`), and POCS alternates phase projection with restoring the
   measured complex samples while applying a smooth half-cosine roll-off on the extrapolated edge (`lines 48–63`).
   Zero filling (`--pf zero-fill`) remains available.
4. 2D inverse FFT, magnitude → NIfTI 128 × 64 × 1 × 7, 1.875 × 1.875 × 3 mm, volumes in `bvals` order.

It stops with an error if the raw data do not belong to the sequence, if the navigator flags differ from
the `NAV` labels, or if the line counters do not match the trajectory.

**Hardware delay (Task 4).** Simulated with every ADC 3 µs early, reconstructed with the ideal sequence:

| | background / object | NRMSE vs. no delay |
|---|---|---|
| no delay | 0.030 | – |
| 3 µs, no ghost correction | 0.641 | 0.82 |
| 3 µs, navigator correction | 0.043 | 0.05 |

The navigators measure φ₁ = −0.077 rad/pixel and φ₀ ≈ 0 in every volume: a pure timing delay gives a
linear phase only.

**Cross-check with the hands-on's method.** The same two files, exported with the hands-on's
`preparation/export_koma.jl` and fitted with its b = 0 entropy minimisation (`epi_recon.fit_b0`):
delay 0.00 µs for flow only and 3.26 µs for the 3 µs file (even–odd phase ≤ 0.002 rad). Our navigator
slope corresponds to about 3.2 µs: two independent methods, the same delay. (The hands-on's fit needed one
fix for KomaMRI exports: the exported gradient knot times step back by ~1e-15 s at four block
boundaries, which `gradient_integral` rejects; `np.maximum.accumulate` on `gx_time_s` removes it.)

![N/2 ghost from a 3 µs hardware delay, without and with navigator correction](figures/ghost_hwdelay3us.png)

**Pipeline output** (full motion): breathing shifts between volumes, the kicks on volumes 2, 4 and 6
(clearest at b = 350), the flow regions darkening with b, no ghosts.

![dwi.nii.gz of the pipeline, all volumes](figures/dwi_overview_full_motion.png)

Flow only, and full motion with B0 off-resonance:

![flow only](figures/flow_only.png)
![full motion and B0](figures/full_motion_b0.png)

### Method audit: navigator vs. hybrid DSP ghosting, and partial Fourier comparison

We audited every alternative from the Day 2 `zs-corner` reconstruction experiments (`fit_b0_dsp` +
`hybrid_linear_phase` / `apply_hybrid_phase`, `tukey_zerofill`, `damped_pocs`) against Jan's baseline
(`navigator_phase` + zero-filled PF) on both the `3 µs` KomaMRI hardware-delay scan and the bundled
ground-truth `day2/reconstruction/data/sequence_dwi.npz` benchmark (`2.70 µs` delay, `0.72 rad` even–odd
phase, `48/64` PF):

- **Nyquist ghost calibration — kept Jan's `navigator_phase`:**
  - Dedicated `ky = 0` navigators (`−, +, −`) directly measure `φ₀ + φ₁·x` from `neg * conj(pos)` on
    every volume in `< 1 ms`, tracking motion-induced per-volume phase changes and reducing the `3 µs`
    delay ghost ratio from `64.1%` (`0.641`) to `4.3%` (`0.043`, `3.0%` without delay) with zero branch
    ambiguity.
  - Referenceless `fit_b0_dsp` + `hybrid_linear_phase` (`0.5 * angle(Z)` from adjacent imaging lines) is
    also fast (`4.5 ms` vs. `177 ms` for 2D entropy `fit_b0`, lowering KomaMRI `hwdelay3us` GSR from
    `~0.40` to `0.04–0.05`), but its half-angle `π`-branch ambiguity caused a branch flip on
    `sequence_dwi.npz` (`φ₀ = −2.371` vs. injected `+0.720 rad`, inflating GSR from `0.506` to `1.506`).
    Because our sequence acquires 3 navigators per volume, `navigator_phase` is strictly cleaner and
    more reliable.
- **Partial Fourier (`6/8`) — upgraded to 10-iteration `damped_pocs` (`--pf damped-pocs`):**
  - On ghost-corrected `day2/reconstruction/data/sequence_dwi.npz` (and verified on synthetic complex
    phantoms in `day2/reconstruction/bench_methods.py`):

| PF method (`sequence_dwi.npz`) | `b = 0` GSR | `b = 0` NRMSE | `b = 0` edge ringing | `b = 500` GSR | `b = 500` NRMSE | `b = 500` edge ringing |
|---|---|---|---|---|---|---|
| Zero-fill (baseline) | `0.062` | `0.128` | `0.143` | `0.086` | `0.155` | `0.189` |
| Tukey zero-fill (`taper=4`) | `0.056` | `0.146` | `0.172` | `0.066` | `0.167` | `0.181` |
| **Seam-damped POCS (10 iter, new default)** | **`0.043`** | **`0.080`** | **`0.093`** | **`0.047`** | **`0.095`** | **`0.098`** |

  - Seam-damped POCS cuts NRMSE by `37%` (`b = 0`) and `39%` (`b = 500`), cuts edge Gibbs ringing by
    `35–48%`, preserves all measured complex k-space samples to machine precision (`< 4 × 10⁻¹⁵`), adds
    `< 0.1 s` across 7 volumes, and avoids the bright overshoot halos that Homodyne/hard POCS produce
    around steep flow-jet phase twists at `b = 350`. `tukey_zerofill` lowered background GSR slightly
    but broadened edges (`NRMSE` increased to `0.146` / `0.167`).

## Limitations and next steps

- **Steady state**: the dummy volume is the known fix, tested but deliberately not applied (above).
- **Partial Fourier**: upgraded from zero-filling to 10-iteration seam-damped POCS (`--pf damped-pocs`),
  recovering `y`-axis sharpness while avoiding high-flow phase halos (`--pf zero-fill` retained).
- **Runtime**: the kicks dominate (169 s vs. 50 s without). Compiling the motion over the sequence's
  21 s (`compile_motion` of phantom-utils) may be faster, at a cost in memory; to be measured.

## Credits

- Phantom and `phantom-utils`: hands-on by Pablo Villacorta-Aylagas and Carlos Castillo-Passi,
  [Zenodo 24591782](https://zenodo.org/records/24591782); phantom after Hutchinson GJ et al., *Magn Reson
  Med* 2025; 93: 1629–1641, [doi:10.1002/mrm.30379](https://doi.org/10.1002/mrm.30379).
- [KomaMRI.jl](https://github.com/JuliaHealth/KomaMRI.jl).
- `recon.py` builds on the EPI reconstruction of the Day 1 Pulseq hands-on
  (`tools/simulation/recon_epi_rs.py`, [pulseq/MRI_together_2026_pypulseq](https://github.com/pulseq/MRI_together_2026_pypulseq), MIT).
- Reconstruction hands-on and notebook: Mengye Lyu.
