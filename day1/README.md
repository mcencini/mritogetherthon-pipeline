# Day 1: sequence

A diffusion-weighted spin-echo EPI for the placenta in Pulseq, with the b-values chosen by simulation
and TADRED.

| File | |
|---|---|
| `build_sequence.py` | builds the sequence: `python build_sequence.py [--out DIR] [--plot]` (~3 s) |
| `sequence.seq` | the Pulseq file: 7 volumes, one after the other |
| `bvals`, `bvecs` | FSL format, one column per volume |
| `placenta_b_optimisation.ipynb` | how we chose the b-values (TADRED, ADC and IVIM) |
| `figures/` | sequence diagram and k-space of one volume |

## Protocol

| Volume | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| b [s/mm²] | 0 | 15 | 30 | 120 | 180 | 250 | 350 |
| direction | – | (1,1,1)/√3 | ← | ← | ← | ← | ← |

b = 0 plus the six b-values TADRED selected for placental IVIM (notebook, extension 3). Four of them are
below 200 s/mm², where the signal of the maternal blood in the intervillous space decays. One direction
only: the placenta is close to isotropic, and each extra direction would cost a volume here and
simulation time on Day 2. Directions are in the logical frame (x = readout, y = phase encoding,
z = slice).

## Sequence

| | |
|---|---|
| type | 2D single-shot spin-echo EPI, Stejskal–Tanner diffusion gradients |
| FOV, matrix | 240 × 120 mm, 128 × 64 (1.9 mm), one 3 mm slice |
| readout | bipolar, 30 % ramp sampling, 1920 Hz/pixel, echo spacing 0.76 ms |
| partial Fourier | 6/8 (48 of 64 lines), to be zero-filled; no acceleration |
| navigators | 3 lines at ky = 0 after the 90°, for the odd/even correction |
| RF | 90°: sinc 3 ms, TBW 4 (7.7 µT) · 180°: SLR 6 ms, TBW 4 (15.0 µT) |
| TE / TR | 41.1 ms (shortest TE for b = 350) / 3 s per volume, 21 s in total |
| diffusion | δ = 3.45 ms, Δ = 18.6 ms, up to 89 mT/m per axis |
| labels | `REP` = volume (0–6), `SLC` = 0, `NAV` on the navigator lines |

Choices that differ from the hands-on's reference:

- **Several b-values in one file.** The diffusion timing is set once, for the largest b; smaller
  b-values scale the gradient amplitude with √b. The b = 0 volume has a delay of the same length instead of
  the gradients, so all volumes share the same TE.
- **TE is computed**, as the shortest TE on a 0.1 ms grid that reaches the largest b.
- **One slice**, because the Day 2 phantom is 2D, and the FOV of its grid (240 × 120 mm).
- **A 6 ms SLR refocusing pulse.** With 3 ms it would need 30 µT, above the 20 µT limit of the hands-on;
  6 ms gives 15 µT and less SAR, which matters in pregnancy, for 2.4 ms more TE.

## Checks

The workshop's checker (`tools/check_seq.py`, milestone 3) passes 26 of 26 checks on a single-volume
build at b = 350: timing, gradient and slew limits, k-space coverage, TE, b-value, navigators. For the
full file, the b-value of each volume measured from the gradient waveforms:

| bvals | 0 | 15 | 30 | 120 | 180 | 250 | 350 |
|---|---|---|---|---|---|---|---|
| measured | 0.1 | 15.9 | 31.2 | 122.4 | 183.0 | 253.5 | 354.1 |

The difference (≤ 1 s/mm² plus ~1 %) comes from the crushers and imaging gradients; `bvals` gives the
nominal values. Every volume has 51 ADC events of 140 samples (3 navigators + 48 lines).

![sequence diagram](figures/sequence.png)

![k-space trajectory of one volume: ramp sampling, partial Fourier 6/8, and the three navigator lines at ky = 0](figures/sequence_kspace.png)

## Why these b-values

Details and plots are in the notebook. In short:

- With the plain ADC model, TADRED keeps 4 of 16 candidates, [400, 600, 700, 1200] s/mm², and gets
  about 1.5× the error of all 16 b-values. Subsets of the same size do worse: every k-th candidate
  ~1.4×, b-values evenly spaced in b ~1.75×, random ~1.3×, at every budget (2–12) and SNR (10–100) we
  tried.
- It drops b = 0 because the simulation assumes a known S₀ = 1. Real and simulated images do not have
  that, so the sequence adds b = 0.
- With IVIM the selection moves to low b-values. We chose this protocol because the Day 2 phantom has
  maternal blood flow, and because a maximum b of 350 keeps TE at 41 ms and the simulation small.

**Limitation.** The highest b is 350 s/mm², so the tissue diffusivity D is poorly determined (r = 0.84 in
the notebook), and a mono-exponential ADC from these volumes includes perfusion and will be higher than D.
If Day 4 needs a tissue ADC, one or two volumes at 600–900 s/mm² are the first thing to add.

## Credits

[pulseq/MRI_together_2026_pypulseq](https://github.com/pulseq/MRI_together_2026_pypulseq)
[TADRED](https://github.com/PaddySlator/tadred) through [ED_MRI](https://github.com/sbb-gh/ED_MRI).
