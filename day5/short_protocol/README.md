# Short protocol and repeated b0 validation

## Change

The candidate default is 25 acquired volumes:
21 diffusion-weighted volumes plus four b0s at indices 0, 7, 15, 24.
Two dummy TRs are separate.

Nonzero b-values: 10, 20, 200, 250, 350, 500, 750 s/mm²,
with three orthogonal directions each.

- Candidate: [protocol.txt](../../day1/sequence/protocol.txt)
- Original 52-volume design: [protocol_full.txt](../../day1/sequence/protocol_full.txt)
- TE: 44.30 ms; TR: 1.5 s.
- All sequence checks passed; 25/25 waveform b-values and labels verified.
- The shorter direction set does not identify a full diffusion tensor.

## Full noisy pipeline

| Measure | Result |
|---|---:|
| Exit code | 0 |
| Wall time | 401.9 s (about 6 min 42 s) |
| Peak memory | 3.24 GiB |
| Retained volumes | 25/25 |
| Noise sigma / seed | 107 / 5 |
| Final b0 SNR | 22.61 |
| Static ADC median | -3.2742e-05 mm²/s |
| Static ADC median check | True |
| Static voxels within tolerance | 61.6% |

This was a full local run with a fresh explicit output directory.
It was NOT a fresh-HOME, no-argument organiser-style run.
No matched current 52-volume end-to-end baseline was measured here,
so no controlled percentage runtime reduction is claimed.

All four b0s were residual-flagged, but no volume was rejected.
A passing static median check does not imply every voxel is accurate.

Code base: `fe279e25e4cedaecd00996c2feab1a18d2839f05` plus the candidate protocol change.
Later merged changes require a final integration run.

## Problem 2: repeated-reference findings

The noise-free comparison used the same 255 labelled static voxels
for all four b0s. The first b0 remained 1.6-2.0% darker than the later ones.
Maximum deviation from the four-b0 mean:
1.2929%.
The proposed +/-0.5% consistency criterion was not met.

The b0 positions nominally include two flow phases if the cycle is 1 s.
This does not establish the actual mechanism of the first-b0 offset.

On the SAME 25-volume acquisition, with identical diffusion-weighted
frames and a fixed analysis mask, first-b0-only versus four-b0 averaging:

| Metric | First b0 only | Four-b0 mean |
|---|---:|---:|
| Static ADC median, mm²/s | -3.39170e-5 | -2.68084e-5 |
| Blood D median, mm²/s | 3.61486e-5 | 3.61486e-5 |
| Blood f median | -0.026181 | -0.012836 |

The static ADC median moved closer to zero; high-b D was unchanged.
This does not resolve the cause of the dark first b0 or prove
physiological accuracy of f.

## Files and remaining work

- `validation_summary.json`: measured run, code/protocol provenance.
- `timing_25.txt`: per-stage wall times.
- `b0_static_comparison.csv` and `.json`: noise-free b0 comparison.
- `analysis_b0_comparison.json`: fixed-input reference comparison.

Review results before merge. After integration, perform a fresh-HOME,
no-argument run and refresh final submission timings as needed.

![25-volume phantom MRI](../../docs/figures/day5_short_protocol_mri.png)

Final post-processed phantom images, with a common brightness scale.
b0 is averaged over four volumes; other panels over three directions.
This figure contains no Hannover patient images.
