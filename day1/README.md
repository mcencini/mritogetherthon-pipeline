# Day 1 — Placental diffusion MRI sequence

Team 03 built a diffusion-weighted spin-echo EPI sequence with ramp sampling, 75% partial Fourier, and three navigator echoes per slice. The sequence acquires seven volumes with five interleaved slices each. TE is 50.5 ms, TR is 8 s per volume, and the total duration is 56 s.

The b-values are **0, 0, 400, 500, 600, 700, 800 s/mm²**, in acquisition order. The two b = 0 volumes are references. The remaining volumes encode diffusion along x. This seven-volume protocol was selected using simulated ADC estimation.

## Outputs

- [`sequence.seq`](sequence.seq) contains the complete Pulseq sequence.
- [`bvals`](bvals) lists the b-value of each volume in acquisition order.
- [`bvecs`](bvecs) lists the corresponding diffusion directions in FSL format.

## Reproduce

In the TogetherThon environment, run this from the repository root:

```bash
python day1/export_sequence.py --output-dir /tmp/day1-export
```

The exporter uses the [Milestone 4 notebook](pulseq/notebooks/level1_beginner.ipynb). Each volume passed the workshop sequence checks. The combined export also passed checks for Pulseq timing, volume and slice order, navigator labels, and total duration.

## MRzero reconstruction

The workshop's 2D brain phantom is used to reconstruct the central slice at two diffusion weightings. These images use the submitted 240 × 120 mm field of view.

**b = 0 s/mm²**

![MRzero central-slice reconstruction at b = 0](figures/reconstruction-b0.png)

**b = 800 s/mm²**

![MRzero central-slice reconstruction at b = 800](figures/reconstruction-b800.png)

## Experiments

See the [Day 1 experiment record](experiments/README.md) for sequence revisions, b-value comparisons and simulation results.
