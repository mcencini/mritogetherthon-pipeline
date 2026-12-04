# Day 1 · sequence stage (Team A)

Writes the stage's three files, as [`stages/sequence`](../../stages/sequence) asks:
`output/sequence.seq`, `output/bvals`, `output/bvecs`.

```bash
cd ~/team/day1/sequence
python make_sequence.py        # protocol.txt -> output/  (~2 min), then the workshop checker
python verify_volumes.py       # every volume: b from the waveforms vs bvals/bvecs, REP label
```

## Who owns what

| File | Owner | What it is |
|---|---|---|
| `../pulseq/level1_beginner.py` | Team A | the DW-SE-EPI, all TODOs filled; milestones 1–4 pass `check_seq.py` |
| `protocol.txt` | Team B | one volume per row: `b x y z` |
| `make_sequence.py` | Team A | builds one volume per protocol row with `level1_beginner.main()` and joins them |
| `bmatrix.py`, `verify_volumes.py` | Team A | b-matrix of each volume from the gradient waveforms |

**Team B:** to change the b-values or directions, edit only `protocol.txt` and rerun
`make_sequence.py`. The default is the Q1 × Q2 design: 16 b-values × 3 orthogonal directions
= 46 volumes, 69 s.

## Current output

| | |
|---|---|
| Volumes | 46 (one b = 0, then 15 b-values × x, y, z), REP label = volume index |
| Geometry | 1 slice (day 2 phantom is 2D), FOV 240 × 240 mm, matrix 64 × 64, 3 mm |
| Timing | TE 46.5 ms (shortest that reaches b = 1000), TR 1.5 s, scan 69 s |
| Readout | EPI, ramp sampling 30 %, partial Fourier 0.75 (48 of 64 lines), 3 navigators |
| Checks | `check_seq.py`: 24 passed, 0 failed · `verify_volumes.py`: 46/46 volumes |

## Design notes

- **One TE for every volume:** the shortest TE at which the largest b in `protocol.txt` is
  reachable along every direction it lists. Found automatically from the level file's
  "minimum TE" errors.
- **Exact b on the slice axis:** the slice crushers are on z and add to a z diffusion gradient
  (cross-terms, up to +4 % here). `make_sequence.py` corrects the requested b until the b
  measured from all gradients matches `bvals` (within 0.2 %).
- **Directions** are in the sequence frame: x = readout, y = phase encoding, z = slice.
- **No acceleration.** Partial Fourier is 0.75; reconstruct it by zero filling, as the
  contract asks.

## Diffusion encoding modes (Day 5, problem 1)

`make_sequence.py --diffusion mono|fc|nc|m2`. **The pipeline uses `mono` (the default), unchanged:** with the
default mode the written `sequence.seq` is byte-identical to main.

| Mode | Effective waveform | Moments | Static tissue S(b750)/S(0), x / y / z |
|---|---|---|---|
| `mono` | Stejskal–Tanner pair | M1 ≠ 0 | 1.057 / 1.148 / 1.000 |
| `fc` | two bipolar pairs, `+- \| -+` | M1 = 0, M2 ≠ 0 | 1.037 / 1.049 / 1.000 |
| `nc` | `+- \| +-`: same b and timing as `fc`, velocity-sensitive control | M1 ≠ 0 | (at TE 67.2 ms: 1.091 / 1.127 / 1.016) |
| `m2` | `+a,-1 \| 180 \| +1,-a`, odd about the 180°, a = (h + w/2)/(h + 3w/2) | M1 = M2 = 0 | **1.012 / 1.021 / 1.000** |

Mini protocol (b0, b750 x/y/z, b200 x/y), same phantom and recon, TE 84.5 ms (the `m2` minimum), no noise; target
1.00. Problem 1 (static tissue too bright at b > 0) comes from the phase moving blood picks up in the diffusion
gradients: velocity (M1) and acceleration (M2). Nulling both removes it to within 1–2 %, and the background ghosting
with it. (z = 1.000 here because these test sequences also had the problem 2 dummy-phase fix.)

**Not a drop-in fix:** the same nulling removes the flow decay of the blood, which is what IVIM measures (blood
S(b750)/S(0) 0.71 → 0.98). `fc` and `m2` are a reference acquisition to pair with `mono` (the difference is the
flow signal), not a replacement. Check any build with
`python check_moments.py OUT/sequence.seq OUT/bvals OUT/bvecs` (b, M0, M1, M2 per volume from the waveform).
