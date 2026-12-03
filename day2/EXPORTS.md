# Day 2 exports (team 21)

Raw ISMRMRD files in `simulation/raw_exports/`, simulated in KomaMRI with `simulation/run_sims.jl` from the Day 1 volumes (`day1/volumes/`). Full-motion volume v starts at (v-1) x TR, so breathing and kicks change across volumes.

| File | Phantom | b (s/mm²) | Direction | Hardware delay |
|---|---|---|---|---|
| `flow_b0000_1.mrd` | flow only (ivs + outer) | 0 | none | no |
| `flow_b0000_1_hwdelay3us.mrd` | flow only (ivs + outer) | 0 | none | ADC 3 us early, ideal trajectory attached (N/2 ghosts) |
| `flow_b0500_x.mrd` | flow only (ivs + outer) | 500 | x | no |
| `flow_b1000_x.mrd` | flow only (ivs + outer) | 1000 | x | no |
| `full_b0000_1.mrd` | flow + breathing + kicks | 0 | none | no |
| `full_b0000_2.mrd` | flow + breathing + kicks | 0 | none | no |
| `full_b0050_x.mrd` | flow + breathing + kicks | 50 | x | no |
| `full_b0050_y.mrd` | flow + breathing + kicks | 50 | y | no |
| `full_b0100_x.mrd` | flow + breathing + kicks | 100 | x | no |
| `full_b0100_y.mrd` | flow + breathing + kicks | 100 | y | no |
| `full_b0150_x.mrd` | flow + breathing + kicks | 150 | x | no |
| `full_b0150_y.mrd` | flow + breathing + kicks | 150 | y | no |
| `full_b0200_x.mrd` | flow + breathing + kicks | 200 | x | no |
| `full_b0200_y.mrd` | flow + breathing + kicks | 200 | y | no |
| `full_b0300_x.mrd` | flow + breathing + kicks | 300 | x | no |
| `full_b0300_y.mrd` | flow + breathing + kicks | 300 | y | no |
| `full_b0400_x.mrd` | flow + breathing + kicks | 400 | x | no |
| `full_b0400_y.mrd` | flow + breathing + kicks | 400 | y | no |
| `full_b0500_x.mrd` | flow + breathing + kicks | 500 | x | no |
| `full_b0500_y.mrd` | flow + breathing + kicks | 500 | y | no |
| `full_b0600_x.mrd` | flow + breathing + kicks | 600 | x | no |
| `full_b0600_y.mrd` | flow + breathing + kicks | 600 | y | no |
| `full_b0700_x.mrd` | flow + breathing + kicks | 700 | x | no |
| `full_b0700_y.mrd` | flow + breathing + kicks | 700 | y | no |
| `full_b0800_x.mrd` | flow + breathing + kicks | 800 | x | no |
| `full_b0800_y.mrd` | flow + breathing + kicks | 800 | y | no |
| `full_b1000_x.mrd` | flow + breathing + kicks | 1000 | x | no |
| `full_b1000_y.mrd` | flow + breathing + kicks | 1000 | y | no |
| `full_b1200_x.mrd` | flow + breathing + kicks | 1200 | x | no |
| `full_b1200_y.mrd` | flow + breathing + kicks | 1200 | y | no |
| `full_b1500_x.mrd` | flow + breathing + kicks | 1500 | x | no |
| `full_b1500_y.mrd` | flow + breathing + kicks | 1500 | y | no |
| `full_b2000_x.mrd` | flow + breathing + kicks | 2000 | x | no |
| `full_b2000_y.mrd` | flow + breathing + kicks | 2000 | y | no |

Pipeline: `pipeline/raw.mrd` (full motion, from `run_sims.jl --assemble`), `reconstruction/results/dwi.nii.gz` with its `bvals` and `bvecs`.

## Results

- Full motion: 30/30 volumes in `results/dwi.nii.gz` (b=0 fit: delay -0.00 us, phase 0.000 rad).
- Ghost test: fitted delay 3.25 us (3 us simulated), phase 0.002 rad. See `results/ghosts.png`.
- Attenuation, S/S0 at b = [0, 500, 1000]: IVS (flow): 1.00 / 0.87 / 0.84, outer (static): 1.00 / 0.95 / 0.92. See `results/attenuation.png`.
