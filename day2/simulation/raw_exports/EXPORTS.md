# Day 2 simulation exports (team 18)

Generated 2026-12-01 22:55 UTC by `../tasks_1_2_simulate.jl`.
Sequences: our level 1 exports `../sequences/my_dwepi_M1.seq` (b = 0) and `../sequences/my_dwepi_M2.seq` (b = 500 s/mm², x).
Phantom: 2D placenta of day2_dwi_epi_simulation.ipynb (ivs + outer), KomaMRI 0.15.0.

| File | Phantom configuration | b (s/mm²) |
|---|---|---|
| `placenta_flow_b0.mrd` | flow only (ivs + outer), sequence starts at t = 0 | 0 |
| `placenta_flow_b500.mrd` | flow only (ivs + outer), sequence starts at t = 0 | 500 (x) |
| `placenta_fullmotion_b0.mrd` | flow + breathing + fetal kicks (compiled), sequence starts at t = 2.1 s | 0 |
| `placenta_fullmotion_b500.mrd` | flow + breathing + fetal kicks (compiled), sequence starts at t = 2.1 s | 500 (x) |

No hardware delay in these four files: `../task_4_hw_delay.jl` appends the hardware-delay files (Task 4) in a section of their own. `previews.mat` holds direct-reconstruction magnitudes for a quick look.

## Task 4: hardware-delay files (N/2 ghosts)

Generated 2026-12-01 22:56 UTC by `../task_4_hw_delay.jl`. A direct reconstruction without ghost correction shows N/2 ghosts; the readout-delay and even–odd phase fit of the reconstruction stage should remove them.

| File | What it contains | b (s/mm²) |
|---|---|---|
| `placenta_flow_b0_hwdelay3us.mrd` | flow only (ivs + outer), simulated with `my_dwepi_M1_hwdelay3us.seq` (ADCs 3 µs early = gradients 3 µs late), trajectory of the ideal `my_dwepi_M1.seq` attached | 0 |
| `placenta_flow_b500_hwdelay3us.mrd` | flow only (ivs + outer), simulated with `my_dwepi_M2_hwdelay3us.seq` (ADCs 3 µs early = gradients 3 µs late), trajectory of the ideal `my_dwepi_M2.seq` attached | 500 (x) |
