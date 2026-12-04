# Team 05: placenta diffusion MRI pipeline

MRI TogetherThon 2026 (30 November – 4 December), Team 05: Sabian, Argya, Jordan, Kazuki, Josh.

An end-to-end pipeline for placental diffusion (IVIM) MRI, built one stage a day: a diffusion-weighted EPI sequence, its simulation on a digital placenta, image reconstruction, denoising, motion correction, IVIM maps (ADC, D, f) and a QC report. One command runs all of it:

```bash
sh ~/team/run_pipeline.sh        # no arguments, about 10 min, writes ~/data/team05_pipeline_run
```

![The whole pipeline: inputs, the eight stages, and a real picture of what each one writes](docs/figures/pipeline_overview.png)

*Every picture above comes from one clean run of `main` (`bb10356`, 25 volumes, phantom only). Remake it with [`day5/make_pipeline_overview.py`](day5/make_pipeline_overview.py).*

The stage contracts are in [`stages/`](stages) and in the [organisers' pipeline repository](https://github.com/mcencini/mritogetherthon-pipeline).

| Stage | Day | Folder | Status |
|---|---|---|---|
| Sequence | 1 | [`day1/`](day1) | ✅ done |
| Simulation + reconstruction | 2 | [`day2/`](day2) | ✅ done |
| Post-processing (denoising + motion correction) | 3 | [`day3/`](day3) | ✅ done |
| QC, segmentation, analysis (ADC, D, f maps, metrics) | 4 | [`day4/`](day4) | ✅ done |
| Full pipeline (`run_pipeline.sh`), six problems found and handled | 5 | root, [`day5/`](day5) | ✅ done |

---

## Day 1 · Sequence

**Output:** [`day1/sequence/output/`](day1/sequence/output): `sequence.seq`, `bvals`, `bvecs`, as the [sequence contract](stages/sequence) asks.

### The b-values: what we measure

We chose 16 b-values from our literature review of placental IVIM: dense below 50 s/mm² for the fast blood signal (f, D\*), b = 0 as the reference, and a few up to 1000 s/mm² for tissue diffusion (D). Each b-value is applied along x, y and z (averaged later in the IVIM analysis), and at b = 750 s/mm² we add 6 non-collinear dual-gradient directions (`[1,±1,0]`, `[1,0,±1]`, `[0,1,±1]`, normalised) to form a 9-direction tensor shell, giving **52 volumes** in total (on Day 5 the default became a shorter 25-volume design, see [TADRED](#can-we-scan-fewer-b-values-tadred) below). Why: every placental study in our review uses at least 3 orthogonal directions, and a diffusion tensor needs at least 6 non-collinear ones. FA inside the placenta is low (about 0.2–0.45; Javor et al., 2013; Hutter et al., 2021), while the uterine wall and the perfusion signal are more anisotropic (Slator et al., 2018, 2021). The extra shell lets us measure that instead of assuming it.

`0, 3, 5, 10, 20, 35, 50, 75, 100, 150, 200, 250, 350, 500, 750, 1000` s/mm²

![Our 16 b-values, bunched at the low end](docs/figures/day1_bvalues.png)

### The sequence: how the scanner measures it

A diffusion-weighted spin-echo EPI written in PyPulseq ([`day1/pulseq/level1_beginner.py`](day1/pulseq/level1_beginner.py), milestones 1–4), assembled into one multi-volume file by [`day1/sequence/make_sequence.py`](day1/sequence/make_sequence.py). We added a fat-saturation pulse before each excitation. Fat suppression is standard in body DWI, because fat stays bright at high b (it barely diffuses) and its chemical shift causes ghosting in EPI (Palombo et al., 2026). It is also used in fetal MRI protocols (Akram et al., 2026). We found no placental study that tests it directly.

| | |
|---|---|
| Volumes | **Default, 25** ([`protocol.txt`](day1/sequence/protocol.txt)): 7 b-values × 3 orthogonal directions + 4 b = 0 spread through the scan (volumes 0, 7, 15, 24). **Full design, 52** ([`protocol_full.txt`](day1/sequence/protocol_full.txt)): 1 × b = 0, 15 b-values × 3 directions, + 6 non-collinear directions at b = 750 s/mm² |
| Geometry | 1 slice, FOV 240 × 240 mm, 64 × 64, 3 mm |
| Fat sat | Gaussian 90° saturation pulse (`15 ms`, BW `200 Hz`, `−3.4 ppm` = `−217.1 Hz` at `B0 = 1.5 T`) + z spoiler (`+16.2 ms`/TR; `FAT_SAT = True`) |
| Timing | TE 44.3 ms for the default (46.5 ms in the full design, the shortest that reaches b = 1000), TR 1.5 s (`83.2 ms` active + `1416.9 ms` delay), 2 dummy TRs first (81.0 s in total for 52 volumes) |
| Readout | EPI, 30 % ramp sampling, partial Fourier 0.75, 3 navigators; every EPI line carries a `LIN` label (k-space line 47 … 0), read on Day 2 as `idx.kspace_encode_step_1` |
| Checks | organisers' `check_seq.py`: 23 of 24 passed (see dummy scans below) · `verify_volumes.py`: every volume (25/25, and 52/52 for the full design) matches `bvals`/`bvecs` · `check_tensor_design.py`: MD = 0.002 mm²/s, FA = 0.0 |

**Dummy scans (added on Day 2).** Two full TRs with RF and gradients but no readout come before the first volume. Without them, the first volume (our only b = 0) starts from full magnetisation, while every later volume only recovers to the T1 steady state: 1 − e^(−TR/T1) = 1 − e^(−1.5/1.65) ≈ 61 % in the placenta phantom. The Day 2 simulation showed this: b = 0 came out about 1.6× brighter than everything else, which an IVIM fit would read as a fake blood fraction of about 0.4. The dummy pulses are tagged `preparation` (and phase-shifted 180°, so PyPulseq stores them separately), so they are played but not counted as imaging excitations. On Day 5 we found that the fat-sat pulse inside the dummy TRs did not get that 180° shift, which tipped water by about 1.6° and left the first b = 0 about 1.8 % dark (Sabian); it is shifted too now (Kazuki). The one failed organisers' check is the total-duration rule (81.0 s ≠ 52 × 1.5 s), which assumes no dummy scans. `make_sequence.py --dummy 0` builds the old version.

![One volume of the sequence: RF, readout, phase and slice gradients](docs/figures/day1_sequence_diagram.png)

*One volume (b = 1000 s/mm² along x): the 90° pulse, three navigator echoes, the two diffusion gradients around the 180° pulse, then the EPI readout.*

### Can we scan fewer b-values? (TADRED)

In [`day1/placenta_b_optimisation.ipynb`](day1/placenta_b_optimisation.ipynb) we simulated 5,000 voxels with known parameters and used TADRED to pick a shorter protocol.

- **ADC (D only), 4 b-values:** TADRED picked 350, 500, 750, 1000 and beat random and evenly spaced subsets (RMSE 9.1–9.5 vs 11.1 and 15.8 × 10⁻⁵ mm²/s; all 16: 7.3 × 10⁻⁵).
- **IVIM (f, D, D\*), 8 b-values:** TADRED picked 0, 10, 20, 200, 250, 350, 500, 750. With fair fitting limits, all 16 b-values remain best for f; TADRED's network gives the lowest D error.
- **Noise matters:** a network trained at SNR 30 holds up at SNR 15 but falls behind standard fits at SNR 50, so it should be trained at the SNR measured on the phantom.

![IVIM error for f, D and D* across protocols](docs/figures/day1_ivim_fair_comparison.png)

![Error at SNR 15, 30 and 50](docs/figures/day1_snr_stress_test.png)

**Since Day 5 the 8-value TADRED design is the default**, with three extra b = 0 spread through the scan as a steady reference: 25 volumes in [`protocol.txt`](day1/sequence/protocol.txt). It halves the pipeline's runtime (see [Day 5](#day-5--full-pipeline)). The 52-volume design is kept in [`protocol_full.txt`](day1/sequence/protocol_full.txt); copy it over `protocol.txt` to build it.

### Run it

```bash
cd ~/team/day1/sequence
python make_sequence.py          # protocol.txt -> output/ (about 2 min)
python verify_volumes.py         # checks every volume's b-value and direction
python check_tensor_design.py    # sanity-checks DTI fit (MD, FA) on b = 0 + 750 shell
```

---

## Day 2 · Simulation and reconstruction

**Output:** [`day2/simulation/output/raw.mrd`](day2/simulation/output) → [`day2/reconstruction/output/dwi.nii.gz`](day2/reconstruction/output), as the [simulation](stages/simulation) and [reconstruction](stages/reconstruction) contracts ask.

![Day 2: from our Day 1 sequence to dwi.nii.gz](docs/figures/day2_overview.png)

### What we simulated

Our 52-volume Day 1 sequence on the placenta phantom in KomaMRI: blood flow in the intervillous space, breathing (5 mm, 12 breaths/min) and three fetal kicks, repeating every 5 s. The full 78 s scan takes about 15 minutes to simulate (about 12 s per volume).

| Check | Result |
|---|---|
| `raw.mrd` | 52 volumes (`idx.repetition` 0–51), each with k-space lines 0–47 once (`idx.kspace_encode_step_1`), plus 3 navigator echoes flagged as navigation data |
| `dwi.nii.gz` | 64 × 64 × 1 × 52, 3.75 × 3.75 × 3 mm, volumes in `bvals` order, all values finite |

### What we found

**Blood fades at b = 750 (Task 3).** Regions come from the phantom itself: the fastest and slowest quarter of the intervillous space by spin speed, and the static outer tissue.

| Region | Pixels | Speed | S(750) / S(0) |
|---|---|---|---|
| Fast blood | 104 | 6.2 mm/s | 0.14 |
| Slow blood | 104 | 0.2 mm/s | 0.60 |
| Static tissue | 194 | 0 | 0.69 |

Volume 1 starts only 1.5 s after volume 0, so it is T1-saturated: every region is dimmer before diffusion plays any part (slow blood 0.60 = 1 − e^(−1.5/1.65), its T1 alone). Fast ÷ slow blood shares one T1 and cancels this: **fast blood keeps about 23 % of its signal**, in line with Sabian's separately relaxed simulation (27–28 %).

**N/2 ghosts from a 3 µs gradient delay (Task 4).** We simulated with every readout 3 µs early but gave the reconstruction the ideal trajectory, as a real scanner does. Our three navigator echoes measure the even–odd shift (0.42 samples) and remove it.

| Reconstruction | Ghost / object |
|---|---|
| No delay | 2.2 % |
| 3 µs delay, no correction | 45.1 % |
| 3 µs delay, navigator correction | 1.4 % |

**Only flowing blood fades, and only along x and y.** A second, flow-only run of all 52 volumes with the two dummy TRs (Sabian; `runs/flow_only_dummy_trs/`), signal in the intervillous space as a percentage of b = 0:

| b (s/mm²) | x | y | z |
|---|---|---|---|
| 200 | 86.9 | 86.6 | 101.8 |
| 750 | 77.9 | 77.6 | 102.3 |
| 1000 | 75.8 | 75.1 | 102.5 |

- The phantom is 2D: its flow moves at most 0.25 mm in z, so z gradients see no flow while x and y agree. Averaging x, y and z (our Q2 plan) would dilute the blood fraction; for this phantom, average x and y only.
- Static outer tissue stays at about 100 % at every b: the phantom has flow but no ordinary tissue diffusion, so a fitted D will come out near 0.
- **No rebound.** Hutchinson et al. (2025) predict that maternal flow makes the signal rise again near b ≈ 200 s/mm², and our 16 b-values bracket it (Q1). Simulating all 16 along x and y, the fastest quarter of the IVS fell steadily to about 27 % at b = 1000 and never rose again.
- With the dummy TRs, b = 0 is at the same T1 steady state as the rest: b = 3 reads about 100 % (61 % without them).
- Flow repeats every 1 s and TR is 1.5 s, so consecutive volumes catch two flow phases (about 3 % difference in mean IVS speed).

**A fetal kick wipes out two volumes.** Volumes 38 (b = 500) and 48 (b = 750) start during kick 2. Volumes 8, 18 and 28 hit the same kick at low b and look normal: strong diffusion gradients turn tissue motion into signal loss. Day 3 (motion correction) and Day 4 (outlier rejection) need to handle this.

### Fixes along the way

| Problem | Effect | Fix |
|---|---|---|
| No `LIN` label in the Day 1 sequence | Every line in `raw.mrd` had `kspace_encode_step_1 = 0` | Label each EPI line with its k-space index (47 … 0) in `level1_beginner.py` |
| Compiled motion covers 0–5 s, not periodic | Blood flow and breathing stop after 5 s of a 78 s scan | Make the compiled motion periodic (5 s) |
| Volume 0 starts fully relaxed | b = 0 is about 1.6× brighter than every other volume, biasing the IVIM S0 | Two dummy TRs (no readout) before volume 0, in the Day 1 sequence (Sabian). Verified on the flow-only run; **the full-motion `raw.mrd` above is still the pre-dummy run** and is re-simulated next |
| `KomaMRIBase` not importable in the Docker image | `setup.jl` fails | Add it to `~/.julia/environments/v1.12/Project.toml` (one line, see below) |

### Files

| File | What it contains |
|---|---|
| `day2/simulation/sequences/test_b0_b750/` | 2-volume cut of the protocol (b = 0; b = 750 along x), same TE, plus `sequence_hwdelay3us.seq` |
| `day2/simulation/raw_exports/flow_b0_b750.mrd` | Flow-only phantom, test sequence |
| `day2/simulation/raw_exports/motion_b0_b750.mrd` | Full-motion phantom, test sequence |
| `day2/simulation/raw_exports/flow_hwdelay3us_b0_b750.mrd` | Flow-only, 3 µs delay, ideal trajectory attached |
| `day2/simulation/output/raw.mrd` | Full motion, all 52 volumes: the pipeline file (the current run, before the dummy TRs; `sequence.seq` next to it is the sequence it was simulated from) |
| `day2/reconstruction/output/dwi.nii.gz` | Its reconstruction, with `bvals` and `bvecs` |
| `day2/simulation/runs/no_dummy_trs/`, `day2/reconstruction/runs/no_dummy_trs/` | The first full run, before the dummy TRs, kept for comparison (`raw.mrd`, `dwi.nii.gz`, `all_volumes.png`) |
| `day2/reconstruction/mrd_recon.py`, `reconstruct.py` | Reconstruction: navigator ghost correction, ramp-sample regridding, partial Fourier by zero filling |
| `day2/simulation/flow_attenuation.py`, `day2/reconstruction/ghost_demo.py` | Task 3 and Task 4 analyses |
| `day2/simulation/runs/flow_only_dummy_trs/`, `day2/reconstruction/runs/flow_only_dummy_trs/` | Flow-only phantom, all 52 volumes, with the two dummy TRs: `sequence.seq`, `bvals`, `bvecs`, `raw.mrd`, `dwi.nii.gz` |
| `day2/simulation/make_raw.jl`, `day2/reconstruction/reconstruct_dwi.py` | Command-line versions of the two stages (flow-only phantom; reconstruction without ghost correction, falls back to `--seq` if a file has no stored trajectory) |
| `day2/simulation/day2_simulation_sabian.ipynb` | Sabian's notebook: speed-based regions, the 16-b x/y rebound test, the first per-volume tests |

### Run it

```bash
# once per container: let the phantom helpers import KomaMRIBase
E=~/.julia/environments/v1.12; mkdir -p $E && cp /opt/julia/env/Project.toml /opt/julia/env/Manifest.toml $E/ && sed -i '/^\[deps\]/a KomaMRIBase = "d0bc0b20-b151-4d03-b2a4-6ca51751cb9c"' $E/Project.toml
```

Then open `day2/simulation/day2_dwi_epi_simulation.ipynb` (Julia 1.12), run Sections 0–1, and the Team 05 phases (2b–8) below them. Phase 8 writes `raw.mrd` and calls the reconstruction:

```bash
cd ~/team/day2/reconstruction
python reconstruct.py            # ../simulation/output/raw.mrd -> output/dwi.nii.gz
```

## Day 3 · Post-processing

**Question:** the organiser notebook fits a T2\*-diffusion model to a real ZEBRA placenta scan (Hannover, 100×100×40, 102 volumes: 12 b-values × 3 directions × 3 echo times). Can we clean the data first, with denoising and motion correction, so the maps are closer to the truth? Full write-up: [`day3/TEAM05_DAY3_SUMMARY.md`](day3/TEAM05_DAY3_SUMMARY.md).

**How we judged it.** The real scan has no ground truth, so we built a synthetic placenta from it with **known** two-compartment maps (f, T2\*p, Dp, T2\*t, Dt), then added noise and motion we control. Every method is scored on the same sets by one scorer ([`t5_shared.py`](day3/team05_pipeline/t5_shared.py)): the median error of each fitted parameter against the truth.

![f error by denoising method](docs/figures/day3_f_error.png)

### What we found
1. **The scan's noise is not the textbook kind** (Argya). Measured in the air, it is spatially correlated (neighbour correlation 0.30 / 0.16) and non-central χ, with a floor above the Rician one. Plain MP-PCA misreads it and estimates σ about 3× too low, so it removes almost nothing ([Henriques et al. 2023](https://doi.org/10.1162/imag_a_00049)).
2. **The recipe that works** is Argya's variant V6: PCA with the σ measured in the air (`genpca`), then the noise-floor correction M = √max(M² − ⟨M²⟩<sub>air</sub>, 0), then a least-squares fit. On realistic noise the f error falls from **14.5 % to 7.7 %**; ADC 4.8 %, Dt 6.9 %, T2\*t 3.5 %.
3. **Never correct twice.** A floor correction followed by a Rician-likelihood fit pushes f down by 13 % at SNR 20 and 29 % at SNR 10.
4. **Self-supervised ML did not beat PCA.** Patch2Self and our J-invariant MLP denoisers (7 activations, CPU) cleaned the images but left the f error at 11–15 %. These methods assume spatially independent noise ([Wu et al. 2025, Replace2Self](https://doi.org/10.1109/TMI.2025.3552611)), which this scan does not have.
5. **Motion** (Josh, [`day3/motion/`](day3/motion)): rigid registration to b0 plus rejection of dropout volumes. On the known-motion set, MP-PCA alone gives f 7.1 %, and adding registration + rejection gives **6.6 %**, with 3/3 dropouts caught and 0 good volumes lost. Registering to a one-compartment model prediction failed: that prediction cannot follow two-compartment data ([`t5_motiondiag.py`](day3/team05_pipeline/t5_motiondiag.py)).

### On the real scan
Whole placenta (9,771 voxels), medians, notebook default → Team 05 recipe: f 0.372 → 0.397, Dt 0.00197 → 0.00182 mm²/s, T2\*t 155 → 158 ms, Dp stuck at a fit bound 15.1 % → 12.5 % of voxels. The measured b0 SNR is about 50–90, not the notebook's default of 20.

**Overall challenge answer** (notebook §7b): use the **two-compartment T2\*-IVIM model**, which wins the voxel-wise BIC in ~89 % of voxels. Trust T2\*t and Dt (3–7 % error on known truth), read f regionally (7–12 %), and treat T2\*p and Dp with caution.

Kazuki ran the same steps on the second real dataset (Nottingham, 19 b-values). MP-PCA changed the maps little and D\* often hits its bound, the same pattern as Hannover ([`day3/kazuki_real_data/`](day3/kazuki_real_data)).

### Files
| Path | What |
|---|---|
| [`day3/team05_notebook/`](day3/team05_notebook) | the organiser notebook, filled in by Argya, with §7a (denoising) and §7b (overall answer) |
| [`day3/team05_pipeline/`](day3/team05_pipeline) | test sets and scorer (`t5_synth.py`, `t5_shared.py`), denoisers (`t5_denoise.py`), final run (`t5_final.py`), noise tests (`t5_corrtest.py`, `t5_floortest.py`) |
| [`day3/motion/`](day3/motion) | Josh's motion correction (phantom + ZEBRA) |
| [`day3/team05_pipeline/antigravity/`](day3/team05_pipeline/antigravity) | PyTorch J-invariant MLP activation sweep |

### Run it
```bash
cd ~/team/day3/team05_pipeline
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # avoids thread oversubscription (MP-PCA 46 min -> 77 s)
python t5_shared.py make                     # known-truth test sets -> ~/data/zebra-placenta/team05_output/shared/
python t5_final.py                           # real scan: before/after maps + summary.csv -> team05_output/final/
python t5_shared.py score <denoised.nii.gz> --set corr_snr20 --fit mse --label my_method
```

**Data use.** The scans and everything derived from them (synthetic sets, maps, image figures) stay in `~/data`, outside this repository. Only code and summary numbers are committed here.

## Day 4 · QC, segmentation and analysis

**Output:** [`day4/analysis/analyze.py`](day4/analysis/analyze.py) writes `adc.nii.gz` + `metrics.json` (plus `d.nii.gz`, `f.nii.gz`), as the [analysis contract](stages/analysis) asks. [`day4/analysis/qc_and_segment.py`](day4/analysis/qc_and_segment.py) does volume QC and placenta segmentation in one call (notebook §8.5).

**Data.** The organisers' notebook copies the Hannover ZEBRA scan (102 volumes, 3 TEs) and plants four faults in the copy: a slice dropout in volume 4 (b 20) and volume 79 (b 500), motion inside volume 58 (b 300) and extra noise in volume 20 (b 30). We picked our checks and thresholds first and looked at the answer after. The experts' placenta mask is only used to score.

### Volume QC (Josh)

DTIPlayground's SLICE_Check and INTERLACE_Check, plus our own background-noise check. Scripts and full notes: [`day4/qc/`](day4/qc).

![INTERLACE_Check rotation per volume](docs/figures/day4_interlace_rotation.png)

- **We raised the INTERLACE rotation threshold from 0.5° to 1.5°.** Intact volumes sit up to 0.9°: odd and even slices are 8 mm apart, so registering them jitters. At 0.5° the default dropped 20 intact volumes. 1.5° is about one voxel at the edge of the field of view.
- **That cost us volume 79.** The default only caught it at 0.53°, by luck. Its hole is small and at b 500, where the signal is already low, so no whole-slice check sees it.
- **Noise needs its own check.** σ of the background (1.4826 × MAD outside the body) is 4.1× the median in volume 20, and no correlation check flags it. We flag σ > 1.5× the median.
- **Volumes 93 and 95 are probably false alarms.** Both are intact b = 1000 volumes (8.2° and 2.3°), where the signal is lowest and registration is least stable. We kept them dropped: we had decided the rule before scoring.

| Check | Dropped | Planted faults found | Intact dropped |
|---|---|---|---|
| DTIPlayground default | 23 | 3 of 4 (4, 58, 79) | 20 |
| DTIPlayground, rotation 1.5° | 8 | 2 (4, 58) | 6 |
| Background noise | 1 | 1 (20) | 0 |
| **Ours: tuned + noise** | **9** | **3 (4, 20, 58)** | **6** |

Our drop list is `[4, 7, 10, 20, 52, 55, 58, 93, 95]`. Volumes 7, 10, 52 and 55 are not planted, but they are real dropouts in the original scan: ZEBRA reads its three TEs after one diffusion preparation, so a real event shows up at all three TEs (4, 7, 10 and 52, 55 are such sets). On the original scan, the analysis drops only those five: `[4, 7, 10, 52, 55]`.

### Placenta segmentation (Kazuki, Argya, Josh)

All methods threshold the same smoothed maps inside the body: b = 0 signal, the T2 ratio (longest ÷ shortest TE), and tensor MD or MSK (mean signal kurtosis). Kazuki's write-up, with KMeans and the rejected trials: [`day4/segmentation/`](day4/segmentation).

![Mask volume vs Dice for every segmentation we tried](docs/figures/day4_segmentation.png)

- **No mask is good enough for placenta-only numbers.** The best Dice is 0.53, against the 0.6–0.8 our literature review found for automatic methods.
- **The MD window decides between size and overlap.** MD ≥ 3 × 10⁻³ mm²/s gets the volume right (621 mL vs 625) but misses the placenta core (Dice 0.32). A lower window finds more of the placenta but leaks into the fetus and nearby soft tissue (1,000–1,700 mL).
- **A reference-free check does not track accuracy.** Ours asks for one connected piece, a plausible volume, and Dice ≥ 0.8 against the same segmentation with no QC and with every threshold ±10 %. It fails the team default (Dice 0.51), because the −10 % run grows into soft tissue. Kazuki's similar check passes his MD 3.0–6.0 mask, at Dice 0.32.

### Analysis stage (Sabian)

[`day4/analysis/analyze.py`](day4/analysis/analyze.py) averages the directions of each b-value, removes the noise floor (√max(M² − 2σ², 0), σ from the background median), then fits:

| Map | Fit | b-values (s/mm²) |
|---|---|---|
| `adc.nii.gz` | S²-weighted log-linear, mono-exponential | all ≤ 1000 |
| `d.nii.gz` | same fit | ≥ 200 |
| `f.nii.gz` | segmented: f = 1 − S0(D fit) / S0(measured) | |

D\* is not fitted: its test-retest error is above 50 % with almost every method in our review. On synthetic data (D = 1.7 × 10⁻³, f = 0.30) it recovers D and f exactly down to SNR 20. On the Day 3 phantom output, the ADC is within −1.4 % of the motion-free truth (R² 0.975).

On the original Hannover scan, one TE at a time, five real dropouts removed, whole-body mask (we have no reliable placenta mask yet):

| TE (ms) | SNR b0 | ADC (×10⁻³ mm²/s) | D (×10⁻³ mm²/s) | f |
|---|---|---|---|---|
| 117 | 33 | 3.35 | 1.63 | 0.51 |
| 161 | 31 | 3.47 | 1.68 | 0.53 |
| 205 | 27 | 3.44 | 1.64 | 0.54 |

SNR falls with TE, as it should. The ADC is close to that of amniotic fluid (about 3.0 × 10⁻³ at 37 °C), which fills much of the mask. f rises with TE because blood has a longer T2 than tissue.

### Files

| Path | What |
|---|---|
| [`day4/qc/`](day4/qc) | QC track: default and tuned DTIPlayground runs, noise check, the reveal table |
| [`day4/analysis/`](day4/analysis) | `analyze.py` (analysis stage), `hannover_input.py` (split the scan by TE), `qc_and_segment.py` + `team05_protocol.yml` (§8.5), `check_qc_and_segment.py` (scores it against the experts' mask) |
| [`day4/segmentation/`](day4/segmentation) | Kazuki's `segment.py`, `segment_kmeans.py`, settings and comparison tables |
| [`day4/qc-segmentation/`](day4/qc-segmentation) | the organiser notebook with Argya's answers |
| [`day4/make_readme_figures.py`](day4/make_readme_figures.py) | the two figures above |

### Run it

```bash
cd ~/team
export OMP_NUM_THREADS=1
python3 day4/qc/step1_default_qc.py && python3 day4/qc/noisy_volume.py && python3 day4/qc/step2_tuned_qc.py   # ~7 min
python3 day4/analysis/qc_and_segment.py ~/data/zebra-placenta/day4_output/bids ~/data/zebra-placenta/day4_output/qc_and_segment   # ~3 min
python3 day4/analysis/hannover_input.py
for d in ~/data/zebra-placenta/team05_analysis/te*; do python3 day4/analysis/analyze.py --in $d/in --out $d/res; done
```

## Day 5 · Full pipeline

[`run_pipeline.sh`](run_pipeline.sh) at the root runs nine timed stages in order, with no arguments and no manual steps:

    sequence -> simulation -> noise -> reconstruction -> denoising -> postprocessing -> labels -> analysis -> qc

Each stage reads the previous stage's files from `~/data/team05_pipeline_run` and writes its own there (the stage contracts are in `stages/*/README.md`). The [overview figure](#team-05-placenta-diffusion-mri-pipeline) at the top shows one picture per stage.

### Timing

We ran it the way the organisers will: a fresh home folder holding only `team/` (`main` at `bb10356`) and `material/` (read-only), a throwaway container on the latest environment image, and `sh team/run_pipeline.sh` with no arguments. It exited 0 after **574 s (9.6 min)**.

| Stage | Wall time | Peak memory |
|---|---|---|
| 1. Sequence | 58.1 s | 751 MB |
| 2. Simulation | 439.0 s | 3298 MB |
| 3. Noise | 0.3 s | 68 MB |
| 4. Reconstruction | 11.2 s | 95 MB |
| 5. Denoising | 2.2 s | 118 MB |
| 6. Motion correction (`postprocessing`) | 57.0 s | 222 MB |
| 7. Labels + analysis | 4.4 s | 121 MB |
| 8. QC | 0.6 s | 77 MB |

The simulation is 77 % of the runtime and sets the memory peak. The same run with the 52-volume design took 1057 s. Every stage runs with `OMP_NUM_THREADS=1`, because on Day 3 thread oversubscription made MP-PCA denoising take 46 min instead of 77 s.

### What the numbers say

The pipeline phantom (the organisers' `ivs + outer`) has relaxation and maternal blood flow, but **no diffusion**. So the right answers are known: static tissue must keep S(b)/S(0) = 1 and an ADC of 0, and any decay in the blood space comes from the flow alone. A whole-mask placenta window is the wrong yardstick for this phantom (median ADC 3.8 ×10⁻⁵ mm²/s, 38 % negative), so [`phantom_labels.py`](day4/analysis/phantom_labels.py) splits the mask by region from the phantom's own spin positions. The labels are used for scoring only, never in the fit.

| Region | Voxels | ADC median (×10⁻⁵ mm²/s) | IQR (×10⁻⁵) | Negative |
|---|---|---|---|---|
| Static tissue (truth 0) | 153 | **−2.3** | 15 | 60 % |
| Blood space (flow only) | 367 | 3.6 | 90 | 38 % |
| Mixed edge voxels | 184 | 21 | 74 | 21 % |

Static tissue fits to 0 (`static_adc_ok`: \|median\| < 10⁻⁴), and about half the values are negative because they scatter around a true value of 0. Its signal stays within 3.5 % of b = 0 at every b (1.010, 1.016, 1.013, 1.007, 1.023, 1.035, 1.029 at b = 10 … 750). That remaining bias is the flow ghosts of problem 1 below.

**QC** ([`day4/qc/pipeline_flags.py`](day4/qc/pipeline_flags.py), Sabian) adds a `qc` block to `metrics.json` and writes `analysis/qc.json`. It flags a bad run but never stops it. On this run all seven checks pass:

| Check | Value | Limit |
|---|---|---|
| motion (largest shift found, voxels) | 0.21 | 1 |
| rejected volumes | 0 of 25 | 20 % |
| fit coverage | 100 % | 90 % |
| mask size (fraction of the image) | 0.17 | 0.02–0.6 |
| SNR at b = 0 | 22.7 | 10 |
| b = 0 consistency (spread of the 4 b = 0) | 1.1 % | 2 % |
| static bias (worst S(b)/S(0) − 1) | 3.5 % | 5 % |

### Six problems we found, and what we did

On Day 5 we reviewed the whole pipeline against the literature and against what the phantom must give. The full write-up with before/after figures is the team PDF shared in Slack.

| # | Problem | What we did | Status |
|---|---|---|---|
| 1 | Flowing blood ghosts onto static tissue, which reads up to 6 % too bright at b > 0 | Diagnosed; optional flow-compensated mode `DIFFUSION=m2` (Sabian). Default kept on purpose, see below | explained, option added |
| 2 | The only b = 0 read about 2 % dark | 4 b = 0 spread through the scan and averaged (Kazuki); fat-sat phase in the dummy TRs (Sabian, Kazuki) | ✅ fixed |
| 3 | Scoring a no-diffusion phantom against a placenta ADC window | Score each region against its own target, plus static S(b)/S(0) per b (Sabian) | ✅ fixed |
| 4 | The simulation had no noise, so denoising had nothing to do | Complex Gaussian noise in k-space (σ = 107, SNR 25), PCA denoising before motion correction (Argya, Josh) | ✅ fixed |
| 5 | Motion correction moved a phantom that does not move (up to 0.6 mm) | Still-series guard: if every shift found is below 0.25 voxel, copy the volumes unchanged (Sabian) | ✅ fixed |
| 6 | 17.6 min per run, 82 % of it simulation | 25-volume TADRED protocol: 574 s (Kazuki) | ✅ fixed |

#### Problem 1: why the default is not flow-compensated

Static tissue reads brighter at b > 0. Cause: the moving blood picks up phase in the diffusion gradients, from its velocity (about 2/3) and acceleration (most of the rest), and that signal ghosts along the phase-encode axis onto static tissue. Readout motion, crushers and partial Fourier were tested and ruled out as the main cause.

`DIFFUSION=m2 sh run_pipeline.sh OUT` builds the same protocol with velocity- and acceleration-compensated encoding (M1 = M2 = 0). Full pipeline, 25-volume protocol, noise-free (`NOISE_SIGMA=0`), both runs exit 0 and QC pass:

| b | static S(b)/S(0), mono | static, **m2** | blood, mono | blood, m2 | flow signal (pair) |
|---|---|---|---|---|---|
| 10 | 1.062 | **1.002** | 0.989 | 0.999 | 0.990 |
| 200 | 1.035 | **1.011** | 0.912 | 0.988 | 0.923 |
| 500 | 1.051 | **1.011** | 0.880 | 0.984 | 0.894 |
| 750 | 1.053 | **1.011** | 0.859 | 0.987 | 0.870 |
| max off 1.00 | 6.2 % | **1.1 %** | | | |

m2 brings static tissue within 1.00 ± 0.02, but the blood then keeps about 99 % of its signal: **compensation also removes the flow decay that IVIM measures**, so f would come out near 0. The default stays monopolar on purpose. m2 is a reference to pair with it (the flow signal is the mono / m2 ratio, [`compare_modes.py`](day1/sequence/compare_modes.py)); a paired acquisition is future work. m2 costs a longer TE and sequence build (131 s against 71 s).

#### Problems 2 + 6: the shorter protocol

25 volumes: 21 diffusion-weighted (b = 10, 20, 200, 250, 350, 500, 750 s/mm², three orthogonal directions each) plus four b = 0 at volumes 0, 7, 15 and 24. In the clean run above the four b = 0 read 1.005, 0.989, 1.004 and 1.002 of their mean in static tissue. The fat-sat fix removed the dark first b = 0; the small dip left at volume 7 most likely comes from the flow (each volume lands at a different point of the 1 s flow cycle), and averaging the four absorbs it. Three directions cannot identify a full diffusion tensor. Timings, b = 0 comparisons and limitations: [`day5/short_protocol/`](day5/short_protocol/README.md).

### Files

| File | What it does |
|---|---|
| [`run_pipeline.sh`](run_pipeline.sh) | runs the nine stages, times each one, writes `timing.log` |
| [`day2/simulation/add_noise.py`](day2/simulation/add_noise.py), [`day5/noise/`](day5/noise) | the noise stage and its checks |
| [`day3/denoising/denoise_dwi.py`](day3/denoising/denoise_dwi.py), [`noise_floor.py`](day3/denoising/noise_floor.py) | the denoising stage |
| [`day4/analysis/phantom_labels.py`](day4/analysis/phantom_labels.py) | region labels from the phantom's spin positions (scoring only) |
| [`day4/qc/pipeline_flags.py`](day4/qc/pipeline_flags.py), [`test_pipeline_flags.py`](day4/qc/test_pipeline_flags.py) | the QC stage and its 10 test cases |
| [`day1/sequence/compare_modes.py`](day1/sequence/compare_modes.py), [`check_moments.py`](day1/sequence/check_moments.py) | problem 1: compares a mono and an m2 run, checks the gradient moments |
| [`day5/short_protocol/`](day5/short_protocol) | problems 2 + 6: timings and b = 0 comparisons |
| [`day5/make_pipeline_overview.py`](day5/make_pipeline_overview.py) | the overview figure at the top, from a pipeline run |

### Run it

```bash
sh ~/team/run_pipeline.sh                                 # default: 25 volumes, noise, ~10 min
NOISE_SIGMA=0 sh ~/team/run_pipeline.sh ~/data/clean       # noise-free, skips denoising
DIFFUSION=m2 sh ~/team/run_pipeline.sh ~/data/m2           # flow-compensated reference (problem 1)
python3 ~/team/day5/make_pipeline_overview.py              # the overview figure (inside the container)
```

---

*AI tools were used for the literature review and to help write the code. All cells were run and all results were checked by the team.*
