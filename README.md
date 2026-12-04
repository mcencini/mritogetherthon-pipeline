# Team 16: placenta diffusion MRI, from the sequence to the analysis

Our pipeline for the [MRI TogetherThon 2026](https://mritogether.esmrmb.org/26m/), one stage a day.
The contracts of the stages are in [`stages/`](stages).

```bash
./run_pipeline.sh            # all five stages, results in ./output
python tests/test_stages.py  # three checks against known truth, no Julia needed
```

| Stage | Day | Folder | Writes |
|---|---|---|---|
| sequence | 1 | [`day1`](day1) | `sequence.seq`, `bvals`, `bvecs` |
| simulation | 2 | [`day2/simulation`](day2/simulation) | `raw.mrd` |
| reconstruction | 2 | [`day2/reconstruction`](day2/reconstruction) | `dwi.nii.gz` |
| postprocessing | 3 | [`day3`](day3) | `dwi.nii.gz`, corrected |
| analysis | 4 | [`day4`](day4) | `adc.nii.gz`, `metrics.json` |

One unattended run in the TogetherThon environment: **exit 0 in 3 min 13 s**, of which the KomaMRI
simulation is 181 s (94 %); peak memory 4.03 GB (largest single process, via `getrusage`). A second
run gave identical numbers. Every number and figure below is from that run.

## How we checked our work

`tests/test_stages.py` runs three tests: stages 4 and 5 on a synthetic phantom whose answer we
know, the partial-Fourier reconstruction against a fully sampled reference, and the 0.55 T QC and
segmentation module on a synthetic three-echo scan with one planted faulty volume. All three pass:

| Check | Result | Truth |
|---|---|---|
| motion correction, recovered shifts | max error **0.100 px** | – |
| ADC in static outer tissue | **1.500 × 10⁻³ mm²/s** | 1.5 × 10⁻³ |
| IVIM `f`, perfused inner region | **0.250** | 0.25 |
| IVIM `f`, static outer region | **0.002** | 0 |
| partial Fourier, NRMSE | zero filling 0.074 → **damped POCS 0.047** | – |
| QC, planted faulty volume | flags **volume 10 only** | volume 10 |
| tensor design rank, 3 directions | **4**, FA reported invalid | 4 |
| segmented placenta volume | **67 ml** (test requires Dice > 0.5) | ellipsoid ≈ 87 ml |

We wrote these because the pipeline's own output cannot tell us whether a fit is right — only
whether it ran.

## 1. Sequence

Single-shot spin-echo EPI with ramp sampling, partial Fourier 6/8 (48 of 64 lines) and 3 navigators;
one 3 mm slice, 240 × 120 mm, 128 × 64, TE 41.1 ms, TR 3 s, 21 s in total. δ = 3.45 ms, Δ = 18.63 ms,
up to 153.6 mT/m per axis. Seven volumes:

| Volume | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| b [s/mm²] | 0 | 15 | 30 | 120 | 180 | 250 | 350 |

The b-values are dense at the low end because placental IVIM lives there; we chose them with TADRED
rather than by habit, and `day1/placenta_b_optimisation.ipynb` shows the comparison against the full
set. Pulseq's timing check passes. Details and the reasoning: [`day1/README.md`](day1/README.md).

![sequence diagram of one volume](day1/figures/sequence.png)

## 2. Simulation

The Day 1 sequence simulated with KomaMRI 0.14.0 on the hands-on's 2D placenta phantom: 65 295 spins,
50 000 of them carrying maternal blood flow in the intervillous space. All 21 s are simulated in one
run, so each volume sees its own motion state: breathing at 12/min, 5 mm along −y (about 0, 4.5, 1.7,
1.7, 4.5, 0, 4.5 mm for volumes 0–6), plus three fetal kicks.

The hands-on's kick times fall between our volumes, which are acquired in ~70 ms every 3 s, so they
would have had no effect at all. We moved each kick onto the centre of a volume — 2, 4 and 6 — so
that the later stages have something real to find.

`raw.mrd` holds 7 volumes × (3 navigators + 48 of 64 lines) × 140 samples, one coil, with the
navigators flagged `ACQ_IS_NAVIGATION_DATA`. 169.8 s on one thread.

![raw.mrd: k-space per volume with the navigator traces](day2/figures/raw_kspace.png)

More, including the five simulated motion variants: [`day2/README.md`](day2/README.md).

## 3. Reconstruction

`day2/reconstruction/recon.py` (~5 s): ramp-sampling regridding from the trajectory of `sequence.seq`,
per-volume Nyquist ghost correction from the navigators, **seam-damped POCS** partial Fourier
(10 iterations, `--pf damped-pocs`; `--pf zero-fill` kept for comparison), 2D FFT → `dwi.nii.gz`
(128 × 64 × 1 × 7).

We moved from zero filling to POCS because zero filling blurs the placenta/fluid boundary where the
IVIM signal is strongest: NRMSE 0.074 → 0.047 against a fully sampled reference, with the measured
k-space samples preserved.

**The navigator correction does nothing in this run**, and that is expected: `phi0` and `phi1` are
0.000 for all seven volumes because the default simulation has no hardware delay. Its value shows in a
separate experiment, with every ADC 3 µs early, where it brings the N/2 ghost from 64 % to 4 % of the
object signal — the figure below is from that experiment, not from the pipeline.

![dwi.nii.gz of the pipeline, all volumes](day2/figures/dwi_overview_full_motion.png)

![N/2 ghost from a 3 µs hardware delay, without and with navigator correction](day2/figures/ghost_hwdelay3us.png)

## 4. Postprocessing

`day3/postprocess.py` reads the reconstructed `dwi.nii.gz` (kept as `dwi_recon.nii.gz`) and writes the
corrected one in the same format.

**Motion correction: in-plane translation only.** The hands-on exercise offers rigid registration for
the breathing, non-rigid for the kicks, and a strategy that switches between them per frame. We
deliberately did not do that. With 7 volumes of a single 2D slice, a non-rigid warp has enough freedom
to flatten the very signal decay that Stage 5 measures, and we could not tell a corrected kick from a
damaged IVIM curve. A 2-pass gradient-magnitude phase correlation anchored to b = 0 is less
ambitious and verifiable: normalised edge maps mean the signal drop at high b does not drag the
estimate.

**Denoising: non-local means, not MP-PCA.** On the 0.55 T scan (102 volumes), MP-PCA with
5×5×3 patches reported SNR 179.7 (rank 70/102) where the fit residuals say ~21.9: a 75-voxel patch is
too small for 102 volumes. Our pipeline data has the opposite problem — only 7 volumes, so the
Marchenko–Pastur fit has 7 eigenvalues to work with. We used NLM, which needs no rank assumption. NLM is scaled by the background
Rayleigh noise and applied only inside the b = 0 mask, so air stays untouched and Stage 5 can still
measure the noise itself.

Recovered shifts along y, volumes 0–6: **0.00, 4.41, 1.97, 1.69, 4.97, 0.00, 5.34 mm** (x stays below
0.1 mm except +0.09 mm on volume 4), against prescribed breathing of 0, 4.5, 1.7, 1.7, 4.5, 0, 4.5 mm
plus the kicks on 2, 4 and 6. Mask 2 967 voxels.

![before, after motion correction and NLM denoising, and the difference](day3/figures/postprocess_overview.png)

Method table with everything we rejected and why: [`day3/README.md`](day3/README.md).

## 5. Analysis

`day4/analyze.py` writes `adc.nii.gz`, `metrics.json` and the IVIM maps (`ivim_f`, `ivim_dstar`,
`p_ivim`, `ivim_q`, `adc_se`). ADC is a weighted log-linear fit with an analytical Cramér–Rao bound on
each voxel, because a map without an uncertainty is not a measurement. IVIM is a bounded
2-compartment fit, and we report an AICc probability that the second compartment is justified at all
rather than fitting it everywhere and believing the result.

| | |
|---|---|
| background noise σ, SNR(b=0) | 0.3742, **39.45** |
| volumes flagged noisy | **2, 4** |
| valid tissue voxels | 2 298 / 2 963 (77.6 %) |
| ADC median (IQR) | **0.703 × 10⁻³ mm²/s** (IQR 0.768 × 10⁻³) |
| ADC median CRLB SE | 0.090 × 10⁻³ mm²/s (14 %) |
| IVIM `f` median | 0.161 |
| voxels surviving the IVIM F-test at FDR 5 % | **0 %** |

![b=0 mask, ADC, ADC CRLB SE, IVIM f, and P(IVIM | data)](day4/figures/analysis_overview.png)

Full method table and the 0.55 T ZEBRA validation: [`day4/README.md`](day4/README.md).

## What we know is wrong with it

- **The QC misses one of the three kicks.** Kicks were simulated on volumes 2, 4 and 6; the
  background-noise check flags 2 and 4. Volume 6 is the last one and the highest b, where the signal
  is weakest and our threshold is relative to the shell median. The raw k-space in section 2 shows
  the disturbance plainly in volume 6, so the information is in the data — our test is what misses
  it, not the acquisition.
- **No voxel survives the IVIM F-test at FDR 5 %.** With 7 b-values and 3 of them kicked, the nested
  test has almost no power. We report it as 0 rather than loosening the threshold until something
  appears.
- **The IVIM `f` floor of about 0.16 is an artefact of our own sequence**, not placental perfusion:
  volume 0 has no dummy scan, so the static outer tissue sits at a different point of the T1 steady
  state between b = 0 and b = 15. We found this on Day 2 and ran out of time to add the dummy volume.
- **The median `D*` of 0.19 mm²/s sits on the upper bound of the fit (0.2)**, so it is a constraint,
  not a measurement. Treat `ivim_dstar.nii.gz` as qualitative.
- **`raw.mrd`'s header is not readable by the strict ISMRMRD Python parser**: `simulate.jl` omits
  `patientPosition`, which the schema requires. Our own reconstruction is unaffected, but a standard
  MRD reader will refuse the file.

## Credits

- **Day 1 sequence** builds on the Pulseq hands-on,
  [pulseq/MRI_together_2026_pypulseq](https://github.com/pulseq/MRI_together_2026_pypulseq) (MIT),
  speakers Maxim Zaitsev, Jon-Fredrik Nielsen and the Freiburg/Cardiff tutors.
- **b-value optimisation** with [TADRED](https://github.com/PaddySlator/tadred) through
  [ED_MRI](https://github.com/sbb-gh/ED_MRI) (Paddy Slator).
- **Phantom and `phantom-utils`** from the Day 2 hands-on by Pablo Villacorta-Aylagas and Carlos
  Castillo-Passi, [Zenodo 24591782](https://zenodo.org/records/24591782), phantom after Hutchinson GJ
  et al., *Magn Reson Med* 2025; 93: 1629–1641,
  [doi:10.1002/mrm.30379](https://doi.org/10.1002/mrm.30379). Simulated with
  [KomaMRI.jl](https://github.com/JuliaHealth/KomaMRI.jl).
- **`recon.py`** builds on the EPI reconstruction of the Day 1 hands-on
  (`tools/simulation/recon_epi_rs.py`, MIT); reconstruction hands-on by Mengye Lyu.
- **Day 3 and Day 4 exercise notebooks** are the organisers' material; our work on them is the
  `*_Reb.ipynb` and `*_ZS.ipynb` notebooks beside them.
- **0.55 T ZEBRA data** from the Day 3 hands-on.

**Team 16:** Zeyad Ashraf Abdo Muhammed, Rebekka Steinmann, Jan Schreiber,
Madita Schürmann, Rosario Huaranca.

## Tooling and AI use

We used **GitHub Copilot**, **Claude Code** and **Google Gemini** for the coding work, refining and
refactoring the stage scripts, the test suite and the figure code, and for debugging, and Claude
Code for drafting this documentation, including the per-day READMEs.
