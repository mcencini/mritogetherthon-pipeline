# Day 1 experiments

The [Day 1 submission](../README.md) uses seven volumes with b-values of 0, 0, 400, 500, 600, 700 and 800 s/mm². Its Pulseq file and sidecars are in the parent directory.

## Sequence development

- [Step 4](sequence/level1_beginner_step4.ipynb) and [Step 10](sequence/level1_beginner_step10.ipynb) record the partial Fourier and timing work.
- [First Milestone 1 run](sequence/level1_beginner_step11.ipynb) records the initial reconstruction and two failed checks. The [fixed version](sequence/level1_beginner_milestone1_fixed.ipynb) passes both.
- [Milestone 2](sequence/milestone2-run.log) adds diffusion weighting. [Reconstruction](sequence/milestone2-reconstruction.png) · [k-space](sequence/milestone2-kspace.png)
- [Milestone 3](sequence/level1_beginner_milestone3.ipynb) adds navigators. The [3 µs delay test](sequence/milestone3-delay-3us.png) shows their effect on ghosting.
- [Milestone 4](sequence/level1_beginner_milestone4.ipynb) adds five-slice acquisition. The [220 mm phase-encoding FOV test](sequence/milestone4-fovy220-reconstruction.png) reduced wrap-around in the brain phantom. The submitted sequence uses 120 mm in that direction.
- [Final sequence validation](sequence/day1-optimised-validation.log) · [Acquisition timeline](sequence/sequence-overview.png) · [Pulse and gradient waveforms](sequence/sequence-waveforms-relative.png)

## b-value selection

- The [team optimisation notebook](../placenta_b_optimisation.ipynb) includes the four-measurement experiment.
- The [six-measurement baseline](b-values/placenta_b_optimisation_baseline.ipynb) used a short candidate list. The [template baseline](b-values/placenta_b_optimisation_template_baseline.ipynb) used all 16 template acquisitions.
- TADRED runs from that template retained [4](b-values/placenta_b_optimisation_tadred.ipynb), [6](b-values/placenta_b_optimisation_tadred_6.ipynb) or [8](b-values/placenta_b_optimisation_tadred_8.ipynb) measurements.
- [Subset screening](b-values/placenta-subset-screen.txt) used signals with a known baseline. [Reference comparison](b-values/placenta-reference-comparison.txt) fitted the baseline jointly with ADC and counted the b = 0 references. The seven-volume protocol stayed within the team's 25% RMSE margin in all four tests.
- [High b-value simulation](b-values/high-b-simulation.log), [waveform checks](b-values/high-b-waveform.log) and [TE sensitivity](b-values/placenta-te-sensitivity.txt) compare the cost and benefit of an extra high b-value measurement.
