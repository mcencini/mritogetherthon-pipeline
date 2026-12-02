## Motion correction: the right tool for each motion

The placenta phantom of day 2, moving as it did there: the mother breathing (rigid,
periodic) and the fetus kicking (local, non-rigid). The notebook images it every
0.1 s, with noise and with the true motion of every frame, so that you can measure
how well each correction works: rigid registration for the breathing, non-rigid for
the kicks, and a strategy that chooses between them frame by frame.

### In the environment

Open `moco_phantom.ipynb` in your team's copy, `~/team/day3/moco-phantom`, in the
*Python 3* kernel, with `moco_helpers.py` next to it. It uses the phantom files that
day 2's set-up downloaded to `~/material/data/phantoms`; without them, it downloads
them (340 MB, once) to `~/data/phantoms`. Everything else is in the environment.

## Completed motion-correction run

Open `moco_phantom_completed.ipynb` for the fully executed version, with plots and numeric results. Algorithms are in `motion_correction.py`; the original notebook remains the exercise template. This is 2D frame-to-reference registration. Results are in `../results/motion_correction`.

The implementation compares rigid breathing correction, non-rigid kick correction, and an image-only robust residual gate for mixed motion. Ground-truth motion is used only afterwards for evaluation. Uniform tissue remains ambiguous for optical flow; motion estimates are not guaranteed on arbitrary patient data. Large phantom input files remain outside Git.

### Section 6: selective correction of the team's Day 2 DWI

The completed notebook applies rigid registration and uses held-out same-b targets to decide which volumes also need a local warp. The estimation uses each run's own images and protocol. `flow_only` is used in a separate scoring step. Run the two cells in Section 6 independently once `day1/sequence.seq` and `day2/reconstruction/outputs` are available. See [the saved DWI results](../results/day2_dwi_selective_moco).
