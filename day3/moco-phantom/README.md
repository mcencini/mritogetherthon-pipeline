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

This is a 2D frame-to-reference registration exercise, rather than slice-to-volume reconstruction. The phantom inputs are downloaded separately; they are not stored in this team repository.
