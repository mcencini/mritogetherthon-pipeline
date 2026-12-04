"""Helpers for the motion-correction hands-on: image series of the day-2 placenta
phantom, moved by its breathing and fetal kicks, with the true motion of every frame.

The motions are day 2's, with day 2's parameters: breathing, a rigid periodic
translation along -y, and three fetal kicks, Gaussian bumps of displacement. The
images are made from the phantom's own spins: each spin is moved, and the spins
are gridded onto the image matrix of day 2's deformation fields (FOV 24 x 12 cm,
128 x 64 pixels; dimension 0 is x, dimension 1 is y). The blood flow in the
intervillous space is left out: here, we only care about the bulk motion.
"""

import os
import urllib.request

import h5py
import numpy as np
from scipy import ndimage

ZENODO = "https://zenodo.org/records/24591782/files"
FOV = (0.24, 0.12)             # m
NMATRIX = (128, 64)
PIXEL = (FOV[0] / NMATRIX[0], FOV[1] / NMATRIX[1])   # m

# day 2's motions
BREATHING_RATE = 12            # breaths/min
BREATHING_AMP = 0.5e-2         # m, along -y
KICK_DIRECTION = (0.0, -1.0)
KICK_AMPLITUDE = (8e-3, 7e-3, 9e-3)   # m
KICK_SIGMA = 3e-2              # m
KICK_DURATION = 0.4            # s
KICK_TIMES = (0.8, 2.1, 4.3)   # s
KICK_CENTER_X = (-0.06, 0.05, 0.0)    # m

T2 = {"outer": 0.079, "ivs": 0.150}  # s, the phantom's


# ------------------------------------------------------------------------- spins
def find_phantoms():
    """The folder with ivs.phantom and outer.phantom: day 2's download, or a new one
    in ~/data/phantoms (ivs.phantom is 340 MB)."""
    home = os.path.expanduser("~")
    for d in (os.path.join(home, "material", "data", "phantoms"), os.path.join(home, "data", "phantoms")):
        if all(os.path.isfile(os.path.join(d, f)) for f in ("ivs.phantom", "outer.phantom")):
            return d
    d = os.path.join(home, "data", "phantoms")
    os.makedirs(d, exist_ok=True)
    for f in ("outer.phantom", "ivs.phantom"):
        dest = os.path.join(d, f)
        if not os.path.isfile(dest):
            print(f"downloading {f} from Zenodo to {d} ...", flush=True)
            urllib.request.urlretrieve(f"{ZENODO}/{f}?download=1", dest + ".part")
            os.replace(dest + ".part", dest)
    return d


def load_spins(folder):
    """The spins' rest positions (m) and tissue, centred in y as day 2 centres the placenta."""
    xs, ys, tissue = [], [], []
    for name in ("outer", "ivs"):
        with h5py.File(os.path.join(folder, f"{name}.phantom"), "r") as f:
            xs.append(f["position/x"][()])
            ys.append(f["position/y"][()])
        tissue += [name] * len(xs[-1])
    x, y = np.concatenate(xs), np.concatenate(ys)
    y = y - (y.max() + y.min()) / 2
    return {"x": x, "y": y, "tissue": np.array(tissue)}


# ------------------------------------------------------------------------ motion
def breathing_dy(t):
    """Rigid breathing displacement along y (m) at time(s) t: one positive lobe per breath."""
    return -BREATHING_AMP * np.sin(np.pi * (BREATHING_RATE / 60) * np.asarray(t, float)) ** 2


def _kick_unit(t, t_peak):
    return np.clip(1 - np.abs(t - t_peak) / (KICK_DURATION / 2), 0, None)


def displacement(x, y, t, y_center, breathing=True, kicks=True):
    """Displacement (ux, uy) in m of points at rest positions (x, y), at time t. The kicks
    act on the positions breathing leaves, as in day 2's phantom."""
    ux = np.zeros_like(x, dtype=float)
    uy = np.full_like(y, breathing_dy(t) if breathing else 0.0, dtype=float)
    if kicks:
        x1, y1 = x + ux, y + uy
        n = np.hypot(*KICK_DIRECTION)
        for cx, amp, tp in zip(KICK_CENTER_X, KICK_AMPLITUDE, KICK_TIMES):
            k = _kick_unit(t, tp)
            if k == 0:
                continue
            bump = np.exp(-((x1 - cx) ** 2 + (y1 - y_center) ** 2) / (2 * KICK_SIGMA ** 2))
            ux += k * amp * bump * KICK_DIRECTION[0] / n
            uy += k * amp * bump * KICK_DIRECTION[1] / n
    return ux, uy


def grid_coords():
    """Pixel centre coordinates (m), day 2's centred convention: (X, Y), each (Nx, Ny)."""
    ax = [(np.arange(n) - n // 2) * p for n, p in zip(NMATRIX, PIXEL)]
    return np.meshgrid(ax[0], ax[1], indexing="ij")


# ------------------------------------------------------------------------ images
def _pixel_index(x, y):
    i = np.floor(x / PIXEL[0] + 0.5).astype(int) + NMATRIX[0] // 2
    j = np.floor(y / PIXEL[1] + 0.5).astype(int) + NMATRIX[1] // 2
    ok = (i >= 0) & (i < NMATRIX[0]) & (j >= 0) & (j < NMATRIX[1])
    return i, j, ok


def make_series(spins, times, breathing=True, kicks=True, te=0.08, snr=30, contrast=None, seed=0):
    """Frames of the moving phantom at `times` (s): an array (frames, Nx, Ny).

    Each spin carries the signal exp(-TE/T2) of its tissue, divided by the number of
    spins in its pixel at rest, so that every tissue looks uniform at rest. `contrast`,
    if given, is one dict per frame {"outer": factor, "ivs": factor} that multiplies the
    tissues' signal (e.g. a diffusion weighting changing from frame to frame).
    Magnitude images with Rician noise: noise sigma = 1/snr of the brightest tissue.

    Returns frames, the reference (rest position, no noise), and the true motion:
    dy_breathing (frames,) in m, and u_true (frames, Nx, Ny, 2) in m, the displacement
    of each pixel's rest position at each time (day 2's 'forward' field)."""
    rng = np.random.default_rng(seed)
    x, y, tissue = spins["x"], spins["y"], spins["tissue"]
    y_center = y.mean()
    i0, j0, ok0 = _pixel_index(x, y)
    count = np.zeros(NMATRIX)
    np.add.at(count, (i0[ok0], j0[ok0]), 1)
    density = np.where(ok0, count[np.clip(i0, 0, NMATRIX[0] - 1), np.clip(j0, 0, NMATRIX[1] - 1)], 1)
    base = np.array([np.exp(-te / T2[t]) for t in tissue]) / np.maximum(density, 1)

    def grid_spins(px, py, w):
        img = np.zeros(NMATRIX)
        i, j, ok = _pixel_index(px, py)
        np.add.at(img, (i[ok], j[ok]), w[ok])
        return ndimage.gaussian_filter(img, 0.6)

    reference = grid_spins(x, y, base)
    sigma = reference.max() / snr
    X, Y = grid_coords()
    frames, u_true, dyb = [], [], []
    for k, t in enumerate(times):
        w = base
        if contrast is not None:
            w = base * np.where(tissue == "ivs", contrast[k]["ivs"], contrast[k]["outer"])
        ux, uy = displacement(x, y, t, y_center, breathing, kicks)
        img = grid_spins(x + ux, y + uy, w)
        frames.append(np.abs(img + rng.normal(0, sigma, img.shape) + 1j * rng.normal(0, sigma, img.shape)))
        gx, gy = displacement(X, Y, t, y_center, breathing, kicks)
        u_true.append(np.stack([gx, gy], -1))
        dyb.append(breathing_dy(t) if breathing else 0.0)
    return np.array(frames), reference, np.array(dyb), np.array(u_true)


def show(img, ax, title="", **kw):
    """An image with x across and y up, as day 2 shows the phantom."""
    ax.imshow(img.T, origin="lower", cmap=kw.pop("cmap", "gray"),
              extent=[-FOV[0] / 2 * 100, FOV[0] / 2 * 100, -FOV[1] / 2 * 100, FOV[1] / 2 * 100], **kw)
    ax.set_title(title); ax.set_xlabel("x (cm)"); ax.set_ylabel("y (cm)")


def endpoint_error(u_est, u_true, region):
    """Mean distance (mm) between estimated and true displacements over `region`."""
    return float(np.mean(np.hypot(*(u_est - u_true)[region].T)) * 1e3)
