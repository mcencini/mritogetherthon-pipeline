"""Region labels for the pipeline phantom (organisers' ivs + outer), for scoring the analysis stage.

The phantom has no diffusion: static tissue (outer) has a true ADC of 0, and any signal decay in the intervillous
space (ivs) comes from the maternal flow alone. So analyze.py scores each region against its own target
(problem 3 of the Day 5 pipeline review) instead of against a real-tissue ADC window.

Writes an integer map on the grid of --like: 0 background, 1 static (outer spins only), 2 blood (ivs spins only,
anywhere along their flow paths), 3 mixed (both). Positions are centred in y exactly as make_raw.jl does.

Usage:  python phantom_labels.py --like recon/dwi.nii.gz --out labels.nii.gz [--phantoms ~/material/data/phantoms]
"""
import argparse
import os

import h5py
import nibabel as nib
import numpy as np

LABELS = {1: "static", 2: "blood", 3: "mixed"}


def read_xy(path):
    with h5py.File(path, "r") as f:
        return f["position/x"][()], f["position/y"][()]


def splat(x_m, y_m, affine, shape):
    """Voxels hit by at least one spin; positions in metres, affine in mm (the reconstruction's frame)."""
    ij = np.linalg.inv(affine) @ np.stack([1e3 * x_m, 1e3 * y_m, np.zeros_like(x_m), np.ones_like(x_m)])
    i, j = np.rint(ij[:2]).astype(int)
    ok = (i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1])
    hit = np.zeros(shape[:2], dtype=bool)
    hit[i[ok], j[ok]] = True
    return hit


def flow_footprint(path, yc, affine, shape):
    """Voxels the flowing spins visit at any time of the cycle (every FlowPath), one time point at a time."""
    hit = np.zeros(shape[:2], dtype=bool)
    with h5py.File(path, "r") as f:
        x, y = f["position/x"][()], f["position/y"][()] - yc
        hit |= splat(x, y, affine, shape)
        for m in f.get("motion", {}).values():
            dx, dy = m["action/dx"], m["action/dy"]
            for t in range(dx.shape[0]):
                hit |= splat(x + dx[t], y + dy[t], affine, shape)
    return hit


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--like", required=True, help="NIfTI on the target grid (e.g. recon/dwi.nii.gz)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--phantoms", default=os.path.expanduser("~/material/data/phantoms"))
    a = ap.parse_args()

    ref = nib.load(a.like)
    shape = ref.shape[:2]
    xo, yo = read_xy(os.path.join(a.phantoms, "outer.phantom"))
    _, yi0 = read_xy(os.path.join(a.phantoms, "ivs.phantom"))
    yc = (max(yo.max(), yi0.max()) + min(yo.min(), yi0.min())) / 2      # make_raw.jl: obj.y .-= (max + min) / 2

    static = splat(xo, yo - yc, ref.affine, shape)
    blood = flow_footprint(os.path.join(a.phantoms, "ivs.phantom"), yc, ref.affine, shape)
    lab = np.zeros(shape, dtype=np.uint8)
    lab[static & ~blood] = 1
    lab[blood & ~static] = 2
    lab[static & blood] = 3
    nib.save(nib.Nifti1Image(lab[:, :, None], ref.affine), a.out)
    print("labels: " + ", ".join(f"{n} {int((lab == k).sum())}" for k, n in LABELS.items()) + f" -> {a.out}")


if __name__ == "__main__":
    main()
