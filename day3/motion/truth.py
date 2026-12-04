"""Ground-truth motion for each volume of the Day 2 simulation.

The organisers' `material/data/dvf.mat` holds the true breathing and fetal-kick
deformation fields over one 5 s motion cycle. This module finds when each volume
was read out (from the timestamps in `raw.mrd`), looks up the displacement at that
moment, and resamples it onto the image grid of `dwi.nii.gz`.

Conventions (from `phantom-utils/dvf.jl`):
- `forward` u_fwd(x0, t) = phi_t(x0) - x0: where reference pixel x0 has moved at time t.
  A moving image is unwarped with I_corr(x0) = I_t(x0 + u_fwd(x0, t)).
- dvf.mat arrays are stored (t, y, x) in metres; we return (i, j) = (x, y) in mm.
- Image axis i is phantom x, axis j is phantom y, same sign (checked: the image
  centre of mass follows the breathing shift along j).
"""
import h5py
import numpy as np
from scipy.interpolate import RegularGridInterpolator

MOTION_PERIOD_S = 5.0  # breathing at 12/min; the compiled motion repeats every 5 s


def volume_times(raw_mrd, n_volumes):
    """Time (s) of the k-space centre line of each volume, from the MRD timestamps (us)."""
    with h5py.File(raw_mrd, "r") as f:
        head = f["dataset/data"]["head"]
        ts = head["acquisition_time_stamp"].astype(float) * 1e-6
        rep = head["idx"]["repetition"]
        k1 = head["idx"]["kspace_encode_step_1"]
    centre = int(np.median(np.unique(k1)))
    times = np.empty(n_volumes)
    for v in range(n_volumes):
        lines = (rep == v) & (k1 == centre)
        times[v] = ts[lines].mean() if lines.any() else ts[rep == v].mean()
    return times


def _load_component(f, name):
    g = f[name]
    t = g["t"][()].ravel()
    x = g["x"][()].ravel() * 1e3  # mm
    y = g["y"][()].ravel() * 1e3
    dx = g["forward/dx"][()] * 1e3  # (t, y, x), mm
    dy = g["forward/dy"][()] * 1e3
    return t, x, y, dx, dy


def true_displacement(dvf_mat, times, affine, shape):
    """Forward displacement (mm) of every image pixel for every volume.

    Returns dict with arrays of shape (n_vol, Ni, Nj): 'breathing_dx/dy', 'kicks_dx/dy',
    'total_dx/dy', and per-volume rigid breathing shift 'breathing_shift_mm' (along j).
    Breathing is rigid, so outside the DVF's y range it is extended with its nearest
    value; kicks are local, so outside the range they are zero.
    """
    ni, nj = shape
    ii, jj = np.meshgrid(np.arange(ni), np.arange(nj), indexing="ij")
    xs = affine[0, 0] * ii + affine[0, 3]  # mm, phantom x
    ys = affine[1, 1] * jj + affine[1, 3]  # mm, phantom y
    phase = np.mod(times, MOTION_PERIOD_S)
    out = {}
    with h5py.File(dvf_mat, "r") as f:
        for name, key, fill in (("dvf_breathing", "breathing", None), ("dvf_fetal_kicks", "kicks", 0.0)):
            t, x, y, dx, dy = _load_component(f, name)
            res = {"dx": np.zeros((len(times), ni, nj)), "dy": np.zeros((len(times), ni, nj))}
            for comp, arr in (("dx", dx), ("dy", dy)):
                interp = RegularGridInterpolator((t, y, x), arr, bounds_error=False, fill_value=fill)
                for v, p in enumerate(phase):
                    yq = ys if fill is not None else np.clip(ys, y.min(), y.max())
                    xq = xs if fill is not None else np.clip(xs, x.min(), x.max())
                    pts = np.stack([np.full(xs.size, p), yq.ravel(), xq.ravel()], axis=1)
                    res[comp][v] = interp(pts).reshape(ni, nj)
            out[f"{key}_dx"], out[f"{key}_dy"] = res["dx"], res["dy"]
    # kicks are applied after breathing; for displacements of a few mm, adding them is
    # a good approximation of the composition
    out["total_dx"] = out["breathing_dx"] + out["kicks_dx"]
    out["total_dy"] = out["breathing_dy"] + out["kicks_dy"]
    out["breathing_shift_mm"] = out["breathing_dy"].mean(axis=(1, 2))
    out["times"], out["phase"] = times, phase
    return out


if __name__ == "__main__":
    import argparse
    import nibabel as nib

    ap = argparse.ArgumentParser(description="Write the per-volume ground-truth motion as truth.npz")
    ap.add_argument("--dwi", default="../../day2/reconstruction/runs/motion_dummy_trs/dwi.nii.gz")
    ap.add_argument("--raw", default="../../day2/simulation/runs/motion_dummy_trs/raw.mrd")
    ap.add_argument("--dvf", default="~/material/data/dvf.mat")
    ap.add_argument("--out", default="output/truth/truth.npz")
    a = ap.parse_args()
    import os
    img = nib.load(os.path.expanduser(a.dwi))
    n_vol = img.shape[-1]
    times = volume_times(os.path.expanduser(a.raw), n_vol)
    tr = true_displacement(os.path.expanduser(a.dvf), times, img.affine, img.shape[:2])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, **tr)
    kick_max = np.abs(tr["kicks_dy"]).max(axis=(1, 2))
    print("vol  t(s)  phase  breathing_dy(mm)  max|kick|(mm)")
    for v in range(n_vol):
        print(f"{v:3d} {times[v]:6.2f} {tr['phase'][v]:5.2f} {tr['breathing_shift_mm'][v]:8.2f} {kick_max[v]:10.2f}")
    print("wrote", a.out)
