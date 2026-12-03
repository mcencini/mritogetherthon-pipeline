#!/usr/bin/env python3
"""Day 3 stage: motion correction and post-processing.

Reads  dwi.nii.gz, bvals, bvecs   (the reconstruction stage's output)
Writes dwi.nii.gz, bvals, bvecs   (corrected; same grid, volumes in bvals order)
       motion.tsv, qc.png         (what was done, for checking)

Steps
1. Target: the b = 0 volumes, aligned to the first one and averaged (less noise).
2. Rigid (translation) registration of every volume to the target, by phase
   cross-correlation. This handles breathing, a bulk shift.
3. Volumes that still differ clearly from the target after step 2 (local motion,
   e.g. a fetal kick) are corrected non-rigidly with TV-L1 optical flow, slice by
   slice. Signal is matched to the target's scale first, so that the drop with b
   is not mistaken for motion.
4. Optional MP-PCA denoising (--denoise).
The corrections are translations and in-plane warps, with no rotation, so bvecs
are unchanged.

Usage: python postprocess.py [--in-dir DIR] [--out-dir DIR] [--denoise]
"""

import argparse
import os
import shutil

import nibabel as nib
import numpy as np
from scipy import ndimage
from skimage.registration import optical_flow_tvl1, phase_cross_correlation
from skimage.transform import warp

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_IN = os.path.join(HERE, "..", "..", "day2", "reconstruction", "results")
DEFAULT_OUT = os.path.join(HERE, "results")
NONRIGID_FACTOR = 1.3      # residual above this x the local median (in b) -> non-rigid
TVL1 = dict(attachment=5, tightness=0.3)


def rigid_shift(target, moving):
    """Shift (voxels, per axis) that moves `moving` onto `target`."""
    shift, _, _ = phase_cross_correlation(target, moving, upsample_factor=20)
    if target.shape[2] == 1:
        shift[2] = 0.0
    return shift


def apply_shift(vol, shift):
    return ndimage.shift(vol, shift, order=3, mode="nearest")


def body_mask(img):
    """The object: above a fraction of a robust maximum, cleaned up."""
    m = img > 0.2 * np.percentile(img, 99)
    for z in range(m.shape[2]):            # in-plane, so that single-slice data works
        m[:, :, z] = ndimage.binary_fill_holes(ndimage.binary_opening(m[:, :, z], iterations=1))
    return m


def scaled_residual(vol, target, mask):
    """RMS difference to the target after matching the overall signal level."""
    a, b = vol[mask], target[mask]
    scale = np.dot(a, b) / max(np.dot(a, a), 1e-12)
    return float(np.sqrt(np.mean((scale * a - b) ** 2)) / np.mean(b))


def nonrigid(vol, target, mask):
    """TV-L1 optical flow, slice by slice; the moving slice is scaled to the target first."""
    out = vol.copy()
    for z in range(vol.shape[2]):
        mov, fix = vol[:, :, z], target[:, :, z]
        m = mask[:, :, z]
        if m.sum() < 10:
            continue
        scale = np.dot(mov[m], fix[m]) / max(np.dot(mov[m], mov[m]), 1e-12)
        flow = optical_flow_tvl1(fix, mov * scale, **TVL1)
        coords = np.mgrid[0:mov.shape[0], 0:mov.shape[1]]
        out[:, :, z] = warp(mov, coords + flow, mode="edge", preserve_range=True)
    return out


def denoise(dwi, bvals):
    from dipy.denoise.localpca import mppca
    # a patch needs more voxels than there are volumes
    radius = [3, 3, 0] if dwi.shape[2] == 1 else 2
    return mppca(dwi, patch_radius=radius)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", default=DEFAULT_IN)
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--denoise", action="store_true", help="MP-PCA denoising after motion correction")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    img = nib.load(os.path.join(args.in_dir, "dwi.nii.gz"))
    dwi = np.asarray(img.dataobj, dtype=np.float64)
    if dwi.ndim == 3:
        dwi = dwi[:, :, np.newaxis, :] if dwi.shape[-1] != 1 else dwi[..., np.newaxis]
    bvals = np.loadtxt(os.path.join(args.in_dir, "bvals"), ndmin=1)
    nvol = dwi.shape[3]
    if len(bvals) != nvol:
        raise ValueError(f"{nvol} volumes but {len(bvals)} b-values")
    vox = np.array(img.header.get_zooms()[:3], dtype=float)

    # 1. target: b = 0 volumes aligned to the first and averaged
    b0 = np.flatnonzero(bvals < 1)
    if b0.size == 0:
        b0 = np.array([int(np.argmin(bvals))])
    first = dwi[..., b0[0]]
    target = np.mean([apply_shift(dwi[..., v], rigid_shift(first, dwi[..., v])) for v in b0], axis=0)
    mask = body_mask(target)

    # 2. rigid
    shifts = np.array([rigid_shift(target, dwi[..., v]) for v in range(nvol)])
    rigid = np.stack([apply_shift(dwi[..., v], shifts[v]) for v in range(nvol)], axis=-1)

    # 3. non-rigid where rigid is not enough
    # The residual grows with b because the contrast changes (blood fades faster than
    # tissue), so compare each volume with its neighbours in b, not with one fixed level.
    resid = np.array([scaled_residual(rigid[..., v], target, mask) for v in range(nvol)])
    order = np.argsort(bvals, kind="stable")
    trend = np.empty(nvol)
    trend[order] = ndimage.median_filter(resid[order], size=5, mode="nearest")
    threshold = NONRIGID_FACTOR * trend
    nonrigid_vols = np.flatnonzero(resid > threshold)
    corrected = rigid.copy()
    for v in nonrigid_vols:
        corrected[..., v] = nonrigid(rigid[..., v], target, mask)
    resid_after = np.array([scaled_residual(corrected[..., v], target, mask) for v in range(nvol)])

    # 4. denoising
    if args.denoise:
        corrected = denoise(corrected, bvals)

    corrected = np.nan_to_num(corrected, nan=0.0, posinf=0.0, neginf=0.0)
    corrected = np.clip(corrected, 0, None).astype(np.float32)
    out = nib.Nifti1Image(corrected.reshape(img.shape) if img.ndim == corrected.ndim else corrected,
                          img.affine, img.header)
    out.set_data_dtype(np.float32)
    nib.save(out, os.path.join(args.out_dir, "dwi.nii.gz"))
    for name in ("bvals", "bvecs"):
        src, dst = os.path.join(args.in_dir, name), os.path.join(args.out_dir, name)
        if os.path.abspath(src) != os.path.abspath(dst):
            shutil.copyfile(src, dst)

    # report
    with open(os.path.join(args.out_dir, "motion.tsv"), "w") as fh:
        fh.write("volume\tb\tdx_mm\tdy_mm\tdz_mm\tresidual_rigid\tresidual_final\tnonrigid\n")
        for v in range(nvol):
            d = -shifts[v] * vox            # motion = minus the correction
            fh.write(f"{v}\t{bvals[v]:g}\t{d[0]:.3f}\t{d[1]:.3f}\t{d[2]:.3f}\t"
                     f"{resid[v]:.4f}\t{resid_after[v]:.4f}\t{int(v in nonrigid_vols)}\n")
    qc_figure(dwi, corrected, shifts * -vox, resid, resid_after, threshold, nonrigid_vols, bvals,
              os.path.join(args.out_dir, "qc.png"))
    print(f"{nvol} volumes; max rigid motion {np.abs(shifts * vox).max():.2f} mm; "
          f"non-rigid: {list(map(int, nonrigid_vols))}; denoised: {args.denoise}")
    print(f"wrote {args.out_dir}")


def qc_figure(before, after, motion, resid, resid_after, threshold, nonrigid_vols, bvals, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = before.shape[2] // 2
    x = before.shape[0] // 2
    fig, ax = plt.subplots(2, 3, figsize=(16, 7))
    for a, data, title in ((ax[0, 0], before, "before"), (ax[1, 0], after, "after")):
        # 'M-mode': one column of voxels (along y) across volumes, each volume scaled to its own level
        col = data[x, :, z, :]
        col = col / np.maximum(np.percentile(col, 99, axis=0, keepdims=True), 1e-12)
        a.imshow(col, aspect="auto", origin="lower", cmap="gray", vmax=1)
        a.set_title(f"x = {x}, across volumes: {title}"); a.set_xlabel("volume"); a.set_ylabel("y (voxel)")
    for a, data, title in ((ax[0, 1], before, "mean image before"), (ax[1, 1], after, "mean image after")):
        a.imshow(data[:, :, z, :].mean(-1).T, origin="lower", cmap="gray"); a.set_title(title); a.axis("off")
    vols = np.arange(len(bvals))
    for k, lab in enumerate(("x", "y", "z")):
        if np.any(motion[:, k]):
            ax[0, 2].plot(vols, motion[:, k], "o-", ms=3, label=f"d{lab}")
    ax[0, 2].set_xlabel("volume"); ax[0, 2].set_ylabel("estimated motion (mm)"); ax[0, 2].legend()
    ax[0, 2].set_title("rigid motion")
    ax[1, 2].plot(vols, resid, "o-", ms=3, label="after rigid")
    ax[1, 2].plot(vols, resid_after, "o-", ms=3, label="final")
    ax[1, 2].plot(vols, threshold, "k--", lw=1, label="non-rigid threshold")
    for v in nonrigid_vols:
        ax[1, 2].axvline(v, color="orange", alpha=0.3)
    ax[1, 2].set_xlabel("volume"); ax[1, 2].set_ylabel("relative residual to target"); ax[1, 2].legend()
    plt.tight_layout()
    plt.savefig(path, dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main()
