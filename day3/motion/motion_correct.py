"""Classical motion correction for the single-slice placenta DWI (Day 3, stream 2).

Reads dwi.nii.gz, bvals, bvecs (the reconstruction contract) and writes the corrected
dwi.nii.gz, bvals, bvecs, plus the list of rejected volumes.

Steps (Q7 recommendation, classical part):
1. Flag: a signal-drop test against the other volumes with the same b-value, after
   subtracting the background noise floor (Verdera 2026: corrupted if < 0.65 x).
2. Register every volume in-plane (2D rigid, smoothed coarse-to-fine), method:
   - "b0" (default): to the first b = 0 volume, Mattes mutual information;
   - "model": then to its own prediction from a direction-aware IVIM fit, iterated
              3 times, keeping an update only if it matches better (Flouri 2020; the
              IVIM-Morph idea, done classically);
   - "model+bspline": "model", then a coarse B-spline for local (kick) motion. Tested
              and not used: it halves the error on kicked volumes but doubles it on
              the others (README).
   "b0" is the default: on this phantom it is as accurate as "model" and 5x faster.
3. Reject: volumes flagged in step 1, plus volumes whose model residual after
   registration is an outlier (robust z > 3.5). Never rejects a b = 0 volume or every
   volume of one b-value.
4. Rotate the b-vectors by each volume's in-plane rotation (about z).

Still-series guard (Day 5, pipeline review problem 5): on data with no motion the
registration still finds small spurious shifts (median 0.11 mm, max 0.63 mm on the
4 Dec phantom), and resampling with them changed every volume by 1-4 %. So if the
largest 95th-percentile displacement over the mask, across all volumes, is below
--still-threshold voxels (default 0.25 = 0.94 mm), the series is treated as still and
every volume is copied unchanged; flagging and rejection run as before. Volumes
already flagged by the signal-drop test do not count in this decision: they are
rejected anyway, and a dark volume's registration is the least reliable, so one dropout
must not switch the guard off for the whole series. Day 3's breathing run has d95
median 2.66 mm, so the guard stays off there. The threshold is our engineering choice,
tested on our runs only (Literature/Results/Q7/P5/P5_SYNTHESIS.md). Known limit: one
real twitch above the threshold still switches the guard off, and then every volume is
resampled as before (deciding per volume instead was slightly worse on the breathing
run: NRMSE 0.0531 -> 0.0548).

--interp bspline resamples moved volumes with a cubic B-spline (as eddy, MRtrix3 and
TORTOISE do), clamped at 0. Not the default: on Day 3's breathing run it lowers NRMSE
0.0531 -> 0.0498 without noise, but at SNR 20 (seed 42) it falsely rejects volumes 50 and
51, which linear keeps (linear smooths the noise that the residual test sees).

The output is in the frame of the reference volume (the first b = 0), not of any
absolute "rest" position: a registration cannot know the latter.

Writes, in --out:
  dwi.nii.gz, bvals, bvecs        rejected volumes removed (the pipeline file)
  rejected_volumes.txt            original indices of removed volumes, with the reason
  all_volumes/dwi.nii.gz, bvals, bvecs   all volumes, corrected, nothing removed
  transforms.npz                  per-volume transform parameters and displacement fields
"""
import argparse
import os

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from scipy.ndimage import binary_dilation, binary_fill_holes
from scipy.optimize import least_squares
from skimage.filters import threshold_otsu

DROP_RATIO = 0.65     # Verdera 2026 (T = 0.35)
RESID_Z = 3.5         # robust z-score for the residual test
N_MODEL_ITERS = 3
STILL_VOXELS = 0.25   # still-series guard: max d95 displacement, in voxels
INTERPOLATORS = {"bspline": sitk.sitkBSpline, "linear": sitk.sitkLinear}


# ---------------------------------------------------------------- images
def to_sitk(arr2d, affine):
    """numpy (i, j) -> SimpleITK image with physical coordinates in mm (x = i, y = j)."""
    im = sitk.GetImageFromArray(np.ascontiguousarray(arr2d.T.astype(np.float64)))
    im.SetSpacing((float(affine[0, 0]), float(affine[1, 1])))
    im.SetOrigin((float(affine[0, 3]), float(affine[1, 3])))
    return im


def from_sitk(im):
    return sitk.GetArrayFromImage(im).T


def object_mask(data):
    """The placenta plus its rim: half the Otsu level, holes filled, dilated by 2 pixels,
    so the registration sees the object's edges."""
    mean = data.mean(axis=-1)
    m = binary_fill_holes(mean > 0.5 * threshold_otsu(mean))
    return binary_dilation(m, iterations=2)


# ---------------------------------------------------------------- registration
def register(fixed, moving, mask_img, metric, init=None, bspline=False):
    """Return the transform mapping fixed-space points to moving-space points."""
    reg = sitk.ImageRegistrationMethod()
    if metric == "mi":
        reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    else:
        reg.SetMetricAsCorrelation()
    reg.SetMetricFixedMask(mask_img)
    reg.SetMetricSamplingStrategy(reg.NONE)
    reg.SetInterpolator(sitk.sitkLinear)
    if bspline:
        tx = sitk.BSplineTransformInitializer(fixed, [4, 4], order=3)
        reg.SetOptimizerAsLBFGSB(gradientConvergenceTolerance=1e-6, numberOfIterations=100)
        reg.SetMovingInitialTransform(init)
        reg.SetInitialTransform(tx, inPlace=True)
        reg.Execute(fixed, moving)
        return sitk.CompositeTransform([init, tx])
    tx = sitk.Euler2DTransform(init) if init is not None else sitk.Euler2DTransform()
    if init is None:
        tx.SetCenter(fixed.TransformContinuousIndexToPhysicalPoint(
            [(s - 1) / 2 for s in fixed.GetSize()]))
    reg.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=1e-4,
                                                 numberOfIterations=300,
                                                 relaxationFactor=0.7)
    reg.SetOptimizerScalesFromPhysicalShift()
    # coarse-to-fine on smoothed images: keeps noisy, low-signal volumes from locking
    # onto noise (no shrinking: the image is only 64 x 64)
    reg.SetShrinkFactorsPerLevel([1, 1])
    reg.SetSmoothingSigmasPerLevel([2.0, 0.5])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOff()
    reg.SetInitialTransform(tx, inPlace=True)
    reg.Execute(fixed, moving)
    return tx


def match(fixed, moving, mask_img, tx):
    """Correlation-based misfit (lower is better) of moving, warped by tx, against fixed."""
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsCorrelation()
    reg.SetMetricFixedMask(mask_img)
    reg.SetMetricSamplingStrategy(reg.NONE)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetInitialTransform(tx)
    return reg.MetricEvaluate(fixed, moving)


def displacement(tx, ref):
    """Forward displacement (mm) T(x0) - x0 on the grid of ref, as (dx, dy) arrays (i, j)."""
    f = sitk.TransformToDisplacementField(tx, sitk.sitkVectorFloat64, ref.GetSize(),
                                          ref.GetOrigin(), ref.GetSpacing(), ref.GetDirection())
    a = sitk.GetArrayFromImage(f)  # (j, i, 2)
    return a[..., 0].T, a[..., 1].T


def resample(moving, ref, tx, interp="linear"):
    """Warp moving onto ref's grid. B-spline can overshoot below 0 near edges: clamp."""
    out = sitk.Resample(moving, ref, tx, INTERPOLATORS[interp], 0.0)
    return sitk.Clamp(out, lowerBound=0.0) if interp == "bspline" else out


def d95_mm(disp, mask):
    """Per-volume 95th percentile of the displacement magnitude (mm) inside the mask.
    disp: (nv, 2, Ni, Nj) as returned by displacement()."""
    mag = np.hypot(disp[:, 0], disp[:, 1])
    if not mask.any():                      # nothing to measure: report no displacement
        return np.zeros(len(mag))
    return np.percentile(mag[:, mask], 95, axis=1)


def rotation_angle(tx):
    if isinstance(tx, sitk.CompositeTransform):
        tx = tx.GetNthTransform(0)
    return sitk.Euler2DTransform(tx).GetAngle()


# ---------------------------------------------------------------- IVIM model
def ivim(b, s0, f, dstar, d):
    return s0 * (f * np.exp(-b * dstar) + (1 - f) * np.exp(-b * d))


def fit_ivim(data, bvals, mask, use):
    """Voxel-wise IVIM fit (S0, f, D*, D) on the volumes in `use`; the caller passes
    b > 0 volumes only (b = 0 volumes get their own scale in predict_volumes)."""
    b = bvals[use]
    params = np.zeros(mask.shape + (4,))
    lo = np.array([0, 0, 0.003, 0])
    hi = np.array([np.inf, 0.7, 0.5, 0.005])
    for i, j in zip(*np.nonzero(mask)):
        y = data[i, j, use]
        high = b >= 200
        if high.sum() >= 2 and np.all(y[high] > 0):
            slope, inter = np.polyfit(b[high], np.log(y[high]), 1)
            d0 = float(np.clip(-slope, 1e-5, 0.0049))
        else:
            d0, inter = 0.002, np.log(max(y.max(), 1e-6))
        s00 = max(y[b == b.min()].mean(), 1e-6)
        f0 = float(np.clip(1 - np.exp(inter) / s00, 0.01, 0.6))
        x0 = np.clip([s00, f0, 0.02, d0], lo + 1e-9, hi - 1e-9)
        try:
            r = least_squares(lambda p: ivim(b, *p) - y, x0, bounds=(lo, hi),
                              x_scale=[s00, 0.1, 0.01, 0.001], max_nfev=200)
            params[i, j] = r.x
        except ValueError:
            params[i, j] = x0
    return params


def direction_groups(bvals, bvecs):
    """Group the b > 0 volumes by gradient direction (sign ignored)."""
    groups = {}
    for v in np.nonzero(bvals > 0)[0]:
        g = bvecs[:, v] / np.linalg.norm(bvecs[:, v])
        g = g if g[np.argmax(np.abs(g))] > 0 else -g
        groups.setdefault(tuple(np.round(g, 3)), []).append(int(v))
    return groups


def predict_volumes(data, bvals, bvecs, mask, use):
    """Model prediction of every volume, direction-aware.

    The flow in this 2D phantom is in-plane, so the x, y and z volumes decay
    differently: one isotropic IVIM fit cannot describe them (the z volumes keep
    the fast-blood signal). So:
    - every direction with >= 4 b-values gets its own voxel-wise IVIM fit;
    - directions measured at one b only (the 6 diagonal ones of the b = 750 shell)
      come from a voxel-wise tensor fit of ln S on that shell;
    - b = 0 volumes: mean fitted S0, rescaled to the volume's own level (robust to a
      b = 0 volume with a different saturation, e.g. a run without dummy TRs).
    Outside the mask the prediction is the data itself, so it has no artificial edge.
    Only volumes in `use` are fitted.
    """
    nv = data.shape[-1]
    pred = data.copy()
    s0_maps = []
    groups = direction_groups(bvals, bvecs)
    singles = []
    for g, vols in groups.items():
        vols_fit = [v for v in vols if use[v]]
        if len(set(bvals[vols])) >= 4:
            p = fit_ivim(data[..., vols_fit], bvals[vols_fit], mask, np.ones(len(vols_fit), bool))
            s0_maps.append(p[..., 0])
            for v in vols:
                pv = ivim(bvals[v], *np.moveaxis(p, -1, 0))
                pred[mask, v] = pv[mask]
        else:
            singles += vols
    # tensor fit per shell for the single-b directions (uses every fitted volume of that b)
    for b in sorted(set(bvals[singles])):
        shell = [v for v in range(nv) if bvals[v] == b and use[v]]
        g = bvecs[:, shell] / np.linalg.norm(bvecs[:, shell], axis=0)
        design = np.stack([np.ones(len(shell)), -b * g[0] ** 2, -b * g[1] ** 2, -b * g[2] ** 2,
                           -2 * b * g[0] * g[1], -2 * b * g[0] * g[2], -2 * b * g[1] * g[2]], axis=1)
        y = np.log(np.maximum(data[mask][:, shell], 1e-6)).T  # (n_shell, n_vox)
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        for v in [v for v in singles if bvals[v] == b]:
            gv = bvecs[:, v] / np.linalg.norm(bvecs[:, v])
            row = np.array([1, -b * gv[0] ** 2, -b * gv[1] ** 2, -b * gv[2] ** 2,
                            -2 * b * gv[0] * gv[1], -2 * b * gv[0] * gv[2], -2 * b * gv[1] * gv[2]])
            pred[mask, v] = np.exp(row @ coef)
    s0 = np.mean(s0_maps, axis=0)
    for v in np.nonzero(bvals == 0)[0]:
        k = np.median(data[mask, v] / np.maximum(s0[mask], 1e-6))
        pred[mask, v] = (s0 * k)[mask]
    return pred


def residuals(data, pred, mask):
    """Per-volume relative RMS residual inside the mask."""
    diff = (data - pred)[mask]
    return np.sqrt((diff ** 2).mean(axis=0)) / np.maximum(np.abs(pred[mask]).mean(axis=0), 1e-9)


def robust_z(x):
    med = np.median(x)
    mad = 1.4826 * np.median(np.abs(x - med))
    return (x - med) / max(mad, 1e-12)


# ---------------------------------------------------------------- flagging
def signal_drop_flags(data, bvals, mask):
    """Mean signal in the object against the median of the volumes with the same b-value.
    The noise floor of magnitude images (the mean of the background) is subtracted first:
    otherwise noise lifts every mean and hides the drop."""
    floor = np.median(data[~binary_dilation(mask, iterations=4)].mean(axis=0))
    means = data[mask].mean(axis=0) - floor
    ratio = np.ones(len(bvals))
    for b in np.unique(bvals):
        idx = np.nonzero(bvals == b)[0]
        if len(idx) >= 3:
            ratio[idx] = means[idx] / np.median(means[idx])
    return ratio < DROP_RATIO, ratio


def safe_reject(candidates, bvals):
    """Never reject a b = 0 volume, nor every volume of one b-value."""
    out = []
    for v in sorted(candidates):
        if bvals[v] == 0:
            continue
        others = [u for u in np.nonzero(bvals == bvals[v])[0] if u != v and u not in out]
        if others:
            out.append(v)
    return out


# ---------------------------------------------------------------- pipeline
def correct(data, bvals, bvecs, affine, method, log=print, interp="linear",
            still_voxels=STILL_VOXELS):
    nv = data.shape[-1]
    mask = object_mask(data)
    mask_img = sitk.Cast(to_sitk(mask.astype(float), affine), sitk.sitkUInt8)
    b0_vols = np.nonzero(bvals == 0)[0]
    ref_v = int(b0_vols[0])
    imgs = [to_sitk(data[..., v], affine) for v in range(nv)]
    ref = imgs[ref_v]

    flagged, ratio = signal_drop_flags(data, bvals, mask)
    log(f"signal-drop flags (ratio < {DROP_RATIO}): {np.nonzero(flagged)[0].tolist()}")

    identity = sitk.Euler2DTransform()
    identity.SetCenter(ref.TransformContinuousIndexToPhysicalPoint([(s - 1) / 2 for s in ref.GetSize()]))
    txs = [sitk.Euler2DTransform(identity) for _ in range(nv)]

    if method != "none":
        for v in range(nv):
            if v != ref_v:
                txs[v] = register(ref, imgs[v], mask_img, "mi")
        log("registered to b = 0 (rigid, mutual information)")

    def apply(txs):
        return np.stack([from_sitk(resample(imgs[v], ref, txs[v], interp)) for v in range(nv)],
                        axis=-1)

    corrected = apply(txs)
    use = np.array([(bvals[v] > 0) and not flagged[v] for v in range(nv)])

    if method.startswith("model"):
        for it in range(N_MODEL_ITERS):
            pred = predict_volumes(corrected, bvals, bvecs, mask, use)
            for v in range(nv):
                if v == ref_v:
                    continue
                target = to_sitk(pred[..., v], affine)
                new = register(target, imgs[v], mask_img, "corr", init=txs[v])
                # keep the update only if it matches the prediction better
                if match(target, imgs[v], mask_img, new) < match(target, imgs[v], mask_img, txs[v]):
                    txs[v] = new
            corrected = apply(txs)
            log(f"model-driven iteration {it + 1}: median residual "
                f"{np.median(residuals(corrected, pred, mask)[use]):.4f}")
        if method == "model+bspline":
            pred = predict_volumes(corrected, bvals, bvecs, mask, use)
            for v in range(nv):
                if v == ref_v or flagged[v]:
                    continue
                txs[v] = register(to_sitk(pred[..., v], affine), imgs[v], mask_img, "corr",
                                  init=txs[v], bspline=True)
            corrected = apply(txs)
            log("B-spline refinement done")

    # still-series guard: if no volume moves by more than still_voxels, the found
    # transforms are registration noise, so keep the data exactly as it was
    # (signal-drop volumes are left out of the decision: they are rejected anyway)
    still, d95 = False, np.zeros(nv)
    if method != "none" and still_voxels > 0:
        voxel_mm = float(np.linalg.norm(affine[:3, :2], axis=0).min())   # in-plane voxel size, any orientation
        d95 = d95_mm(np.stack([np.stack(displacement(t, ref)) for t in txs]), mask)
        decide = d95[~flagged] if (~flagged).any() else d95
        still = bool(decide.max() < still_voxels * voxel_mm)
        log(f"d95 displacement: median {np.median(decide):.2f} mm, max {decide.max():.2f} mm "
            f"over {decide.size} volumes ({int(flagged.sum())} signal-drop volumes left out; "
            f"guard {still_voxels * voxel_mm:.2f} mm) -> "
            + ("still series, volumes copied unchanged" if still else "volumes resampled"))
    if still:
        txs = [sitk.Euler2DTransform(identity) for _ in range(nv)]
        corrected = data.copy()

    # residual test on the corrected data
    pred = predict_volumes(corrected, bvals, bvecs, mask, use)
    res = residuals(corrected, pred, mask)
    z = robust_z(res)
    resid_flag = z > RESID_Z
    log(f"residual flags (robust z > {RESID_Z}): {np.nonzero(resid_flag)[0].tolist()}")
    reasons = {}
    for v in np.nonzero(flagged)[0]:
        reasons.setdefault(int(v), []).append(f"signal drop (ratio {ratio[v]:.2f})")
    for v in np.nonzero(resid_flag)[0]:
        reasons.setdefault(int(v), []).append(f"fit residual (z {z[v]:.1f})")
    rejected = safe_reject(list(reasons), bvals)

    disp = np.stack([np.stack(displacement(t, ref)) for t in txs])  # (nv, 2, Ni, Nj)
    angles = np.array([rotation_angle(t) for t in txs])
    return dict(corrected=corrected, mask=mask, rejected=rejected, reasons=reasons,
                displacement=disp, angles=angles, residual=res, residual_z=z,
                drop_ratio=ratio, d95_found=d95, still=still)


def rotate_bvecs(bvecs, angles):
    """Rotate each b-vector by the inverse of its volume's in-plane rotation (about z),
    so it is expressed in the corrected (reference) frame. Angles are small here."""
    out = bvecs.copy()
    for v, a in enumerate(angles):
        c, s = np.cos(-a), np.sin(-a)
        x, y = bvecs[0, v], bvecs[1, v]
        out[0, v], out[1, v] = c * x - s * y, s * x + c * y
    return out


def write(out_dir, data, affine, header, bvals, bvecs):
    os.makedirs(out_dir, exist_ok=True)
    nib.save(nib.Nifti1Image(data[:, :, None, :].astype(np.float32), affine, header),
             os.path.join(out_dir, "dwi.nii.gz"))
    np.savetxt(os.path.join(out_dir, "bvals"), bvals[None], fmt="%g")
    np.savetxt(os.path.join(out_dir, "bvecs"), bvecs, fmt="%.6f")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in", dest="inp", default="../../day2/reconstruction/runs/motion_dummy_trs")
    ap.add_argument("--out", default="output")
    ap.add_argument("--method", default="b0", choices=["none", "b0", "model", "model+bspline"])
    ap.add_argument("--interp", default="linear", choices=list(INTERPOLATORS),
                    help="resampling of moved volumes (bspline: see docstring)")
    ap.add_argument("--still-threshold", type=float, default=STILL_VOXELS,
                    help="still-series guard in voxels of max d95 displacement; 0 = off")
    a = ap.parse_args()
    if a.still_threshold < 0:
        ap.error("--still-threshold must be >= 0 (0 = guard off)")

    img = nib.load(os.path.join(a.inp, "dwi.nii.gz"))
    data = img.get_fdata()[:, :, 0, :]
    bvals = np.loadtxt(os.path.join(a.inp, "bvals")).ravel()
    bvecs = np.loadtxt(os.path.join(a.inp, "bvecs"))
    r = correct(data, bvals, bvecs, img.affine, a.method, interp=a.interp,
                still_voxels=a.still_threshold)

    new_bvecs = rotate_bvecs(bvecs, r["angles"])
    write(os.path.join(a.out, "all_volumes"), r["corrected"], img.affine, img.header, bvals, new_bvecs)
    keep = np.array([v not in r["rejected"] for v in range(len(bvals))])
    write(a.out, r["corrected"][..., keep], img.affine, img.header, bvals[keep], new_bvecs[:, keep])
    with open(os.path.join(a.out, "rejected_volumes.txt"), "w") as f:
        f.write("# original volume index, b-value, reason (method: %s)\n" % a.method)
        for v in r["rejected"]:
            f.write(f"{v}\t{bvals[v]:g}\t{'; '.join(r['reasons'][v])}\n")
    np.savez_compressed(os.path.join(a.out, "transforms.npz"), displacement=r["displacement"],
                        angles=r["angles"], residual=r["residual"], residual_z=r["residual_z"],
                        drop_ratio=r["drop_ratio"], mask=r["mask"], rejected=np.array(r["rejected"]),
                        d95_found=r["d95_found"], still=r["still"])
    print(f"rejected {r['rejected']}; wrote {keep.sum()} volumes to {a.out}/dwi.nii.gz")


if __name__ == "__main__":
    main()
