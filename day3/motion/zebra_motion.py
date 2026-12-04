"""Classical motion correction for ZEBRA-layout data (Hannover; Sabian's motion_snr20 set).

The 3D, multi-echo counterpart of motion_correct.py (which handles the single-slice
pipeline phantom). Same method:
1. Flag dropouts: mean signal in the placenta, minus the background noise floor, against
   the median of the volumes with the same b-value AND echo time (the 3 directions);
   flagged below 0.65 (Verdera 2026).
2. Register every volume rigidly in 3D (Euler3D, Mattes mutual information, smoothed
   coarse-to-fine) to the reference volume: the first b = min, TE = min volume.
3. Residual test, model-free: after registration, each volume against the median of its
   (b, TE) group; robust z > 3.5 is flagged. The median of 3 directions ignores one bad one.
4. Reject flagged volumes (never a whole (b, TE) group, never the reference).

Writes, in --out: dwi.nii.gz (all volumes, corrected, same shape as the input),
keep.txt (1 = kept, 0 = rejected: the format t5_shared.py score --keep reads),
rejected_volumes.txt (index, b, TE, reason) and transforms.npz.

Registrations that do not beat "no motion" on the metric are discarded (keeps noisy
volumes from picking up spurious corrections). --denoise mppca runs the team's MP-PCA
first (the order the team pipeline uses).

usage: python zebra_motion.py INPUT.nii.gz --grad grad.txt --mask mask.nii.gz --out DIR
                              [--denoise mppca]
"""
import argparse
import os

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from joblib import Parallel, delayed
from scipy.ndimage import binary_dilation

DROP_RATIO = 0.65
RESID_Z = 3.5


def to_sitk(vol, spacing):
    im = sitk.GetImageFromArray(np.ascontiguousarray(vol.transpose(2, 1, 0)).astype(np.float32))
    im.SetSpacing([float(s) for s in spacing])
    return im


def from_sitk(im):
    return sitk.GetArrayFromImage(im).transpose(2, 1, 0)


def register_one(fixed, moving, roi, spacing):
    """Rigid 3D registration of `moving` to `fixed`; returns (resampled volume, 6 parameters)."""
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    F, M = to_sitk(fixed, spacing), to_sitk(moving, spacing)
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    roi_img = sitk.Cast(to_sitk(roi.astype(np.float32), spacing), sitk.sitkUInt8)
    R.SetMetricFixedMask(roi_img)
    R.SetMetricSamplingStrategy(R.NONE)
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=1e-4,
                                               numberOfIterations=200, relaxationFactor=0.7)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel([2, 1])
    R.SetSmoothingSigmasPerLevel([2.0, 0.5])
    R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOff()
    T = sitk.Euler3DTransform()
    T.SetCenter(F.TransformContinuousIndexToPhysicalPoint([(s - 1) / 2 for s in F.GetSize()]))
    R.SetInitialTransform(T, inPlace=True)
    # a separate identity transform (copying T would share its parameters, and the
    # registration updates T in place)
    identity = sitk.Euler3DTransform()
    identity.SetCenter(T.GetCenter())
    try:
        R.Execute(F, M)
    except RuntimeError:
        return moving, np.zeros(6)
    # keep the registration only if it matches the reference better than no motion
    # (noisy high-b, long-TE volumes otherwise pick up small spurious corrections)
    if metric_at(F, M, roi_img, T) >= metric_at(F, M, roi_img, identity):
        return moving, np.zeros(6)
    return from_sitk(sitk.Resample(M, F, T, sitk.sitkLinear, 0.0)), np.array(T.GetParameters())


def metric_at(F, M, roi_img, T):
    """Value of the registration metric (lower is better) at transform T, full resolution."""
    E = sitk.ImageRegistrationMethod()
    E.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    E.SetMetricFixedMask(roi_img)
    E.SetMetricSamplingStrategy(E.NONE)
    E.SetInterpolator(sitk.sitkLinear)
    E.SetInitialTransform(T, inPlace=False)
    return E.MetricEvaluate(F, M)


def groups(grad):
    """Volumes sharing b-value and echo time (the diffusion directions)."""
    key = [(round(b, 1), round(te, 1)) for b, te in grad[:, 3:5]]
    out = {}
    for v, k in enumerate(key):
        out.setdefault(k, []).append(v)
    return out


def drop_flags(data, grad, mask):
    floor = np.median(data[~binary_dilation(mask, iterations=4)].mean(axis=0))
    means = data[mask].mean(axis=0) - floor
    ratio = np.ones(data.shape[-1])
    for vols in groups(grad).values():
        if len(vols) >= 3:
            ratio[vols] = means[vols] / np.median(means[vols])
    return ratio < DROP_RATIO, ratio


def residual_z(data, grad, mask):
    res = np.zeros(data.shape[-1])
    for vols in groups(grad).values():
        if len(vols) < 3:
            continue
        med = np.median(data[mask][:, vols], axis=1)
        for v in vols:
            res[v] = np.sqrt(np.mean((data[mask][:, v] - med) ** 2)) / max(med.mean(), 1e-9)
    scored = res > 0
    m = np.median(res[scored])
    mad = 1.4826 * np.median(np.abs(res[scored] - m))
    z = np.where(scored, (res - m) / max(mad, 1e-12), 0.0)
    return z


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input")
    ap.add_argument("--grad", required=True, help="gx gy gz b TE per volume")
    ap.add_argument("--mask", required=True, help="placenta mask")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--denoise", choices=["none", "mppca"], default="none",
                    help="denoise first with the team's MP-PCA (day3/team05_pipeline/t5_denoise.py)")
    a = ap.parse_args()

    img = nib.load(a.input)
    data = img.get_fdata(dtype=np.float32)
    grad = np.loadtxt(a.grad)
    mask = nib.load(a.mask).get_fdata() > 0
    spacing = img.header.get_zooms()[:3]
    if a.denoise == "mppca":
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "team05_pipeline"))
        from t5_denoise import mppca
        data = mppca(data, mask)
        print("denoised (MP-PCA, team05_pipeline)", flush=True)
    nv = data.shape[-1]
    b, te = grad[:, 3], grad[:, 4]
    ref = int(np.nonzero((b == b.min()) & np.isclose(te, te[b == b.min()].min()))[0][0])
    roi = binary_dilation(mask, iterations=3)

    flagged, ratio = drop_flags(data, grad, mask)
    print(f"signal-drop flags (ratio < {DROP_RATIO}): {np.nonzero(flagged)[0].tolist()}", flush=True)

    res = Parallel(n_jobs=a.jobs)(delayed(register_one)(data[..., ref], data[..., v], roi, spacing)
                                  if v != ref else delayed(lambda x: (x, np.zeros(6)))(data[..., v])
                                  for v in range(nv))
    corrected = np.stack([r[0] for r in res], axis=-1).astype(np.float32)
    params = np.stack([r[1] for r in res])
    print("registered (rigid 3D, mutual information)", flush=True)

    z = residual_z(corrected, grad, mask)
    resid_flag = z > RESID_Z
    print(f"residual flags (robust z > {RESID_Z}): {np.nonzero(resid_flag)[0].tolist()}", flush=True)

    reasons = {}
    for v in np.nonzero(flagged)[0]:
        reasons.setdefault(int(v), []).append(f"signal drop (ratio {ratio[v]:.2f})")
    for v in np.nonzero(resid_flag)[0]:
        reasons.setdefault(int(v), []).append(f"group residual (z {z[v]:.1f})")
    keep = np.ones(nv, bool)
    for vols in groups(grad).values():
        bad = [v for v in vols if v in reasons and v != ref]
        if len(bad) < len(vols):  # never empty a whole (b, TE) group
            keep[bad] = False

    os.makedirs(a.out, exist_ok=True)
    nib.save(nib.Nifti1Image(corrected, img.affine, img.header), os.path.join(a.out, "dwi.nii.gz"))
    np.savetxt(os.path.join(a.out, "keep.txt"), keep.astype(int), fmt="%d")
    with open(os.path.join(a.out, "rejected_volumes.txt"), "w") as f:
        f.write("# volume index, b-value, TE (ms), reason\n")
        for v in np.nonzero(~keep)[0]:
            f.write(f"{v}\t{b[v]:g}\t{te[v]:g}\t{'; '.join(reasons[v])}\n")
    np.savez_compressed(os.path.join(a.out, "transforms.npz"), params=params, drop_ratio=ratio,
                        residual_z=z, keep=keep)
    print(f"rejected {np.nonzero(~keep)[0].tolist()}; wrote {a.out}/dwi.nii.gz", flush=True)


if __name__ == "__main__":
    main()
