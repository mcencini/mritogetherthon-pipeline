"""Classical ZEBRA processing, independent of the synthetic truth and scorer."""
import argparse
import json
from time import perf_counter

from denoise import OUT, SETS, _roi, cache, inputs

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from t5_motion import _to_sitk

sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(4)


def predict(current, grad, keep):
    """Profile nonnegative pool amplitudes over a small shared-T2* IVIM dictionary."""
    shells, group = np.unique(grad[:, 3:], axis=0, return_inverse=True)
    usable = np.array([np.any((group == i) & keep) for i in range(len(shells))])
    signals = np.stack([np.median(current[..., (group == i) & keep], axis=-1)
                        for i in np.flatnonzero(usable)], axis=-1)
    b, te = shells.T
    t2, dt, dp = np.meshgrid([35, 55, 85, 130, 205, 340, 650],
                             [.0004, .0009, .0015, .0022, .0032, .0048],
                             [.012, .035, .09], indexing="ij")
    decay = np.exp(-(te - te.min()) / t2.reshape(-1, 1))
    slow = (decay * np.exp(-dt.reshape(-1, 1) * b)).astype("f")
    fast = (decay * np.exp(-dp.reshape(-1, 1) * b)).astype("f")
    weights = np.where((b == b.min()) & (te == te.min()), 4., 1.).astype("f")[usable]
    a, h = slow[:, usable], fast[:, usable]
    aa, hh, ah = ((x * weights).sum(1) for x in (a*a, h*h, a*h))
    det = np.maximum(aa*hh - ah*ah, 1e-8)
    y = signals.reshape(-1, len(weights))
    out = np.empty((len(y), len(shells)), dtype="f")
    for start in range(0, len(y), 2048):
        block = y[start:start+2048] * weights
        ay, hy = block @ a.T, block @ h.T
        s = np.maximum((ay*hh - hy*ah) / det, 0)
        p = np.maximum((hy*aa - ay*ah) / det, 0)
        s = np.where(p == 0, np.maximum(ay / aa, 0), s)
        p = np.where(s == 0, np.maximum(hy / hh, 0), p)
        loss = s*s*aa + p*p*hh + 2*s*p*ah - 2*(s*ay+p*hy)
        best = np.argmin(loss, axis=1)
        rows = np.arange(len(best))
        out[start:start+len(rows)] = s[rows,best,None]*slow[best] + p[rows,best,None]*fast[best]
    return out.reshape(current.shape[:3] + (len(shells),)), group


def quality(current, pred, group, mask, sigma):
    y, target = current[mask], pred[mask][:, group]
    level = np.median(target, axis=0)
    residual = np.median(np.abs(y-target), axis=0) / np.maximum(level+2*sigma, 1e-8)
    ratio = np.median(y, axis=0) / np.maximum(level, 1e-8)
    # Compare to volumes of similar predicted brightness to account for heteroscedasticity.
    peers = np.argsort(np.abs(level[:, None] - level[None, :]), axis=1)[:, :27]
    center = np.median(residual[peers], axis=1)
    mad = np.median(np.abs(residual[peers] - center[:, None]), axis=1)
    bad = (residual > center + np.maximum(4.5 * 1.4826 * mad, .075)) | (
        (ratio < .70) & (level > 2*sigma))
    return bad, residual, ratio


def keep_mask(bad, residual, ratio, anchor):
    keep = ~bad
    if not keep[anchor].any():
        refs = np.flatnonzero(anchor)
        keep[refs[np.argmin(residual[refs] + np.abs(1-ratio[refs]))]] = True
    return keep


def warp(vol, matrix, offset, origin):
    # The transform maps fixed to moving voxel coordinates relative to the crop.
    return ndi.affine_transform(vol, matrix, offset=origin + offset - matrix @ origin,
                                order=1, mode="constant", cval=0., prefilter=False)


def register(moving, fixed, roi, spacing, prior, anchor):
    mat0, off0 = prior
    if anchor:
        return prior
    fixed_im, moving_im = _to_sitk(fixed, spacing), _to_sitk(moving, spacing)
    transform = sitk.Euler3DTransform()
    center = (np.asarray(moving.shape) - 1) * spacing / 2
    transform.SetCenter(center.tolist())
    method = sitk.ImageRegistrationMethod()
    method.SetMetricAsCorrelation()
    method.SetMetricFixedMask(sitk.Cast(_to_sitk(roi, spacing), sitk.sitkUInt8))
    method.SetInterpolator(sitk.sitkLinear)
    method.SetOptimizerAsRegularStepGradientDescent(1.0, .04, 55, relaxationFactor=.55)
    method.SetOptimizerScalesFromPhysicalShift()
    method.SetShrinkFactorsPerLevel([2, 1])
    method.SetSmoothingSigmasPerLevel([1, 0])
    method.SetInitialTransform(transform, inPlace=True)
    method.Execute(fixed_im, moving_im)
    rotation = np.array(transform.GetMatrix()).reshape(3, 3)
    matrix = rotation * spacing[None, :] / spacing[:, None]
    offset = (center - rotation @ center + transform.GetTranslation()) / spacing
    # Retain a registration only if the ROI correlation gain supports interpolating the data.
    def correlation(mat, off):
        y = warp(moving, mat, off, np.zeros(3))[roi]
        x = fixed[roi]
        x, y = x-x.mean(), y-y.mean()
        return np.dot(x, y) / max(np.linalg.norm(x)*np.linalg.norm(y), 1e-12)
    if correlation(matrix, offset) > correlation(mat0, off0) + .008:
        return matrix, offset
    return prior


def run(name, variant):
    base = OUT / name
    den_dir = base / "mppca"
    if not (den_dir / "timing.json").exists():
        cache(name)
    den_time = json.loads((den_dir / "timing.json").read_text())["seconds"]
    t0 = perf_counter()
    data, grad, mask, aff = inputs(name)
    crop = _roi(mask, margin=4)
    origin = np.array([sl.start for sl in crop])
    inner = mask[crop]
    reg_roi = ndi.binary_dilation(inner, iterations=2)
    spacing = nib.affines.voxel_sizes(aff)
    den = np.load(den_dir / "dwi_crop.npy")
    sigma = np.load(den_dir / "sigma_crop.npy")
    if variant == "rician":
        den = np.sqrt(np.maximum(den**2 - 2*sigma[..., None]**2, 0))
    data[crop] = den
    anchor = (grad[:, 3] == grad[:, 3].min()) & np.isclose(grad[:, 4], grad[:, 4].min())
    transforms = [(np.eye(3), np.zeros(3)) for _ in grad]
    keep = np.ones(len(grad), dtype=bool)
    current = den
    flags = []
    for iteration in range(3):
        pred, group = predict(current, grad, keep)
        bad, residual, ratio = quality(current, pred, group, inner, np.median(sigma[inner]))
        keep = keep_mask(bad, residual, ratio, anchor)
        flags.append({"flags": bad.tolist(), "residual": residual.tolist(), "ratio": ratio.tolist()})
        if iteration == 2:
            break
        def fit_volume(i):
            return register(den[..., i], pred[..., group[i]], reg_roi, spacing, transforms[i], anchor[i])
        transforms = [fit_volume(i) for i in range(len(grad))]
        current = np.stack([warp(den[..., i], *tr, np.zeros(3)) for i, tr in enumerate(transforms)], axis=-1)
    dest = base / variant
    dest.mkdir(parents=True, exist_ok=True)
    bvecs = grad[:, :3].copy()
    for i, (matrix, offset) in enumerate(transforms):
        if np.array_equal(matrix, np.eye(3)) and np.all(offset == 0):
            continue
        data[..., i] = warp(data[..., i], matrix, offset, origin)
        rotation = matrix * spacing[:, None] / spacing[None, :]
        bvecs[i] = rotation.T @ bvecs[i]
    if not np.isfinite(data).all() or not np.allclose(np.linalg.norm(bvecs,axis=1),
                                                        np.linalg.norm(grad[:, :3],axis=1)):
        raise ValueError("Invalid corrected DWI or rotated directions")
    nib.save(nib.Nifti1Image(data, aff), dest / "dwi.nii.gz")
    np.savetxt(dest / "keep.txt", keep.astype(int), fmt="%d")
    np.savetxt(dest / "bvecs", bvecs.T, fmt="%.8f")
    qc = dict(mppca_s=den_time, process_s=perf_counter()-t0, qc=flags,
              transforms=[dict(matrix=m.tolist(), offset=o.tolist()) for m,o in transforms],
              crop_origin=origin.tolist())
    (dest / "qc.json").write_text(json.dumps(qc))
    print(name, variant, "complete", int(keep.sum()), "kept", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=SETS)
    ap.add_argument("variant", choices=("none", "rician"))
    args = ap.parse_args()
    run(args.dataset, args.variant)
