"""Team 05 Day 3 motion handling (Q7 recommendation, workstream 2 baseline).

!! DO NOT USE correct() — known bug, found by Josh (2 Dec). Use Josh's motion method instead.
   On the CLEAN synthetic image (no noise, no motion) it flags every b >= 300 volume (data/prediction ratio 1.5-7.6x,
   because a 1-compartment prediction cannot follow 2-compartment data) and shifts unmoved volumes by up to ~10 mm
   (prediction vs truth correlation only 0.35-0.49; 4408 of 22587 ROI voxels have prediction = 0).
   Repro: t5_motiondiag.py. s0_map / flag_volumes helpers are still used by t5_synth.

Loop (Q7 / IVIM-Morph idea, classical version):
  1. fit the 1-compartment T2*-ADC model to the current data (direction-averaged)
  2. predict every volume from the fit (S0 x model), so each b/TE volume gets a target with the SAME contrast
  3. flag volumes whose residual or signal level is off (robust z-score / signal drop)
  4. rigidly register each kept volume to its predicted image (SimpleITK, correlation metric, dilated-mask ROI)
  5. repeat 2-3 times; volumes still flagged at the end are rejected
Directions are averaged before fitting (isotropic model), so b-vector rotation does not change the fit.
"""
import numpy as np
import SimpleITK as sitk
from joblib import Parallel, delayed
from scipy import ndimage

import t5_core as c


def s0_map(data, grad):
    b, te = grad[:, 3], grad[:, 4]
    ref = (b == b.min()) & np.isclose(te, te[b == b.min()].min())
    return data[..., ref].mean(-1)


def predict(data, grad, region, objective="rician", sigma=0.05):
    """Fit 1c inside `region`, return predicted 4D image (zeros outside) and the fitted params (V,2)."""
    da, g = c.prepare(data, grad)
    P = c.fit_1c(da[region], g, objective, sigma)
    S0 = s0_map(data, grad)[region]
    pred_v = S0[:, None] * c.t2adc_signal(P[:, :1], P[:, 1:], grad[:, 3], grad[:, 4])
    pred = np.zeros(data.shape, np.float32)
    pred[region] = np.nan_to_num(pred_v)
    return pred, P


def flag_volumes(data, pred, mask, z_thr=3.0, drop_thr=0.75):
    """Per-volume relative residual (robust z) and signal ratio inside the mask."""
    y, p = data[mask], pred[mask]
    resid = np.median(np.abs(y - p), axis=0) / (np.median(p, axis=0) + 1e-6)
    ratio = np.median(y, axis=0) / (np.median(p, axis=0) + 1e-6)
    med = np.median(resid)
    mad = 1.4826 * np.median(np.abs(resid - med)) + 1e-9
    z = (resid - med) / mad
    flagged = (z > z_thr) | (ratio < drop_thr)
    return flagged, z, ratio


def _to_sitk(vol, spacing):
    im = sitk.GetImageFromArray(np.ascontiguousarray(vol.transpose(2, 1, 0)).astype(np.float32))
    im.SetSpacing([float(s) for s in spacing])
    return im


def _from_sitk(im):
    return sitk.GetArrayFromImage(im).transpose(2, 1, 0)


def register_one(moving, fixed, roi, spacing):
    """Rigid (Euler3D) registration of one volume to its prediction. Returns (resampled, 6 params)."""
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    F, M = _to_sitk(fixed, spacing), _to_sitk(moving, spacing)
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsCorrelation()
    R.SetMetricFixedMask(sitk.Cast(_to_sitk(roi.astype(np.float32), spacing), sitk.sitkUInt8))
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=1e-3, numberOfIterations=100,
                                               relaxationFactor=0.5)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel([2, 1])
    R.SetSmoothingSigmasPerLevel([1, 0])
    init = sitk.CenteredTransformInitializer(F, M, sitk.Euler3DTransform(),
                                             sitk.CenteredTransformInitializerFilter.GEOMETRY)
    R.SetInitialTransform(init, inPlace=False)
    try:
        T = R.Execute(F, M)
    except RuntimeError:
        return moving, np.zeros(6)
    out = sitk.Resample(M, F, T, sitk.sitkLinear, 0.0)
    params = np.array(sitk.CompositeTransform(T).GetNthTransform(0).GetParameters()) if T.GetName() == "CompositeTransform" \
        else np.array(T.GetParameters())
    return _from_sitk(out), params[:6]


def correct(data, grad, mask, spacing=(4, 4, 4), n_iter=2, n_jobs=-1, verbose=True):
    """Iterative model-based registration. Returns corrected data, keep (bool per volume), log dict."""
    region = ndimage.binary_dilation(mask, iterations=2) & (s0_map(data, grad) > 0)
    roi = ndimage.binary_dilation(mask, iterations=3)
    cur = data.copy()
    log = {"flagged": [], "params": None}
    for it in range(n_iter):
        pred, _ = predict(cur, grad, region)
        flagged, z, ratio = flag_volumes(cur, pred, mask)
        if verbose:
            print(f"  motion iter {it}: flagged {flagged.sum()} vols {np.where(flagged)[0].tolist()}", flush=True)
        res = Parallel(n_jobs=n_jobs)(delayed(register_one)(data[..., v], pred[..., v], roi, spacing)
                                      for v in range(data.shape[-1]))      # always from the ORIGINAL data
        cur = np.stack([r[0] for r in res], axis=-1).astype(np.float32)
        log["params"] = np.stack([r[1] for r in res])
        log["flagged"].append(np.where(flagged)[0].tolist())
    pred, _ = predict(cur, grad, region)
    flagged, z, ratio = flag_volumes(cur, pred, mask)
    keep = ~flagged
    # never drop the normalisation reference volumes entirely
    b, te = grad[:, 3], grad[:, 4]
    ref = (b == b.min()) & np.isclose(te, te[b == b.min()].min())
    if not keep[ref].any():
        keep[ref] = True
    log.update(final_flagged=np.where(flagged)[0].tolist(), z=z, ratio=ratio)
    if verbose:
        print(f"  motion final: rejected {(~keep).sum()} vols {np.where(~keep)[0].tolist()}", flush=True)
    return cur, keep, log
