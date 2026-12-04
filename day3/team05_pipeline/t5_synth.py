"""Team 05 Day 3: known-truth synthetic ZEBRA placenta data (replaces dependence on the Day 2 simulation).

Clean image = S0 (smoothed real b0) x two-compartment T2*-IVIM signal with known maps inside the placenta mask,
and a generic 1-compartment tissue outside. Then (optionally) known rigid motion + signal dropouts on some
volumes, then Rician noise at a chosen SNR (sigma = median placental S0 / SNR).
Everything stays in memory or in ~/data/zebra-placenta/team05_output; nothing goes into ~/team.
"""
import numpy as np
import SimpleITK as sitk
from scipy import ndimage

import t5_core as c
from t5_motion import s0_map, _to_sitk, _from_sitk


def truth_maps(mask, P1, seed=0):
    """Known 2c maps in the mask, shaped by the real 1c fit (P1: (V,2) T2*, ADC) plus a smooth random f field."""
    rng = np.random.default_rng(seed)
    field = ndimage.gaussian_filter(rng.standard_normal(mask.shape), 3)
    field = (field - field[mask].mean()) / (field[mask].std() + 1e-9)
    f = np.clip(0.30 + 0.08 * field[mask], 0.10, 0.50)
    t2 = ndimage.gaussian_filter(np.nan_to_num(c.to_img(P1[:, 0], mask, 0)), 1)[mask]
    adc = ndimage.gaussian_filter(np.nan_to_num(c.to_img(P1[:, 1], mask, 0)), 1)[mask]
    t2t = np.clip(t2, 60, 300)
    X = np.column_stack([f, t2t * 1.0, np.full_like(f, 0.03), t2t, np.clip(0.5 * adc, 0.0010, 0.0035)])
    return X                                                            # (V,5): f, T2*p, Dp, T2*t, Dt


def clean_image(data, grad, mask, X):
    S0 = ndimage.gaussian_filter(s0_map(data, grad), 0.7)
    b, te = grad[:, 3], grad[:, 4]
    out = (S0[..., None] * c.t2adc_signal(80.0, 0.0015, b, te)).astype(np.float32)   # background tissue
    sig = X[:, :1] * c.t2adc_signal(X[:, 1:2], X[:, 2:3], b, te) + \
        (1 - X[:, :1]) * c.t2adc_signal(X[:, 3:4], X[:, 4:5], b, te)
    out[mask] = S0[mask][:, None] * sig
    return out


def apply_motion(img, grad, n_moved=12, n_drop=3, spacing=(4, 4, 4), mask=None, seed=1):
    """Known rigid motion (<=3 deg, <=1.5 voxel) on random non-reference volumes, plus dropouts (x0.6 in mask)."""
    rng = np.random.default_rng(seed)
    b = grad[:, 3]
    cand = np.where(b > b.min())[0]
    moved = np.sort(rng.choice(cand, n_moved, replace=False))
    dropped = np.sort(rng.choice(np.setdiff1d(cand, moved), n_drop, replace=False))
    out = img.copy()
    truth = {}
    for v in moved:
        ang = np.deg2rad(rng.uniform(-3, 3, 3))
        sh = rng.uniform(-1.5, 1.5, 3) * np.array(spacing)
        im = _to_sitk(img[..., v], spacing)
        T = sitk.Euler3DTransform()
        T.SetCenter(im.TransformContinuousIndexToPhysicalPoint([(s - 1) / 2 for s in im.GetSize()]))
        T.SetRotation(*ang)
        T.SetTranslation(sh.tolist())
        out[..., v] = _from_sitk(sitk.Resample(im, im, T, sitk.sitkLinear, 0.0))
        truth[int(v)] = np.r_[ang, sh]
    for v in dropped:
        out[..., v][mask] *= 0.6
    return out, moved, dropped, truth


def rician(img, sigma, seed=2):
    rng = np.random.default_rng(seed)
    return np.sqrt((img + sigma * rng.standard_normal(img.shape)) ** 2 +
                   (sigma * rng.standard_normal(img.shape)) ** 2).astype(np.float32)


def nc_chi_correlated(img, sigma, coils=2, kernel=(0.46, 0.37, 0.0), seed=2):
    """Noise like the real Hannover scan: non-central chi (sum of squares over `coils`, so the floor sits above
    Rician) with in-plane spatially correlated noise. kernel = Gaussian sigma (voxels) per axis; 0.46 / 0.37 give
    neighbour correlations ~0.3 / ~0.16, as measured in the scan's background. Each channel's noise has SD sigma."""
    rng = np.random.default_rng(seed)
    out = np.zeros(img.shape, np.float64)
    k = tuple(kernel) + (0.0,)
    for _ in range(coils):
        part = img / np.sqrt(coils)
        for comp in range(2):
            n = ndimage.gaussian_filter(rng.standard_normal(img.shape), k)
            n *= sigma / n.std()
            out += (part + n) ** 2 if comp == 0 else n ** 2
    return np.sqrt(out).astype(np.float32)


def make(data, grad, mask, P1, snr=20, motion=False, seed=0, noise="rician"):
    X = truth_maps(mask, P1, seed)
    clean = clean_image(data, grad, mask, X)
    sigma = float(np.median(clean[mask][:, 0]) / snr)
    info = {"snr": snr, "sigma": sigma, "noise": noise, "moved": [], "dropped": []}
    img = clean
    if motion:
        img, moved, dropped, mt = apply_motion(clean, grad, mask=mask, seed=seed + 1)
        info.update(moved=moved.tolist(), dropped=dropped.tolist(), motion_truth=mt)
    noisy = rician(img, sigma, seed + 2) if noise == "rician" else nc_chi_correlated(img, sigma, seed=seed + 2)
    return noisy, clean, X, info


# ---------------------------------------------------------------- scoring
def score(proc, clean, grad, mask, X, keep=None, n2c=1500, seed=0, sigma_norm=0.05, objective="rician"):
    """Image NRMSE in mask (all volumes) and parameter errors vs truth.
    1c params are scored against the 1c fit of the CLEAN image; 2c params against the true maps (random subset)."""
    keep = np.ones(grad.shape[0], bool) if keep is None else keep
    out = {}
    y, t = proc[mask], clean[mask]
    out["nrmse_img"] = float(np.sqrt(np.mean((y - t) ** 2)) / np.mean(t))
    lowb = grad[:, 3] <= 200
    out["nrmse_lowb"] = float(np.sqrt(np.mean((y[:, lowb] - t[:, lowb]) ** 2)) / np.mean(t[:, lowb]))
    da, g = c.prepare(proc[..., keep], grad[keep])
    dc, gc = c.prepare(clean, grad)
    Y, Yc = da[mask], dc[mask]
    P = c.fit_1c(Y, g, objective, sigma_norm)
    Pc = c.fit_1c(Yc, gc, "mse")
    for i, n in enumerate(["T2*", "ADC"]):
        rel = (P[:, i] - Pc[:, i]) / Pc[:, i]
        out[f"{n}_medAbsErr%"] = float(100 * np.nanmedian(np.abs(rel)))
        out[f"{n}_bias%"] = float(100 * np.nanmedian(rel))
    idx = np.random.default_rng(seed).choice(len(Y), min(n2c, len(Y)), replace=False)
    P2 = c.fit_2c_many(Y[idx], g, P[idx], objective, sigma_norm)
    for i, n in [(0, "f"), (3, "T2*t"), (4, "Dt")]:
        rel = (P2[:, i] - X[idx, i]) / X[idx, i]
        out[f"{n}_medAbsErr%"] = float(100 * np.nanmedian(np.abs(rel)))
        out[f"{n}_bias%"] = float(100 * np.nanmedian(rel))
    return out


def floor_correct(img, sigma, coils=1):
    """Second-moment noise-floor correction for (non-central chi) magnitude data: E[M^2] = S^2 + 2*L*sigma^2."""
    return np.sqrt(np.maximum(img.astype(np.float64) ** 2 - 2 * coils * sigma ** 2, 0)).astype(np.float32)
