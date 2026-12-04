"""Team 05 Day 3 core: loading, models and fast voxel-wise fitting for the ZEBRA placenta data.

Implements the organiser notebook's TODOs (vol_index, t2adc_signal, fit_voxel, t2ivim_signal, RSS/BIC)
as importable functions, plus a parallel whole-placenta fit. No data are stored in this folder:
inputs come from ~/data/zebra-placenta, outputs go to ~/data/zebra-placenta/team05_output.
"""
import glob
import os
import re
import sys

import numpy as np
import nibabel as nib
import scipy as sp
from scipy.special import i0e
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "process-055T"))
from helpers import normalise, direction_average  # noqa: E402  (organiser helpers)

ROOT = os.path.expanduser("~/data/zebra-placenta")
OUT = os.path.join(ROOT, "team05_output")
FOLDER_REGEX = r"zebr\w*?_g\d+_(\d+)_cor"
BOUNDS = [(10, 1000), (0.00001, 0.1)]                 # T2* (ms), ADC (mm2/s): as in the organiser notebook
BOUNDS_2C = [(0, 1), (10, 1000), (0.005, 0.5), (10, 1000), (0.00001, 0.005)]
NAMES_2C = ["f", "T2*_p", "D_p", "T2*_t", "D_t"]
SCALE_2C = np.array([1, 100, 0.1, 100, 0.001])


# ---------------------------------------------------------------- loading (organiser section 1)
def _find_one(root, pattern):
    hits = glob.glob(os.path.join(root, "**", pattern), recursive=True)
    if len(hits) != 1:
        raise FileNotFoundError(f"Expected 1 file matching '{pattern}' under {root}, found {len(hits)}")
    return hits[0]


def load(root=ROOT):
    """Return data (X,Y,Z,N) float32, grad (N,5) [gx gy gz b TE], mask (X,Y,Z) bool, affine, plotting slice s."""
    series = {}
    for folder in sorted(glob.glob(os.path.join(root, "**", "*"), recursive=True)):
        m = re.search(FOLDER_REGEX, os.path.basename(folder))
        if os.path.isdir(folder) and m:
            niis = sorted(glob.glob(os.path.join(folder, "*.nii")) + glob.glob(os.path.join(folder, "*.nii.gz")))
            series[int(m.group(1))] = niis[0]
    protocol = np.loadtxt(_find_one(root, "grad_echo*.txt"))
    b_order = list(dict.fromkeys(protocol[:, 3].astype(int)))
    vols = []
    for b in b_order:
        img = nib.load(series[b])
        d = img.get_fdata()
        vols.append(d[..., None] if d.ndim == 3 else d)
    data = np.concatenate(vols, axis=3).astype(np.float32)
    grad = np.concatenate([protocol[protocol[:, 3].astype(int) == b] for b in b_order])
    mask = nib.load(_find_one(root, "*zebra_mask_placenta.nii*")).get_fdata() > 0
    s = int(np.argmax(mask.sum(axis=(0, 1))))
    return data, grad, mask, img.affine, s


# ---------------------------------------------------------------- organiser TODOs
def vol_index(grad, b, te):
    """Index of the first volume with b-value b and echo time te (TODO, section 2)."""
    return int(np.where((grad[:, 3] == b) & np.isclose(grad[:, 4], te))[0][0])


def t2adc_signal(t2, adc, b, te):
    """Normalised one-compartment signal (TODO, section 4). b, te: arrays; t2 in ms, adc in mm2/s."""
    b, te = np.asarray(b, float), np.asarray(te, float)
    return np.exp(-(te - te.min()) / t2) * np.exp(-b * adc)


def t2ivim_signal(x, g):
    """Two-compartment T2*-IVIM signal, x = [f, T2*_p, D_p, T2*_t, D_t] (TODO, section 6)."""
    f, t2p, dp, t2t, dt = x
    return f * t2adc_signal(t2p, dp, g[:, 3], g[:, 4]) + (1 - f) * t2adc_signal(t2t, dt, g[:, 3], g[:, 4])


def rss_bic(y, s, k):
    """RSS and BIC = n ln(RSS/n) + k ln n (TODO, section 6)."""
    n = len(y)
    rss = float(np.sum((y - s) ** 2))
    return rss, n * np.log(rss / n) + k * np.log(n)


# ---------------------------------------------------------------- objectives (vectorised)
def _nll_rician(y, s, sigma, eps=1e-12):
    """Negative mean Rician log-likelihood; y, s broadcastable, mean over the last axis."""
    y = np.maximum(y, eps)
    s = np.maximum(s, eps)
    z = y * s / sigma**2
    ll = np.log(y) - 2 * np.log(sigma) - (y**2 + s**2) / (2 * sigma**2) + np.log(i0e(z) + eps) + z
    return -ll.mean(axis=-1)


def _loss(y, s, objective, sigma):
    if objective == "mse":
        return ((y - s) ** 2).mean(axis=-1)
    return _nll_rician(y, s, sigma)


# ---------------------------------------------------------------- one-compartment fit
T2_GRID = np.geomspace(20, 900, 40)
ADC_GRID = np.geomspace(0.0001, 0.05, 40)


def grid_start(Y, g, objective="rician", sigma=0.05, chunk=400):
    """Vectorised grid search over T2_GRID x ADC_GRID for all voxels Y (V, M). Returns (V, 2) starts."""
    tt, aa = np.meshgrid(T2_GRID, ADC_GRID, indexing="ij")
    P = np.column_stack([tt.ravel(), aa.ravel()])
    S = np.stack([t2adc_signal(t2, a, g[:, 3], g[:, 4]) for t2, a in P])      # (P, M)
    best = np.empty((len(Y), 2))
    for i in range(0, len(Y), chunk):
        L = _loss(Y[i:i + chunk, None, :], S[None], objective, sigma)        # (c, P)
        best[i:i + chunk] = P[np.argmin(L, axis=1)]
    return best


def fit_voxel(y, g, x0=None, objective="rician", sigma=0.05):
    """Grid search (if no x0) then L-BFGS-B within BOUNDS (TODO, section 5). Returns [T2*, ADC]."""
    if not np.all(np.isfinite(y)):
        return np.array([np.nan, np.nan])
    if x0 is None:
        x0 = grid_start(y[None], g, objective, sigma)[0]
    fun = lambda p: _loss(y, t2adc_signal(p[0], p[1], g[:, 3], g[:, 4]), objective, sigma)
    sc = np.array([100.0, 0.001])
    r = sp.optimize.minimize(lambda q: fun(q * sc), x0 / sc, method="L-BFGS-B",
                             bounds=[(lo / s_, hi / s_) for (lo, hi), s_ in zip(BOUNDS, sc)])
    return r.x * sc


def fit_1c(Y, g, objective="rician", sigma=0.05, n_jobs=-1):
    """Fit every row of Y (V, M). Rows with inf/NaN give NaN. Returns (V, 2)."""
    ok = np.all(np.isfinite(Y), axis=1)
    out = np.full((len(Y), 2), np.nan)
    if ok.any():
        x0 = grid_start(Y[ok], g, objective, sigma)
        res = Parallel(n_jobs=n_jobs, batch_size=256)(
            delayed(fit_voxel)(y, g, x, objective, sigma) for y, x in zip(Y[ok], x0))
        out[ok] = np.array(res)
    return out


# ---------------------------------------------------------------- two-compartment fit (organiser fit_2c)
def fit_2c(y, g, t2_1c, adc_1c, objective="rician", sigma=0.05, fix_dp=None):
    """T2*-IVIM fit from 4 starts around the 1-compartment result. fix_dp: hold D_p fixed (go-further #4)."""
    if not (np.all(np.isfinite(y)) and np.isfinite(t2_1c) and np.isfinite(adc_1c)):
        return np.full(5, np.nan), np.nan
    lo = np.array([b[0] for b in BOUNDS_2C]); hi = np.array([b[1] for b in BOUNDS_2C])
    if fix_dp is not None:
        lo[2] = hi[2] = fix_dp
    bs = [(l / s_, h / s_) for l, h, s_ in zip(lo, hi, SCALE_2C)]
    fun = lambda xs: _loss(y, t2ivim_signal(xs * SCALE_2C, g), objective, sigma)
    best = None
    for f0 in (0.1, 0.3):
        for dp0 in ((fix_dp,) if fix_dp is not None else (0.02, 0.1)):
            x0 = np.clip([f0, t2_1c, dp0, t2_1c, min(max(adc_1c, 1e-4), 0.004)], lo, hi)
            r = sp.optimize.minimize(fun, x0 / SCALE_2C, method="L-BFGS-B", bounds=bs)
            if best is None or r.fun < best.fun:
                best = r
    return best.x * SCALE_2C, best.fun


def fit_2c_many(Y, g, P1, objective="rician", sigma=0.05, fix_dp=None, n_jobs=-1):
    res = Parallel(n_jobs=n_jobs, batch_size=32)(
        delayed(fit_2c)(y, g, p[0], p[1], objective, sigma, fix_dp) for y, p in zip(Y, P1))
    return np.array([r[0] for r in res])


# ---------------------------------------------------------------- convenience
def prepare(data, grad):
    """Normalise (b=0, shortest TE = 1) and direction-average, as in organiser section 3."""
    norm = normalise(data, grad)
    return direction_average(norm, grad)


def to_img(values, mask, fill=np.nan):
    out = np.full(mask.shape + values.shape[1:], fill, dtype=np.float32)
    out[mask] = values
    return out


def save(img, affine, name):
    os.makedirs(OUT, exist_ok=True)
    nib.save(nib.Nifti1Image(np.asarray(img, np.float32), affine), os.path.join(OUT, name))
