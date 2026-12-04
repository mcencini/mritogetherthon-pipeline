"""Noise-floor model for magnitude MR data (non-central chi; Rician when L = 1): mean, first-moment correction,
effective coil count. Used by the pipeline's denoising step (denoise_dwi.py) and by the Day 3 analysis
(mppca_hannover.py). numpy and scipy only, so it runs in the organisers' environment as is.

E[M] = sigma sqrt(2) G(L+1/2)/G(L) 1F1(-1/2; L; -A^2 / 2 sigma^2)   (St-Jean et al. 2020; Koay & Basser 2006 for L = 1)
"""
import functools

import numpy as np
import scipy as sp
import scipy.optimize  # noqa: F401  (sp.optimize.brentq)
from scipy.special import gammaln, hyp1f1


def chi_mean_over_sigma(theta, L=1.0):
    """E[M] / sigma for a true amplitude A = theta sigma and L coils (L = 1: Rician)."""
    return np.sqrt(2) * np.exp(gammaln(L + 0.5) - gammaln(L)) * hyp1f1(-0.5, L, -np.asarray(theta, float) ** 2 / 2)


@functools.lru_cache(maxsize=8)
def _table(L):
    theta = np.concatenate([np.linspace(0, 10, 4001), np.linspace(10.01, 60, 2000)])
    return theta, chi_mean_over_sigma(theta, L)


def chi_mean(a, sigma, L=1.0):
    """E[M] for true amplitude a (vectorised, table-interpolated; sqrt(a^2 + (2L-1) sigma^2) beyond SNR 60)."""
    theta, mean = _table(round(float(L), 3))
    t = np.asarray(a, float) / sigma
    return sigma * np.where(t <= theta[-1], np.interp(t, theta, mean), np.sqrt(t ** 2 + 2 * L - 1))


def first_moment_correct(m, sigma, L=1.0):
    """True amplitude A from a mean magnitude m (e.g. PCA-denoised); A = 0 at or below the noise floor."""
    theta, mean = _table(round(float(L), 3))
    r = np.asarray(m, float) / sigma
    out = np.interp(r, mean, theta, left=0.0, right=np.nan)
    big = np.isnan(out)
    out[big] = np.sqrt(np.maximum(r[big] ** 2 - (2 * L - 1), 0))
    return out * sigma


def estimate_L(mean_air, sigma):
    """Effective coil count from the mean of pure-noise magnitude: E[M | A=0] = sigma sqrt(2) G(L+1/2)/G(L)."""
    if mean_air <= chi_mean_over_sigma(0, 1.0) * sigma:
        return 1.0
    f = lambda L: chi_mean_over_sigma(0, L) * sigma - mean_air  # noqa: E731
    return float(sp.optimize.brentq(f, 1.0, 64.0))
