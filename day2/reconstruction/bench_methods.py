#!/usr/bin/env python3
"""Synthetic benchmark for the Stage 3 method audit (numpy only, runs in seconds, no Julia needed).

Compares Jan's recon.py steps with the alternatives of Z.S.'s Day 2 notebook on a noisy complex
phantom with the geometry of our sequence (128 x 64, 48 acquired lines of 64, 3 navigators -,+,-,
linear even/odd phase error phi(x) = phi0 + phi1 * x):

  ghost estimate : navigators (Jan, recon.navigator_phase)  vs  referenceless lag-1 hybrid-phase estimator
  partial Fourier: zero fill (Jan)  vs  Tukey zero fill  vs  damped POCS
Metrics: N/2 ghost ratio (background/object), NRMSE to the truth magnitude, Gibbs ringing next to the
edges, and the apparent-D bias of a b = 0 -> 350 s/mm^2 decay measured on the reconstructed images.

usage: python bench_methods.py [--trials 20]
"""
import argparse
import sys
import types

import numpy as np

# recon.py imports I/O packages that the numeric functions do not need
for _m in ('ismrmrd', 'nibabel', 'pypulseq'):
    sys.modules.setdefault(_m, types.ModuleType(_m))
sys.modules['scipy.interpolate'] = __import__('scipy.interpolate', fromlist=['CubicSpline'])
from recon import damped_pocs as recon_pocs, ifft_c, navigator_phase  # noqa: E402

NX, NY, NACQ = 128, 64, 48        # acquired lines are 0..47 (partial Fourier 6/8, edge at the end)


def fft_c(a, axis):
    return np.fft.fftshift(np.fft.fft(np.fft.ifftshift(a, axes=axis), axis=axis), axes=axis)


def phantom(b):
    """Elliptical 'placenta' with a smooth image phase, two compartments with different D."""
    x, y = np.meshgrid(np.arange(NX) - NX // 2, np.arange(NY) - NY // 2, indexing='ij')
    outer = ((x / 40.0) ** 2 + (y / 12.0) ** 2) < 1
    inner = (((x - 8) / 20.0) ** 2 + ((y + 1) / 6.0) ** 2) < 1
    mag = np.where(outer, 0.7 * np.exp(-b * 1.5e-3), 0.0)         # D = 1.5e-3 mm^2/s
    mag = np.where(inner, 1.0 * np.exp(-b * 3.0e-3), mag)         # D = 3.0e-3 mm^2/s
    phase = 0.5 * np.sin(2 * np.pi * x / 90) + 0.4 * np.cos(2 * np.pi * y / 50)   # motion-induced phase
    return mag * np.exp(1j * phase), outer


def acquire(img, pol_img, phi0, phi1, sigma, rng):
    """hybrid data (line, x) with the polarity phase error, plus 3 navigators (-,+,-) at ky = 0."""
    xi = np.arange(NX) - NX // 2
    hyb = fft_c(img, axis=1).T                                   # (ky, x): kx already inverse-transformed
    err = lambda p: np.exp(1j * 0.5 * p[:, None] * (phi0 + phi1 * xi[None, :]))   # noqa: E731
    lines = hyb[:NACQ] * err(pol_img)
    nav_pol = np.array([-1, 1, -1])
    nav = np.tile(hyb[NY // 2], (3, 1)) * err(nav_pol)
    noise = lambda shape: sigma * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))  # noqa: E731
    return lines + noise(lines.shape), nav + noise(nav.shape), nav_pol


def kay_phase(lines, pol):
    """Referenceless lag-1 estimator of phi0 + phi1 * x (closed form, from the Day 2 notebook)."""
    x_idx = np.arange(NX) - NX // 2
    H = lines.T                                                  # (x, line)
    pairs = H[:, :-1] * H[:, 1:].conj()
    R_pos = pairs[:, pol[:-1] > 0].sum(axis=1)
    R_neg = pairs[:, pol[:-1] < 0].sum(axis=1)
    Z = R_pos * R_neg.conj()
    phi1 = 0.5 * np.angle(np.sum(Z[1:] * Z[:-1].conj()))
    phi0 = 0.5 * np.angle(np.sum(Z * np.exp(-2j * phi1 * x_idx)))
    c0 = H * np.exp(-0.5j * pol[None, :] * (phi0 + phi1 * x_idx[:, None]))
    c1 = H * np.exp(-0.5j * pol[None, :] * (phi0 + np.pi + phi1 * x_idx[:, None]))
    if np.sum(np.abs(np.diff(c1, axis=1)) ** 2) < np.sum(np.abs(np.diff(c0, axis=1)) ** 2):
        phi0 = (phi0 + 2 * np.pi) % (2 * np.pi) - np.pi
    return phi0, phi1


def correct(lines, pol, phi0, phi1):
    xi = np.arange(NX) - NX // 2
    return lines * np.exp(-0.5j * pol[:, None] * (phi0 + phi1 * xi[None, :]))


def to_kspace(lines):
    """hybrid (line, x) -> hybrid (x, ky) with the missing edge zero (kx is already transformed)."""
    full = np.zeros((NY, NX), complex)
    full[:NACQ] = lines
    return full.T


def image_zf(k):
    return ifft_c(k, axis=1)


def tukey_zf(k, taper=4):
    win = np.zeros(NY)
    win[:NACQ] = 1.0
    ramp = 0.5 * (1 - np.cos(np.pi * np.arange(1, taper + 1) / (taper + 1)))
    win[NACQ - taper:NACQ] = ramp[::-1]
    return ifft_c(k * win[None, :], axis=1)


def damped_pocs(k, q=None):
    """the implementation that recon.py ships (works on (ky line, x))."""
    return recon_pocs(k.T, np.arange(NACQ)).T


def ghost_ratio(mag, obj):
    ghost_zone = np.roll(obj, NY // 2, axis=1) & ~obj             # N/2-shifted object outside the object
    return mag[ghost_zone].mean() / mag[obj].mean()


def ringing(mag, truth_mag, obj):
    """rms error in a 3-pixel band outside the object edge, relative to the object mean."""
    from scipy import ndimage
    band = ndimage.binary_dilation(obj, iterations=3) & ~obj
    return np.sqrt(np.mean((mag[band] - truth_mag[band]) ** 2)) / truth_mag[obj].mean()


def nrmse(mag, truth_mag):
    return np.linalg.norm(mag - truth_mag) / np.linalg.norm(truth_mag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trials', type=int, default=20)
    args = ap.parse_args()
    pol_img = np.where(np.arange(NACQ) % 2 == 0, 1, -1)          # alternating readout directions
    phi0_true, phi1_true = 0.8, 0.03
    rows = {}
    for sigma in (0.0, 0.01, 0.03):                              # noise std relative to a 0.7 object
        for t in range(args.trials):
            rng = np.random.default_rng(t)
            res = {}
            truths = {}
            for b in (0, 350):
                img, obj = phantom(b)
                truths[b] = np.abs(img)
                lines, nav, nav_pol = acquire(img, pol_img, phi0_true, phi1_true, sigma * 128 ** 0.5, rng)
                # --- ghost estimates
                p_nav = navigator_phase(nav, nav_pol, NX)                             # Jan's navigator fit
                # Jan applies the whole phase to negative lines: express as a symmetric pair for this test
                lines_nav = lines.copy()
                lines_nav[pol_img < 0] *= np.exp(-1j * (p_nav[0] + p_nav[1] * (np.arange(NX) - NX // 2)))[None, :]
                p_kay = kay_phase(lines, pol_img)
                lines_kay = correct(lines, pol_img, *p_kay)
                lines_none = lines
                for ge, ln in (('none', lines_none), ('navigator', lines_nav), ('kay-hybrid', lines_kay)):
                    k = to_kspace(ln)
                    res[(ge, 'zero-fill', b)] = np.abs(image_zf(k))
                    if ge == 'navigator':
                        res[(ge, 'tukey', b)] = np.abs(tukey_zf(k))
                        res[(ge, 'damped-POCS', b)] = np.abs(damped_pocs(k))
            for ge, pf in {k[:2] for k in res}:
                m0, m1 = res[(ge, pf, 0)], res[(ge, pf, 350)]
                d_app = np.log(m0[obj].mean() / m1[obj].mean()) / 350 * 1e3
                rows.setdefault((sigma, ge, pf), []).append(
                    (ghost_ratio(m0, obj), nrmse(m0, truths[0]), ringing(m0, truths[0], obj), d_app))
    print(f'{"noise":>6} {"ghost corr.":>11} {"partial Fourier":>15} | ghost/obj   NRMSE   edge ringing   apparent D (x1e-3)')
    for (sigma, ge, pf), v in sorted(rows.items()):
        v = np.array(v)
        print(f'{sigma:6.2f} {ge:>11} {pf:>15} | {v[:,0].mean():8.3f} {v[:,1].mean():8.3f} {v[:,2].mean():12.3f} {v[:,3].mean():14.3f}')


if __name__ == '__main__':
    main()
