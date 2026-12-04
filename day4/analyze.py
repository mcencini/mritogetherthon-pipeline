#!/usr/bin/env python3
"""Team 16, Day 4 analysis stage: dwi.nii.gz + bvals + bvecs -> adc.nii.gz, metrics.json, extra maps

Reads the corrected dwi.nii.gz of stage 4. Writes to --out (a folder):
  adc.nii.gz         mono-exponential ADC in mm^2/s, NaN outside the tissue mask or where there is no fit
  adc_se.nii.gz      analytical Cramer-Rao standard error of the ADC, mm^2/s
  ivim_f.nii.gz      perfusion fraction of the bounded 2-compartment IVIM fit (NaN where no fit)
  ivim_dstar.nii.gz  pseudo-diffusion D*, mm^2/s
  p_ivim.nii.gz      P(IVIM | data): small-sample AICc (Akaike) weight of IVIM against the mono-exponential
  ivim_q.nii.gz      Benjamini-Hochberg q-value of the IVIM-over-mono-exponential F-test
  metrics.json       flat JSON of named numbers and strings

Noise: the background Rayleigh estimate, never MP-PCA (which gave an unphysical ~180 dB SNR on
low-noise data with few volumes). background = ~binary_dilation(mask, 2 pixels);
sigma_bg = median over volumes of std(background) / 0.655 (std of a Rayleigh distribution =
0.655 sigma). noisy volumes: background std > 1.5 x the median of all volumes.
If the background is noise-free (sigma_bg < 1e-3 * s0_mean), snr_b0 is null, never an unphysical
large number.

Models (S = signal, n volumes):
  mono   S = S0 exp(-b D)                                   k = 2   weighted log-linear (weights S^2)
  IVIM   S = S0 [(1-f) exp(-b D) + f exp(-b D*)]            k = 4   bounded least squares:
         0 <= f <= 0.7, 1e-4 <= D <= 5e-3, 5e-3 <= D* <= 0.2 mm^2/s, started from a segmented fit
  AICc = n ln(RSS/n) + 2k + 2k(k+1)/(n-k-1) (n = 7);  P(IVIM) = 1 / (1 + exp(-(AICc_mono - AICc_ivim)/2))
  p-value: nested F-test of the two extra parameters, then BH-FDR over fitted voxels (frac_ivim_fdr05 = q < 0.05).
  ADC CRLB: var(ln S_i) = sigma^2 / S_i^2, so the Fisher matrix of (ln S0, D) is X' diag(S_i^2 / sigma^2) X
  with X = [1, -b]; SE(D) = sqrt([Fisher^-1]_DD) with sigma = sigma_bg (or RMS residual when noise-free).

usage: python analyze.py --dwi dwi.nii.gz --bvals bvals --bvecs bvecs --out DIR [--png overview.png]
"""

import argparse
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage, optimize, stats

ADC_RANGE = (0.0, 0.01)                         # mm^2/s, physical ADC range
BOUNDS = ([0.0, 1e-4, 5e-3], [0.7, 5e-3, 0.2])  # f, D, D*
NOISY_RATIO = 1.5
RAYLEIGH = 0.655


def tissue_mask(dwi, bvals=None, frac=0.10):
    """Tissue mask from the lowest-b (b = 0) volume: above `frac` of its 99th percentile, closed
    (2 px), largest connected piece, holes filled in-plane (matches Day 3 postprocess & Day 4 body)."""
    b0_idx = int(np.argmin(bvals)) if bvals is not None else 0
    ref = dwi[..., b0_idx]
    out = np.zeros(ref.shape, bool)
    thr = frac * np.percentile(ref, 99)
    for z in range(ref.shape[2]):
        m = ref[:, :, z] > thr
        if m.any():
            m = ndimage.binary_closing(m, iterations=2)
        lbl, n = ndimage.label(m)
        if n > 1:
            m = lbl == (np.argmax(np.bincount(lbl.ravel())[1:]) + 1)
        out[:, :, z] = ndimage.binary_fill_holes(m)
    return out


def background_noise(dwi, mask):
    """Per-volume std of the background and the Rayleigh sigma (None if there is no background)."""
    bg = ~np.stack([ndimage.binary_dilation(mask[..., z], iterations=2) for z in range(mask.shape[2])], -1)
    if bg.sum() < 20:
        return None, None
    stds = np.array([dwi[..., v][bg].std() for v in range(dwi.shape[-1])])
    return stds, float(np.median(stds) / RAYLEIGH)


def fit_mono(y, b):
    """Weighted log-linear fit for y (n_vox, n_vol). Returns S0, D, RSS, valid."""
    n = len(b)
    valid = (y > 0).sum(axis=1) >= 3
    ly = np.log(np.clip(y, 1e-6, None))
    w = np.clip(y, 1e-6, None) ** 2  # weights S^2 (var(ln S) ~ 1/S^2)
    sw, swb, swbb = w.sum(1), (w * b).sum(1), (w * b * b).sum(1)
    swy, swby = (w * ly).sum(1), (w * b * ly).sum(1)
    det = sw * swbb - swb ** 2
    det = np.where(np.abs(det) < 1e-30, np.nan, det)
    slope = (sw * swby - swb * swy) / det
    icpt = (swbb * swy - swb * swby) / det
    D, S0 = -slope, np.exp(icpt)
    rss = ((y - S0[:, None] * np.exp(-np.outer(D, b))) ** 2).sum(1)
    return S0, D, rss, valid & np.isfinite(D) & (n >= 3)


def ivim_signal(p, b):
    s0, f, d, dstar = p
    return s0 * ((1 - f) * np.exp(-b * d) + f * np.exp(-b * dstar))


def fit_ivim_voxel(y, b, d_mono):
    """Bounded 2-compartment IVIM fit of one curve. Segmented start (D from b >= 120, f from the
    intercept), then least squares over (S0, f, D, D*) with bounds. Returns (S0, f, D, D*, RSS) or None."""
    hi = b >= 120
    if hi.sum() >= 2 and (y[hi] > 0).all():
        slope, icpt = np.polyfit(b[hi], np.log(y[hi]), 1)
        d0 = float(np.clip(-slope, BOUNDS[0][1], BOUNDS[1][1]))
        f0 = float(np.clip(1 - np.exp(icpt) / max(y[b == b.min()].mean(), 1e-9), 0.02, 0.5))
    else:
        d0, f0 = float(np.clip(d_mono, BOUNDS[0][1], BOUNDS[1][1])), 0.1
    scale = np.array([max(y.max(), 1.0), 1.0, 1e-3, 1e-2])
    lo = np.array([0.0, BOUNDS[0][0], BOUNDS[0][1], BOUNDS[0][2]]) / scale
    up = np.array([np.inf, BOUNDS[1][0], BOUNDS[1][1], BOUNDS[1][2]]) / scale
    best = None
    for dstar0 in (0.02, 0.06):
        x0 = np.clip(np.array([max(y[b == b.min()].mean(), 1e-6), f0, d0, dstar0]) / scale, lo + 1e-9, up - 1e-9)
        try:
            res = optimize.least_squares(lambda x: ivim_signal(x * scale, b) - y, x0, bounds=(lo, up),
                                         method='trf', xtol=1e-10, ftol=1e-10, max_nfev=200)
        except (ValueError, FloatingPointError):
            continue
        if best is None or res.cost < best.cost:
            best = res
    if best is None:
        return None
    p = best.x * scale
    return p[0], p[1], p[2], p[3], 2.0 * best.cost


def aicc(rss, n, k):
    rss = np.maximum(rss, 1e-12 * n)
    return n * np.log(rss / n) + 2 * k + 2.0 * k * (k + 1) / (n - k - 1)


def bh_adjust(p):
    """Benjamini-Hochberg q-values."""
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    q = p[order] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.clip(q, 0, 1)
    return out


def robust(a):
    a = a[np.isfinite(a)]
    if a.size == 0:
        return None, None, None
    return float(np.mean(a)), float(np.median(a)), float(np.percentile(a, 75) - np.percentile(a, 25))


def save_overview(dwi, bvals, mask, maps, metrics, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    z = dwi.shape[2] // 2
    b0_idx = int(np.argmin(bvals))
    b0 = dwi[:, :, z, b0_idx].T
    m2 = mask[:, :, z].T

    panels = [
        (b0, 'gray', (0, float(np.percentile(b0, 99.5)) or 1.0), 'b = 0 + tissue mask', None),
        (maps['adc'][:, :, z].T * 1e3, 'viridis', (0.0, 4.0), 'ADC (×10⁻³ mm²/s)', 'mm²/s ×10⁻³'),
        (maps['adc_se'][:, :, z].T * 1e3, 'magma', (0.0, 0.5), 'ADC CRLB SE (×10⁻³)', 'mm²/s ×10⁻³'),
        (maps['ivim_f'][:, :, z].T, 'plasma', (0.0, 0.5), 'IVIM perfusion f', 'f'),
        (maps['p_ivim'][:, :, z].T, 'coolwarm', (0.0, 1.0), 'P(IVIM | data) [AICc]', 'P(IVIM)'),
    ]
    fig, axs = plt.subplots(1, 5, figsize=(16.5, 3.2))
    for i, (arr, cmap, (vmin, vmax), title, cb_lbl) in enumerate(panels):
        ax = axs[i]
        if i == 0:
            ax.imshow(arr, cmap=cmap, origin='lower', vmin=vmin, vmax=vmax)
            if m2.any():
                ax.contour(m2.astype(float), [0.5], colors='cyan', linewidths=1.2)
        else:
            ax.imshow(b0, cmap='gray', origin='lower', vmin=0, vmax=float(np.percentile(b0, 99.5)) or 1.0, alpha=0.35)
            im = ax.imshow(arr, cmap=cmap, origin='lower', vmin=vmin, vmax=vmax)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    snr_str = f"SNR(b=0) = {metrics['snr_b0']:.1f}" if metrics['snr_b0'] is not None else 'noise-free'
    adc_med = metrics['adc_median_mm2_s']
    adc_str = f"med ADC = {adc_med * 1e3:.2f}×10⁻³" if adc_med is not None else 'med ADC = n/a'
    fdr_str = f"FDR<0.05 = {100 * metrics['frac_ivim_fdr05']:.1f}%" if metrics['frac_ivim_fdr05'] is not None else ''
    fig.suptitle(
        f"Stage 5 Analysis: Rayleigh {snr_str} | σ_bg = {metrics['bg_noise_sigma']} | "
        f"{adc_str} mm²/s | {fdr_str}",
        fontsize=10,
    )
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def analyze(dwi, bvals):
    """Everything stage 5 computes. dwi (x, y, z, volumes), magnitude. Returns maps (dict), metrics (dict), mask."""
    shape = dwi.shape[:3]
    n = dwi.shape[-1]
    mask = tissue_mask(dwi, bvals)
    stds, sigma_bg = background_noise(dwi, mask)
    b0 = bvals == bvals.min()
    s0_mean = float(dwi[..., b0][mask].mean()) if mask.any() else float(dwi[..., b0].mean())
    noise_free = sigma_bg is None or sigma_bg < 1e-3 * s0_mean
    noisy = [] if stds is None else [int(v) for v in np.where(stds > NOISY_RATIO * np.median(stds))[0]]

    idx = np.flatnonzero(mask.ravel())
    y = dwi.reshape(-1, n)[idx].astype(float)

    S0, D, rss1, ok = fit_mono(y, bvals)
    ok &= (D > ADC_RANGE[0]) & (D < ADC_RANGE[1])
    sigma_vox = np.sqrt(rss1 / max(n - 2, 1))
    sigma_crlb = np.full(len(idx), sigma_bg if not noise_free else np.nan)
    sigma_crlb = np.where(np.isfinite(sigma_crlb), sigma_crlb, sigma_vox)
    # analytical CRLB of D: Fisher information of (ln S0, D), weights S_i^2 / sigma^2
    wgt = (S0[:, None] * np.exp(-np.outer(D, bvals))) ** 2 / np.maximum(sigma_crlb, 1e-9)[:, None] ** 2
    f00, f01, f11 = wgt.sum(1), -(wgt * bvals).sum(1), (wgt * bvals ** 2).sum(1)
    det = f00 * f11 - f01 ** 2
    se = np.sqrt(np.where(det > 0, f00 / np.where(det > 0, det, 1), np.nan))

    ivim = np.full((len(idx), 4), np.nan)
    rss2 = np.full(len(idx), np.nan)
    for i in np.flatnonzero(ok):
        r = fit_ivim_voxel(y[i], bvals, D[i])
        if r is not None:
            ivim[i], rss2[i] = r[:4], r[4]
    fit2 = np.isfinite(rss2) & ok
    a1, a2 = aicc(rss1, n, 2), aicc(rss2, n, 4)
    p_ivim = np.full(len(idx), np.nan)
    p_ivim[fit2] = 1.0 / (1.0 + np.exp(np.clip(-(a1[fit2] - a2[fit2]) / 2.0, -50, 50)))

    # nested-model F test (two extra parameters), then BH-FDR over the fitted voxels
    df2 = n - 4
    num = np.maximum(rss1 - rss2, 0) / 2.0
    den = np.maximum(rss2, 1e-12) / df2
    pval = np.full(len(idx), np.nan)
    pval[fit2] = stats.f.sf(num[fit2] / den[fit2], 2, df2)
    q = np.full(len(idx), np.nan)
    if fit2.any():
        q[fit2] = bh_adjust(pval[fit2])

    def to_map(vec, valid=None):
        m = np.full(int(np.prod(shape)), np.nan, np.float32)
        v = np.where(ok if valid is None else valid, vec, np.nan)
        m[idx] = v
        return m.reshape(shape)

    maps = {
        'adc': to_map(D), 'adc_se': to_map(se),
        'ivim_f': to_map(ivim[:, 1], fit2), 'ivim_dstar': to_map(ivim[:, 3], fit2),
        'p_ivim': to_map(p_ivim, fit2), 'ivim_q': to_map(q, fit2),
    }
    adc_mean, adc_med, adc_iqr = robust(D[ok])
    se_med = float(np.nanmedian(se[ok])) if ok.any() else None
    f_mean, f_med, f_iqr = robust(ivim[fit2, 1])
    metrics = {
        'n_volumes': int(n),
        'n_mask_voxels': int(mask.sum()),
        'n_adc_voxels': int(ok.sum()),
        'frac_adc_valid': float(ok.mean()) if len(ok) else None,
        'bg_noise_sigma': None if sigma_bg is None else round(sigma_bg, 4),
        'bg_noise_estimator': 'background Rayleigh, median(std)/0.655 outside binary_dilation(mask, 2)',
        'bg_noise_free': bool(noise_free),
        'snr_b0': None if noise_free else round(s0_mean / sigma_bg, 2),
        'noisy_volumes': ','.join(map(str, noisy)),
        'n_noisy_volumes': len(noisy),
        'adc_mean_mm2_s': adc_mean, 'adc_median_mm2_s': adc_med, 'adc_iqr_mm2_s': adc_iqr,
        'adc_se_median_mm2_s': se_med,
        'adc_se_rel_median': float(np.nanmedian((se / D)[ok])) if ok.any() else None,
        'ivim_f_mean': f_mean, 'ivim_f_median': f_med, 'ivim_f_iqr': f_iqr,
        'ivim_dstar_median_mm2_s': float(np.nanmedian(ivim[fit2, 3])) if fit2.any() else None,
        'ivim_n_fit_voxels': int(fit2.sum()),
        'p_ivim_median': float(np.nanmedian(p_ivim[fit2])) if fit2.any() else None,
        'frac_p_ivim_gt_0p5': float(np.mean(p_ivim[fit2] > 0.5)) if fit2.any() else None,
        'frac_ivim_fdr05': float(np.mean(q[fit2] < 0.05)) if fit2.any() else None,
    }
    return maps, metrics, mask


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--dwi', type=Path, required=True)
    ap.add_argument('--bvals', type=Path, required=True)
    ap.add_argument('--bvecs', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True, help='output folder: adc.nii.gz, metrics.json, ...')
    ap.add_argument('--png', type=Path, help='overview figure: b=0 mask, ADC, CRLB SE, IVIM f, P(IVIM)')
    args = ap.parse_args(argv)

    img = nib.load(str(args.dwi))
    dwi = np.asarray(img.dataobj, dtype=np.float64)
    bvals = np.loadtxt(args.bvals, ndmin=1)
    bvecs = np.loadtxt(args.bvecs, ndmin=2)
    if dwi.ndim != 4 or dwi.shape[-1] != len(bvals) or bvecs.shape != (3, len(bvals)):
        sys.exit(f'{args.dwi}: shape {dwi.shape}, but {len(bvals)} b-values and bvecs {bvecs.shape}')

    maps, metrics, mask = analyze(dwi, bvals)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, arr in maps.items():
        nib.save(nib.Nifti1Image(arr.astype(np.float32), img.affine), str(args.out / f'{name}.nii.gz'))
    (args.out / 'metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False))
    print(f'wrote {args.out}/adc.nii.gz and metrics.json')
    for k in ('bg_noise_sigma', 'snr_b0', 'noisy_volumes', 'adc_median_mm2_s', 'adc_se_median_mm2_s',
              'ivim_f_median', 'p_ivim_median', 'frac_ivim_fdr05'):
        print(f'  {k}: {metrics[k]}')
    if args.png:
        save_overview(dwi, bvals, mask, maps, metrics, args.png)
        print(f'wrote {args.png}')


if __name__ == '__main__':
    main()
