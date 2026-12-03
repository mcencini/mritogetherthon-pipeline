#!/usr/bin/env python3
"""Day 4 stage: analysis.

Reads  dwi.nii.gz, bvals, bvecs   (the post-processing stage's output)
Writes adc.nii.gz                  ADC in mm²/s, NaN where there is no fit
       ivim_f.nii.gz, ivim_d.nii.gz, s0.nii.gz   further maps (segmented IVIM)
       metrics.json                image-quality metrics and summary values
       qc.png                      maps and signal curves, for checking

Method
- Mask: the object in the mean b = 0 image (threshold, cleaned up in-plane).
- Directions are averaged at each b (the ADC is then direction-independent).
- ADC: mono-exponential fit, log-linear and weighted by the signal, over
  b <= ADC_BMAX (higher b sits near the noise floor, which biases the ADC low).
- IVIM, segmented: the tissue diffusivity D from b >= IVIM_BMIN, where the fast
  blood component has gone; the perfusion fraction f from how far the b = 0
  signal sits above D's line extrapolated to b = 0.
- Quality metrics: SNR of the b = 0 image (background method, Rayleigh-corrected),
  N/2 ghost-to-signal ratio, b = 0 repeatability, fit quality.

Usage: python analyse.py [--in-dir DIR] [--out-dir DIR]
"""

import argparse
import json
import os

import nibabel as nib
import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_IN = os.path.join(HERE, "..", "..", "day3", "postprocessing", "results")
DEFAULT_OUT = os.path.join(HERE, "results")
ADC_BMAX = 1000      # s/mm²
IVIM_BMIN = 200      # s/mm²
RAYLEIGH = 0.655     # std of pure-noise magnitude = 0.655 sigma


def body_mask(img):
    from skimage.filters import threshold_otsu
    m = img > 0.5 * threshold_otsu(img)       # half Otsu: keeps the darker outer tissue
    for z in range(m.shape[2]):
        m[:, :, z] = ndimage.binary_fill_holes(ndimage.binary_opening(m[:, :, z], iterations=1))
    return m


def direction_average(sig, bvals):
    """sig (n_vox, n_vol) -> (n_vox, n_b) averaged over the volumes of each b."""
    ub = np.unique(np.round(bvals))
    return ub, np.stack([sig[:, np.round(bvals) == b].mean(axis=1) for b in ub], axis=1)


def loglinear_fit(sig, b):
    """Weighted log-linear fit of S = S0 exp(-b D), per voxel. Returns S0, D, R² (NaN if invalid)."""
    n = sig.shape[0]
    s0, d, r2 = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    ok = np.all(sig > 0, axis=1)
    if not ok.any():
        return s0, d, r2
    y = np.log(sig[ok])
    w = sig[ok] ** 2                     # var(log S) ~ sigma²/S²
    X = np.stack([np.ones_like(b), -b], axis=1)
    for i, (yi, wi) in enumerate(zip(y, w)):
        W = np.sqrt(wi)
        coef, *_ = np.linalg.lstsq(X * W[:, None], yi * W, rcond=None)
        pred = X @ coef
        ss_res = np.sum(wi * (yi - pred) ** 2)
        ss_tot = np.sum(wi * (yi - np.average(yi, weights=wi)) ** 2)
        idx = np.flatnonzero(ok)[i]
        s0[idx], d[idx] = np.exp(coef[0]), coef[1]
        r2[idx] = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return s0, d, r2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", default=DEFAULT_IN)
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    img = nib.load(os.path.join(args.in_dir, "dwi.nii.gz"))
    dwi = np.asarray(img.dataobj, dtype=np.float64)
    if dwi.ndim == 3:
        dwi = dwi[:, :, np.newaxis, :]
    bvals = np.loadtxt(os.path.join(args.in_dir, "bvals"), ndmin=1)
    if len(bvals) != dwi.shape[3]:
        raise ValueError(f"{dwi.shape[3]} volumes but {len(bvals)} b-values")
    shape3 = dwi.shape[:3]

    b0 = np.flatnonzero(bvals < 1)
    if b0.size == 0:
        raise ValueError("no b = 0 volume")
    mean_b0 = dwi[..., b0].mean(axis=-1)
    mask = body_mask(mean_b0)

    ub, sig = direction_average(dwi[mask], bvals)

    # ADC
    sel = ub <= ADC_BMAX
    s0, adc, r2 = loglinear_fit(sig[:, sel], ub[sel])
    # No measurable decay gives a slightly negative ADC from noise: report 0 there, and
    # NaN only where the fit failed or is far outside any tissue value.
    adc[adc > 0.1] = np.nan
    n_neg = int(np.sum(adc < 0))
    adc = np.where(adc < 0, 0.0, adc)

    # IVIM, segmented
    sel_hi = ub >= IVIM_BMIN
    s0_t, d_t, _ = loglinear_fit(sig[:, sel_hi], ub[sel_hi])
    s_b0 = sig[:, ub == 0].mean(axis=1)
    f = 1 - s0_t / s_b0
    bad = ~np.isfinite(d_t) | (d_t > 0.1) | ~np.isfinite(f)
    d_t[bad], f[bad] = np.nan, np.nan
    d_t = np.where(d_t < 0, 0.0, d_t)
    f = np.clip(f, 0, 1)

    def to_img(vals):
        out = np.full(shape3, np.nan, dtype=np.float32)
        out[mask] = vals
        return out.reshape(img.shape[:3])

    hdr = img.header.copy()
    hdr.set_data_shape(img.shape[:3])
    for name, vals in (("adc", adc), ("ivim_f", f), ("ivim_d", d_t), ("s0", s0)):
        im = nib.Nifti1Image(to_img(vals), img.affine, hdr)
        im.set_data_dtype(np.float32)
        nib.save(im, os.path.join(args.out_dir, f"{name}.nii.gz"))

    metrics = quality_metrics(dwi, bvals, b0, mean_b0, mask)
    mean_sig = sig.mean(axis=0, keepdims=True)
    mean_fit = [v[0] for v in loglinear_fit(mean_sig[:, sel], ub[sel])[:2]]
    mean_fit_t = [v[0] for v in loglinear_fit(mean_sig[:, sel_hi], ub[sel_hi])[:2]]
    fin = np.isfinite(adc)
    metrics.update({
        "mask_voxels": int(mask.sum()),
        "adc_fitted_voxels": int(fin.sum()),
        "adc_bmax_s_mm2": ADC_BMAX,
        "adc_median_mm2_s": float(np.nanmedian(adc)),
        "adc_iqr_mm2_s": float(np.nanpercentile(adc, 75) - np.nanpercentile(adc, 25)),
        "adc_fit_r2_median": float(np.nanmedian(r2[fin])),
        "adc_negative_set_to_zero_fraction": n_neg / max(int(fin.sum()), 1),
        "adc_mean_signal_mm2_s": float(mean_fit[1]),
        "ivim_bmin_s_mm2": IVIM_BMIN,
        "ivim_f_median": float(np.nanmedian(f)),
        "ivim_d_median_mm2_s": float(np.nanmedian(d_t)),
    })
    motion = os.path.join(args.in_dir, "motion.tsv")
    if os.path.isfile(motion):            # written by our day-3 stage, if it ran
        m = np.genfromtxt(motion, names=True, delimiter="\t")
        metrics["max_motion_mm"] = float(np.max(np.sqrt(m["dx_mm"] ** 2 + m["dy_mm"] ** 2 + m["dz_mm"] ** 2)))
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)

    qc_figure(mean_b0, mask, to_img(adc), to_img(f), ub, mean_sig[0], mean_fit, mean_fit_t,
              os.path.join(args.out_dir, "qc.png"))
    print(json.dumps(metrics, indent=2))
    print(f"wrote {args.out_dir}")


def quality_metrics(dwi, bvals, b0, mean_b0, mask):
    """SNR, ghosting and b = 0 repeatability."""
    ny = mask.shape[1]
    # N/2 ghost: the object shifted by half the field of view along the phase-encode axis (y)
    ghost = np.roll(mask, ny // 2, axis=1) & ~ndimage.binary_dilation(mask, iterations=2)
    background = ~ndimage.binary_dilation(mask, iterations=4) & ~ghost
    signal = float(mean_b0[mask].mean())
    first_b0 = dwi[..., b0[0]]
    noise = float(first_b0[background].std() / RAYLEIGH) if background.any() else float("nan")
    out = {
        "snr_b0": signal / noise if noise > 0 else float("nan"),
        "ghost_to_signal_ratio": float(mean_b0[ghost].mean() / signal) if ghost.any() else float("nan"),
        "noise_sigma": noise,
        "n_volumes": int(dwi.shape[3]),
        "b_values_s_mm2": " ".join(f"{b:g}" for b in sorted(set(np.round(bvals)))),   # contract: numbers or strings
    }
    if b0.size >= 2:     # two b = 0 volumes: how well do they agree (after motion correction)?
        a, c = dwi[..., b0[0]][mask], dwi[..., b0[1]][mask]
        out["b0_repeatability_cov"] = float(np.std(a - c) / np.sqrt(2) / np.mean((a + c) / 2))
    return out


def qc_figure(mean_b0, mask, adc_img, f_img, ub, mean_sig, mean_fit, mean_fit_t, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = mean_b0.shape[2] // 2 if mean_b0.ndim == 3 else 0
    sl = lambda a: (a[:, :, z] if a.ndim == 3 else a).T
    fig, ax = plt.subplots(1, 4, figsize=(22, 4.5))
    ax[0].imshow(sl(mean_b0), origin="lower", cmap="gray")
    ax[0].contour(sl(mask), [0.5], colors="r", linewidths=1); ax[0].set_title("mean b = 0 and mask"); ax[0].axis("off")
    for a, im, title, vmax in ((ax[1], adc_img, "ADC (mm²/s)", np.nanpercentile(adc_img, 99)),
                               (ax[2], f_img, "IVIM f", np.nanpercentile(f_img, 99))):
        a.imshow(sl(mean_b0), origin="lower", cmap="gray")
        h = a.imshow(np.ma.masked_invalid(sl(im)), origin="lower", cmap="viridis", vmin=0, vmax=vmax, alpha=0.85)
        fig.colorbar(h, ax=a, fraction=0.03); a.set_title(title); a.axis("off")
    bb = np.linspace(0, ub.max(), 200)
    ax[3].semilogy(ub, mean_sig / mean_sig[0], "ko", label="mean signal in mask")
    ax[3].semilogy(bb, mean_fit[0] * np.exp(-bb * mean_fit[1]) / mean_sig[0], "C0-",
                   label=f"ADC fit, b ≤ {ADC_BMAX}: {mean_fit[1]:.2e} mm²/s")
    ax[3].semilogy(bb, mean_fit_t[0] * np.exp(-bb * mean_fit_t[1]) / mean_sig[0], "C1--",
                   label=f"tissue D, b ≥ {IVIM_BMIN}: {mean_fit_t[1]:.2e} mm²/s")
    ax[3].set_xlabel("b (s/mm²)"); ax[3].set_ylabel("normalised signal"); ax[3].legend(fontsize=8)
    ax[3].set_title("mean signal in the mask, with fits")
    plt.tight_layout(); plt.savefig(path, dpi=80); plt.close(fig)


if __name__ == "__main__":
    main()
