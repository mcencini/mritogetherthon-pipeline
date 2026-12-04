"""MRI TogetherThon 2026 · Team 18 · analysis stage (day 4): image quality and diffusion parameters.

Reads IN/dwi.nii.gz, bvals, bvecs and writes OUT/adc.nii.gz and OUT/metrics.json (stages/analysis/README.md), plus
f.nii.gz, dstar.nii.gz and d.nii.gz when the scan has enough b-values for IVIM, and adc.png, a quick look.

Built from the day 3 ivim-denoise-fit hands-on (go further 5), where it was tried on the placenta slice of the
day 3 data (19 b-values) and on our own pipeline:
- volumes with the same b-value are averaged (direction average: a trace ADC);
- object mask: the b = 0 signal above 20 % of its 99th percentile;
- noise sigma: from the background (Rayleigh: mean / sqrt(pi / 2)) when the image has one, otherwise from
  neighbouring voxels (median absolute deviation of their differences / sqrt 2). On interpolated images neighbours
  share noise, so the neighbour value is then a lower bound;
- denoising: PCA across the volumes, keeping the components above the Marchenko-Pastur noise edge, only with at
  least 6 volumes (none for our two);
- ADC in mm²/s: mono-exponential fit over b >= 200 when there are at least two such b-values, otherwise the
  two-point value between the lowest and the highest b (our pipeline: b = 0 and 500); NaN outside the object and
  where no fit;
- IVIM (f, D*, D) with at least 4 b-values between 0 and 200 and 2 at or above 200: segmented fit, D from
  b >= 200 first, then f and D* with D fixed;
- metrics.json: object voxels, noise sigma, SNR per b-value, N/2 ghost-to-signal per b-value (copy shifted by half
  the field of view along the second image axis, the phase-encoding axis of our reconstruction), ADC median and
  IQR, fraction of object voxels without a fit, IVIM medians.

Run in the TogetherThon container:  python analysis_stage.py [IN [OUT]]
Defaults: IN = ../../day3/postprocessing/output, OUT = ./output.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage, optimize  # noqa: E402

HERE = Path(__file__).resolve().parent
MASK_FRACTION = 0.2        # object: b = 0 signal above this fraction of its 99th percentile
B_HIGH = 200.0             # s/mm²: above it the blood (pseudo-diffusion) signal has decayed
MIN_VOLUMES_PCA = 6


def mono(b, s0, d):
    return s0 * np.exp(-b * d)


def ivim(b, s0, f, dstar, d):
    return s0 * (f * np.exp(-b * dstar) + (1 - f) * np.exp(-b * d))


def fit_adc(b, s):
    try:
        return optimize.curve_fit(mono, b, s, p0=[s[0], 0.0015], bounds=([0, 0], [np.inf, 0.01]), maxfev=5000)[0][1]
    except (RuntimeError, ValueError):
        return np.nan


def fit_ivim(b, s):
    """Segmented IVIM fit (day 3 hands-on, section 3): (f, D*, D), NaN where no fit."""
    hi = b >= B_HIGH
    try:
        (s0_t, d), _ = optimize.curve_fit(mono, b[hi], s[hi], p0=[s[hi][0], 0.0015], bounds=([0, 0], [np.inf, 0.005]),
                                          maxfev=5000)
        f0 = float(np.clip(1 - s0_t / s[0], 0.01, 0.99))
        (_, f, dstar), _ = optimize.curve_fit(lambda x, s0, f, dstar: ivim(x, s0, f, dstar, d), b, s,
                                              p0=[s[0], f0, 0.05], bounds=([0, 0, 0.005], [np.inf, 1, 1]), maxfev=5000)
        return f, dstar, d
    except (RuntimeError, ValueError):
        return np.nan, np.nan, np.nan


def noise_sigma(b0, mask):
    """Noise sigma from the background if there is one, else from neighbouring voxels inside the object."""
    background = ~ndimage.binary_dilation(mask, iterations=3) & (b0 != 0)
    if background.sum() >= 500:
        return float(np.abs(b0[background]).mean() / np.sqrt(np.pi / 2)), "background (Rayleigh)"
    diffs = []
    for z in range(b0.shape[2]):
        for axis in (0, 1):
            both = mask[:, :, z] & np.roll(mask[:, :, z], 1, axis=axis)
            diffs.append((b0[:, :, z] - np.roll(b0[:, :, z], 1, axis=axis))[both])
    d = np.concatenate(diffs)
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)), "neighbouring voxels (lower bound)"


def ghost_to_signal(vol, mask):
    """Mean magnitude where an N/2 copy of the object lands (outside it) / mean magnitude in the object."""
    ghost = np.roll(mask, mask.shape[1] // 2, axis=1) & ~mask
    return float(vol[ghost].mean() / vol[mask].mean()) if ghost.any() else float("nan")


def main():
    args = [Path(a).resolve() for a in sys.argv[1:3]]
    work = args[0] if args else HERE.parents[1] / "day3" / "postprocessing" / "output"
    out = args[1] if len(args) > 1 else HERE / "output"
    img = nib.load(work / "dwi.nii.gz")
    data = np.asarray(img.dataobj, dtype=np.float64)
    data = data[:, :, None, :] if data.ndim == 3 else data
    bvals = np.atleast_1d(np.loadtxt(work / "bvals"))
    bvecs = np.loadtxt(work / "bvecs")
    assert data.ndim == 4 and data.shape[3] == len(bvals), "dwi.nii.gz: x × y × z × volumes, one per b-value"
    assert bvecs.size == 3 * len(bvals), "bvecs: three numbers per volume"

    # direction average: one image per b-value
    b = np.unique(bvals)
    avg = np.stack([data[..., bvals == bv].mean(axis=-1) for bv in b], axis=-1)
    b0 = avg[..., 0]
    mask = b0 > MASK_FRACTION * np.percentile(b0[b0 > 0], 99)
    sigma, sigma_source = noise_sigma(b0, mask)
    metrics = {"b_values": ", ".join(f"{bv:g}" for bv in b), "volumes": int(len(bvals)), "object_voxels": int(mask.sum()),
               "noise_sigma": round(sigma, 3), "noise_sigma_source": sigma_source}
    for k, bv in enumerate(b):
        metrics[f"snr_b{bv:g}"] = round(float(np.median(avg[..., k][mask]) / sigma), 2) if sigma > 0 else None
        metrics[f"ghost_to_signal_b{bv:g}"] = round(float(np.nanmean(
            [ghost_to_signal(avg[:, :, z, k], mask[:, :, z]) for z in range(avg.shape[2]) if mask[:, :, z].any()])), 4)

    X = avg[mask]                                               # voxels × b-values
    if len(bvals) >= MIN_VOLUMES_PCA and len(b) >= MIN_VOLUMES_PCA:
        mu = X.mean(axis=0)
        U, s, Vt = np.linalg.svd(X - mu, full_matrices=False)
        k_keep = max(1, int(np.sum(s ** 2 / (len(X) - 1) > sigma ** 2 * (1 + np.sqrt(len(b) / len(X))) ** 2)))
        X = mu + (U[:, :k_keep] * s[:k_keep]) @ Vt[:k_keep]
        metrics["denoising"] = f"PCA across b-values, {k_keep} of {len(b)} components"
    else:
        metrics["denoising"] = "none"

    hi = (b >= B_HIGH) & (b > b.min())
    if hi.sum() >= 2:
        adc = np.array([fit_adc(b[hi], s[hi]) for s in X])
        metrics["adc_definition"] = f"mono-exponential fit, b >= {B_HIGH:g} s/mm2"
    else:
        lo_i, hi_i = 0, len(b) - 1
        with np.errstate(divide="ignore", invalid="ignore"):
            adc = np.log(X[:, lo_i] / X[:, hi_i]) / (b[hi_i] - b[lo_i])
        adc[~np.isfinite(adc)] = np.nan
        metrics["adc_definition"] = f"two-point, b = {b[lo_i]:g} and {b[hi_i]:g} s/mm2"
    metrics.update({"adc_median_mm2_s": float(np.nanmedian(adc)),
                    "adc_iqr_mm2_s": float(np.nanpercentile(adc, 75) - np.nanpercentile(adc, 25)),
                    "adc_no_fit_fraction": round(float(np.mean(np.isnan(adc))), 4)})

    out.mkdir(parents=True, exist_ok=True)

    def save(values, name):
        vol = np.full(mask.shape, np.nan, dtype=np.float32)
        vol[mask] = values
        nib.save(nib.Nifti1Image(vol, img.affine), out / name)
        return vol

    adc_img = save(adc, "adc.nii.gz")
    if ((b > 0) & (b < B_HIGH)).sum() >= 4 and (b >= B_HIGH).sum() >= 2:
        P = np.array([fit_ivim(b, s) for s in X])
        for k, name in enumerate(("f", "dstar", "d")):
            save(P[:, k], f"{name}.nii.gz")
            metrics[f"ivim_{name}_median"] = float(np.nanmedian(P[:, k]))
        metrics["ivim_no_fit_fraction"] = round(float(np.mean(np.isnan(P[:, 0]))), 4)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")

    z = int(np.argmax(mask.sum(axis=(0, 1))))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    ax[0].imshow(b0[:, :, z].T, cmap="gray", origin="lower"); ax[0].set_title(f"b = {b[0]:g}, slice {z}")
    im = ax[1].imshow(adc_img[:, :, z].T, cmap="viridis", origin="lower", vmin=0, vmax=0.004)
    fig.colorbar(im, ax=ax[1], label="mm²/s"); ax[1].set_title(f"ADC ({metrics['adc_definition']})")
    for a in ax:
        a.axis("off")
    fig.savefig(out / "adc.png", dpi=90)
    print(json.dumps(metrics, indent=1))
    print(f"wrote {sorted(p.name for p in out.iterdir())} to {out}")


if __name__ == "__main__":
    main()
