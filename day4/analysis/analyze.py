"""Team 05 analysis stage (day 4): ADC map + image-quality metrics.

Contract (stages/analysis): reads dwi.nii.gz, bvals, bvecs; writes adc.nii.gz (mm^2/s, NaN where there is no fit)
and metrics.json (named numbers). Also writes d.nii.gz and f.nii.gz (segmented IVIM) as further maps.

Choices (literature: Literature/Results/Q9/Q9_quick_lookup.md, Q10/Q10_SLR.md):
  - noise sigma from the background (Rayleigh median, robust to ghosts), then noise-floor correction of every volume,
    M_c = sqrt(max(M^2 - 2 sigma^2, 0)) (Day 3 recipe);
  - the directions of each b-value are averaged arithmetically before fitting (Q2: geometric means bias IVIM);
  - ADC: weighted log-linear mono-exponential fit on b <= --bmax (default 1000), weights S^2;
  - D: the same fit on b >= --bmin-d (default 200); f: segmented, f = 1 - S0_intercept(D fit) / S0_measured.
    D* is not fitted: its test-retest error is > 50% with almost every method (Gurney-Champion 2018).
  - With --truth, the same fit is run on a motion-free reference and the ADC is scored against it
    (QIBA-style bias %, NRMSE, slope and R^2).
  - With --labels (phantom_labels.py), each phantom region is scored against its own target: static tissue against
    ADC = 0 (the phantom has no diffusion), the blood space reported apart (its decay is the flow signal).

Usage:  python analyze.py --in DIR --out DIR [--mask mask.nii.gz] [--labels labels.nii.gz] [--truth DIR]
                          [--truth-shift-mm DY]
No plots, no prints except a one-line summary; writes only into --out.
"""
import argparse
import json
import os
import time

import nibabel as nib
import numpy as np
from scipy import ndimage

ADC_TISSUE_RANGE = (1.0e-3, 3.5e-3)   # mm^2/s, plausible placenta/fluid window (Q10 A2); reported, not enforced
# --labels (phantom_labels.py): the pipeline phantom has no diffusion, so static tissue is scored against ADC = 0
# and the flowing blood is reported on its own (pipeline review problem 3)
REGIONS = {1: "static", 2: "blood", 3: "mixed"}
STATIC_ADC_TOL = 1.0e-4               # mm^2/s: |ADC| below this counts as "0" in static tissue


def load(d):
    img = nib.load(os.path.join(d, "dwi.nii.gz"))
    data = np.asarray(img.dataobj, dtype=np.float64)
    if data.ndim == 3:                       # single slice stored as (x, y, vol)
        data = data[:, :, None, :]
    bvals = np.loadtxt(os.path.join(d, "bvals")).ravel()
    if bvals.size != data.shape[-1]:
        raise ValueError(f"{d}: {bvals.size} bvals for {data.shape[-1]} volumes")
    return img, data, bvals


def auto_mask(data, bvals):
    """Mean b0 > 10% of its maximum (the day3/shared rule), largest connected component, holes filled."""
    b0 = data[..., bvals < 1].mean(-1)
    m = b0 > 0.1 * b0.max()
    lab, n = ndimage.label(m)
    if n > 1:
        m = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    return ndimage.binary_fill_holes(m)


def background_sigma(data, mask, dilate=6):
    """Gaussian sigma from the magnitude background: sigma = median / sqrt(2 ln 2) (Rayleigh median), over all
    volumes, outside the mask dilated by `dilate` voxels. The median ignores ghosts and other structured signal in
    the background, which inflate <M^2> (on the Hannover scan <M^2>/2 gave 26 at TE 117 vs 14 at TE 161; the median
    gives ~12 at every b and TE). Zero padding is skipped. NaN if there are too few background voxels."""
    bg = ~ndimage.binary_dilation(mask, iterations=dilate, structure=np.ones((3, 3, 3)) if mask.shape[2] > 1
                                  else np.ones((3, 3, 1)))
    vals = data[bg]                      # (n_bg, n_vol)
    vals = vals[np.all(vals != 0, axis=1)]
    if vals.shape[0] < 50:
        return float("nan")
    return float(np.median(vals) / np.sqrt(2 * np.log(2)))


def shell_average(data, bvals):
    """Arithmetic mean over the volumes (directions) of each b-value. Returns (b_unique, signal[..., n_b])."""
    br = np.round(bvals).astype(int)
    bu = np.unique(br)
    return bu.astype(float), np.stack([data[..., br == b].mean(-1) for b in bu], axis=-1)


def loglin_fit(sig, b, use):
    """Weighted (S^2) log-linear fit of ln S = ln S0 - b*D per voxel on the b-values in `use`.
    sig: (n_vox, n_b). Returns S0, D, R^2 (signal domain); NaN where the fit is not possible."""
    s = sig[:, use]
    x = b[use]
    ok = np.all(s > 0, axis=1) & (use.sum() >= 2)
    s0 = np.full(sig.shape[0], np.nan)
    dd = np.full(sig.shape[0], np.nan)
    r2 = np.full(sig.shape[0], np.nan)
    if not ok.any():
        return s0, dd, r2
    y = np.log(s[ok])
    w = s[ok] ** 2
    sw = w.sum(1)
    xm = (w * x).sum(1) / sw
    ym = (w * y).sum(1) / sw
    slope = (w * (x - xm[:, None]) * (y - ym[:, None])).sum(1) / (w * (x - xm[:, None]) ** 2).sum(1)
    icpt = ym - slope * xm
    s0[ok], dd[ok] = np.exp(icpt), -slope
    pred = s0[ok, None] * np.exp(-dd[ok, None] * x)
    ss_res = ((s[ok] - pred) ** 2).sum(1)
    ss_tot = ((s[ok] - s[ok].mean(1, keepdims=True)) ** 2).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2[ok] = np.where(ss_tot > 0, 1 - ss_res / ss_tot, np.nan)
    return s0, dd, r2


def fit_maps(data, bvals, mask, sigma, bmax, bmin_d, floor=True):
    if floor and np.isfinite(sigma):
        data = np.sqrt(np.maximum(data ** 2 - 2 * sigma ** 2, 0))
    b, sig = shell_average(data, bvals)
    v = sig[mask]                                     # (n_vox, n_b)
    s0_meas = v[:, b < 1].mean(1) if np.any(b < 1) else np.full(v.shape[0], np.nan)
    _, adc, r2 = loglin_fit(v, b, b <= bmax)
    s0_d, d, _ = loglin_fit(v, b, (b >= bmin_d) & (b <= bmax))
    with np.errstate(divide="ignore", invalid="ignore"):
        f = 1 - s0_d / s0_meas
    return {"adc": adc, "r2": r2, "d": d, "f": f, "b": b, "sig": v}


def to_volume(vals, mask):
    out = np.full(mask.shape, np.nan, dtype=np.float32)
    out[mask] = vals
    return out


def stats(x, prefix):
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {f"{prefix}_median": None}
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return {f"{prefix}_median": float(med), f"{prefix}_iqr": float(q3 - q1), f"{prefix}_mean": float(x.mean())}


def region_scores(m, mask, labels_path):
    """Per-region metrics on a label map (0 background, 1 static, 2 blood, 3 mixed), inside the analysis mask."""
    lab = np.asarray(nib.load(labels_path).dataobj).astype(int)
    lab = lab.reshape(mask.shape)[mask]
    out = {"labels_source": labels_path, "static_adc_target": 0.0, "static_adc_tolerance": STATIC_ADC_TOL}
    for k, name in REGIONS.items():
        sel = lab == k
        adc = m["adc"][sel]
        fin = adc[np.isfinite(adc)]
        out[f"{name}_voxels"] = int(fin.size)
        if fin.size == 0:
            continue
        out.update(stats(adc, f"{name}_adc"))
        out[f"{name}_adc_negative_fraction"] = float((fin < 0).mean())
        if name == "static":
            out["static_adc_within_tolerance_fraction"] = float((np.abs(fin) < STATIC_ADC_TOL).mean())
            out["static_adc_ok"] = bool(abs(np.median(fin)) < STATIC_ADC_TOL)
            # static tissue should not change with b at all: median S(b)/S(0) per b, target 1.00.
            # A jump at every b > 0 goes into the fit intercept, so the ADC check above cannot see it
            # (problems 1 and 2 of the Day 5 review); this shows it, and when it is fixed.
            s = m["sig"][sel]
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.nanmedian(s / s[:, m["b"] < 1].mean(1, keepdims=True), axis=0)
            out["static_signal_ratio_target"] = 1.0
            out["static_signal_ratio_by_b"] = {f"{b:g}": round(float(r), 4) for b, r in zip(m["b"], ratio)}
            out["static_signal_ratio_max_deviation"] = round(float(np.nanmax(np.abs(ratio - 1))), 4)
        else:
            out[f"{name}_d_median"] = stats(m["d"][sel], "x")["x_median"]
            out[f"{name}_f_median"] = stats(m["f"][sel], "x")["x_median"]
    return out


def truth_scores(adc, truth_dir, truth_shift_mm, mask, args, affine):
    """Fit the motion-free reference the same way and score the ADC against it (QIBA-style)."""
    _, tdata, tb = load(truth_dir)
    if truth_shift_mm:
        dy_px = truth_shift_mm / abs(affine[1, 1])
        tdata = ndimage.shift(tdata, (0, dy_px, 0, 0), order=3, mode="constant")
    t = fit_maps(tdata, tb, mask, float("nan"), args.bmax, args.bmin_d, floor=False)
    ok = np.isfinite(adc) & np.isfinite(t["adc"]) & (t["adc"] > 1e-5)
    if ok.sum() < 10:
        return {"truth_voxels": int(ok.sum())}
    a, r = adc[ok], t["adc"][ok]
    slope, icpt = np.polyfit(r, a, 1)
    return {
        "truth_voxels": int(ok.sum()),
        "adc_truth_median": float(np.median(r)),
        "adc_bias_pct": float(100 * np.median((a - r) / r)),
        "adc_nrmse": float(np.sqrt(np.sum((a - r) ** 2) / np.sum(r ** 2))),
        "adc_truth_slope": float(slope),
        "adc_truth_r2": float(np.corrcoef(r, a)[0, 1] ** 2),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True, help="folder with dwi.nii.gz, bvals, bvecs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mask", help="optional mask NIfTI (e.g. the placenta mask); default: automatic")
    ap.add_argument("--bmax", type=float, default=1000.0, help="largest b used in the fits (s/mm^2)")
    ap.add_argument("--bmin-d", type=float, default=200.0, help="smallest b for the D fit (s/mm^2)")
    ap.add_argument("--no-floor-correction", action="store_true")
    ap.add_argument("--labels", help="optional region map from phantom_labels.py (1 static, 2 blood, 3 mixed): "
                                     "adds static_* (target ADC 0) and blood_* metrics")
    ap.add_argument("--truth", help="optional folder with a motion-free dwi.nii.gz + bvals to score against")
    ap.add_argument("--truth-shift-mm", type=float, default=0.0,
                    help="shift the truth along image axis j by this many mm first (day3 output: -4.39)")
    args = ap.parse_args()
    t0 = time.time()

    img, data, bvals = load(args.inp)
    mask = (np.asarray(nib.load(args.mask).dataobj) > 0) if args.mask else auto_mask(data, bvals)
    if mask.ndim == 2:
        mask = mask[:, :, None]
    sigma = background_sigma(data, mask)
    m = fit_maps(data, bvals, mask, sigma, args.bmax, args.bmin_d, floor=not args.no_floor_correction)

    os.makedirs(args.out, exist_ok=True)
    shape3 = img.shape[:3] if len(img.shape) == 4 else img.shape[:2]
    for name in ("adc", "d", "f"):
        vol = to_volume(m[name], mask).reshape(shape3)
        nib.save(nib.Nifti1Image(vol, img.affine), os.path.join(args.out, f"{name}.nii.gz"))

    b0 = data[..., bvals < 1].mean(-1)[mask]
    adc_fin = m["adc"][np.isfinite(m["adc"])]
    f_fin = m["f"][np.isfinite(m["f"])]
    metrics = {
        "n_volumes": int(data.shape[-1]),
        "b_values": [float(x) for x in m["b"]],
        "adc_b_range": [0.0, float(args.bmax)],
        "d_b_range": [float(args.bmin_d), float(args.bmax)],
        "floor_correction": bool(not args.no_floor_correction and np.isfinite(sigma)),
        "mask_source": args.mask or "auto (mean b0 > 10% of max, largest component)",
        "mask_voxels": int(mask.sum()),
        "sigma_background": sigma,
        "snr_b0": float(b0.mean() / sigma) if np.isfinite(sigma) and sigma > 0 else None,
        **stats(m["adc"], "adc"),
        "adc_fit_fraction": float(np.isfinite(m["adc"]).mean()),
        "adc_negative_fraction": float((adc_fin < 0).mean()) if adc_fin.size else None,
        "adc_in_tissue_range_fraction": float(((adc_fin >= ADC_TISSUE_RANGE[0]) &
                                               (adc_fin <= ADC_TISSUE_RANGE[1])).mean()) if adc_fin.size else None,
        "adc_tissue_range": list(ADC_TISSUE_RANGE),
        **stats(m["r2"], "adc_fit_r2"),
        **stats(m["d"], "d"),
        **stats(m["f"], "f"),
        "f_out_of_0_1_fraction": float(((f_fin < 0) | (f_fin > 1)).mean()) if f_fin.size else None,
    }
    if args.labels:
        metrics.update(region_scores(m, mask, args.labels))
    if args.truth:
        metrics.update(truth_scores(m["adc"], args.truth, args.truth_shift_mm, mask, args, img.affine))
    metrics["runtime_s"] = round(time.time() - t0, 2)
    with open(os.path.join(args.out, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=1)
    print(f"analysis: ADC median {metrics['adc_median']}, SNR {metrics['snr_b0']}, -> {args.out}")


if __name__ == "__main__":
    main()
