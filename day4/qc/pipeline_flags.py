"""Pipeline QC flags (Day 5, task 11): say when a run went wrong, and why.

Reads one run_pipeline.sh output folder and adds a "qc" block to analysis/metrics.json (also written alone to
analysis/qc.json). Every check reports its measured value, its threshold, and one of
    pass | flag | not_applicable | missing
so a reader sees the number behind the flag, not only the verdict. It never stops the pipeline: QC informs,
the rejection in motion_correct.py is what removes volumes.

Checks (thresholds are engineering choices for this pipeline, not literature constants):
    motion          largest d95 displacement the registration FOUND (before the still guard replaces it with
                    identity), in voxels. Flag above 1 voxel: real motion was corrected, check the volumes.
    rejected        fraction of volumes rejected by motion_correct.py. Flag above 20 %: the fit rests on few volumes.
    fit_coverage    fraction of mask voxels with a finite ADC fit. Flag below 90 %.
    mask_size       mask voxels / image voxels. Flag outside 2-60 % (empty or runaway mask).
    snr             snr_b0 from analyze.py. Flag below 10.
    b0_consistency  spread of the b = 0 volumes in the mask (static tissue if labels exist): max |b0_i / mean - 1|.
                    Flag above 2 %. Needs 2 or more b = 0 volumes (problem 2), else not_applicable.
    static_bias     phantom only: max |S(b)/S(0) - 1| in static tissue over every b (from analyze.py --labels).
                    Flag above 5 %. not_applicable without labels (no known static tissue in real data).
R^2 is deliberately not used: static tissue has a flat curve, where R^2 is undefined (fit_coverage covers failed fits).

usage:  python pipeline_flags.py --run OUT_DIR
"""
import argparse
import json
import os

import nibabel as nib
import numpy as np

LIMITS = dict(motion_voxels=1.0, rejected_fraction=0.20, fit_coverage=0.90, mask_fraction=(0.02, 0.60),
              snr_b0=10.0, b0_spread=0.02, static_ratio_deviation=0.05)


def check(value, ok, limit, note=""):
    if value is None:
        return {"status": "missing", "value": None, "limit": limit, "note": note}
    value = float(value)
    if not np.isfinite(value):
        return {"status": "missing", "value": None, "limit": limit, "note": note}
    return {"status": "pass" if ok(value) else "flag", "value": round(value, 4), "limit": limit, "note": note}


def na(note):
    return {"status": "not_applicable", "value": None, "limit": None, "note": note}


def run_qc(run):
    metrics_path = os.path.join(run, "analysis", "metrics.json")
    metrics = json.load(open(metrics_path)) if os.path.exists(metrics_path) else {}
    tx_path = os.path.join(run, "post", "transforms.npz")
    tx = np.load(tx_path) if os.path.exists(tx_path) else None
    qc = {}

    # motion: what registration found, in voxels (d95_found is in mm; voxel size from the motion output's affine)
    if tx is not None and "d95_found" in tx.files:
        vox = float(np.linalg.norm(nib.load(os.path.join(run, "post", "dwi.nii.gz")).affine[:3, :2], axis=0).min())
        d = np.asarray(tx["d95_found"], float)
        q = check(d.max() / vox if d.size else None, lambda v: v <= LIMITS["motion_voxels"], LIMITS["motion_voxels"],
                  f"max d95 found {d.max():.2f} mm, voxel {vox:.2f} mm; still guard "
                  f"{'on (data copied unchanged)' if bool(tx['still']) else 'off'}")
        qc["motion"] = q
    else:
        qc["motion"] = check(None, None, LIMITS["motion_voxels"], "post/transforms.npz has no d95_found")

    if tx is not None and "rejected" in tx.files:
        n_rej = int(np.asarray(tx["rejected"]).size)
        n_vol = int(np.asarray(tx["residual"]).size) if "residual" in tx.files else metrics.get("n_volumes")
        frac = n_rej / n_vol if n_vol else None
        qc["rejected"] = check(frac, lambda v: v <= LIMITS["rejected_fraction"], LIMITS["rejected_fraction"],
                               f"{n_rej} of {n_vol} volumes rejected")
    else:
        qc["rejected"] = check(None, None, LIMITS["rejected_fraction"], "no rejection record")

    qc["fit_coverage"] = check(metrics.get("adc_fit_fraction"), lambda v: v >= LIMITS["fit_coverage"],
                               LIMITS["fit_coverage"], "finite ADC fits / mask voxels")

    adc_path = os.path.join(run, "analysis", "adc.nii.gz")
    if "mask_voxels" in metrics and os.path.exists(adc_path):
        lo, hi = LIMITS["mask_fraction"]
        n_img = int(np.prod(nib.load(adc_path).shape[:3]))
        qc["mask_size"] = check(metrics["mask_voxels"] / n_img, lambda v: lo <= v <= hi, [lo, hi],
                                f"{metrics['mask_voxels']} of {n_img} voxels")
    else:
        qc["mask_size"] = check(None, None, list(LIMITS["mask_fraction"]), "no mask_voxels or adc.nii.gz")

    qc["snr"] = check(metrics.get("snr_b0"), lambda v: v >= LIMITS["snr_b0"], LIMITS["snr_b0"],
                      "mean b0 in mask / background sigma")

    # b0 consistency, on the data the fits used (post), in static tissue when the phantom labels exist
    dwi_path, bval_path = os.path.join(run, "post", "dwi.nii.gz"), os.path.join(run, "post", "bvals")
    if os.path.exists(dwi_path) and os.path.exists(bval_path):
        data = np.asarray(nib.load(dwi_path).dataobj, float)
        b = np.loadtxt(bval_path).ravel()
        b0 = data[..., b < 1]
        if b0.shape[-1] < 2:
            qc["b0_consistency"] = na(f"{b0.shape[-1]} b = 0 volume(s): nothing to compare (problem 2)")
        else:
            lab_path, region = os.path.join(run, "labels.nii.gz"), "mask"
            if os.path.exists(lab_path):
                sel, region = np.asarray(nib.load(lab_path).dataobj).reshape(data.shape[:3]) == 1, "static tissue"
            else:
                sel = np.isfinite(np.asarray(nib.load(adc_path).dataobj, float)).reshape(data.shape[:3]) if os.path.exists(adc_path) \
                    else b0.mean(-1) > 0.1 * b0.mean(-1).max()
            means = b0[sel].mean(0)
            spread = np.max(np.abs(means / means.mean() - 1))
            qc["b0_consistency"] = check(spread, lambda v: v <= LIMITS["b0_spread"], LIMITS["b0_spread"],
                                         f"{b0.shape[-1]} b = 0 volumes in {region}: " +
                                         ", ".join(f"{x / means.mean():.3f}" for x in means) + " of their mean")
    else:
        qc["b0_consistency"] = check(None, None, LIMITS["b0_spread"], "no post/dwi.nii.gz + bvals")

    if "static_signal_ratio_by_b" in metrics:
        r = metrics["static_signal_ratio_by_b"]
        dev = {k: abs(v - 1) for k, v in r.items() if v is not None and float(k) >= 1}
        worst = max(dev, key=dev.get) if dev else None
        qc["static_bias"] = check(dev[worst] if worst else None,
                                  lambda v: v <= LIMITS["static_ratio_deviation"], LIMITS["static_ratio_deviation"],
                                  f"worst b = {worst}: S(b)/S(0) = {r[worst]}" if worst else "no b > 0")
    else:
        qc["static_bias"] = na("no phantom labels: static tissue is unknown in real data")

    flagged = sorted(k for k, v in qc.items() if v["status"] in ("flag", "missing"))
    return {"overall": "pass" if not flagged else "attention", "flagged": flagged, "checks": qc,
            "limits": {k: list(v) if isinstance(v, tuple) else v for k, v in LIMITS.items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run_pipeline.sh output folder")
    args = ap.parse_args()
    qc = run_qc(args.run)
    out = os.path.join(args.run, "analysis")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "qc.json"), "w") as fh:
        json.dump(qc, fh, indent=1)
    mpath = os.path.join(out, "metrics.json")
    if os.path.exists(mpath):
        metrics = json.load(open(mpath))
        metrics["qc"] = qc
        with open(mpath, "w") as fh:
            json.dump(metrics, fh, indent=1)
    for name, c in qc["checks"].items():
        print(f"  {name:15s} {c['status']:15s} {c['value']!s:>8s}  limit {c['limit']!s:12s} {c['note']}")
    print(f"qc: {qc['overall']}" + (f" ({', '.join(qc['flagged'])})" if qc["flagged"] else ""))


if __name__ == "__main__":
    main()
