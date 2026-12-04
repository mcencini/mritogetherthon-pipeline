"""Team 05, day 4 (notebook §8.5): volume QC + automatic placenta segmentation + segmentation QC, in one call.

    qc_and_segment(bids_dir, out_dir, protocol=None, segment_fn=None) -> (flagged, mask, metrics)
    python qc_and_segment.py BIDS_DIR OUT_DIR [--protocol team05_protocol.yml]

Input: a BIDS folder as the notebook's write_bids makes it (sub-01/dwi/sub-01_acq-TE<ms>_dwi.{nii.gz,bval,bvec,json},
one series per echo time). No experts' mask, no prints or plots; writes only into out_dir:
    placenta_mask.nii.gz, metrics.json, flagged.json, work/ (tool outputs)

Steps
  §2  QC: DTIPlayground SLICE_Check + INTERLACE_Check with our tuned protocol (rotation 1.5 deg, translation 4 mm,
      day4/qc/README.md), plus the background-noise check (sigma > 1.5x the scan median, day4/qc/noisy_volume.py).
      A flagged volume is named "<series>#<index in the series>", e.g. "TE117#2".
  §5  features (b = 0 signal at the shortest TE, T2 ratio longest/shortest TE, QSIRecon tensor MD on the kept volumes
      of the shortest-TE series), then segment_fn(features, body) -> boolean mask (default: segment() below).
  §6.2 stability without a reference: the same segmentation with no QC, and with every threshold moved by +-10 %;
      segmentation_ok = one connected piece, a plausible volume, and every agreement (Dice) >= 0.8.
"""
import argparse
import glob
import json
import os
import re
import subprocess

import nibabel as nib
import numpy as np
import yaml
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PROTOCOL = os.path.join(HERE, "team05_protocol.yml")
NOISE_X_MEDIAN = 1.5
VOLUME_ML_RANGE = (150.0, 1200.0)   # whole placenta, ~20 weeks to term (gestational age unknown): wide on purpose
MIN_AGREEMENT = 0.8


# ---------------------------------------------------------------- input
def load_bids(bids_dir):
    """{series: dict(data, bvals, bvecs, te_ms, path)} and the affine, from sub-01/dwi/*_acq-TE*_dwi.nii.gz."""
    series, affine = {}, None
    for nii in sorted(glob.glob(os.path.join(bids_dir, "sub-*", "dwi", "*_acq-*_dwi.nii.gz"))):
        base = nii[:-len(".nii.gz")]
        name = re.search(r"_acq-([^_]+)_dwi", nii).group(1)
        img = nib.load(nii)
        te = json.load(open(base + ".json"))["EchoTime"] * 1000 if os.path.exists(base + ".json") \
            else float(re.sub(r"\D", "", name))
        series[name] = dict(data=np.asarray(img.dataobj, np.float32), bvals=np.loadtxt(base + ".bval").ravel(),
                            bvecs=np.loadtxt(base + ".bvec").reshape(3, -1), te_ms=float(te), path=base)
        affine = img.affine
    if not series:
        raise FileNotFoundError(f"no sub-*/dwi/*_acq-*_dwi.nii.gz under {bids_dir}")
    return series, affine


def body_mask(b0):
    return ndimage.binary_fill_holes(ndimage.binary_closing(b0 > 0.1 * np.percentile(b0, 99), iterations=2))


# ---------------------------------------------------------------- §2 volume QC
def tool_flags(bids_dir, work, protocol):
    """Volumes excluded by DTIPlayground's SLICE_Check or INTERLACE_Check: {"TE117#2": reason}."""
    out = os.path.join(work, "dtiplayground")
    if not glob.glob(os.path.join(out, "sub-*", "dwi", "*", "*", "*_INTERLACE_Check")):
        with open(os.path.join(work, "dtiplayground.log"), "w") as log:
            subprocess.run(["dmriprep", "bids", bids_dir, out, "participant", "-p", protocol, "-t", "4"],
                           stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, check=True)
    flags = {}
    for root in glob.glob(os.path.join(out, "sub-*", "dwi", "*", "*_acq-*_dwi")):
        name = re.search(r"_acq-([^_]+)_dwi", root).group(1)
        for f in glob.glob(os.path.join(root, "*_SLICE_Check", "computations", "artifacts.yml")):
            for j, slices in (yaml.safe_load(open(f)) or {}).items():
                flags[f"{name}#{int(j)}"] = f"SLICE_Check: slices {[s['slice'] for s in slices]}"
        for f in glob.glob(os.path.join(root, "*_INTERLACE_Check", "computations", "checks.yml")):
            for r in yaml.safe_load(open(f)) or []:
                if r.get("excluded"):
                    flags[f"{name}#{int(r['original_gradient_index'])}"] = (
                        f"INTERLACE_Check: rotation {r['max_rotation_in_degree']:.2f} deg, "
                        f"translation {r['max_translation']:.2f} mm, correlation {r['correlation']:.3f}")
    return flags


def noise_flags(series, body):
    """Volumes whose background noise (1.4826 x MAD outside the dilated body) is > NOISE_X_MEDIAN x the scan median."""
    bg = ~ndimage.binary_dilation(body, iterations=3)
    sig = {}
    for name, s in series.items():
        for j in range(s["data"].shape[-1]):
            x = s["data"][..., j][bg]
            x = x[x != 0]
            sig[f"{name}#{j}"] = 1.4826 * np.median(np.abs(x - np.median(x)))
    med = np.median(list(sig.values()))
    return {k: f"noise: background sigma {v / med:.1f}x the scan median" for k, v in sig.items()
            if v > NOISE_X_MEDIAN * med}, med


# ---------------------------------------------------------------- §5 features + segmentation
def tensor_md(s, keep, body, affine, work, tag):
    """QSIRecon's TensorReconstruction MD on the kept volumes of one series."""
    from qsirecon.interfaces.dipy import TensorReconstruction   # import here: slow, and only needed for this
    d = os.path.join(work, f"tensor_{tag}")
    os.makedirs(d, exist_ok=True)
    base = os.path.join(d, "dwi")
    nib.save(nib.Nifti1Image(s["data"][..., keep], affine), base + ".nii.gz")
    np.savetxt(base + ".bval", s["bvals"][keep][None], fmt="%g")
    np.savetxt(base + ".bvec", s["bvecs"][:, keep], fmt="%.6f")
    nib.save(nib.Nifti1Image(body.astype(np.uint8), affine), os.path.join(d, "body.nii.gz"))
    here = os.getcwd()
    os.chdir(d)
    try:
        res = TensorReconstruction(dwi_file=base + ".nii.gz", bval_file=base + ".bval", bvec_file=base + ".bvec",
                                   mask_file=os.path.join(d, "body.nii.gz"), b0_threshold=10,
                                   write_fibgz=False, write_mif=False).run()
    finally:
        os.chdir(here)
    return nib.load(res.outputs.md_image).get_fdata()


def features(series, keep, md, sigma=1.0):
    """s0 (b = 0, shortest TE), t2_ratio (b = 0, longest / shortest TE), md: all smoothed (sigma in voxels)."""
    by_te = sorted(series, key=lambda n: series[n]["te_ms"])

    def b0(name):
        s = series[name]
        k = keep[name] & (s["bvals"] < 10)
        return ndimage.gaussian_filter(s["data"][..., k].mean(-1), sigma)

    s0, s_long = b0(by_te[0]), b0(by_te[-1])
    t2 = np.divide(s_long, s0, out=np.zeros_like(s0), where=s0 > 0)
    return {"s0": s0, "t2_ratio": t2, "md": ndimage.gaussian_filter(md, sigma)}


def largest_component(m):
    lab, n = ndimage.label(m)
    if n == 0:
        return m
    return lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)


def segment(f, body, erode=2, s0_min=0.25, s0_pct=99, t2_range=(0.35, 0.75), md_range=(1.4e-3, 3.2e-3),
            open_iter=1, close_iter=2):
    """Notebook §5 recipe. s0_min is relative to the s0_pct percentile of s0 in the body; md in mm^2/s."""
    core = ndimage.binary_erosion(body, iterations=erode)
    s0_ref = np.percentile(f["s0"][body], s0_pct)
    cand = (core & (f["s0"] > s0_min * s0_ref)
            & (f["t2_ratio"] >= t2_range[0]) & (f["t2_ratio"] <= t2_range[1])
            & (f["md"] >= md_range[0]) & (f["md"] <= md_range[1]))
    m = ndimage.binary_opening(cand, iterations=open_iter)
    m = largest_component(m)
    m = ndimage.binary_closing(m, iterations=close_iter)
    return largest_component(ndimage.binary_fill_holes(m) & body)


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * np.logical_and(a, b).sum() / s


def perturbed(segment_fn, f, body, scale):
    """The segmentation with every numeric threshold of the default segment() multiplied by `scale`."""
    if segment_fn is not segment:
        return None
    return segment(f, body, s0_min=0.25 * scale, t2_range=(0.35 * scale, 0.75 * scale),
                   md_range=(1.4e-3 * scale, 3.2e-3 * scale))


# ---------------------------------------------------------------- the pipeline function
def qc_and_segment(bids_dir, out_dir, protocol=None, segment_fn=None):
    protocol = protocol or DEFAULT_PROTOCOL
    segment_fn = segment_fn or segment
    work = os.path.join(out_dir, "work")
    os.makedirs(work, exist_ok=True)
    series, affine = load_bids(bids_dir)
    by_te = sorted(series, key=lambda n: series[n]["te_ms"])
    first = series[by_te[0]]
    body = body_mask(first["data"][..., np.argmax(first["bvals"] < 10)])
    spacing = np.sqrt((affine[:3, :3] ** 2).sum(axis=0))
    voxel_ml = float(np.prod(spacing)) / 1000

    # §2 QC
    reasons = tool_flags(bids_dir, work, protocol)
    noisy, sigma_med = noise_flags(series, body)
    reasons.update(noisy)
    flagged = sorted(reasons, key=lambda k: (k.split("#")[0], int(k.split("#")[1])))
    keep = {n: np.array([f"{n}#{j}" not in reasons for j in range(s["data"].shape[-1])]) for n, s in series.items()}
    keep_all = {n: np.ones(s["data"].shape[-1], bool) for n, s in series.items()}

    # §5 segmentation
    md = tensor_md(first, keep[by_te[0]], body, affine, work, "qc")
    f = features(series, keep, md)
    mask = segment_fn(f, body)

    # §6.2 stability, no reference
    agreement = {"no_qc": dice(segment_fn(features(series, keep_all,
                                                   tensor_md(first, keep_all[by_te[0]], body, affine, work, "all")),
                                          body), mask)}
    for scale, tag in ((0.9, "thresholds_minus10pct"), (1.1, "thresholds_plus10pct")):
        m = perturbed(segment_fn, f, body, scale)
        if m is not None:
            agreement[tag] = dice(m, mask)
    n_components = int(ndimage.label(mask)[1])
    volume_ml = float(mask.sum() * voxel_ml)
    segmentation_ok = bool(n_components == 1 and VOLUME_ML_RANGE[0] <= volume_ml <= VOLUME_ML_RANGE[1]
                           and min(agreement.values()) >= MIN_AGREEMENT)

    inside = mask & (md > 0)
    metrics = {
        "n_volumes": int(sum(s["data"].shape[-1] for s in series.values())),
        "n_flagged_volumes": len(flagged),
        "flagged_volumes": ",".join(flagged),
        "background_sigma_median": float(sigma_med),
        "placenta_volume_ml": volume_ml,
        "placenta_n_components": n_components,
        "placenta_md_median_mm2_s": float(np.median(md[inside])) if inside.any() else float("nan"),
        "placenta_t2_ratio_median": float(np.median(f["t2_ratio"][mask])) if mask.any() else float("nan"),
        **{f"stability_dice_{k}": float(v) for k, v in agreement.items()},
        "segmentation_ok": segmentation_ok,
        "segmentation_ok_rule": f"1 component, {VOLUME_ML_RANGE[0]:.0f}-{VOLUME_ML_RANGE[1]:.0f} ml, "
                                f"all stability Dice >= {MIN_AGREEMENT}",
        "qc_protocol": os.path.basename(protocol),
    }
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), affine), os.path.join(out_dir, "placenta_mask.nii.gz"))
    with open(os.path.join(out_dir, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)
    with open(os.path.join(out_dir, "flagged.json"), "w") as fh:
        json.dump({k: reasons[k] for k in flagged}, fh, indent=1)
    return flagged, mask, metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bids_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--protocol", default=None, help=f"DTIPlayground protocol (default {DEFAULT_PROTOCOL})")
    a = ap.parse_args()
    qc_and_segment(a.bids_dir, a.out_dir, a.protocol)
