"""Paired mono vs m2 comparison of two full pipeline runs (problem 1).

python compare_modes.py MONO_RUN M2_RUN [--json OUT.json]
Static tissue S(b)/S(0) per b (target 1.00), the blood signal per b, and the flow signal that only the
pair gives: blood S_mono(b)/S_m2(b) (m2 nulls velocity and acceleration, so the ratio is the flow decay).
"""
import argparse
import json
import os

import nibabel as nib
import numpy as np


def load(run):
    m = json.load(open(os.path.join(run, "analysis", "metrics.json")))
    img = nib.load(os.path.join(run, "post", "dwi.nii.gz")).get_fdata()
    bvals = np.loadtxt(os.path.join(run, "post", "bvals")).ravel()
    lab = nib.load(os.path.join(run, "labels.nii.gz")).get_fdata()
    return m, img, bvals, lab


def per_b(img, bvals, mask):
    sig = img[mask]                       # voxels x volumes
    out = {}
    for b in np.unique(bvals):
        out[float(b)] = float(sig[:, bvals == b].mean())
    return out


ap = argparse.ArgumentParser()
ap.add_argument("mono")
ap.add_argument("m2")
ap.add_argument("--json")
a = ap.parse_args()

mm, im, bm, lab = load(a.mono)
m2, i2, b2, _ = load(a.m2)
assert np.allclose(bm, b2), "the two runs must use the same protocol"
codes = {int(v) for v in np.unique(lab)}
print("label codes:", sorted(codes))

res = {"static": {}, "blood": {}}
for name, code in (("static", 1), ("blood", 2)):
    mask = lab == code
    sm, s2 = per_b(im, bm, mask), per_b(i2, b2, mask)
    for b in sm:
        res[name][b] = {"mono": sm[b] / sm[0.0], "m2": s2[b] / s2[0.0], "flow": sm[b] / s2[b] * s2[0.0] / sm[0.0]}

print(f"\n{'b':>6} | static mono  static m2 | blood mono  blood m2 | flow signal S_mono/S_m2")
for b in sorted(res["static"]):
    s, bl = res["static"][b], res["blood"][b]
    print(f"{b:6.0f} | {s['mono']:10.4f} {s['m2']:10.4f} | {bl['mono']:10.4f} {bl['m2']:9.4f} | {bl['flow']:8.4f}")

dev = {k: max(abs(v[k] - 1) for v in res["static"].values()) for k in ("mono", "m2")}
print(f"\nstatic max |S(b)/S(0) - 1|: mono {dev['mono']:.4f}, m2 {dev['m2']:.4f}  (QC limit 0.05, done-check 0.02)")
for k, m in (("mono", mm), ("m2", m2)):
    q = m.get("qc", {})
    print(f"{k}: qc {q.get('overall')} {q.get('flagged')}, static_adc_ok {m.get('static_adc_ok')}, "
          f"blood_f_median {m.get('blood_f_median'):.4f}, f_median {m.get('f_median'):.4f}")
if a.json:
    json.dump({"static_max_dev": dev, "per_b": res}, open(a.json, "w"), indent=1)
