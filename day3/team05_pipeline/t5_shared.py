"""Phase 1 (workstream 1): shared known-truth datasets + one scorer for everyone.

  python t5_shared.py make                      # writes the shared sets (once; fixed seeds)
  python t5_shared.py score <processed.nii.gz> --set snr20 [--keep keep.txt] [--label my_method]

Sets (all 100x100x40x102, same grad table as Hannover), in ~/data/zebra-placenta/team05_output/shared/:
  snr20.nii.gz, snr10.nii.gz           Rician noise only
  motion_snr20.nii.gz                  + 12 rigidly moved volumes (<=3 deg, <=1.5 vox) + 3 signal dropouts
  clean.nii.gz, truth_2c.nii.gz (f, T2*p, Dp, T2*t, Dt), info.json (sigma, moved, dropped volumes)
The scorer appends one row to shared/scores.csv: image NRMSE (all, b<=200), T2*/ADC error vs the clean-image fit,
f / T2*t / Dt error vs the true maps. keep.txt: one 0/1 per volume (1 = kept) if you reject volumes.
"""
import argparse
import json
import os

import nibabel as nib
import numpy as np
import pandas as pd

import t5_core as c
import t5_synth as syn

SH = os.path.join(c.OUT, "shared")


SETS = [("snr20", 20, False, "rician"), ("snr10", 10, False, "rician"), ("motion_snr20", 20, True, "rician"),
        ("corr_snr20", 20, False, "corr")]   # corr: correlated non-central chi noise, like the real scan


def make(only=None):
    os.makedirs(SH, exist_ok=True)
    data, grad, mask, aff, s = c.load()
    da, g = c.prepare(data, grad)
    P1 = c.fit_1c(da[mask], g)
    ip = os.path.join(SH, "info.json")
    info = json.load(open(ip)) if os.path.exists(ip) else {}
    for name, snr, mot, noise in SETS:
        if only and name not in only:
            continue
        noisy, clean, X, inf = syn.make(data, grad, mask, P1, snr=snr, motion=mot, noise=noise)
        c.save(noisy, aff, f"shared/{name}.nii.gz")
        inf.pop("motion_truth", None)
        info[name] = inf
        print(name, "sigma", round(inf["sigma"], 2), "moved", inf["moved"], "dropped", inf["dropped"], flush=True)
    c.save(clean, aff, "shared/clean.nii.gz")
    c.save(c.to_img(X, mask), aff, "shared/truth_2c.nii.gz")
    np.savetxt(os.path.join(SH, "grad.txt"), grad, fmt="%.4f", header="gx gy gz b TE")
    json.dump(info, open(os.path.join(SH, "info.json"), "w"), indent=1)
    print("written to", SH)


def score_file(path, set_name, keep_path=None, label=None, objective="rician"):
    data, grad, mask, aff, s = c.load()
    proc = nib.load(path).get_fdata().astype(np.float32)
    clean = nib.load(os.path.join(SH, "clean.nii.gz")).get_fdata().astype(np.float32)
    X = nib.load(os.path.join(SH, "truth_2c.nii.gz")).get_fdata()[mask]
    snr = json.load(open(os.path.join(SH, "info.json")))[set_name]["snr"]
    keep = np.loadtxt(keep_path).astype(bool) if keep_path else None
    r = syn.score(proc, clean, grad, mask, X, keep=keep, sigma_norm=1 / snr, objective=objective)
    row = {"label": label or os.path.basename(path), "set": set_name,
           "vols_kept": int(keep.sum()) if keep is not None else grad.shape[0], **r}
    f = os.path.join(SH, "scores.csv")
    pd.DataFrame([row]).to_csv(f, mode="a", header=not os.path.exists(f), index=False)
    print(pd.DataFrame([row]).round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "score"])
    ap.add_argument("path", nargs="?")
    ap.add_argument("--set", default="snr20", choices=[s_[0] for s_ in SETS])
    ap.add_argument("--keep")
    ap.add_argument("--label")
    ap.add_argument("--fit", default="rician", choices=["rician", "mse"], help="score: fit objective")
    ap.add_argument("--only", help="make: comma list of sets to (re)make, e.g. corr_snr20")
    a = ap.parse_args()
    make(a.only.split(",") if a.only else None) if a.cmd == "make" else score_file(a.path, a.set, a.keep, a.label, a.fit)
