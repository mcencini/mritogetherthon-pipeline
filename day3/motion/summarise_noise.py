"""Robustness of motion correction to noise: mean over noise seeds of the motion scores
of output/runs/snr{SNR}_s{SEED}_{METHOD}/ against the ground truth (relative to the
reference volume, as in score_motion.py). Prints a Markdown table."""
import glob
import os
import re

import numpy as np

tr = np.load("output/truth/truth.npz")
true = np.stack([tr["total_dx"], tr["total_dy"]], axis=1)
true = true - true[0]  # relative to the reference volume (volume 0)
kicked = set(np.nonzero(np.abs(tr["kicks_dy"]).max(axis=(1, 2)) > 1.0)[0].tolist())
RUINED = {26, 46}  # kicked under an in-plane gradient at b >= 150: signal lost (noise-free run)

rows = {}
for run in sorted(glob.glob("output/runs/snr*_s*_*/transforms.npz")):
    snr, seed, method = re.search(r"snr([\d.]+)_s(\d+)_([^/]+)/", run).groups()
    t = np.load(run)
    mask = t["mask"]
    err = np.sqrt((((t["displacement"] - true) ** 2).sum(axis=1))[:, mask].mean(axis=1))
    breathing = [v for v in range(len(err)) if v not in kicked]
    rej = set(t["rejected"].tolist())
    rows.setdefault((float(snr), method), []).append(dict(
        mean=err[breathing].mean(), worst=err[breathing].max(),
        missed=len(RUINED - rej), false=len(rej - RUINED)))

print("| SNR | Method | Seeds | Mean error (mm) | Worst volume (mm) | Ruined missed | False rejects |")
print("|---|---|---|---|---|---|---|")
for (snr, method), r in sorted(rows.items(), key=lambda k: (-k[0][0], k[0][1])):
    g = lambda k: np.mean([x[k] for x in r])
    print(f"| {snr:g} | {method} | {len(r)} | {g('mean'):.2f} | {g('worst'):.2f} | "
          f"{sum(x['missed'] for x in r)}/{len(RUINED) * len(r)} | {sum(x['false'] for x in r)} |")
