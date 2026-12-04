"""Day 4: signal-dropout check by slice intensity (HERON-style rule, as in our day3/motion/motion_correct.py).

For every b > 0 volume and slice: mean signal inside the body, divided by the median of the same slice in the other
volumes of its (b, TE) shell (the other diffusion directions). A slice below 0.65 (Aviles Verdera 2026) is a dropout.
Threshold fixed before scoring. No reference mask is used.
"""
import json
import os

import numpy as np

OUTPUT_DIR = os.path.expanduser("~/data/zebra-placenta/day4_output")
RATIO = 0.65
d = np.load(os.path.join(OUTPUT_DIR, "damaged.npz"), allow_pickle=True)
data, grad, body, idx = d["data"], d["grad"], d["body"], d["idx"]
n_vol, nz = data.shape[-1], data.shape[2]
zs = [z for z in range(nz) if body[:, :, z].sum() > 200]          # slices with enough body
mean = np.array([[data[:, :, z, v][body[:, :, z]].mean() for z in zs] for v in range(n_vol)])
hits = {}
for v in np.where(grad[:, 3] > 0)[0]:
    others = [w for w in np.where(idx == idx[v])[0] if w != v]
    ratio = mean[v] / np.median(mean[others], axis=0)
    bad = [zs[k] for k in np.where(ratio < RATIO)[0]]
    if bad:
        hits[int(v)] = {"slices": bad, "min_ratio": round(float(ratio.min()), 2)}
        print(f"volume {v:3d} b={grad[v, 3]:4.0f} TE={grad[v, 4]:3.0f}  slices {bad}  min ratio {ratio.min():.2f}")
json.dump(hits, open(os.path.join(OUTPUT_DIR, "dropout_volumes.json"), "w"), indent=1)
