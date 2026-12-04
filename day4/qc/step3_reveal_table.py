"""Day 4 QC track, step 3: after `flagged` is fixed, reveal the planted faults (notebook cell 15) and build the
QC comparison table: which check found which fault, and how many intact volumes each one drops.
Writes day4_output/qc_table.csv and prints it as Markdown (summary numbers only, no images).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "qc-segmentation"))
from qc_helpers import load_scan, damage, reveal, score, dtiplayground_flags  # noqa: E402

ROOT = os.path.expanduser("~/data/zebra-placenta")
OUT = os.path.join(ROOT, "day4_output")
data, grad, reference, affine = load_scan(ROOT)
damaged = damage(data, grad, reference)
clean = reveal()
diff = np.abs(damaged - clean).reshape(-1, damaged.shape[-1]).max(0)
truth = [int(v) for v in np.where(diff > 0)[0]]
print("planted faults in volumes:", truth, [(int(grad[v, 3]), int(grad[v, 4])) for v in truth])

d = np.load(os.path.join(OUT, "damaged.npz"), allow_pickle=True)
volume_of = {(s, int(i)): int(v) for s, i, v in d["volume_of"]}
excl = lambda rows: sorted({r["volume"] for r in rows if r["module"] in ("SLICE_Check", "INTERLACE_Check")})
default = excl(dtiplayground_flags(os.path.join(OUT, "dtiplayground"), volume_of))
fl = json.load(open(os.path.join(OUT, "flagged.json")))
noisy = json.load(open(os.path.join(OUT, "noisy_volumes.json")))["noisy"]
drop = [int(v) for v in json.load(open(os.path.join(OUT, "dropout_volumes.json")))]
checks = {
    "DTIPlayground default (SLICE+INTERLACE)": default,
    "DTIPlayground tuned (rotation 1.5 deg)": fl["tool_excluded"],
    "Background noise (sigma > 1.5x median)": noisy,
    "Slice intensity (< 0.65x shell)": drop,
    "Our flagged (tuned + noise)": fl["flagged"],
}
lines = ["| Check | Dropped | Planted found (of 4) | Intact dropped | Which planted found |", "|---|---|---|---|---|"]
for name, vols in checks.items():
    found = [v for v in truth if v in vols]
    lines.append(f"| {name} | {len(vols)} | {len(found)} | {len(set(vols) - set(truth))} | {found} |")
print("\n".join(lines))
open(os.path.join(OUT, "qc_table.md"), "w").write("\n".join(lines) + "\n")
