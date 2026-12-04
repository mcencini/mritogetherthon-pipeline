"""Day 4, QC track, step 1: damage the scan, write BIDS, run DTIPlayground with its default protocol.

Same steps as qc_segmentation.ipynb cells 2, 4, 6 and 8 (without MRIQC and the plots).
Writes to ~/data/zebra-placenta/day4_output (outside the repository).
Run inside the container:  OMP_NUM_THREADS=1 python day4/qc/step1_default_qc.py
"""
import json
import os
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "qc-segmentation"))
from qc_helpers import load_scan, damage, shells, write_bids, run_tool, dtiplayground_flags  # noqa: E402

ROOT = os.path.expanduser("~/data/zebra-placenta")
OUTPUT_DIR = os.path.join(ROOT, "day4_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

data, grad, reference, affine = load_scan(ROOT)
sh, idx = shells(grad)
data = damage(data, grad, reference)
b0 = data[..., 0]
body = ndimage.binary_fill_holes(ndimage.binary_closing(b0 > 0.1 * np.percentile(b0, 99), iterations=2))

BIDS = os.path.join(OUTPUT_DIR, "bids")
volume_of = write_bids(data, grad, affine, BIDS)
# keep the damaged scan for the later steps (no need to re-run damage)
np.savez_compressed(os.path.join(OUTPUT_DIR, "damaged.npz"), data=data, grad=grad, affine=affine, body=body,
                    idx=idx, volume_of=np.array([(s, i, v) for (s, i), v in volume_of.items()], dtype=object))

DTIP = os.path.join(OUTPUT_DIR, "dtiplayground")
run_tool(["dmriprep", "bids", BIDS, DTIP, "participant",
          "-d", "SLICE_Check", "INTERLACE_Check", "BASELINE_Average", "DTI_Estimate", "QC_Report", "-t", "4"],
         os.path.join(OUTPUT_DIR, "dtiplayground.log"))

flags = dtiplayground_flags(DTIP, volume_of)
rows = []
for r in flags:
    v = r["volume"]
    rows.append({**{k: r[k] for k in ("volume", "series", "index", "module", "reason")},
                 "b": float(grad[v, 3]), "TE": float(grad[v, 4])})
    print(f"volume {v:3d} ({r['series']} #{r['index']:2d}, b={grad[v, 3]:4.0f}, TE={grad[v, 4]:3.0f})  "
          f"{r['module']:15s} {r['reason']}")
with open(os.path.join(OUTPUT_DIR, "flags_default.json"), "w") as fh:
    json.dump(rows, fh, indent=1, default=str)
