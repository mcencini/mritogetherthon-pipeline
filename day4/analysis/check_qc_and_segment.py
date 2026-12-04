"""Check qc_and_segment.py against the notebook, on the damaged day-4 scan (scoring only: the experts' mask is used
here and nowhere in qc_and_segment.py).

    python check_qc_and_segment.py [OUT_DIR]      (default ~/data/zebra-placenta/day4_output/qc_and_segment)

Prints: the flagged volumes in the notebook's numbering, and Dice / volume / mean surface distance / HD95 of the mask
against the experts' mask. Needs day4/qc/step1_default_qc.py to have run (damaged.npz holds the volume numbering).
"""
import json
import os
import sys

import nibabel as nib
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "qc-segmentation"))
from qc_helpers import load_scan, voxel_size, dice, surface_distances  # noqa: E402

ROOT = os.path.expanduser("~/data/zebra-placenta")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "day4_output", "qc_and_segment")
d = np.load(os.path.join(ROOT, "day4_output", "damaged.npz"), allow_pickle=True)
vmap = {f"{s}#{int(i)}": int(v) for s, i, v in d["volume_of"]}
flagged = sorted(vmap[k] for k in json.load(open(os.path.join(OUT, "flagged.json"))))
_, _, reference, affine = load_scan(ROOT)
mask = nib.load(os.path.join(OUT, "placenta_mask.nii.gz")).get_fdata() > 0
sp = voxel_size(affine)
sd = surface_distances(mask, reference, sp)
m = json.load(open(os.path.join(OUT, "metrics.json")))
print(f"flagged (notebook numbering): {flagged}")
print(f"mask {mask.sum() * np.prod(sp) / 1000:.0f} ml vs reference {reference.sum() * np.prod(sp) / 1000:.0f} ml | "
      f"Dice {dice(mask, reference):.3f} | mean surface distance {sd.mean():.1f} mm | HD95 {np.percentile(sd, 95):.1f} mm"
      f" | segmentation_ok {m['segmentation_ok']}")
