"""Day 4, QC track, step 2 (notebook §2.3): tuned DTIPlayground protocol + the background-noise check.

Thresholds, decided from the default run's reasons BEFORE scoring:
  INTERLACE_Check rotationThreshold 0.5 -> 1.5 deg: intact volumes sit at 0.5-0.9 deg, the registration jitter
      between odd and even slices 8 mm apart; 1.5 deg at 150 mm from the centre ~ 4 mm = one voxel.
  INTERLACE_Check translationThreshold 4.0 mm: kept, it is one voxel.
  SLICE_Check: defaults kept (its flags matched visible dropouts).
Dropped volumes = SLICE_Check/INTERLACE_Check exclusions of the tuned run + the noisy volumes (noisy_volume.py).
Run inside the container after step1 and noisy_volume.py:  OMP_NUM_THREADS=1 python day4/qc/step2_tuned_qc.py
"""
import json
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "qc-segmentation"))
from qc_helpers import load_scan, damage, score, run_tool, dtiplayground_flags  # noqa: E402

ROOT = os.path.expanduser("~/data/zebra-placenta")
OUTPUT_DIR = os.path.join(ROOT, "day4_output")
BIDS, DTIP = os.path.join(OUTPUT_DIR, "bids"), os.path.join(OUTPUT_DIR, "dtiplayground")
d = np.load(os.path.join(OUTPUT_DIR, "damaged.npz"), allow_pickle=True)
grad = d["grad"]
volume_of = {(s, int(i)): int(v) for s, i, v in d["volume_of"]}

with open(os.path.join(DTIP, "batch", "default_protocols", "protocol_1.yml")) as fh:
    protocol = yaml.safe_load(fh)
protocol["pipeline"] = [step for step in protocol["pipeline"] if step[0] in ("SLICE_Check", "INTERLACE_Check")]
interlace = dict(protocol["pipeline"])["INTERLACE_Check"]["protocol"]
interlace["rotationThreshold"] = 1.5
interlace["translationThreshold"] = 4.0
MY_PROTOCOL = os.path.join(OUTPUT_DIR, "my_protocol.yml")
with open(MY_PROTOCOL, "w") as fh:
    yaml.safe_dump(protocol, fh)
DTIP_TUNED = os.path.join(OUTPUT_DIR, "dtiplayground_tuned")
if not os.path.isdir(os.path.join(DTIP_TUNED, "sub-01")):
    run_tool(["dmriprep", "bids", BIDS, DTIP_TUNED, "participant", "-p", MY_PROTOCOL, "-t", "4"],
             os.path.join(OUTPUT_DIR, "dtiplayground_tuned.log"))

rows = dtiplayground_flags(DTIP_TUNED, volume_of)
excluded = sorted({r["volume"] for r in rows if r["module"] in ("SLICE_Check", "INTERLACE_Check")})
for r in rows:
    if r["module"] in ("SLICE_Check", "INTERLACE_Check"):
        print(f"volume {r['volume']:3d} b={grad[r['volume'], 3]:4.0f} TE={grad[r['volume'], 4]:3.0f}  "
              f"{r['module']:15s} {r['reason']}")
noisy = json.load(open(os.path.join(OUTPUT_DIR, "noisy_volumes.json")))["noisy"]
flagged = sorted(set(excluded) | set(noisy))
print("tool exclusions:", excluded, "| noisy:", noisy, "| flagged:", flagged)

# score once, after the choice above (damage() is re-run only to restore score()'s state; same faults)
data, grad2, reference, affine = load_scan(ROOT)
damage(data, grad2, reference)
print("score, tuned tool alone:"); score(excluded)
print("score, tuned tool + noise check (our flagged):"); score(flagged)
with open(os.path.join(OUTPUT_DIR, "flagged.json"), "w") as fh:
    json.dump({"tool_excluded": excluded, "noisy": noisy, "flagged": flagged,
               "rotationThreshold_deg": 1.5, "translationThreshold_mm": 4.0}, fh, indent=1)
