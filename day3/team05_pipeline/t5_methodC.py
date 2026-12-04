"""Method C (Claude): run our denoisers (and motion correction) on the shared sets and score them.
  python t5_methodC.py denoise mppca,p2s_ols,p2s_mlp_relu snr20,snr10
  python t5_methodC.py motion none,mppca
Outputs: ~/data/zebra-placenta/team05_output/claude/; scores go to shared/scores.csv (label C_...).
"""
import os
import sys
import time

import nibabel as nib
import numpy as np

import t5_core as c
import t5_denoise as d
import t5_motion as m
from t5_shared import SH, score_file

OUTC = os.path.join(c.OUT, "claude")


def main():
    mode, methods = sys.argv[1], sys.argv[2].split(",")
    sets = sys.argv[3].split(",") if len(sys.argv) > 3 else ["snr20"]
    os.makedirs(OUTC, exist_ok=True)
    _, grad, mask, aff, _ = c.load()
    if mode == "motion":
        sets = ["motion_snr20"]
    for st in sets:
        noisy = nib.load(os.path.join(SH, f"{st}.nii.gz")).get_fdata().astype(np.float32)
        for name in methods:
            t = time.time()
            proc = d.METHODS[name](noisy, grad[:, 3], mask)
            td = time.time() - t
            keep_path, tag = None, f"C_{name}"
            if mode == "motion":
                proc, keep, log = m.correct(proc, grad, mask)
                keep_path = os.path.join(OUTC, f"keep_{name}_mc.txt")
                np.savetxt(keep_path, keep.astype(int), fmt="%d")
                tag += "_mc"
            out = os.path.join(OUTC, f"{tag}_{st}.nii.gz")
            nib.save(nib.Nifti1Image(proc, aff), out)
            print(f"== {tag} on {st}: processing {time.time() - t:.0f}s (denoise {td:.0f}s)", flush=True)
            score_file(out, st, keep_path, tag)


if __name__ == "__main__":
    main()
