"""Make analysis-stage inputs (dwi.nii.gz, bvals, bvecs) from the Hannover ZEBRA scan, one echo time at a time.

analyze.py assumes one TE (averaging across TE mixes T2 into the ADC, Q10 A3), so this writes one folder per TE.
Volumes in --exclude are left out (default: the dropouts that are real in the original scan, found by the Day 4
QC track: 4, 7, 10 and 52, 55, the same events seen at all three TEs). The experts' mask is never used.
Everything is written under ~/data (never into the repository).

Usage (container, from ~/team):
  python3 day4/analysis/hannover_input.py [--out ~/data/zebra-placenta/team05_analysis] [--exclude 4 7 10 52 55]
  then, per TE:  python3 day4/analysis/analyze.py --in OUT/te<TE>/in --out OUT/te<TE>/res
"""
import argparse
import os
import sys

import nibabel as nib
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "qc-segmentation"))
from qc_helpers import load_scan  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.expanduser("~/data/zebra-placenta"))
    ap.add_argument("--out", default=os.path.expanduser("~/data/zebra-placenta/team05_analysis"))
    ap.add_argument("--exclude", type=int, nargs="*", default=[4, 7, 10, 52, 55])
    a = ap.parse_args()

    data, grad, _expert_mask_unused, affine = load_scan(a.root)
    keep = np.ones(len(grad), bool)
    keep[[v for v in a.exclude if v < len(grad)]] = False
    for te in np.unique(grad[:, 4]):
        sel = keep & (grad[:, 4] == te)
        d = os.path.join(a.out, f"te{int(round(te))}", "in")
        os.makedirs(d, exist_ok=True)
        nib.save(nib.Nifti1Image(data[..., sel], affine), os.path.join(d, "dwi.nii.gz"))
        np.savetxt(os.path.join(d, "bvals"), grad[sel, 3][None], fmt="%g")
        np.savetxt(os.path.join(d, "bvecs"), grad[sel, :3].T, fmt="%.6f")
        print(f"TE {te:g}: {sel.sum()} volumes -> {d}")


if __name__ == "__main__":
    main()
