"""Image-level score of motion correction against the motion-free truth (day3/shared),
using the shared NRMSE and SSIM functions (day3/shared/score.py).

The truth is the flow-only run with dummy TRs; the motion run
(day2/.../runs/motion_dummy_trs) is the same sequence with breathing and kicks. The
corrected images are in the frame of the reference volume (volume 0, acquired 3 s into
the breathing cycle, shifted -4.4 mm), so the truth is moved into that frame first.
Rejected volumes are left out of the run's score (and reported), and the uncorrected
input is scored on the same volumes.

usage: python score_images.py INPUT_DIR RUN_DIR [RUN_DIR ...]
  INPUT_DIR  the uncorrected dwi.nii.gz the runs started from
  RUN_DIR    a motion_correct.py output folder (uses all_volumes/ + rejected_volumes.txt)
"""
import os
import sys

import nibabel as nib
import numpy as np
from scipy.ndimage import shift

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "shared"))
from score import masked_nrmse, masked_ssim_per_volume  # noqa: E402

REF = 0  # reference volume of the registration


def truth_in_reference_frame(truth, truth_npz, affine):
    """The registration aligns every volume to the reference volume, which was itself
    acquired mid-breath. Move the motion-free truth into that frame: breathing is a rigid
    shift along y (image axis j) and the reference volume has no kick."""
    tr = np.load(truth_npz)
    dy_px = tr["breathing_shift_mm"][REF] / affine[1, 1]
    return shift(truth, (0, dy_px, 0, 0), order=3, mode="constant"), tr["breathing_shift_mm"][REF]


def rejected(run):
    path = os.path.join(run, "rejected_volumes.txt")
    if not os.path.exists(path):
        return set()
    return {int(l.split()[0]) for l in open(path) if l.strip() and not l.startswith("#")}


def score(img, truth, mask, vols):
    sub = lambda a: a[..., vols]
    ssim = masked_ssim_per_volume(sub(img), sub(truth), mask)
    low = [i for i, v in enumerate(vols) if BVALS[v] <= 200]
    return (masked_nrmse(sub(img), sub(truth), mask), ssim.mean(),
            masked_nrmse(sub(img)[..., low], sub(truth)[..., low], mask))


if __name__ == "__main__":
    shared = os.path.join(HERE, "..", "shared")
    timg = nib.load(os.path.join(shared, "truth.nii.gz"))
    truth, ref_mm = truth_in_reference_frame(timg.get_fdata(),
                                             os.path.join(HERE, "output", "truth", "truth.npz"),
                                             timg.affine)
    print(f"truth moved into the reference volume's frame: {ref_mm:.2f} mm along y")
    mask = nib.load(os.path.join(shared, "mask.nii.gz")).get_fdata() > 0
    BVALS = np.loadtxt(os.path.join(shared, "bvals")).ravel()
    inp = nib.load(os.path.join(sys.argv[1], "dwi.nii.gz")).get_fdata()
    print(f"{'run':28s} {'vols':>4s} {'NRMSE':>7s} {'b<=200':>7s} {'SSIM':>6s}   "
          f"{'input, same vols':>22s}  rejected")
    for run in sys.argv[2:]:
        out = nib.load(os.path.join(run, "all_volumes", "dwi.nii.gz")).get_fdata()
        rej = rejected(run)
        vols = [v for v in range(truth.shape[-1]) if v not in rej]
        n, s, nl = score(out, truth, mask, vols)
        ni, si, nli = score(inp, truth, mask, vols)
        name = os.path.relpath(run, os.path.join(HERE, "output"))
        print(f"{name:28s} {len(vols):4d} {n:7.4f} {nl:7.4f} {s:6.3f}   "
              f"{ni:7.4f} {nli:7.4f} {si:6.3f}  {sorted(rej)}")
