"""Noisy copies of the full-motion run, with the noise recipe of day3/shared.

day3/shared holds the flow-only run (no breathing, no kicks) with Rician noise, for the
denoising streams. Motion correction needs the run *with* motion, so this script adds
noise to it with the shared recipe: same formula, same sigma (mean b = 0 of the shared
truth in the shared mask / SNR). Seed 42 is the shared seed, so those images differ from
day3/shared/noisy_snr*.nii.gz only by the motion; other seeds test robustness.

Writes output/noisy_motion/snr{SNR}_s{SEED}/{dwi.nii.gz,bvals,bvecs}.

usage: python make_noisy_motion.py [--snr 20 10] [--seeds 42 1 2 3]
"""
import argparse
import os
import shutil

import nibabel as nib
import numpy as np

SHARED = "../shared"
MOTION = "../../day2/reconstruction/runs/motion_dummy_trs"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--snr", type=float, nargs="+", default=[20, 10])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    a = ap.parse_args()

    truth = nib.load(os.path.join(SHARED, "truth.nii.gz")).get_fdata()
    mask = nib.load(os.path.join(SHARED, "mask.nii.gz")).get_fdata() > 0
    img = nib.load(os.path.join(MOTION, "dwi.nii.gz"))
    motion = img.get_fdata()
    b0_mean = truth[..., 0][mask].mean()

    for snr in a.snr:
        sigma = b0_mean / snr
        for seed in a.seeds:
            rng = np.random.default_rng(seed)
            n1 = rng.standard_normal(motion.shape)
            n2 = rng.standard_normal(motion.shape)
            noisy = np.sqrt((motion + sigma * n1) ** 2 + (sigma * n2) ** 2)
            out = f"output/noisy_motion/snr{snr:g}_s{seed}"
            os.makedirs(out, exist_ok=True)
            nib.save(nib.Nifti1Image(noisy.astype(np.float32), img.affine, img.header),
                     os.path.join(out, "dwi.nii.gz"))
            for f in ("bvals", "bvecs"):
                shutil.copy(os.path.join(MOTION, f), out)
            print(f"SNR {snr:g}, seed {seed}: sigma {sigma:.6f} -> {out}")


if __name__ == "__main__":
    main()
