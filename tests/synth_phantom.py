#!/usr/bin/env python3
"""Synthetic 128 x 64 x 1 x 7 placenta-like test series with known motion, ADC and IVIM f.

Stands in for output/dwi.nii.gz when Julia (stage 2) is not available. Same b-values as Day 1,
voxels 1.875 x 1.875 x 3 mm. Ground truth is written to <out>/truth.json:
  - rigid shifts per volume (pixels; breathing ~ 5 mm along -y, a kick on volumes 2, 4, 6 as an extra rigid offset),
  - ADC maps: outer tissue 1.5e-3, inner compartment 2.5e-3 mm^2/s,
  - IVIM perfusion fraction: f = 0.25 in the inner compartment (D* = 0.04 mm^2/s), f = 0 outside.

usage: python synth_phantom.py OUTDIR [--sigma 4] [--seed 0]
"""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

BVALS = np.array([0, 15, 30, 120, 180, 250, 350], float)
# breathing (+ kicks) displacement in pixels (x, y): 5 mm / 1.875 mm = 2.7 px peak
SHIFTS = np.array([[0, 0], [0.3, -2.4], [-0.5, -0.9 - 1.0], [0, -0.9], [0.8, -2.4 - 1.0], [0, 0], [-0.6, -2.4 - 1.5]])
D_OUT, D_IN, F_IN, DSTAR = 1.5e-3, 2.5e-3, 0.25, 0.04
S0 = 600.0


def make(sigma=4.0, seed=0, shifts=SHIFTS):
    nx, ny = 128, 64
    x, y = np.meshgrid(np.arange(nx) - nx // 2, np.arange(ny) - ny // 2, indexing='ij')
    outer = ((x / 38.0) ** 2 + (y / 14.0) ** 2) < 1
    inner = (((x - 6) / 18.0) ** 2 + ((y + 1) / 7.0) ** 2) < 1
    rng = np.random.default_rng(seed)
    vols = []
    for b, s in zip(BVALS, shifts):
        sig = np.where(outer, S0 * np.exp(-b * D_OUT), 0.0)
        sig = np.where(inner, S0 * 1.3 * ((1 - F_IN) * np.exp(-b * D_IN) + F_IN * np.exp(-b * DSTAR)), sig)
        sig = ndimage.gaussian_filter(sig, 0.8)                                       # soft edges
        sig = ndimage.shift(sig, s, order=3, mode='nearest')                          # motion
        noisy = np.hypot(sig + sigma * rng.standard_normal(sig.shape), sigma * rng.standard_normal(sig.shape))
        vols.append(noisy)
    dwi = np.stack(vols, -1)[:, :, None, :].astype(np.float32)
    truth = dict(bvals=BVALS.tolist(), shifts_px=np.asarray(shifts).tolist(), sigma=sigma,
                 d_outer=D_OUT, d_inner=D_IN, f_inner=F_IN, dstar=DSTAR, s0=S0)
    return dwi, outer, inner, truth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--sigma', type=float, default=4.0)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dwi, outer, inner, truth = make(a.sigma, a.seed)
    affine = np.diag([1.875, 1.875, 3.0, 1.0])
    nib.save(nib.Nifti1Image(dwi, affine), str(a.out / 'dwi.nii.gz'))
    np.savetxt(a.out / 'bvals', BVALS[None], fmt='%g')
    np.savetxt(a.out / 'bvecs', np.tile([[1.0], [0.0], [0.0]], (1, len(BVALS))) * (BVALS > 0), fmt='%g')
    np.save(a.out / 'outer_mask.npy', outer)
    np.save(a.out / 'inner_mask.npy', inner)
    (a.out / 'truth.json').write_text(json.dumps(truth, indent=1))
    print(f'wrote {a.out}: {dwi.shape}')


if __name__ == '__main__':
    main()
