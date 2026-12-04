"""Post-processing stage, denoising step: dwi.nii.gz -> denoised (and noise-floor-corrected) dwi.nii.gz.

    python denoise_dwi.py --dwi in/dwi.nii.gz --bvals in/bvals --bvecs in/bvecs --out out_dir
                          [--method genpca|mppca] [--sigma auto|<value>] [--coils auto|<L>] [--no-correction]

- Patches: 3D 5x5x5 for volumes with several slices; 2D 9x9x1 (81 voxels, more than 52 volumes) for one slice,
  as DIPY warns when a patch has fewer voxels than there are volumes.
- genpca needs sigma. 'auto' measures it from volume differences in the air (voxels whose mean b = 0 signal is
  below 5 % of the brightest), and the coil count L from the air's mean (the noise floor). If the air is exactly
  zero (noise-free simulation), nothing is denoised and the input is copied, with a note in denoise_info.json.
- The correction inverts the non-central chi first moment (Rician when L = 1). Skip it (--no-correction) if the
  analysis fits a noise-floor model itself: never correct twice.
Writes dwi.nii.gz (same shape, volumes in bvals order, finite), bvals, bvecs (copied: denoising rotates nothing)
and denoise_info.json.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from noise_floor import estimate_L, first_moment_correct  # noqa: E402  (numpy/scipy only)


def air_noise(dwi, bvals):
    b0 = dwi[..., bvals == bvals.min()].mean(-1)
    air = (b0 > 0) & (b0 < 0.05 * np.percentile(b0, 99.5)) & np.all(dwi > 0, axis=-1)
    if air.sum() < 50:
        return 0.0, 1.0, int(air.sum())
    x = dwi[air]
    sigma = float(np.sqrt(np.median([np.var(x[:, i] - x[:, i + 1]) for i in range(x.shape[1] - 1)]) / 2 / (2 - np.pi / 2)))
    return sigma, estimate_L(float(np.median(x.mean(0))), sigma) if sigma > 0 else 1.0, int(air.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dwi', required=True, type=Path)
    ap.add_argument('--bvals', required=True, type=Path)
    ap.add_argument('--bvecs', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--method', choices=('genpca', 'mppca'), default='genpca')
    ap.add_argument('--sigma', default='auto')
    ap.add_argument('--coils', default='auto')
    ap.add_argument('--no-correction', action='store_true')
    args = ap.parse_args()

    img = nib.load(args.dwi)
    dwi = img.get_fdata().astype(np.float32)
    bvals = np.loadtxt(args.bvals, ndmin=1)
    if dwi.ndim != 4 or dwi.shape[3] != len(bvals):
        sys.exit(f'{args.dwi}: shape {dwi.shape} does not match {len(bvals)} b-values')
    patch = np.array([4, 4, 0]) if dwi.shape[2] == 1 else np.array([2, 2, 2])
    sigma_auto, L_auto, n_air = air_noise(dwi, bvals)
    sigma = sigma_auto if args.sigma == 'auto' else float(args.sigma)
    L = L_auto if args.coils == 'auto' else float(args.coils)
    info = {'method': args.method, 'patch_radius': patch.tolist(), 'sigma': sigma, 'coils_L': L,
            'air_voxels': n_air, 'correction': not args.no_correction}

    if args.method == 'genpca' and sigma <= 0:
        out = dwi
        info['note'] = 'no noise found in the air (noise-free data?): input copied unchanged'
    else:
        from dipy.denoise.localpca import genpca, mppca
        if args.method == 'mppca':
            out, s_map = mppca(dwi, patch_radius=patch, return_sigma=True)
            info['mppca_sigma_median'] = float(np.median(s_map))
            sigma = sigma if sigma > 0 else float(np.median(s_map))
        else:
            out = genpca(dwi, sigma=np.full(dwi.shape[:3], sigma, np.float32), patch_radius=patch)
        if not args.no_correction and sigma > 0:
            out = first_moment_correct(out, sigma, L)
    out = np.nan_to_num(np.asarray(out, np.float32))

    args.out.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(out, img.affine, img.header), args.out / 'dwi.nii.gz')
    for src, name in ((args.bvals, 'bvals'), (args.bvecs, 'bvecs')):
        if src.resolve() != (args.out / name).resolve():
            shutil.copy(src, args.out / name)
    (args.out / 'denoise_info.json').write_text(json.dumps(info, indent=1))
    print(f'dwi.nii.gz {out.shape}, finite {bool(np.isfinite(out).all())}: {json.dumps(info)}')


if __name__ == '__main__':
    main()
