"""Day 2 reconstruction stage: raw.mrd -> dwi.nii.gz (stages/reconstruction).

    python reconstruct.py [--raw ../simulation/output/raw.mrd] [--seq-dir ../../day1/sequence/output]
                          [--out output] [--no-ghost-correction]

Per volume (mrd_recon.py): navigator even/odd correction, kx regridding of the ramp samples, partial
Fourier by zero filling, 2D inverse FFT, magnitude. Writes a NIfTI of x * y * z * volumes (64 x 64 x 1 x N),
volumes in the order of bvals (= idx.repetition), all values finite, plus copies of bvals and bvecs.
"""
import argparse
import re
import shutil
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np

from mrd_recon import reconstruct

HERE = Path(__file__).resolve().parent


def geometry(raw):
    """Voxel size [mm] from the encoded FOV and matrix in the ISMRMRD header."""
    with h5py.File(raw, 'r') as f:
        xml = f['dataset/xml'][0].decode()
    enc = re.search(r'<encodedSpace>(.*?)</encodedSpace>', xml, re.S).group(1)
    mat = [int(re.search(rf'<matrixSize>.*?<{a}>(\d+)</{a}>', enc, re.S).group(1)) for a in 'xyz']
    fov = [float(re.search(rf'<fieldOfView_mm>.*?<{a}>([\d.]+)</{a}>', enc, re.S).group(1)) for a in 'xyz']
    return [f / m for f, m in zip(fov, mat)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--raw', type=Path, default=HERE.parent / 'simulation' / 'output' / 'raw.mrd')
    ap.add_argument('--seq-dir', type=Path, default=HERE.parent.parent / 'day1' / 'sequence' / 'output',
                    help='folder with bvals and bvecs')
    ap.add_argument('--out', type=Path, default=HERE / 'output')
    ap.add_argument('--no-ghost-correction', action='store_true')
    args = ap.parse_args()

    bvals = np.loadtxt(args.seq_dir / 'bvals', ndmin=1)
    images = np.abs(reconstruct(args.raw, ghost_correction=not args.no_ghost_correction))   # (vol, y, x)
    if len(images) != len(bvals):
        raise SystemExit(f'{args.raw} has {len(images)} volumes but bvals has {len(bvals)}')
    if not np.all(np.isfinite(images)):
        raise SystemExit('non-finite values in the reconstruction')

    dwi = images.transpose(2, 1, 0)[:, :, None, :].astype(np.float32)          # x, y, z, volume
    vx = geometry(args.raw)
    affine = np.diag([*vx, 1.0])
    affine[:3, 3] = -np.array(vx) * (np.array(dwi.shape[:3]) // 2)           # centre of the grid at 0
    img = nib.Nifti1Image(dwi, affine)
    img.header.set_xyzt_units('mm', 'sec')

    args.out.mkdir(parents=True, exist_ok=True)
    nib.save(img, args.out / 'dwi.nii.gz')
    for name in ('bvals', 'bvecs'):
        shutil.copy(args.seq_dir / name, args.out / name)

    b0 = dwi[..., bvals == 0].mean(-1)
    print(f'dwi.nii.gz: {dwi.shape}, voxel {vx[0]:.2f} x {vx[1]:.2f} x {vx[2]:.2f} mm, '
          f'{len(bvals)} volumes, finite: {np.isfinite(dwi).all()}')
    for b in np.unique(bvals):
        print(f'  b = {b:6g}: {np.sum(bvals == b):2d} volume(s), mean signal / b0 = '
              f'{dwi[..., bvals == b].mean() / b0.mean():.2f}')
    print('written:', args.out)


if __name__ == '__main__':
    main()
