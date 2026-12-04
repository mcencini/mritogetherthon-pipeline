"""Sanity check that output/bvals and output/bvecs support 3D diffusion tensor fitting (MD, FA).

Simulates an isotropic signal S = exp(-b * 0.002) across all volumes, fits a symmetric 3x3 diffusion
tensor by log-linear ordinary least squares on the b = 0 and tensor-shell (b = 750 s/mm^2) volumes,
and checks that MD ~ 0.002 mm^2/s and FA ~ 0.
"""
import sys
from pathlib import Path

import numpy as np


def fit_tensor_loglinear(bvals, bvecs, signals, b_shell=750.0):
    """Fit ln(S0) and [Dxx, Dyy, Dzz, Dxy, Dxz, Dyz] on b = 0 + b_shell volumes."""
    mask = (bvals == 0) | np.isclose(bvals, b_shell)
    b = bvals[mask]
    gx, gy, gz = bvecs[:, mask]
    X = np.column_stack([
        np.ones_like(b),
        -b * gx * gx,
        -b * gy * gy,
        -b * gz * gz,
        -2.0 * b * gx * gy,
        -2.0 * b * gx * gz,
        -2.0 * b * gy * gz,
    ])
    rank = int(np.linalg.matrix_rank(X))
    if rank < 7:
        raise RuntimeError(f'Tensor design matrix is rank-deficient: rank {rank}/7')

    params, *_ = np.linalg.lstsq(X, np.log(signals[mask]), rcond=None)
    _, dxx, dyy, dzz, dxy, dxz, dyz = params
    D = np.array([
        [dxx, dxy, dxz],
        [dxy, dyy, dyz],
        [dxz, dyz, dzz],
    ])
    evals = np.linalg.eigvalsh(D)
    md = float(np.mean(evals))
    denom = float(np.sum(evals ** 2))
    fa = float(np.sqrt(1.5 * np.sum((evals - md) ** 2) / denom)) if denom > 0 else 0.0
    return D, evals, md, fa, int(np.sum(mask)), rank


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent / 'output')
    bvals = np.loadtxt(out / 'bvals', ndmin=1)
    bvecs = np.loadtxt(out / 'bvecs', ndmin=2)

    if bvecs.shape != (3, len(bvals)):
        sys.exit(f'bvecs shape {bvecs.shape} does not match {len(bvals)} bvals')

    nz = bvals > 0
    norms = np.linalg.norm(bvecs[:, nz], axis=0)
    if not np.allclose(norms, 1.0, atol=1e-5):
        sys.exit(f'bvecs for b > 0 are not unit vectors (min={norms.min():.6f}, max={norms.max():.6f})')

    d_true = 0.002  # mm^2/s
    signals = np.exp(-bvals * d_true)
    D, evals, md, fa, n_used, rank = fit_tensor_loglinear(bvals, bvecs, signals, b_shell=750.0)

    print(f'Loaded {len(bvals)} volumes from {out} (unit bvecs ok)')
    print(f'Tensor fit on {n_used} volumes (b = 0 and b = 750 s/mm^2), design rank = {rank}/7')
    print(f'Eigenvalues: {evals} mm^2/s')
    print(f'MD = {md:.6f} mm^2/s (expected {d_true:.6f}), FA = {fa:.6f} (expected 0.000000)')

    ok = abs(md - d_true) < 1e-6 and fa < 1e-6
    print('PASS' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
