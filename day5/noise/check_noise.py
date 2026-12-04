"""Day 5 problem 4: check the added noise, and score denoising against the noise-free run.

    python3 check_noise.py noise   --clean RECON_CLEAN --noisy RECON_NOISY [--json out.json]
    python3 check_noise.py compare --ref DIR_CLEAN --test DIR [DIR ...] [--json out.json]

The simulation holds no noise, so the noise-free reconstruction of the same raw data is a ground truth: the
difference noisy - clean is the noise alone, ghosts and ringing cancel out. That is a cleaner test than the
background histogram, which on this phantom holds ghosts (problem 1).

noise    image sigma (robust std of noisy - clean in the bright object, where magnitude noise is close to
         Gaussian, Gudbjartsson & Patz 1995), the Rayleigh check in true air (voxels dark in every clean volume),
         the correlation of the noise between neighbouring voxels (zero-filling and kx interpolation correlate it,
         which MP-PCA's noise model does not expect, Mordhorst et al. 2026), and SNR at b = 0.
compare  for each DIR against the clean one: RMSE and mean bias of dwi.nii.gz in the object, at b = 0, at low and
         at high b; and, when both hold them, the median error of adc/d/f.nii.gz in the voxels both fitted.
Each DIR holds dwi.nii.gz and bvals (a reconstruction, post-processing or analysis output folder of one run).
"""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage, stats


def load(d):
    d = Path(d)
    dwi = nib.load(d / 'dwi.nii.gz').get_fdata().astype(np.float64)
    if dwi.ndim == 3:
        dwi = dwi[:, :, None, :] if dwi.shape[-1] > 1 else dwi[..., None]
    return dwi, np.loadtxt(d / 'bvals', ndmin=1)


def object_mask(clean, bvals, frac=0.1):
    """Bright object in the clean mean b = 0 (> 10 % of its maximum), largest component: no reference needed."""
    b0 = clean[..., bvals < 1].mean(-1)
    m = b0 > frac * b0.max()
    lab, n = ndimage.label(m)
    if n > 1:
        m = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    return m


def robust_std(x):
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def neighbour_corr(noise, m, axis):
    """Correlation of the noise between a voxel and its neighbour along axis, both inside m."""
    if noise.shape[axis] < 2:
        return None
    a = np.take(noise, range(noise.shape[axis] - 1), axis=axis)
    b = np.take(noise, range(1, noise.shape[axis]), axis=axis)
    both = np.take(m, range(m.shape[axis] - 1), axis=axis) & np.take(m, range(1, m.shape[axis]), axis=axis)
    if both.sum() < 20:
        return None
    return round(float(np.corrcoef(a[both].ravel(), b[both].ravel())[0, 1]), 3)


def cmd_noise(args):
    clean, bvals = load(args.clean)
    noisy, bvals_n = load(args.noisy)
    assert clean.shape == noisy.shape and np.allclose(bvals, bvals_n), 'clean and noisy runs do not match'
    obj = object_mask(clean, bvals)
    noise = noisy - clean
    sigma_img = robust_std(noise[obj])

    # true air: dark in every clean volume (< 1 % of the brightest), so the noisy magnitude there is pure noise
    air = clean.max(-1) < 0.01 * clean.max()
    air &= ~ndimage.binary_dilation(obj, iterations=2)
    out = {'shape': list(clean.shape), 'object_voxels': int(obj.sum()), 'sigma_image': round(sigma_img, 5)}
    out['snr_b0'] = round(float(clean[..., bvals < 1].mean(-1)[obj].mean() / sigma_img), 1) if sigma_img > 0 else None
    if air.sum() >= 50:
        a = noisy[air].ravel()
        sigma_rayleigh = float(np.sqrt(np.mean(a ** 2) / 2))       # Rayleigh: E[M^2] = 2 sigma^2
        ks = stats.kstest(a / sigma_rayleigh, stats.rayleigh.cdf)
        out.update({'air_voxels': int(air.sum()), 'sigma_air_rayleigh': round(sigma_rayleigh, 5),
                    'air_mean_over_sigma': round(float(a.mean() / sigma_rayleigh), 3),   # Rayleigh: 1.253
                    'air_rayleigh_ks_D': round(float(ks.statistic), 4)})
    else:
        out['air_voxels'] = int(air.sum())
    # noise correlation between neighbours, per axis (white noise: 0)
    for ax, name in enumerate('xyz'):
        out[f'noise_corr_{name}'] = neighbour_corr(noise, np.broadcast_to(obj[..., None], noise.shape), ax)
    report(out, args.json)


def band(bvals):
    return {'b0': bvals < 1, 'b_low_1_199': (bvals >= 1) & (bvals < 200), 'b_high_200plus': bvals >= 200}


def maps_error(ref_dir, test_dir):
    res = {}
    for name in ('adc', 'd', 'f'):
        pr, pt = Path(ref_dir) / f'{name}.nii.gz', Path(test_dir) / f'{name}.nii.gz'
        if pr.exists() and pt.exists():
            r, t = nib.load(pr).get_fdata(), nib.load(pt).get_fdata()
            both = np.isfinite(r) & np.isfinite(t)
            if both.sum():
                res[f'{name}_median_error'] = float(np.median(t[both] - r[both]))
                res[f'{name}_median_abs_error'] = float(np.median(np.abs(t[both] - r[both])))
                res[f'{name}_voxels'] = int(both.sum())
    return res


def cmd_compare(args):
    ref, bvals = load(args.ref) if (Path(args.ref) / 'dwi.nii.gz').exists() else (None, None)
    out = {}
    for t in args.test:
        row = {}
        if ref is not None and (Path(t) / 'dwi.nii.gz').exists():
            test, bt = load(t)
            assert test.shape == ref.shape and np.allclose(bt, bvals), f'{t} does not match {args.ref}'
            obj = object_mask(ref, bvals)
            for name, sel in band(bvals).items():
                if sel.any():
                    diff = (test[..., sel] - ref[..., sel])[obj]
                    row[f'rmse_{name}'] = round(float(np.sqrt(np.mean(diff ** 2))), 5)
                    row[f'bias_{name}'] = round(float(diff.mean()), 5)
            row['rmse_all'] = round(float(np.sqrt(np.mean((test - ref)[obj] ** 2))), 5)
        row.update(maps_error(args.ref, t))
        out[str(t)] = row
    report(out, args.json)


def report(out, path):
    text = json.dumps(out, indent=1)
    print(text)
    if path:
        Path(path).write_text(text + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    n = sub.add_parser('noise')
    n.add_argument('--clean', required=True)
    n.add_argument('--noisy', required=True)
    n.add_argument('--json')
    c = sub.add_parser('compare')
    c.add_argument('--ref', required=True)
    c.add_argument('--test', required=True, nargs='+')
    c.add_argument('--json')
    args = ap.parse_args()
    cmd_noise(args) if args.cmd == 'noise' else cmd_compare(args)


if __name__ == '__main__':
    main()
