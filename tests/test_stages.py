#!/usr/bin/env python3
"""Smoke / contract tests for stages 3-5 on synthetic data (no Julia needed).

  python tests/test_stages.py          (or: python -m pytest tests)

Checks, on a synthetic 128 x 64 x 1 x 7 series with known breathing shifts, ADC and IVIM f:
  stage 4  shape/affine/dtype preserved, finite values, shifts recovered to < 0.25 px, no signal drop at high b
  stage 5  adc.nii.gz in mm^2/s (outer tissue 1.5e-3), NaN outside the mask, metrics.json flat and physical
           (SNR finite and < 1000, no 180 dB), IVIM f higher in the perfusion compartment
  stage 3  damped POCS lowers the partial-Fourier error (day2/reconstruction/bench_methods.py numbers)
  day 4    qc_and_segment on a synthetic 3-TE scan with one extra-noisy volume (needs scikit-image)
"""
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'day3'), str(ROOT / 'day4'), str(ROOT / 'day4' / 'qc-segmentation'),
                str(ROOT / 'day2' / 'reconstruction')]

import nibabel as nib                       # noqa: E402
import synth_phantom as sp                  # noqa: E402
import postprocess                          # noqa: E402
import analyze                              # noqa: E402


def _write(tmp):
    dwi, outer, inner, truth = sp.make(sigma=4.0, seed=0)
    nib.save(nib.Nifti1Image(dwi, np.diag([1.875, 1.875, 3.0, 1.0])), str(tmp / 'dwi_recon.nii.gz'))
    np.savetxt(tmp / 'bvals', sp.BVALS[None], fmt='%g')
    np.savetxt(tmp / 'bvecs', np.tile([[1.0], [0.0], [0.0]], (1, 7)) * (sp.BVALS > 0), fmt='%g')
    return dwi, outer, inner


def test_postprocess_and_analyze():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        dwi, outer, inner = _write(tmp)
        postprocess.main(['--dwi', str(tmp / 'dwi_recon.nii.gz'), '--bvals', str(tmp / 'bvals'),
                          '--bvecs', str(tmp / 'bvecs'), '--out', str(tmp / 'dwi.nii.gz'), '--shifts', str(tmp / 's.csv')])
        out = nib.load(str(tmp / 'dwi.nii.gz'))
        arr = np.asarray(out.dataobj)
        assert arr.shape == dwi.shape == (128, 64, 1, 7) and arr.dtype == np.float32 and np.isfinite(arr).all()
        assert np.allclose(out.affine, np.diag([1.875, 1.875, 3.0, 1.0]))
        est = np.loadtxt(tmp / 's.csv', delimiter=',', skiprows=1)[:, 2:4]
        err = np.abs(est + sp.SHIFTS).max()                      # the correction is minus the motion
        print(f'max shift error {err:.3f} px')
        assert err < 0.25, err
        # against the motion-free, noise-free truth: motion error drops, and the high-b volumes keep their signal
        clean = sp.make(sigma=0.0, shifts=np.zeros((7, 2)))[0]
        e_raw = np.linalg.norm(dwi - clean) / np.linalg.norm(clean)
        e_post = np.linalg.norm(arr - clean) / np.linalg.norm(clean)
        ratio_hi = arr[..., 0, 6][inner].mean() / clean[..., 0, 6][inner].mean()
        print(f'error to the clean series {e_raw:.3f} -> {e_post:.3f}; b = 350 tissue signal x{ratio_hi:.3f}')
        assert e_post < 0.5 * e_raw and 0.95 < ratio_hi < 1.05

        analyze.main(['--dwi', str(tmp / 'dwi.nii.gz'), '--bvals', str(tmp / 'bvals'), '--bvecs', str(tmp / 'bvecs'),
                      '--out', str(tmp / 'an')])
        adc = np.asarray(nib.load(str(tmp / 'an' / 'adc.nii.gz')).dataobj)[..., 0]
        mask = analyze.tissue_mask(arr.astype(float), sp.BVALS)[..., 0]
        assert np.isnan(adc[~mask]).all() and np.isfinite(adc[mask]).all()
        core_out = outer & ~ndimage.binary_dilation(inner, iterations=3) & ndimage.binary_erosion(outer, iterations=3)
        med = float(np.median(adc[core_out]))
        print(f'outer-tissue ADC median {med:.3e} (truth {sp.D_OUT:.1e})')
        assert abs(med - sp.D_OUT) < 0.1 * sp.D_OUT and 1e-4 < np.nanmax(adc) < 1e-2
        m = json.loads((tmp / 'an' / 'metrics.json').read_text())
        assert all(not isinstance(v, (dict, list)) for v in m.values()), 'metrics.json must be flat'
        assert m['snr_b0'] is not None and 5 < m['snr_b0'] < 1000, m['snr_b0']
        assert 0 < m['bg_noise_sigma'] < 10, m['bg_noise_sigma']       # true sigma 4
        f = np.asarray(nib.load(str(tmp / 'an' / 'ivim_f.nii.gz')).dataobj)[..., 0]
        fi = np.nanmedian(f[inner & ~ndimage.binary_dilation(~inner, iterations=2)])
        fo = np.nanmedian(f[core_out])
        print(f'IVIM f: inner median {fi:.3f} (truth {sp.F_IN}), outer {fo:.3f} (truth 0)')
        assert fi > fo + 0.05
        for name in ('adc_se', 'p_ivim', 'ivim_q', 'ivim_dstar'):
            assert (tmp / 'an' / f'{name}.nii.gz').exists()
        assert 0 <= m['frac_ivim_fdr05'] <= 1 and 0 <= m['p_ivim_median'] <= 1


def test_damped_pocs():
    import bench_methods as bm
    rng = np.random.default_rng(0)
    pol = np.where(np.arange(bm.NACQ) % 2 == 0, 1, -1)
    img, obj = bm.phantom(0)
    lines, nav, nav_pol = bm.acquire(img, pol, 0.0, 0.0, 0.0, rng)
    k = bm.to_kspace(lines)
    zf, dp = np.abs(bm.image_zf(k)), np.abs(bm.damped_pocs(k))
    e0, e1 = bm.nrmse(zf, np.abs(img)), bm.nrmse(dp, np.abs(img))
    print(f'partial Fourier NRMSE zero-fill {e0:.3f}, damped POCS {e1:.3f}')
    assert e1 < e0 and np.isfinite(dp).all()


def test_qc_and_segment():
    if importlib.util.find_spec('skimage') is None:
        print('scikit-image missing: skipping qc_and_segment test')
        return
    import qc_and_segment as qs
    rng = np.random.default_rng(1)
    shape = (40, 40, 16)
    x, y, z = np.meshgrid(*[np.arange(n) - n / 2 for n in shape], indexing='ij')
    body = (x / 17) ** 2 + (y / 17) ** 2 + (z / 7) ** 2 < 1
    plac = ((x - 4) / 9) ** 2 + ((y - 2) / 8) ** 2 + (z / 4.5) ** 2 < 1
    bv = [0, 0, 30, 30, 30, 500, 500, 500]
    dirs = [(0, 0, 0)] * 2 + [(1, 0, 0), (0, 1, 0), (0, 0, 1)] * 2
    with tempfile.TemporaryDirectory() as t:
        for te in (117, 161, 205):
            vols = []
            for b in bv:
                s = np.where(body, 500 * np.exp(-te / 70) * np.exp(-b * 1.2e-3), 0)
                s = np.where(plac, 1000 * np.exp(-te / 166) * np.exp(-b * 2.8e-3), s)
                vols.append(np.hypot(s + 15 * rng.standard_normal(shape), 15 * rng.standard_normal(shape)))
            data = np.stack(vols, -1)
            if te == 161:
                # In canonical ZEBRA order (b=0: 6 vols, then b=30 TE117: 6..8, TE161: 9..11),
                # local index 3 (second b=30 dir in TE161) maps to canonical global index 10.
                data[..., 3] = np.hypot(data[..., 3] + 60 * rng.standard_normal(shape), 60 * rng.standard_normal(shape))
            d = Path(t) / 'sub-01' / 'dwi'
            d.mkdir(parents=True, exist_ok=True)
            stem = d / f'sub-01_acq-TE{te}_dwi'
            nib.save(nib.Nifti1Image(data.astype(np.float32), np.diag([4.0, 4.0, 4.0, 1.0])), str(stem) + '.nii.gz')
            np.savetxt(str(stem) + '.bval', np.array(bv)[None], fmt='%g')
            np.savetxt(str(stem) + '.bvec', np.array(dirs).T, fmt='%g')
        flagged, mask, m = qs.qc_and_segment(t, run_dtiplayground=False, md_backend='numpy')
        print('flagged', flagged, 'rank', m['tensor_design_rank'], 'volume', round(m['placenta_volume_ml']), 'ml')
        assert 10 in flagged and m['tensor_design_rank'] == 4 and m['fa_valid'] is False
        assert qs.dice(mask, plac) > 0.5 and np.isfinite(m['placenta_mean_md_mm2_s'])
        assert 1.5e-3 < m['placenta_mean_md_mm2_s'] < 3.5e-3
        json.dumps(m, allow_nan=False)


if __name__ == '__main__':
    for fn in (test_postprocess_and_analyze, test_damped_pocs, test_qc_and_segment):
        fn()
        print('PASS', fn.__name__)
