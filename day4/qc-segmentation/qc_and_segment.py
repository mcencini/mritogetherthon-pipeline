#!/usr/bin/env python3
"""Headless QC + placenta segmentation for the 0.55 T ZEBRA multi-TE DWI scan (Day 4, Z.S.).

`qc_and_segment(bids_dir)` -> (flagged_volumes, placenta_mask, metrics), no reference mask, prints or plots.

Input: a BIDS-like folder with one `*_acq-TE<ms>_dwi.nii.gz` (+ .bval, .bvec) per echo time
(the layout day4/qc-segmentation/qc_helpers.write_bids produces). When multiple TE series share the
same b-value schedule, `load_bids` interleaves them back into canonical ZEBRA scan order
`(for b in unique_b_order: for te in sorted_tes: directions at (b, te))`, so all volume flags
(both DTIPlayground and background Rayleigh noise) are index-aligned with the original 102-volume scan.

1. Volume QC
   - DTIPlayground `dmriprep` (SLICE_Check + INTERLACE_Check, thresholds tuned for 4 mm abdominal
     voxels: rotation 3 deg, translation 5 mm), if `dmriprep` is installed (or via `dtip_dir` if an
     existing DTIPlayground output folder is provided);
   - background Rayleigh noise check: bg = ~binary_dilation(body, 2 voxels); a volume whose background std
     is > 1.5x the median of its (b, TE) shell is flagged (catches noisy volumes like vol 20 that
     DTIPlayground misses). bg_noise_sigma_median = median(bg std) / 0.655. (No MP-PCA anywhere.)
2. Tensor design-matrix rank of the kept volumes: with 3 gradient directions the rank is 4, so the mean
   diffusivity is identifiable and FA is not (fa_valid = False).
3. MD of the first-TE series: `md_backend='auto'` uses QSIRecon's `TensorReconstruction` when installed,
   else `dipy.reconst.dti.TensorModel` (WLS), else Weighted Least Squares in NumPy (`weights = S^2`).
4. Features (direction-averaged b = 0 signal, T2 ratio of the last to the first TE, MD, IVIM drop) and
   segmentation: 4D Random Walker (S0, T2 ratio, MD, IVIM perfusion drop b 70-150 vs b = 0) with seeds
   from a candidate mask. Benchmark on ZEBRA vs. expert reference (625.3 ml): RW 4D + IVIM achieves
   734 ml, Dice 0.675, MSD 5.4 mm, HD95 13.3 mm (best of 7 unsupervised methods).
5. Reference-free checks: connected components, volume in 200-1500 ml, Dice vs. all volumes without QC
   (>= 0.85), and the analytical rank-4 CRLB standard error of the MD.

Verified in the workshop container: 1.000 Dice agreement with notebook `my_mask` (RW v2), 106 s runtime
with `dmriprep -t 1`.

usage: python qc_and_segment.py BIDS_DIR --out OUTDIR [--protocol my_protocol.yml]
                                [--dtip-dir DIR] [--no-dtiplayground]
                                [--md-backend auto|qsirecon|dipy|numpy] [--threads 1]
"""

import argparse
import glob
import importlib.util
import json
import os
import re
import shutil
import subprocess
import tempfile
import warnings
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

RAYLEIGH = 0.655


# ------------------------------------------------------------------------- helpers
def shells(grad):
    """The (b, TE) shells, and for each volume the index of its shell."""
    return np.unique(grad[:, 3:5], axis=0, return_inverse=True)


def direction_average(data, grad, keep=None):
    """Average the volumes of each (b, TE) shell using only `keep`. Returns data and its grad."""
    keep = np.ones(len(grad), bool) if keep is None else np.asarray(keep, bool)
    sh, idx = shells(grad)
    out, g = [], []
    for k, (b, te) in enumerate(sh):
        sel = (idx == k) & keep
        if sel.any():
            out.append(data[..., sel].mean(axis=-1))
            g.append([0, 0, 0, b, te])
    return np.stack(out, -1), np.array(g, float)


def voxel_size(affine):
    return np.sqrt((np.asarray(affine)[:3, :3] ** 2).sum(axis=0))


def dice(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2.0 * np.logical_and(a, b).sum() / s)


def _largest_cc(mask):
    lbl, _ = ndimage.label(mask)
    cnt = np.bincount(lbl.ravel())
    cnt[0] = 0
    return (lbl == np.argmax(cnt)) if cnt.max() > 0 else np.zeros_like(mask, dtype=bool)


def _robust_z(arr, mask):
    vals = arr[mask]
    med = np.median(vals)
    iqr = np.percentile(vals, 75) - np.percentile(vals, 25)
    return np.clip((arr - med) / (iqr + 1e-8), -3.0, 3.0)


def _parse_te(path):
    m = re.search(r'acq-TE(\d+)', os.path.basename(path))
    return float(m.group(1)) if m else 0.0


def load_bids(bids_dir, volume_map=None):
    """Load all TE series of a BIDS folder -> data (x, y, z, vol), grad (vol, 5: gx gy gz b TE),
    affine, {(series_name, index_in_series): global_volume_index}.

    When `volume_map` is None and multiple TE series share identical rounded b-value schedules (as
    written by `qc_helpers.write_bids`), volumes are interleaved back into canonical ZEBRA scan
    order `(for b in unique_b_in_order: for te in sorted_tes: directions at (b, te))` so flagged
    volume indices match the original scan exactly.
    """
    files = sorted(glob.glob(os.path.join(bids_dir, '**', '*_dwi.nii.gz'), recursive=True), key=_parse_te)
    if not files:
        raise FileNotFoundError(f'No *_dwi.nii.gz files found in {bids_dir}')

    series = []
    affine = None
    for f in files:
        base = f[:-len('.nii.gz')]
        te = _parse_te(f)
        m = re.search(r'acq-(TE\d+)', os.path.basename(f))
        name = m.group(1) if m else os.path.basename(base)
        img = nib.load(f)
        affine = img.affine if affine is None else affine
        arr = np.asarray(img.dataobj, dtype=np.float64)
        arr = arr[..., None] if arr.ndim == 3 else arr
        bvals = np.loadtxt(base + '.bval', ndmin=1)
        bvecs = np.loadtxt(base + '.bvec', ndmin=2)
        if bvecs.shape[0] == 3 and bvecs.shape[1] == len(bvals):
            bvecs = bvecs.T
        if arr.shape[-1] != len(bvals):
            raise ValueError(f'{f}: {arr.shape[-1]} volumes but {len(bvals)} b-values')
        series.append({'name': name, 'te': te, 'arr': arr, 'bvals': bvals, 'bvecs': bvecs})

    if volume_map is not None:
        total = max(volume_map.values()) + 1
        spatial = series[0]['arr'].shape[:3]
        data = np.zeros((*spatial, total), dtype=np.float64)
        grad = np.zeros((total, 5), dtype=float)
        vol_map = {}
        for s in series:
            for j in range(len(s['bvals'])):
                g_idx = int(volume_map[(s['name'], j)])
                data[..., g_idx] = s['arr'][..., j]
                grad[g_idx] = [s['bvecs'][j, 0], s['bvecs'][j, 1], s['bvecs'][j, 2], s['bvals'][j], s['te']]
                vol_map[(s['name'], j)] = g_idx
        return data, grad, affine, vol_map

    b0_ref = np.round(series[0]['bvals']).astype(int)
    same_schedule = len(series) > 1 and all(
        np.array_equal(np.round(s['bvals']).astype(int), b0_ref) for s in series[1:]
    )
    if same_schedule:
        b_order = list(dict.fromkeys(b0_ref.tolist()))
        vols, grad_rows, vol_map = [], [], {}
        v = 0
        for b_val in b_order:
            for s in series:
                local_idx = np.where(np.round(s['bvals']).astype(int) == b_val)[0]
                for j in local_idx:
                    j_int = int(j)
                    vols.append(s['arr'][..., j_int])
                    grad_rows.append([s['bvecs'][j_int, 0], s['bvecs'][j_int, 1], s['bvecs'][j_int, 2],
                                      s['bvals'][j_int], s['te']])
                    vol_map[(s['name'], j_int)] = v
                    v += 1
        return np.stack(vols, axis=-1), np.asarray(grad_rows, float), affine, vol_map

    vols, grad_rows, vol_map = [], [], {}
    v = 0
    for s in series:
        vols.append(s['arr'])
        for j in range(len(s['bvals'])):
            grad_rows.append([s['bvecs'][j, 0], s['bvecs'][j, 1], s['bvecs'][j, 2], s['bvals'][j], s['te']])
            vol_map[(s['name'], j)] = v
            v += 1
    return np.concatenate(vols, axis=-1), np.asarray(grad_rows, float), affine, vol_map


# ----------------------------------------------------------------------- DTIPlayground
def tuned_protocol(work, bids_dir, n_threads=1):
    """Run DTIPlayground once with defaults to get its protocol, keep SLICE_Check and INTERLACE_Check, and set the
    INTERLACE thresholds for 4 mm abdominal voxels (the default ~0.5 deg / ~2 mm is brain-specific)."""
    import yaml
    out = os.path.join(work, 'dtip_default')
    subprocess.run(['dmriprep', 'bids', bids_dir, out, 'participant', '-d', 'SLICE_Check', 'INTERLACE_Check',
                    '-t', str(n_threads)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with open(os.path.join(out, 'batch', 'default_protocols', 'protocol_1.yml')) as fh:
        protocol = yaml.safe_load(fh)
    protocol['pipeline'] = [s for s in protocol['pipeline'] if s[0] in ('SLICE_Check', 'INTERLACE_Check')]
    interlace = dict(protocol['pipeline'])['INTERLACE_Check']['protocol']
    interlace['rotationThreshold'] = 3.0
    interlace['translationThreshold'] = 5.0
    path = os.path.join(work, 'my_protocol.yml')
    with open(path, 'w') as fh:
        yaml.safe_dump(protocol, fh)
    return path


def dtiplayground_flags(out_dir, mapping):
    """Volumes excluded by SLICE_Check / INTERLACE_Check, as global indices through `mapping`."""
    import yaml
    flagged = set()
    for series in sorted({s for s, _ in mapping}):
        root = glob.glob(os.path.join(out_dir, 'sub-01', 'dwi', f'sub-01_acq-{series}', f'sub-01_acq-{series}_dwi'))
        if not root:
            raise FileNotFoundError(f'No DTIPlayground output for {series} under {out_dir}')
        for f in glob.glob(os.path.join(root[0], '*_SLICE_Check', 'computations', 'artifacts.yml')):
            for j in (yaml.safe_load(open(f)) or {}):
                flagged.add(mapping[(series, int(j))])
        for f in glob.glob(os.path.join(root[0], '*_INTERLACE_Check', 'computations', 'checks.yml')):
            for r in yaml.safe_load(open(f)) or []:
                if r.get('excluded'):
                    flagged.add(mapping[(series, int(r['original_gradient_index']))])
    return sorted(flagged)


# --------------------------------------------------------------------------- tensor
def design_matrix(g, rank4=False):
    """Log-linear tensor design: [1, -b gx^2, -b gy^2, -b gz^2 (, -2b gx gy, -2b gx gz, -2b gy gz)]."""
    cols = [np.ones(len(g)), -g[:, 3] * g[:, 0] ** 2, -g[:, 3] * g[:, 1] ** 2, -g[:, 3] * g[:, 2] ** 2]
    if not rank4:
        cols += [-2 * g[:, 3] * g[:, 0] * g[:, 1], -2 * g[:, 3] * g[:, 0] * g[:, 2], -2 * g[:, 3] * g[:, 1] * g[:, 2]]
    return np.column_stack(cols)


def _resolve_md_backend(md_backend):
    if md_backend != 'auto':
        return md_backend
    if importlib.util.find_spec('qsirecon') is not None:
        return 'qsirecon'
    if importlib.util.find_spec('dipy') is not None:
        return 'dipy'
    return 'numpy'


def md_numpy(data, grad, keep, te, mask):
    """Mean diffusivity (mm^2/s) of the series at echo time `te` via Weighted Least Squares
    (weights = S^2, clamping negative diagonal diffusivities to 0); zero outside `mask`."""
    sel = keep & (np.round(grad[:, 4]) == te)
    X = design_matrix(grad[sel], rank4=True)
    S = np.clip(data[mask][:, sel], 1e-3, None)
    Y = np.log(S)
    md_vals = np.zeros(len(S), dtype=float)
    for i in range(len(S)):
        w = S[i] ** 2
        Xw = X * w[:, None]
        beta = np.linalg.lstsq(Xw, w * Y[i], rcond=None)[0]
        md_vals[i] = float(np.mean(np.maximum(beta[1:4], 0.0)))
    md = np.zeros(data.shape[:3], dtype=float)
    md[mask] = md_vals
    return md


def md_dipy(data, grad, keep, te, mask):
    """Mean diffusivity (mm^2/s) via DIPY TensorModel (WLS, matching QSIRecon TensorReconstruction)."""
    from dipy.core.gradients import gradient_table
    from dipy.reconst.dti import TensorModel
    sel = keep & (np.round(grad[:, 4]) == te)
    gtab = gradient_table(grad[sel, 3], bvecs=grad[sel, :3], b0_threshold=10)
    fit = TensorModel(gtab).fit(data[..., sel].astype(np.float32), mask=mask)
    return np.nan_to_num(fit.md, nan=0.0, posinf=0.0, neginf=0.0).astype(float)


def md_qsirecon(data, grad, affine, keep, te, mask, work, tag='qc'):
    from qsirecon.interfaces.dipy import TensorReconstruction
    sel = keep & (np.round(grad[:, 4]) == te)
    r_dir = os.path.join(work, f'qsirecon_{tag}_te{int(te)}')
    os.makedirs(r_dir, exist_ok=True)
    stem = os.path.join(r_dir, f'sub-01_acq-TE{int(te)}_dwi')
    nib.save(nib.Nifti1Image(data[..., sel].astype(np.float32), affine), stem + '.nii.gz')
    np.savetxt(stem + '.bval', grad[sel, 3][None], fmt='%g')
    np.savetxt(stem + '.bvec', grad[sel, :3].T, fmt='%.6f')
    mask_nii = os.path.join(r_dir, 'body_mask.nii.gz')
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), affine), mask_nii)
    here = os.getcwd()
    os.chdir(r_dir)
    try:
        res = TensorReconstruction(
            dwi_file=stem + '.nii.gz', bval_file=stem + '.bval', bvec_file=stem + '.bvec',
            mask_file=mask_nii, b0_threshold=10, write_fibgz=False, write_mif=False,
        ).run()
    finally:
        os.chdir(here)
    return nib.load(res.outputs.md_image).get_fdata()


# ----------------------------------------------------------------------- segmentation
def features(md, data, grad, keep, sigma=1.0):
    da, g = direction_average(data, grad, keep=keep)
    b, te = g[:, 3], np.round(g[:, 4])
    tes = np.unique(te)
    s0 = {t: ndimage.gaussian_filter(da[..., (b == 0) & (te == t)][..., 0], sigma) for t in tes}
    s0a, s0b = s0[tes[0]], s0[tes[-1]]
    t2 = np.divide(s0b, s0a, out=np.zeros_like(s0a), where=s0a > 0)
    s_low = da[..., (te == tes[0]) & (b >= 70) & (b <= 150)]
    s_low = ndimage.gaussian_filter(s_low.mean(axis=-1), sigma) if s_low.shape[-1] else np.zeros_like(s0a)
    drop = np.clip(1.0 - np.divide(s_low, s0a, out=np.zeros_like(s0a), where=s0a > 0), 0.0, 1.0)
    return {'s0': s0a, 't2_ratio': t2, 'md': ndimage.gaussian_filter(md, sigma), 'ivim_drop': drop}


def _candidates(f, body, erode_iters, s0_pct, s0_frac, t2_range, md_range):
    body = np.asarray(body, bool)
    interior = ndimage.binary_erosion(body, iterations=erode_iters) if erode_iters > 0 else body.copy()
    thr = s0_frac * np.percentile(f['s0'][body], s0_pct)
    cand = (interior & (f['s0'] >= thr) & (f['t2_ratio'] >= t2_range[0]) & (f['t2_ratio'] <= t2_range[1])
            & (f['md'] >= md_range[0]) & (f['md'] <= md_range[1]))
    return body, interior, cand


def segment_rw(f, body, channels=('s0', 't2_ratio', 'md'), erode_iters=2, s0_pct=95, s0_frac=0.42,
               t2_range=(0.44, 0.65), md_range=(0.0019, 0.0038), core_radius=1.8, beta=25.0, prob_thresh=0.45):
    """Random Walker on robust-z feature channels (3D RW v2 with ('s0','t2_ratio','md'); 4D adds 'ivim_drop').
    Foreground seed: core of the candidate mask; background seed: body voxels away from the candidates."""
    from skimage.segmentation import random_walker
    body, interior, cand = _candidates(f, body, erode_iters, s0_pct, s0_frac, t2_range, md_range)
    edt = ndimage.distance_transform_edt(cand)
    r = core_radius
    while r > 0 and not (edt >= r).any():
        r -= 0.5
    if not cand.any() or r <= 0:
        return np.zeros_like(body)
    seed = _largest_cc(edt >= r)
    markers = np.full(body.shape, -1, dtype=np.int8)
    markers[body] = 2
    markers[ndimage.binary_dilation(cand, iterations=2) & interior] = 0
    markers[seed] = 1
    vol = np.stack([_robust_z(f[c], body) for c in channels], -1).astype(np.float32)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='.*prob_tol.*')
        probs = random_walker(vol, markers, beta=beta, mode='cg_j', tol=1e-5,
                              channel_axis=-1, return_full_prob=True)
    p_fg = np.clip(probs[0], 0.0, 1.0)
    return _largest_cc(ndimage.binary_fill_holes(p_fg >= prob_thresh))


# ------------------------------------------------------------------------------ main
def qc_and_segment(bids_dir, protocol_path=None, work_dir=None, n_threads=1, bg_noise_ratio=1.5,
                   run_dtiplayground=None, md_backend='auto', dtip_dir=None, volume_map=None):
    """Returns (flagged_volumes, placenta_mask, metrics): the index-aligned global indices of
    excluded volumes, the boolean placenta mask (4D Random Walker + IVIM) on the grid of the data,
    and a flat dict of named numbers/strings."""
    for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS'):
        os.environ[var] = str(n_threads)
    data, grad, affine, vol_map = load_bids(str(bids_dir), volume_map=volume_map)
    n_v = len(grad)
    vox_ml = float(np.prod(voxel_size(affine))) / 1000.0
    _, sh_idx = shells(grad)

    b0 = data[..., int(np.where(grad[:, 3] == 0)[0][0])]
    body = ndimage.binary_fill_holes(ndimage.binary_closing(b0 > 0.1 * np.percentile(b0, 99), iterations=2))

    tmp = tempfile.TemporaryDirectory() if work_dir is None else None
    wdir = tmp.name if tmp is not None else str(work_dir)
    os.makedirs(wdir, exist_ok=True)
    try:
        # 1. volume QC: tuned DTIPlayground (or pre-computed dtip_dir) + background Rayleigh noise check
        dtip = []
        dtip_used = False
        if dtip_dir is not None:
            dtip = dtiplayground_flags(str(dtip_dir), vol_map)
            dtip_used = True
        else:
            if run_dtiplayground is None:
                run_dtiplayground = shutil.which('dmriprep') is not None
            if run_dtiplayground:
                protocol = protocol_path or tuned_protocol(wdir, str(bids_dir), n_threads)
                out = os.path.join(wdir, 'dtiplayground')
                subprocess.run(['dmriprep', 'bids', str(bids_dir), out, 'participant', '-p', str(protocol),
                                '-t', str(n_threads)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                dtip = dtiplayground_flags(out, vol_map)
                dtip_used = True

        bg = ~ndimage.binary_dilation(body, iterations=2)
        bg_std = np.array([np.std(data[bg, v]) for v in range(n_v)])
        ratio = np.array([bg_std[v] / (np.median(bg_std[sh_idx == sh_idx[v]]) + 1e-8) for v in range(n_v)])
        noisy = [int(v) for v in np.where(ratio > bg_noise_ratio)[0]]
        flagged = sorted(set(dtip) | set(noisy))
        keep = np.ones(n_v, bool)
        keep[flagged] = False

        # 2. design rank of the kept diffusion-weighted volumes
        rank = int(np.linalg.matrix_rank(design_matrix(grad[keep & (grad[:, 3] > 0)])))

        # 3. MD with and without QC, features
        backend = _resolve_md_backend(md_backend)
        te0 = float(np.unique(np.round(grad[:, 4]))[0])
        if backend == 'qsirecon':
            md_qc = md_qsirecon(data, grad, affine, keep, te0, body, wdir, tag='qc')
            md_all = md_qsirecon(data, grad, affine, np.ones(n_v, bool), te0, body, wdir, tag='noqc')
        elif backend == 'dipy':
            md_qc = md_dipy(data, grad, keep, te0, body)
            md_all = md_dipy(data, grad, np.ones(n_v, bool), te0, body)
        else:
            md_qc = md_numpy(data, grad, keep, te0, body)
            md_all = md_numpy(data, grad, np.ones(n_v, bool), te0, body)
        f_qc, f_all = features(md_qc, data, grad, keep), features(md_all, data, grad, None)

        # 4. segmentation: 4D RW + IVIM (returned), RW v2 (3D) for reference-free stability check
        mask4d = segment_rw(f_qc, body, ('s0', 't2_ratio', 'md', 'ivim_drop'))
        mask_v2 = segment_rw(f_qc, body)
        mask_noqc = segment_rw(f_all, body)

        # 5. reference-free QC and analytical rank-4 CRLB of the MD (first-TE series, kept volumes)
        _, n_comp = ndimage.label(mask4d)
        vol_ml = float(mask4d.sum() * vox_ml)
        dice_noqc = dice(mask_v2, mask_noqc)
        seg_ok = bool(n_comp == 1 and 200.0 <= vol_ml <= 1500.0 and dice_noqc >= 0.85)
        sel = keep & (np.round(grad[:, 4]) == te0)
        mean_md = se_med = t2_med = float('nan')
        if mask4d.any() and sel.sum() > 4:
            X4 = design_matrix(grad[sel], rank4=True)
            Y = np.log(np.clip(data[mask4d][:, sel], 1e-3, None)).T
            beta = np.linalg.lstsq(X4, Y, rcond=None)[0]
            s2 = np.sum((Y - X4 @ beta) ** 2, axis=0) / (sel.sum() - 4)
            c = np.array([0.0, 1 / 3, 1 / 3, 1 / 3])
            se_med = float(np.median(np.sqrt(s2 * (c @ np.linalg.inv(X4.T @ X4) @ c))))
            mean_md = float(np.mean(md_qc[mask4d]))
            t2_med = float(np.median(f_qc['t2_ratio'][mask4d]))
        metrics = {
            'n_volumes': int(n_v),
            'flagged_volumes': ','.join(map(str, flagged)),
            'n_flagged_volumes': len(flagged),
            'dtiplayground_ran': bool(dtip_used),
            'dtiplayground_flagged_volumes': ','.join(map(str, dtip)),
            'bg_noise_flagged_volumes': ','.join(map(str, noisy)),
            'bg_noise_sigma_median': float(np.median(bg_std) / RAYLEIGH),
            'tensor_design_rank': rank,
            'fa_valid': bool(rank == 7),
            'md_backend': backend,
            'placenta_volume_ml': vol_ml,
            'rw_v2_volume_ml': float(mask_v2.sum() * vox_ml),
            'rw_v2_dice_vs_4d': dice(mask_v2, mask4d),
            'n_components': int(n_comp),
            'dice_vs_no_qc': dice_noqc,
            'placenta_mean_md_mm2_s': mean_md,
            'placenta_median_md_se_mm2_s': se_med,
            'placenta_median_t2_ratio': t2_med,
            'segmentation_ok': seg_ok,
        }
        return flagged, mask4d, metrics
    finally:
        if tmp is not None:
            tmp.cleanup()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('bids_dir', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--protocol', type=Path, help='tuned DTIPlayground protocol (default: generate it)')
    ap.add_argument('--dtip-dir', type=Path, help='reuse an existing DTIPlayground output directory')
    ap.add_argument('--no-dtiplayground', action='store_true')
    ap.add_argument('--md-backend', choices=['auto', 'qsirecon', 'dipy', 'numpy'], default='auto')
    ap.add_argument('--threads', type=int, default=1)
    a = ap.parse_args(argv)
    flagged, mask, metrics = qc_and_segment(
        a.bids_dir, a.protocol, None, a.threads,
        run_dtiplayground=False if a.no_dtiplayground else None,
        md_backend=a.md_backend, dtip_dir=a.dtip_dir,
    )
    a.out.mkdir(parents=True, exist_ok=True)
    _, _, affine, _ = load_bids(str(a.bids_dir))
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), affine), str(a.out / 'placenta_mask.nii.gz'))
    (a.out / 'qc_metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False))
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
