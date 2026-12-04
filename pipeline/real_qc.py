"""Reference-free workshop QC and segmentation extracted from the team Day 4 notebook (cells 48 and 51)."""
# Shared, reference-free segmentation helpers for tasks 4 and 5.
import contextlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import nibabel as nib
import numpy as np
from scipy import ndimage


def _largest_component(mask):
    labels, n = ndimage.label(np.asarray(mask, dtype=bool))
    if n == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == sizes.argmax()


def _prepare_segmentation(features, body):
    """Conservative seed: workshop thresholds, fixed before expert evaluation."""
    s0 = np.asarray(features['s0'], float)
    t2 = np.asarray(features['t2_ratio'], float)
    md = np.asarray(features['md'], float)
    body = np.asarray(body, bool)
    if any(a.shape != body.shape for a in (s0, t2, md)):
        raise ValueError('Feature maps and body mask must have the same 3-D shape')
    finite = body & np.isfinite(s0) & np.isfinite(t2) & np.isfinite(md)
    if not finite.any():
        raise ValueError('No finite feature values inside the body mask')
    cutoff = np.percentile(s0[np.isfinite(s0)], 75)
    # Match the current notebook seed settings without using a reference mask.
    foreground = ndimage.binary_erosion(body & (s0 > cutoff), iterations=5)
    seed = finite & foreground & (t2 > 0.50) & (t2 < 0.75) & (md > 0.002) & (md < 0.006)
    seed = _largest_component(ndimage.binary_opening(seed, iterations=2))
    seed = ndimage.binary_fill_holes(ndimage.binary_closing(seed, iterations=2)) & body
    if seed.sum() < 30:
        raise ValueError('Conservative seed has fewer than 30 voxels; inspect features and thresholds')
    return seed


def _refine_from_seed(features, body, seed, quantiles=(0.05, 0.95)):
    """Estimate feature bounds from seed only and segment the whole body."""
    low_q, high_q = quantiles
    if not (0 <= low_q < high_q <= 1):
        raise ValueError('Quantiles must satisfy 0 <= low < high <= 1')
    body = np.asarray(body, bool)
    seed = np.asarray(seed, bool) & body
    candidate = body & ndimage.binary_dilation(seed, iterations=1)
    ranges = {}
    for name in ('s0', 't2_ratio', 'md'):
        a = np.asarray(features[name], float)
        valid = seed & np.isfinite(a)
        if valid.sum() < 30:
            raise ValueError(f'Too few finite seed voxels for {name}')
        lo, hi = np.quantile(a[valid], (low_q, high_q))
        ranges[name] = (float(lo), float(hi))
        candidate &= np.isfinite(a) & (a >= lo) & (a <= hi)
    # Retain the conservative seed and admit qualifying neighbors. This limits
    # leakage into distant, similar-looking tissue; it cannot repair a wrong seed.
    candidate |= seed
    candidate = _largest_component(candidate)
    if not candidate.any():
        raise ValueError('Refinement produced an empty mask; review the feature ranges')
    candidate = ndimage.binary_fill_holes(ndimage.binary_closing(candidate, iterations=1)) & body
    return candidate, ranges


def _feature_maps(data_4d, grad_table, keep_vols, md_map):
    """Use the same b=0/TE ratio and smoothed MD feature as the exercise."""
    keep_vols = np.asarray(keep_vols, bool)
    b0 = np.isclose(grad_table[:, 3], 0)
    tes = np.unique(grad_table[b0, 4])
    if len(tes) < 2:
        raise ValueError('At least two echo times with b=0 are required')
    maps = []
    for te in (tes[0], tes[-1]):
        indices = keep_vols & b0 & np.isclose(grad_table[:, 4], te)
        if not indices.any():
            raise ValueError(f'QC excluded all b=0 volumes at TE={te:g} ms')
        maps.append(ndimage.gaussian_filter(data_4d[..., indices].mean(axis=-1), 1.0))
    ratio = np.divide(maps[1], maps[0], out=np.zeros_like(maps[0]), where=maps[0] > 0)
    return {'s0': maps[0], 't2_ratio': ratio, 'md': ndimage.gaussian_filter(md_map, 1.0)}




def _read_workshop_bids(bids_dir):
    """Load this workshop's one-subject, one-acquisition-per-TE BIDS layout.

    Returned volume indices refer to sorted acquisition files, then each file's
    original volume order. volume_info makes this mapping explicit.
    """
    bids_dir = Path(bids_dir)
    files = sorted(bids_dir.glob('sub-01/dwi/sub-01_acq-*_dwi.nii.gz'))
    if not files:
        raise ValueError('Expected sub-01/dwi/sub-01_acq-*_dwi.nii.gz files')
    all_data, all_grad, volume_info = [], [], []
    affine = None
    ref_shape = None
    seen_series = set()
    for nii_path in files:
        match = re.search(r'_acq-([^_]+)_dwi\.nii\.gz$', nii_path.name)
        series = match.group(1) if match else None
        if not series or series in seen_series:
            raise ValueError(f'Expected a unique acq label in {nii_path.name}')
        seen_series.add(series)
        stem = str(nii_path)[:-7]
        with open(stem + '.json') as fh:
            metadata = json.load(fh)
        if 'EchoTime' not in metadata:
            raise ValueError(f'Missing EchoTime in {stem}.json')
        te_ms = float(metadata['EchoTime']) * 1000
        image = nib.load(nii_path)
        arr = np.asarray(image.dataobj, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[..., None]
        if arr.ndim != 4:
            raise ValueError(f'Expected 3-D/4-D DWI in {nii_path}')
        if affine is None:
            affine, ref_shape = image.affine, arr.shape[:3]
        elif arr.shape[:3] != ref_shape or not np.allclose(image.affine, affine):
            raise ValueError('All TE acquisitions must be on the same image grid')
        bvals = np.asarray(np.loadtxt(stem + '.bval')).reshape(-1)
        bvec = np.asarray(np.loadtxt(stem + '.bvec'))
        if bvec.shape == (3, len(bvals)):
            bvec = bvec.T
        if bvec.shape != (len(bvals), 3) or len(bvals) != arr.shape[-1]:
            raise ValueError(f'B-values/vectors do not match {nii_path.name}')
        all_data.append(arr)
        all_grad.append(np.column_stack((bvec, bvals, np.full(len(bvals), te_ms))))
        for j in range(len(bvals)):
            volume_info.append({'volume': len(volume_info), 'series': series, 'index': j, 'te_ms': te_ms, 'b': float(bvals[j])})
    data_4d = np.concatenate(all_data, axis=-1)
    grad_table = np.concatenate(all_grad, axis=0)
    if len(np.unique(grad_table[:, 4])) < 2:
        raise ValueError('At least two echo times are required for the T2 ratio')
    labels = [int(round(t)) for t in np.unique(grad_table[:, 4])]
    if len(set(labels)) != len(labels):
        raise ValueError('Echo times collide when naming TE acquisitions')
    mapping = {(v['series'], v['index']): v['volume'] for v in volume_info}
    return data_4d, grad_table, affine, volume_info, mapping


def _run_tensor_md(data_4d, grad_table, affine, body, keep_vols, work_dir):
    """Fit the shortest-TE tensor with QSIRecon, keeping temporary files isolated."""
    from qsirecon.interfaces.dipy import TensorReconstruction
    from qc_helpers import write_bids
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    bids = work_dir / 'bids'
    with contextlib.redirect_stdout(io.StringIO()):
        write_bids(data_4d, grad_table, affine, str(bids), keep=keep_vols)
    shortest_te = int(round(np.min(grad_table[:, 4])))
    stem = bids / 'sub-01' / 'dwi' / f'sub-01_acq-TE{shortest_te}_dwi'
    mask_path = work_dir / 'body_mask.nii.gz'
    nib.save(nib.Nifti1Image(body.astype(np.uint8), affine), str(mask_path))
    te_keep = keep_vols & np.isclose(grad_table[:, 4], np.min(grad_table[:, 4]))
    if not np.any(te_keep & np.isclose(grad_table[:, 3], 0)):
        raise ValueError('The shortest-TE tensor needs an included b=0 volume')
    if np.count_nonzero(te_keep & (grad_table[:, 3] > 0)) < 6:
        raise ValueError('Not enough diffusion-weighted measurements for tensor fitting')
    rec_dir = work_dir / 'tensor'
    rec_dir.mkdir(exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        result = TensorReconstruction(dwi_file=str(stem) + '.nii.gz', bval_file=str(stem) + '.bval',
            bvec_file=str(stem) + '.bvec', mask_file=str(mask_path), b0_threshold=10,
            write_fibgz=False, write_mif=False).run(cwd=str(rec_dir))
    return nib.load(result.outputs.md_image).get_fdata()


def qc_and_segment(bids_dir, protocol_path=None, threads=4):
    """Reference-free QC + T2/MD segmentation for the workshop BIDS layout.

    Returns (flagged, mask, metrics). Indices in flagged use the order documented
    by metrics['volume_index']; pass a YAML protocol to apply tuned settings.
    Runs DTIPlayground and QSIRecon using temporary outputs. No reference mask,
    exercise-only damage labels, plots or intentional print statements are used.
    """
    from qc_helpers import dtiplayground_flags, dice, voxel_size
    data_4d, grad_table, affine, volume_info, volume_mapping = _read_workshop_bids(bids_dir)
    n = len(grad_table)
    with tempfile.TemporaryDirectory(prefix='placenta_qc_') as tmp:
        tmp = Path(tmp)
        qc_dir = tmp / 'dtiplayground'
        cmd = ['dmriprep', 'bids', str(bids_dir), str(qc_dir), 'participant']
        if protocol_path is None:
            cmd += ['-d', 'SLICE_Check', 'INTERLACE_Check']
        else:
            cmd += ['-p', str(protocol_path)]
        cmd += ['-t', str(threads)]
        completed = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if completed.returncode:
            raise RuntimeError('DTIPlayground failed:\n' + completed.stdout[-4000:])
        rows = dtiplayground_flags(str(qc_dir), volume_mapping)
        flagged = sorted({int(r['volume']) for r in rows if r['module'] in ('SLICE_Check', 'INTERLACE_Check')})
        keep = np.ones(n, dtype=bool)
        keep[flagged] = False
        b0_idx = np.flatnonzero(keep & np.isclose(grad_table[:, 3], 0))
        if not len(b0_idx):
            raise ValueError('All baseline volumes were excluded by QC')
        b0 = data_4d[..., b0_idx[0]]
        valid = b0[np.isfinite(b0)]
        if not len(valid):
            raise ValueError('No finite baseline intensities')
        body = ndimage.binary_fill_holes(ndimage.binary_closing(b0 > 0.1*np.percentile(valid, 99), iterations=2))
        if not body.any():
            raise ValueError('Body mask is empty')
        md_qc = _run_tensor_md(data_4d, grad_table, affine, body, keep, tmp / 'qc')
        f_qc = _feature_maps(data_4d, grad_table, keep, md_qc)
        seed = _prepare_segmentation(f_qc, body)
        mask, ranges = _refine_from_seed(f_qc, body, seed)
        # A neighboring quantile choice checks threshold sensitivity without a reference.
        mask_q, _ = _refine_from_seed(f_qc, body, seed, quantiles=(0.10, 0.90))
        stability_quantiles = float(dice(mask, mask_q))
        # Re-run with all volumes to measure sensitivity to the QC decisions.
        all_keep = np.ones(n, dtype=bool)
        if keep.all():
            mask_all = mask
        else:
            md_all = _run_tensor_md(data_4d, grad_table, affine, body, all_keep, tmp / 'all')
            f_all = _feature_maps(data_4d, grad_table, all_keep, md_all)
            seed_all = _prepare_segmentation(f_all, body)
            mask_all, _ = _refine_from_seed(f_all, body, seed_all)
        stability_qc = float(dice(mask, mask_all))
        _, n_components = ndimage.label(mask)
        te_sel = keep & np.isclose(grad_table[:, 4], np.min(grad_table[:, 4]))
        g = grad_table[te_sel]
        gx, gy, gz, b = g[:, 0], g[:, 1], g[:, 2], g[:, 3]
        design = np.column_stack([np.ones(len(g)), -b*gx**2, -b*gy**2, -b*gz**2,
                                  -2*b*gx*gy, -2*b*gx*gz, -2*b*gy*gz])
        tensor_rank = int(np.linalg.matrix_rank(design))
        # The full tensor can be underdetermined while its trace (MD) is still
        # identifiable. Check whether the trace is in the design's row space.
        _, _, vh = np.linalg.svd(design, full_matrices=False)
        trace = np.array([0., 1/3, 1/3, 1/3, 0., 0., 0.])
        row_basis = vh[:tensor_rank]
        trace_residual = np.linalg.norm(trace - row_basis.T @ (row_basis @ trace))
        md_identifiable = bool(trace_residual < 1e-8)
        volume_ml = float(mask.sum() * np.prod(voxel_size(affine)) / 1000)
        # Illustrative workflow checks, not clinical acceptance thresholds.
        segmentation_ok = bool(md_identifiable and n_components == 1 and 50 <= volume_ml <= 1500
                               and min(stability_qc, stability_quantiles) >= 0.70)
        metrics = {'n_volumes': n, 'n_flagged_volumes': len(flagged), 'flagged_volumes': flagged,
            'volume_index': volume_info, 'qc_flag_reasons': rows,
            'placenta_volume_ml': volume_ml, 'n_components': int(n_components),
            'tensor_design_rank': tensor_rank, 'md_trace_identifiable': md_identifiable,
            'dice_qc_vs_all': stability_qc, 'dice_quantile_perturbation': stability_quantiles,
            'feature_ranges': ranges, 'segmentation_ok': segmentation_ok,
            'qc_protocol': 'DTIPlayground defaults' if protocol_path is None else str(protocol_path),
            'limitations': ['Thresholds are exploratory, not clinical.',
                'Stable segmentation can be wrong; refined variants retain their seed by construction.',
                'No independent MD-tool or undamaged-data stability check was performed.',
                'Tensor reconstruction uses shortest TE only; tensor rank may be deficient even if MD is identifiable.']}
        return flagged, mask, metrics
