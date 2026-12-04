"""Within-run, leave-one-volume-out screening for selective Day 2 motion correction."""
import argparse
import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from iterative_day2_moco import (
    INPUT_FILES, estimate_rigid, fit_mono, load_protocol,
    nonlinear_after_rigid, registration_feature, resample, rigid_offset,
    sha256, synthesize, tissue_mask, write_nifti,
)


def stable_local_motion(v, rigid, raw, bvals, anchor, params, rigid_field, full_field,
                        grid, spacing, mask, registration_mask, taper):
    """Confirm a local displacement with two disjoint diffusion subsets and a shared b0."""
    nonzero = np.flatnonzero((bvals > 0) & (np.arange(len(bvals)) != v))
    ordered = nonzero[np.argsort(bvals[nonzero])]
    if len(ordered) < 4:
        return {'confirmed': False, 'reason': 'insufficient independent b-value coverage'}
    split = [np.r_[anchor, ordered[::2]], np.r_[anchor, ordered[1::2]]]
    local_fields = []
    for indices in split:
        predicted = synthesize(fit_mono(rigid[..., indices], bvals[indices]), bvals[v])[..., 0]
        _, split_field, qc = nonlinear_after_rigid(predicted, raw[..., v], rigid[..., v], params,
                                                   grid, spacing, registration_mask, taper)
        if not qc['accepted']:
            return {'confirmed': False, 'reason': 'a split estimate failed deformation QC',
                    'volumes_in_splits': [x.tolist() for x in split]}
        local_fields.append(split_field - rigid_field)
    def remove_translation(residual):
        return residual - np.median(residual[:, mask], axis=1)[:, None, None]
    delta = remove_translation(full_field - rigid_field)
    norm = np.linalg.norm(delta, axis=0)
    direction = delta / np.maximum(norm, 1.e-8)
    supported = mask & (norm >= 1.)
    for residual in local_fields:
        supported &= np.sum(remove_translation(residual) * direction, axis=0) >= .5
    labels, _ = ndimage.label(supported)
    counts = np.bincount(labels.ravel())[1:]
    largest = int(counts.max()) if len(counts) else 0
    minimum = int(np.ceil(.01 * mask.sum()))
    return {'confirmed': bool(largest >= minimum), 'volumes_in_splits': [x.tolist() for x in split],
            'largest_agreeing_region_pixels': largest, 'minimum_region_pixels': minimum,
            'max_full_fit_local_shift_pixels_in_mask': float(np.max(norm[mask]))}



def selective_correction(input_dir, sequence, out):
    """Save a rigid baseline and screened correction, using only one run."""
    input_dir, sequence, out = map(Path, (input_dir, sequence, out))
    if out.resolve() == input_dir.resolve():
        raise ValueError('Use a different output directory')
    bvals, _, te, tr = load_protocol(input_dir, sequence)
    input_hashes = {name: sha256(input_dir / name) for name in INPUT_FILES}
    image = nib.load(input_dir / 'dwi.nii.gz')
    data = np.asarray(image.dataobj, dtype=np.float32)
    if data.ndim != 4 or data.shape[:2] != (128, 64) or data.shape[2] not in (1, 5) or data.shape[3] != len(bvals) or not np.isfinite(data).all():
        raise ValueError('Expected finite Day 2 phantom data')
    central_slice = data.shape[2] // 2
    raw = data[:, :, central_slice, :]
    anchor = int(np.flatnonzero(bvals == 0)[0])
    b0 = raw[..., anchor]
    mask = tissue_mask(b0)
    registration_mask = ndimage.binary_dilation(mask, iterations=3)
    taper = np.clip(1. - ndimage.distance_transform_edt(~mask) / 5., 0., 1.)
    spacing = np.asarray(image.header.get_zooms()[:2], dtype=float)
    grid = np.indices(b0.shape, dtype=float)
    rigid = raw.copy()
    parameters = np.zeros((len(bvals), 3))
    fields = np.zeros((len(bvals), 2, *b0.shape), dtype=np.float32)
    rigid_fallbacks = []
    moving_indices = [v for v in range(len(bvals)) if v != anchor]
    for v in moving_indices:
        parameters[v], fallback = estimate_rigid(b0, raw[..., v], spacing, registration_mask)
        if fallback:
            rigid_fallbacks.append(v)
        fields[v] = rigid_offset(parameters[v], grid, spacing)
        rigid[..., v] = resample(raw[..., v], fields[v])
    targets = rigid.copy()
    residuals = np.zeros_like(rigid)
    scores = np.zeros(len(bvals))
    for v in moving_indices:
        train = np.arange(len(bvals)) != v
        target = synthesize(fit_mono(rigid[..., train], bvals[train]), bvals[v])[..., 0]
        targets[..., v] = target
        residual = registration_feature(rigid[..., v]) - registration_feature(target)
        # Smooth before taking magnitude so isolated high-frequency residuals cancel.
        coherent_residual = ndimage.gaussian_filter(residual, sigma=1.2)
        residuals[..., v] = coherent_residual
        scores[v] = np.percentile(np.abs(coherent_residual[registration_mask]), 95)
    sample = scores[moving_indices]
    median = float(np.median(sample))
    scaled_mad = float(1.4826 * np.median(np.abs(sample - median)))
    # Zero MAD is inconclusive for a short run; abstain in that case.
    threshold = median + 3 * scaled_mad if scaled_mad > 1.e-7 else None
    records = []
    corrected = rigid.copy()
    for v, b in enumerate(bvals):
        residual_outlier = bool(v != anchor and threshold is not None and scores[v] > threshold)
        row = {'volume': v, 'b_s_mm2': float(b), 'anchor': v == anchor,
               'residual_size_outlier': residual_outlier,
               'coherent_residual_p95': float(scores[v]) if v != anchor else None, 'applied': False}
        if v != anchor:
            candidate, field, qc = nonlinear_after_rigid(targets[..., v], raw[..., v], rigid[..., v],
                                                          parameters[v], grid, spacing, registration_mask, taper)
            gain = 1 - qc['candidate_feature_rmse'] / max(qc['rigid_feature_rmse'], 1.e-12)
            row['candidate_qc'] = {**qc, 'relative_feature_rmse_reduction': gain}
            if qc['accepted'] and gain >= .10:
                stability = stable_local_motion(v, rigid, raw, bvals, anchor, parameters[v], fields[v],
                                                field, grid, spacing, mask, registration_mask, taper)
                row['stability'] = stability
                if stability['confirmed']:
                    row['applied'] = True
                    corrected[..., v], fields[v] = candidate, field
        records.append(row)
    out.mkdir(parents=True, exist_ok=True)
    frozen = {}
    for name, central in [('initial_rigid', rigid), ('selected_correction', corrected)]:
        path = out / f'{name}.nii.gz'
        full = data.copy()
        full[:, :, central_slice, :] = central
        write_nifti(image, full, path, tr_seconds=tr)
        np.testing.assert_array_equal(np.asarray(nib.load(path).dataobj), full)
        frozen[path.name] = sha256(path)
    np.testing.assert_array_equal(corrected[..., anchor], b0)
    assert input_hashes == {name: sha256(input_dir / name) for name in INPUT_FILES}
    for name in ('bvals', 'bvecs'):
        shutil.copyfile(input_dir / name, out / name)
    np.savez_compressed(out / 'screening_maps.npz', targets=targets, coherent_residuals=residuals,
                        mask=mask, spacing_mm=spacing, sample_offsets_pixels=fields)
    decision = {'case': input_dir.name, 'corrected_slice_zero_based': central_slice, 'bvals': bvals.tolist(), 'te_ms': te.tolist(), 'anchor_volume': anchor,
                'method': 'Leave-one-volume-out mono exponential targets and a reproducible local shift across two disjoint diffusion subsets sharing the anchor b0. Require at least 1 pixel in the full fit, half a pixel in the same direction in both splits, a contiguous 1% of the ROI, acceptable Jacobian and at least 10% feature-RMSE improvement. Residual-size outliers are diagnostic only.',
                'location': median, 'scaled_mad': scaled_mad, 'threshold': threshold, 'volumes': records,
                'rigid_fallbacks': rigid_fallbacks, 'input_sha256': input_hashes, 'frozen_nifti_sha256': frozen}
    (out / 'decision.json').write_text(json.dumps(decision, indent=2) + '\n')
    return decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--sequence', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    decision = selective_correction(args.input_dir, args.sequence, args.output_dir)
    print(f"{decision['case']}, threshold {decision['threshold']}")
    for row in decision['volumes']:
        print(row['volume'], row['b_s_mm2'], row['coherent_residual_p95'], row['residual_size_outlier'], row.get('stability'), row['applied'])


if __name__ == '__main__':
    main()
