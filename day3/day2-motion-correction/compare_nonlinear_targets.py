"""Controlled Day 2 ablation: own b0 vs model reference in the same local registration."""
import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from iterative_day2_moco import (
    CENTRAL_SLICE, INPUT_FILES, estimate_rigid, fit_mono, load_protocol, metrics,
    mi_translation, nonlinear_after_rigid, resample, rigid_offset, sha256,
    synthesize, tissue_mask, write_nifti,
)


METHODS = ('b0_reference', 'same_b_reference')


def correct(input_dir, sequence, out):
    """Use only all_motion and its protocol. Freeze both branches before scoring."""
    input_dir, sequence, out = map(Path, (input_dir, sequence, out))
    bvals, _, te, tr = load_protocol(input_dir, sequence)
    image = nib.load(input_dir / 'dwi.nii.gz')
    original = np.asarray(image.dataobj, dtype=np.float32)
    raw = original[:, :, CENTRAL_SLICE, :]
    anchor = int(np.flatnonzero(bvals == 0)[0])
    b0 = raw[..., anchor]
    mask = tissue_mask(b0)
    registration_mask = ndimage.binary_dilation(mask, iterations=3)
    taper = np.clip(1. - ndimage.distance_transform_edt(~mask) / 5., 0., 1.)
    spacing = np.asarray(image.header.get_zooms()[:2], dtype=float)
    grid = np.indices(b0.shape, dtype=float)
    initial = raw.copy()
    parameters = np.zeros((len(bvals), 3))
    fallbacks = []
    for v in range(len(bvals)):
        if v == anchor:
            continue
        parameters[v], fallback = estimate_rigid(b0, raw[..., v], spacing, registration_mask)
        if fallback:
            fallbacks.append(v)
        initial[..., v] = resample(raw[..., v], rigid_offset(parameters[v], grid, spacing))
    predicted = synthesize(fit_mono(initial, bvals), bvals)
    targets = (np.broadcast_to(b0[..., None], raw.shape), predicted)
    out.mkdir(parents=True, exist_ok=True)
    data = {'initial_rigid': initial, 'b0': b0, 'synthetic': predicted, 'mask': mask,
            'spacing_mm': spacing, 'rigid_parameters': parameters}
    diagnostics = {}
    frozen = {}
    for method, reference in zip(METHODS, targets):
        corrected = original.copy()
        fields = np.zeros((len(bvals), 2, *b0.shape), dtype=np.float32)
        diagnostics[method] = []
        for v, b in enumerate(bvals):
            if v == anchor:
                continue
            pixels, fields[v], log = nonlinear_after_rigid(
                reference[..., v], raw[..., v], initial[..., v], parameters[v],
                grid, spacing, registration_mask, taper)
            corrected[:, :, CENTRAL_SLICE, v] = pixels
            diagnostics[method].append({'volume': v, 'b_s_mm2': float(b), **log})
        dest = out / method
        dest.mkdir(exist_ok=True)
        path = dest / 'corrected.nii.gz'
        write_nifti(image, corrected, path, tr_seconds=tr)
        for name in ('bvals', 'bvecs'):
            shutil.copyfile(input_dir / name, dest / name)
        saved = nib.load(path)
        np.testing.assert_allclose(saved.affine, image.affine)
        np.testing.assert_array_equal(np.asarray(saved.dataobj), corrected)
        np.testing.assert_array_equal(corrected[:, :, [0, 1, 3, 4], :], original[:, :, [0, 1, 3, 4], :])
        np.testing.assert_array_equal(corrected[:, :, CENTRAL_SLICE, anchor], b0)
        frozen[method] = sha256(path)
        data[f'{method}_fields'] = fields
    np.savez_compressed(out / 'shared_initialization_and_fields.npz', **data)
    report = {'anchor_volume': anchor, 'b_values_s_mm2': bvals.tolist(), 'te_ms': te.tolist(),
              'rigid_initialization_fallbacks': fallbacks,
              'design': 'Identical 2D rotation + translation initialization and one TV-L1 pass, with a shared mask, taper and acceptance rule. Only the target changes.',
              'input_sha256': {name: sha256(input_dir / name) for name in INPUT_FILES},
              'frozen_output_sha256': frozen, 'nonlinear_diagnostics': diagnostics}
    (out / 'correction.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def evaluate(input_dir, control_dir, out):
    """Score previously saved outputs with one control-to-anchor translation."""
    input_dir, control_dir, out = map(Path, (input_dir, control_dir, out))
    report = json.loads((out / 'correction.json').read_text())
    frozen = report['frozen_output_sha256']
    assert frozen == {method: sha256(out / method / 'corrected.nii.gz') for method in METHODS}
    bvals = np.asarray(report['b_values_s_mm2'])
    np.testing.assert_array_equal(bvals, np.loadtxt(control_dir / 'bvals'))
    raw_img = nib.load(input_dir / 'dwi.nii.gz')
    gt_img = nib.load(control_dir / 'dwi.nii.gz')
    np.testing.assert_allclose(raw_img.affine, gt_img.affine)
    def central(image):
        return np.asarray(image.dataobj)[:, :, CENTRAL_SLICE, :]
    raw, gt = central(raw_img), central(gt_img)
    with np.load(out / 'shared_initialization_and_fields.npz') as data:
        initial, mask, spacing, predicted = (data[k] for k in ('initial_rigid', 'mask', 'spacing_mm', 'synthetic'))
    anchor = report['anchor_volume']
    _, pose = mi_translation(raw[..., anchor], gt[..., anchor], spacing, mask)
    field = np.broadcast_to((np.asarray(pose['forward_offset_mm']) / spacing)[:, None, None],
                            (2, *mask.shape))
    gt_on_anchor = np.stack([resample(gt[..., v], field) for v in range(len(bvals))], axis=-1)
    stages = {'raw': raw, 'shared_rigid': initial}
    stages.update({method: central(nib.load(out / method / 'corrected.nii.gz')) for method in METHODS})
    kick = int(np.flatnonzero(bvals == 500)[0])
    scores = {}
    for stage, images in stages.items():
        by_volume = [metrics(gt_on_anchor[..., v], images[..., v], mask) for v in range(len(bvals))]
        scores[stage] = {'mean_nrmse': float(np.mean([m['nrmse'] for m in by_volume])),
                         'mean_ssim': float(np.mean([m['ssim'] for m in by_volume])),
                         'b500_nrmse': by_volume[kick]['nrmse'],
                         'mean_nrmse_other_volumes': float(np.mean([m['nrmse'] for v, m in enumerate(by_volume) if v != kick])),
                         'by_volume': by_volume}
    assert frozen == {method: sha256(out / method / 'corrected.nii.gz') for method in METHODS}
    evaluation = {'b_values_s_mm2': bvals.tolist(), 'scores': scores,
                  'control_pose_offset_mm': pose['forward_offset_mm'],
                  'verified_scoring_left_outputs_unchanged': True}
    (out / 'evaluation.json').write_text(json.dumps(evaluation, indent=2) + '\n')
    draw_comparison(out, stages, gt_on_anchor, predicted, kick, bvals, scores, anchor)
    return evaluation


def draw_comparison(out, stages, gt, predicted, kick, bvals, scores, anchor):
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(12, 5), layout='constrained')
    limit = np.percentile(gt[..., kick], 99.5)
    panels = [('Own first b0 target', stages['raw'][..., anchor]),
              ('Same-b synthetic target', predicted[..., kick]), ('Control (scoring)', gt[..., kick]),
              ('Shared rigid input', stages['shared_rigid'][..., kick]),
              ('Local registration to b0', stages['b0_reference'][..., kick]),
              ('Local registration to same b', stages['same_b_reference'][..., kick])]
    for ax, (title, data) in zip(axes.flat, panels):
        ax.imshow(data.T, cmap='gray', origin='lower', vmin=0, vmax=limit)
        ax.set_title(title); ax.set_axis_off()
    fig.suptitle('Day 2 all_motion at b=500')
    fig.savefig(out / 'b500_target_comparison.png', dpi=145)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.2), layout='constrained')
    for stage, label in [('shared_rigid', 'Shared initial rigid'), ('b0_reference', 'Nonrigid to b0'),
                         ('same_b_reference', 'Nonrigid to same b')]:
        ax.plot(range(len(bvals)), [m['nrmse'] for m in scores[stage]['by_volume']], 'o-', label=label)
    ax.set_xticks(range(len(bvals)), [f'{b:g}' for b in bvals])
    ax.set(xlabel='b (s/mm²) in acquisition order', ylabel='nRMSE vs pose-matched control')
    ax.legend()
    fig.savefig(out / 'per_volume_nrmse.png', dpi=145)
    plt.close(fig)
