"""Iterate within-run mono-exponential DWI prediction and 2D registration."""
import argparse
import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from scipy import ndimage
from skimage.registration import optical_flow_tvl1, phase_cross_correlation

from correct_day2_dwi_independent import (
    metrics, mi_translation, reg_image, resample, sha256,
    tissue_mask, write_nifti,
)


INPUT_FILES = ('dwi.nii.gz', 'bvals', 'bvecs')
D_MAX = 0.005  # mm²/s; a bound on the signal template, not a claim about tissue D


def load_protocol(input_dir, sequence):
    definitions = {}
    in_definitions = False
    for line in Path(sequence).read_text().splitlines():
        if line.startswith('['):
            in_definitions = line.strip() == '[DEFINITIONS]'
        if in_definitions and line.split() and not line.startswith(('[', '#')):
            key, *values = line.split()
            definitions[key] = values
    bvals = np.loadtxt(input_dir / 'bvals', ndmin=1)
    bvecs = np.loadtxt(input_dir / 'bvecs')
    np.testing.assert_allclose(bvals, np.array(definitions['BValues'], float))
    te = np.asarray(definitions['TE'], float)
    if len(te) != 1 or bvecs.shape != (3, len(bvals)):
        raise ValueError('Expected the fixed-TE Day 2 sequence and its original b-table')
    if not np.any(bvals == 0) or np.unique(bvals).size < 3:
        raise ValueError('The fit needs a b0 and at least two nonzero b-values')
    return bvals, bvecs, np.full(len(bvals), te.item() * 1000), float(definitions['TR'][0])


def synthesize(parameters, bvals):
    """Evaluate one or two fitted exponential components at arbitrary b-values."""
    bvals = np.atleast_1d(bvals).astype(float)
    predicted = parameters['slow_amplitude'][..., None] * np.exp(-parameters['slow_decay'][..., None] * bvals)
    if 'fast_decay' in parameters:
        predicted += parameters['fast_amplitude'][..., None] * np.exp(-parameters['fast_decay'][..., None] * bvals)
    return predicted.astype(np.float32)


def fit_mono(images, bvals):
    """Signal-space least squares with S0 profiled out; grid plus local refinement."""
    shape = images.shape[:-1]
    signals = images.reshape(-1, images.shape[-1]).astype(float)
    grid = np.linspace(0., D_MAX, 81)
    curves = np.exp(-grid[:, None] * bvals)
    # Minimizing RSS over S0 for a fixed D is maximizing the squared projection.
    unit_curves = curves / np.linalg.norm(curves, axis=1, keepdims=True)
    best = np.argmax(signals @ unit_curves.T, axis=1)
    low = grid[np.maximum(best - 1, 0)]
    high = grid[np.minimum(best + 1, len(grid) - 1)]

    def projection(decay):
        curve = np.exp(-decay[:, None] * bvals)
        return np.sum(signals * curve, axis=1) / np.linalg.norm(curve, axis=1)

    for _ in range(16):
        left = (2 * low + high) / 3
        right = (low + 2 * high) / 3
        keep_left = projection(left) >= projection(right)
        low, high = np.where(keep_left, low, left), np.where(keep_left, right, high)
    decay = (low + high) / 2
    # Retain exact bounds when a boundary gives the better fit.
    edge = grid[best]
    decay = np.where(projection(edge) >= projection(decay), edge, decay)
    curve = np.exp(-decay[:, None] * bvals)
    s0 = np.maximum(np.sum(signals * curve, axis=1) / np.sum(curve**2, axis=1), 0)
    return {'slow_amplitude': s0.reshape(shape).astype(np.float32),
            'slow_decay': decay.reshape(shape).astype(np.float32)}


def fit_double(images, bvals):
    """Fixed-TE IVIM. Search ordered diffusivity pairs and solve both amplitudes by NNLS."""
    slow_grid = np.linspace(0., D_MAX, 61)
    fast_grid = np.geomspace(.005, .5, 25)
    slow, fast = (a.ravel() for a in np.meshgrid(slow_grid, fast_grid, indexing='ij'))
    distinct = fast - slow >= .0005
    slow, fast = slow[distinct], fast[distinct]
    slow_basis = np.exp(-slow[:, None] * bvals)
    fast_basis = np.exp(-fast[:, None] * bvals)
    aa = np.sum(slow_basis**2, axis=1)
    ab = np.sum(slow_basis * fast_basis, axis=1)
    bb = np.sum(fast_basis**2, axis=1)
    determinant = aa * bb - ab**2

    shape = images.shape[:-1]
    signals = images.reshape(-1, images.shape[-1]).astype(float)
    best_amplitudes = np.empty((len(signals), 2))
    best_pair = np.empty(len(signals), dtype=int)
    # Nonnegative least squares with two columns has three candidate solutions:
    # one interior solution and a boundary for each single active component.
    for start in range(0, len(signals), 256):
        rows = slice(start, start + 256)
        y = signals[rows]
        ya, yb = y @ slow_basis.T, y @ fast_basis.T
        area = (ya * bb - yb * ab) / determinant
        spot = (yb * aa - ya * ab) / determinant
        both = np.where((area >= 0) & (spot >= 0), area * ya + spot * yb, -np.inf)
        slow_only, fast_only = ya**2 / aa, yb**2 / bb
        use_both = (both >= slow_only) & (both >= fast_only)
        use_slow = slow_only >= fast_only
        improvement = np.where(use_both, both, np.maximum(slow_only, fast_only))
        cols = np.argmax(improvement, axis=1)
        chosen = np.arange(len(y)), cols
        best_pair[rows] = cols
        best_amplitudes[rows, 0] = np.where(use_both, area, np.where(use_slow, ya / aa, 0.))[chosen]
        best_amplitudes[rows, 1] = np.where(use_both, spot, np.where(use_slow, 0., yb / bb))[chosen]
    return {name: values.reshape(shape).astype(np.float32) for name, values in (
        ('slow_amplitude', best_amplitudes[:, 0]), ('fast_amplitude', best_amplitudes[:, 1]),
        ('slow_decay', slow[best_pair]), ('fast_decay', fast[best_pair]))}


MODELS = {'mono': fit_mono, 'double': fit_double}
MODEL_DESCRIPTIONS = {
    'mono': 'S0 exp(-bD), 0 <= D <= 0.005 mm²/s; signal-space least squares',
    'double': 'A_s exp(-bD_s) + A_f exp(-bD_f); nonnegative amplitudes; '
              'D_s in [0, 0.005], D_f in [0.005, 0.5], D_f-D_s >= 0.0005 mm²/s; grid NNLS',
}


def held_out_b_scores(initial, bvals, mask):
    """Compare predictions from shared b0-rigid data, leaving a whole nonzero b out."""
    scores = {name: {} for name in MODELS}
    for b in np.unique(bvals[bvals > 0]):
        train = bvals != b
        measured = initial[mask][:, ~train]
        for name, fit in MODELS.items():
            parameters = fit(initial[mask][:, train], bvals[train])
            predicted = synthesize(parameters, bvals[~train])
            scores[name][str(b)] = float(np.sqrt(np.mean((predicted - measured)**2) / np.mean(measured**2)))
    return scores


def rigid_offset(parameters, grid, spacing, residual=None):
    """Compose reference -> rigid image -> raw image in physical coordinates."""
    angle, tx, ty = parameters
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    center = ((np.asarray(grid.shape[1:]) - 1) * spacing / 2)[:, None, None]
    scale = spacing[:, None, None]
    position = grid if residual is None else grid + residual
    mapped = np.einsum('ij,jxy->ixy', rot, position * scale - center)
    mapped += center + np.array([tx, ty])[:, None, None]
    return mapped / scale - grid


def estimate_rigid(fixed, raw, spacing, mask, initial=None):
    """Fit an in-plane Euler rigid transform with Mattes mutual information."""
    fixed_norm, moving_norm = reg_image(fixed), reg_image(raw)
    if initial is None:
        shift = phase_cross_correlation(fixed_norm, moving_norm, normalization=None,
                                        upsample_factor=20)[0]
        initial = (0., *(-shift * spacing))
    a = sitk.GetImageFromArray(fixed_norm.T.copy())
    b = sitk.GetImageFromArray(moving_norm.T.copy())
    roi = sitk.GetImageFromArray(mask.T.astype(np.uint8))
    for image in (a, b, roi):
        image.SetSpacing(tuple(spacing))
    transform = sitk.Euler2DTransform()
    transform.SetCenter(tuple((np.asarray(fixed.shape) - 1) * spacing / 2))
    transform.SetParameters(tuple(initial))
    reg = sitk.ImageRegistrationMethod()
    reg.SetNumberOfThreads(1)
    reg.SetNumberOfWorkUnits(1)
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    reg.SetMetricFixedMask(roi)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(1.0, .005, 150, .5, 1e-7)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([2, 1])
    reg.SetSmoothingSigmasPerLevel([1.0, 0.0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInitialTransform(transform, inPlace=False)
    fitted = np.asarray(reg.Execute(a, b).GetParameters())
    fallback = (not np.isfinite(fitted).all() or abs(fitted[0]) > np.deg2rad(7)
                or np.linalg.norm(fitted[1:]) > 15.)
    return np.asarray(initial) if fallback else fitted, bool(fallback)


def registration_feature(image):
    """Use local structure with a small intensity term for same-b registration."""
    image = reg_image(image)
    mean = ndimage.gaussian_filter(image, 3.)
    variance = np.maximum(ndimage.gaussian_filter(image**2, 3.) - mean**2, 0)
    standardized = np.clip((image - mean) / np.sqrt(variance + .075**2), -2, 2)
    return (.7 * image + .3 * (standardized + 2.) / 4.).astype(np.float32)


def jacobian_min(field, mask):
    dxx, dxy = np.gradient(field[0])
    dyx, dyy = np.gradient(field[1])
    return float(np.min(((1 + dxx) * (1 + dyy) - dxy * dyx)[mask]))


def nonlinear_after_rigid(prediction, raw, rigid, rigid_params, grid, spacing, mask, taper):
    """Fit and constrain a smooth local correction, then sample the raw image once."""
    fixed = registration_feature(prediction)
    moving = registration_feature(rigid)
    residual = optical_flow_tvl1(fixed, moving, attachment=18, tightness=.3,
                                 num_warp=5, num_iter=20, prefilter=True)
    residual = ndimage.gaussian_filter(residual, (0, 1.0, 1.0)) * taper
    magnitude = np.linalg.norm(residual, axis=0)
    residual *= np.minimum(1., 2.5 / np.maximum(magnitude, 1.e-6))
    field = rigid_offset(rigid_params, grid, spacing, residual)
    min_jacobian = jacobian_min(field, taper > 0)
    corrected = resample(raw, field)
    loss_before = float(np.sqrt(np.mean((fixed[mask] - moving[mask])**2)))
    loss_candidate = float(np.sqrt(np.mean((fixed[mask] - registration_feature(corrected)[mask])**2)))
    accepted = min_jacobian >= .25 and loss_candidate < .99 * loss_before
    log = {'accepted': bool(accepted), 'rigid_feature_rmse': loss_before,
           'candidate_feature_rmse': loss_candidate, 'candidate_min_jacobian': min_jacobian,
           'candidate_max_local_shift_pixels': float(np.linalg.norm(residual, axis=0).max())}
    if not accepted:
        return rigid, rigid_offset(rigid_params, grid, spacing), log
    return corrected, field, log


def run(input_dir, sequence, output_dir, iterations=5, model="mono"):
    """Estimate and save all correction passes using one moving run only."""
    input_dir, output_dir, sequence = map(Path, (input_dir, output_dir, sequence))
    if iterations < 1:
        raise ValueError('iterations must be at least 1')
    if output_dir.resolve() == input_dir.resolve():
        raise ValueError('Choose a separate output directory')
    fit = MODELS[model]
    input_hashes = {name: sha256(input_dir / name) for name in INPUT_FILES}
    bvals, _, tes, tr = load_protocol(input_dir, sequence)
    image = nib.load(input_dir / 'dwi.nii.gz')
    data = np.asarray(image.dataobj, dtype=np.float32)
    if data.shape != (128, 64, 1, len(bvals)) or not np.isfinite(data).all():
        raise ValueError('Expected finite single-slice DWI with shape (128, 64, 1, n_volumes)')
    slice_index = 0
    raw = data[:, :, slice_index, :].copy()
    anchor = int(np.flatnonzero(bvals == 0)[0])
    reference = raw[..., anchor]
    mask = tissue_mask(reference)
    registration_mask = ndimage.binary_dilation(mask, iterations=3)
    taper = np.clip(1. - ndimage.distance_transform_edt(~mask) / 5., 0., 1.)
    spacing = np.asarray(image.header.get_zooms()[:2], dtype=float)
    grid = np.indices(raw.shape[:2], dtype=float)
    parameters = np.zeros((len(bvals), 3))
    fields = np.zeros((len(bvals), 2, *raw.shape[:2]), dtype=np.float32)
    current = raw.copy()
    rigid_fallbacks = []
    for v, b in enumerate(bvals):
        if v != anchor:
            parameters[v], fallback = estimate_rigid(reference, raw[..., v], spacing, registration_mask)
            rigid_fallbacks.append(bool(fallback))
            fields[v] = rigid_offset(parameters[v], grid, spacing)
            current[..., v] = resample(raw[..., v], fields[v])
    initial = current.copy()
    stages = [initial]
    template_history = []
    rigid_history = []
    field_history = [fields.copy()]
    param_history = [parameters.copy()]
    diagnostics = []
    print(f'[{model}] Initial rigid registration to the first acquired b0 complete.', flush=True)
    for step in range(1, iterations + 1):
        fit_parameters = fit(current, bvals)
        predicted = synthesize(fit_parameters, bvals)
        template_history.append(predicted)
        rigid_stage = raw.copy()
        corrected = raw.copy()
        volumes = []
        for v, b in enumerate(bvals):
            if v == anchor:
                volumes.append({'volume': v, 'b_s_mm2': float(b), 'anchor': True})
                continue
            parameters[v], fallback = estimate_rigid(predicted[..., v], raw[..., v], spacing,
                                                     registration_mask, initial=parameters[v])
            rigid_field = rigid_offset(parameters[v], grid, spacing)
            rigid_stage[..., v] = resample(raw[..., v], rigid_field)
            corrected[..., v], fields[v], log = nonlinear_after_rigid(
                predicted[..., v], raw[..., v], rigid_stage[..., v], parameters[v],
                grid, spacing, registration_mask, taper)
            volumes.append({'volume': v, 'b_s_mm2': float(b), 'rigid_initial_fallback': fallback, **log})
        change = np.linalg.norm((fields - field_history[-1]) * spacing[None, :, None, None], axis=1)
        model_rmse = float(np.sqrt(np.mean((corrected[mask] - predicted[mask])**2)) /
                           np.sqrt(np.mean(predicted[mask]**2)))
        diagnostics.append({'iteration': step, 'nrmse_to_current_template': model_rmse,
                            'p95_field_update_mm': float(np.percentile(change[:, mask], 95)),
                            'accepted_local_volumes': [v['volume'] for v in volumes if v.get('accepted')],
                            'volumes': volumes})
        current = corrected
        stages.append(current)
        rigid_history.append(rigid_stage)
        field_history.append(fields.copy())
        param_history.append(parameters.copy())
        print(f'Iteration {step}: accepted local volumes {diagnostics[-1]["accepted_local_volumes"]}, '
              f'field update p95 {diagnostics[-1]["p95_field_update_mm"]:.3f} mm', flush=True)
    final_parameters = fit(current, bvals)
    final_prediction = synthesize(final_parameters, bvals)
    output_dir.mkdir(parents=True, exist_ok=True)
    for label, central in [('initial_rigid', initial), ('final_rigid_to_model', rigid_history[-1]),
                           ('corrected', current), ('synthetic', final_prediction)]:
        output = np.zeros_like(data) if label == 'synthetic' else data.copy()
        output[:, :, slice_index, :] = central
        path = output_dir / f'{label}.nii.gz'
        write_nifti(image, output, path, tr_seconds=tr)
        saved = nib.load(path)
        np.testing.assert_allclose(saved.affine, image.affine)
        np.testing.assert_array_equal(np.asarray(saved.dataobj), output)
        if label != 'synthetic':
            np.testing.assert_array_equal(central[..., anchor], reference)
    np.savez_compressed(output_dir / 'iterations.npz', bvals=bvals, te_ms=tes,
                        **final_parameters, mask=mask, spacing_mm=spacing,
                        stage_central_images=np.stack(stages), synthetic_targets=np.stack(template_history),
                        model_rigid_images=np.stack(rigid_history),
                        sample_offsets_pixels=np.stack(field_history), rigid_parameters=np.stack(param_history))
    for filename in ('bvals', 'bvecs'):
        shutil.copyfile(input_dir / filename, output_dir / filename)
    summary = {'b_values_s_mm2': bvals.tolist(), 'te_ms': tes.tolist(), 'tr_seconds': tr,
               'central_slice_zero_based': slice_index, 'anchor_volume': anchor, 'iterations': iterations,
               'first_rigid_fallbacks': rigid_fallbacks, 'iteration_diagnostics': diagnostics,
               'model': model, 'model_description': MODEL_DESCRIPTIONS[model],
               'sequence_sha256': sha256(sequence), 'input_sha256': input_hashes,
               'final_fraction_decay_at_zero': float(np.mean(final_parameters['slow_decay'][mask] <= 1.e-8)),
               'final_fraction_decay_at_upper_bound': float(np.mean(final_parameters['slow_decay'][mask] >= D_MAX - 1.e-8)),
               'corrected_file_sha256': sha256(output_dir / 'corrected.nii.gz')}
    if model == 'double':
        total = final_parameters['slow_amplitude'] + final_parameters['fast_amplitude']
        fraction = final_parameters['fast_amplitude'] / np.maximum(total, 1.e-8)
        summary['median_fitted_fast_amplitude_fraction'] = float(np.median(fraction[mask]))
        summary['fraction_voxels_with_active_fast_component'] = float(np.mean(fraction[mask] > .01))
    assert input_hashes == {name: sha256(input_dir / name) for name in INPUT_FILES}
    (output_dir / 'correction.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def evaluate(input_dir, output_dir, control_dir, scoring_pose_mm=None):
    """Evaluate saved motion estimates in the moving run's first-b0 coordinate system."""
    input_dir, output_dir, control_dir = map(Path, (input_dir, output_dir, control_dir))
    frozen = {p.name: sha256(p) for p in output_dir.iterdir() if p.is_file()}
    metadata = json.loads((output_dir / 'correction.json').read_text())
    assert metadata['corrected_file_sha256'] == frozen['corrected.nii.gz']
    assert all(sha256(input_dir / name) == digest for name, digest in metadata['input_sha256'].items())
    with np.load(output_dir / 'iterations.npz') as arrays:
        bvals, mask, spacing = (arrays[k] for k in ('bvals', 'mask', 'spacing_mm'))
        stages = arrays['stage_central_images']
        predictions = arrays['synthetic_targets']
        rigid = arrays['model_rigid_images']
        parameters = {k: arrays[k][mask] for k in ('slow_amplitude', 'slow_decay', 'fast_amplitude', 'fast_decay') if k in arrays}
    raw_img, control_img = (nib.load(p / 'dwi.nii.gz') for p in (input_dir, control_dir))
    np.testing.assert_allclose(raw_img.affine, control_img.affine)
    np.testing.assert_allclose(np.loadtxt(control_dir / 'bvals'), bvals)
    np.testing.assert_allclose(np.loadtxt(control_dir / 'bvecs'), np.loadtxt(input_dir / 'bvecs'))
    raw_data = np.asarray(raw_img.dataobj)
    control_data = np.asarray(control_img.dataobj)
    if raw_data.ndim != 4 or raw_data.shape[2] != 1 or control_data.shape != raw_data.shape:
        raise ValueError('Expected matching single-slice input and control DWI')
    raw = raw_data[:, :, 0, :]
    control = control_data[:, :, 0, :]
    anchor = metadata['anchor_volume']
    if scoring_pose_mm is None:
        _, pose = mi_translation(raw[..., anchor], control[..., anchor], spacing, mask)
        scoring_pose_mm = pose['forward_offset_mm']
    scoring_pose_mm = np.asarray(scoring_pose_mm, dtype=float)
    if scoring_pose_mm.shape != (2,) or not np.isfinite(scoring_pose_mm).all():
        raise ValueError('Expected one finite two-axis scoring translation in mm')
    field = np.broadcast_to((scoring_pose_mm / spacing)[:, None, None], (2, *mask.shape))
    # Use a single scoring transform for all b-values and all stages.
    posed = np.stack([resample(control[..., v], field) for v in range(len(bvals))], axis=-1)
    observed_stages = {'raw': raw, 'initial_rigid': stages[0]}
    for step, corrected in enumerate(stages[1:], start=1):
        observed_stages[f'iteration_{step}_rigid'] = rigid[step - 1]
        observed_stages[f'iteration_{step}_corrected'] = corrected
    scores = {}
    for key, observed in observed_stages.items():
        values = [metrics(posed[..., v], observed[..., v], mask) for v in range(len(bvals))]
        scores[key] = {'mean': {k: float(np.mean([d[k] for d in values])) for k in values[0]},
                       'by_volume': values}
    viz_dir = output_dir / 'evaluation'
    viz_dir.mkdir(exist_ok=True)
    from matplotlib import pyplot as plt

    last = len(stages) - 1
    v = int(np.argmin(np.abs(bvals - 500)))
    panels = [('Measured', raw), ('Initial rigid to b0', stages[0]),
              (f'Synthetic target, pass {last}', predictions[-1]),
              ('Rigid to synthetic', rigid[-1]), ('Rigid + nonlinear', stages[-1]),
              ('Control (scoring only)', posed)]
    fig, axes = plt.subplots(2, 3, figsize=(14, 6), layout='constrained')
    limit = np.percentile(posed[..., v], 99.5)
    for ax, (title, series) in zip(axes.flat, panels):
        ax.imshow(series[..., v].T, origin='lower', cmap='gray', vmin=0, vmax=limit)
        ax.set_title(title)
        ax.set_axis_off()
    fig.suptitle(f'all_motion: volume {v}, b = {bvals[v]:g} s/mm²')
    fig.savefig(viz_dir / 'b500_stages.png', dpi=145)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    for ax, volume, title in zip(axes, (None, v), ('All seven volumes', f'b = {bvals[v]:g} s/mm²')):
        def score(key):
            row = scores[key]['mean'] if volume is None else scores[key]['by_volume'][volume]
            return row['nrmse']
        for suffix, label, color in [('rigid', 'Rigid stage', 'C0'), ('corrected', 'After nonlinear stage', 'C1')]:
            values = [score('initial_rigid')] + [score(f'iteration_{i}_{suffix}') for i in range(1, last + 1)]
            ax.plot(range(last + 1), values, 'o-', label=label, color=color)
        ax.axhline(score('raw'), linestyle='--', color='0.45', label='Measured')
        ax.set(xlabel='Pass (0 = initial rigid)', ylabel='nRMSE vs pose-matched control', title=title)
        ax.set_xticks(range(last + 1))
    axes[0].legend()
    fig.savefig(viz_dir / 'iteration_scores.png', dpi=145)
    plt.close(fig)

    observed = stages[-1]
    b_dense = np.linspace(0, max(bvals), 161)
    model_dense = synthesize(parameters, b_dense)
    fig, ax = plt.subplots(figsize=(8, 4.4), layout='constrained')
    ax.scatter(bvals, observed[mask].mean(axis=0), label='Corrected measurements', color='C0')
    ax.plot(b_dense, model_dense.mean(axis=0), color='C1', label='Mean of fitted pixelwise curves')
    ax.set(xlabel='b (s/mm²)', ylabel='Signal (a.u.)', title=f"Final {metadata['model']} signal model in the anchor mask")
    ax.legend()
    fig.savefig(viz_dir / 'continuous_signal.png', dpi=145)
    plt.close(fig)

    assert frozen == {p.name: sha256(p) for p in output_dir.iterdir() if p.is_file()}
    report = {'shared_scoring_pose_offset_mm': scoring_pose_mm.tolist(),
              'description': 'Control used after correction. One b0-derived pose transform for all control b-values and all stages.',
              'scores': scores, 'corrected_file_sha256': frozen['corrected.nii.gz']}
    (viz_dir / 'evaluation.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--sequence', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--iterations', type=int, default=5)
    parser.add_argument('--model', choices=MODELS, default='mono')
    args = parser.parse_args()
    run(args.input_dir, args.sequence, args.output_dir, args.iterations, args.model)


if __name__ == '__main__':
    main()
