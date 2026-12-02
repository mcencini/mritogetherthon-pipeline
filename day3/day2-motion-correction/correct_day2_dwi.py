"""LEGACY REFERENCE-ASSISTED EXPERIMENT; not the no-control main method.
Use correct_day2_dwi_independent.py for within-run correction.

2D central-slice correction of the team's Day 2 reconstructed DWI.

Primary experiment: matched-volume, matched-b flow_only reference assistance.
Comparator: translation-only Mattes mutual information to the flow_only b0 only.
The flow-only control is preserved, and other spatial slices remain unchanged.
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess

import numpy as np
import nibabel as nib
from scipy import ndimage
from skimage.registration import phase_cross_correlation, optical_flow_tvl1
from skimage.metrics import structural_similarity
import SimpleITK as sitk

CASES = ('flow_only', 'flow_breathing', 'all_motion')
CENTRAL_SLICE = 2


def fetch_inputs(team, refresh=True):
    """Import missing binary files from Git without checking out the dirty main."""
    team = Path(team)
    if refresh:
        subprocess.run(['git', '-C', str(team), 'fetch', 'origin', 'main'], check=True)
    sha = subprocess.check_output(['git', '-C', str(team), 'rev-parse', 'origin/main'], text=True).strip()
    imported = []
    for case in CASES:
        for name in ('dwi.nii.gz', 'bvals', 'bvecs', 'reconstruction.json'):
            relative = f'day2/reconstruction/outputs/{case}/{name}'
            result = subprocess.run(['git', '-C', str(team), 'show', f'{sha}:{relative}'], capture_output=True)
            if result.returncode:
                if name == 'reconstruction.json':
                    continue
                raise FileNotFoundError(relative)
            path = team / relative
            if path.exists() and path.read_bytes() != result.stdout:
                raise FileExistsError(f'Existing input differs from {sha}: {path}')
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_bytes(result.stdout)
            imported.append({'path': relative, 'bytes': len(result.stdout),
                             'sha256': hashlib.sha256(result.stdout).hexdigest()})
    return {'repository': 'qiyuan04/mritogetherthon-pipeline', 'commit': sha, 'files': imported}


def reg_image(image):
    image = ndimage.gaussian_filter(np.asarray(image, np.float32), 0.6)
    background = np.percentile(image, 5)
    scale = max(float(np.percentile(image, 99.5) - background), 1e-8)
    return np.maximum(image - background, 0) / scale


def tissue_mask(reference):
    image = ndimage.gaussian_filter(reference, 0.7)
    mask = image > 0.15 * np.percentile(reference, 99.5)
    labels, _ = ndimage.label(mask)
    counts = np.bincount(labels.ravel()); counts[0] = 0
    mask = ndimage.binary_fill_holes(labels == np.argmax(counts))
    return ndimage.binary_erosion(mask)


def resample(image, forward_pixels):
    if np.max(np.abs(forward_pixels)) < 1e-12:
        return image.copy()
    coords = np.indices(image.shape, dtype=float) + forward_pixels
    return np.maximum(ndimage.map_coordinates(image, coords, order=3,
                      mode='constant', cval=0, prefilter=True), 0)


def folding_fraction(field, mask):
    dxx, dxy = np.gradient(field[0])
    dyx, dyy = np.gradient(field[1])
    determinant = (1 + dxx) * (1 + dyy) - dxy * dyx
    return float(np.mean(determinant[mask] <= 0))


def image_score(fixed, moving, mask):
    return float(np.sqrt(np.mean((reg_image(fixed) - reg_image(moving))[mask] ** 2)))


def metrics(reference, image, mask):
    fixed, moving = reference[mask], image[mask]
    rmse = np.sqrt(np.mean((fixed - moving) ** 2))
    nrmse = rmse / max(np.sqrt(np.mean(fixed ** 2)), 1e-8)
    correlation = float(np.corrcoef(fixed, moving)[0, 1])
    span = max(float(np.percentile(reference, 99.9) - reference.min()), 1e-8)
    _, ssim_map = structural_similarity(reference, image, data_range=span, full=True)
    return {'nrmse': float(nrmse), 'ncc': correlation, 'ssim': float(ssim_map[mask].mean()),
            'mean_signal_ratio': float(moving.mean() / max(fixed.mean(), 1e-8))}


def paired_correction(moving, reference, mask):
    rigid = np.empty_like(moving)
    final = np.empty_like(moving)
    shifts = np.zeros((moving.shape[-1], 2))
    fields = np.zeros((moving.shape[-1], 2) + moving.shape[:2], np.float32)
    scores = []
    for v in range(moving.shape[-1]):
        shifts[v] = phase_cross_correlation(reg_image(reference[..., v]), reg_image(moving[..., v]),
                         normalization=None, upsample_factor=40)[0]
        fields[v] = -shifts[v, :, None, None]
        rigid[..., v] = resample(moving[..., v], fields[v])
        scores.append(image_score(reference[..., v], rigid[..., v], mask))
    scores = np.asarray(scores)
    median = np.median(scores)
    threshold = float(max(median + 3 * 1.4826 * np.median(np.abs(scores - median)), 1e-6))
    candidates = np.flatnonzero(scores > threshold).tolist()
    final[:] = rigid
    accepted, diagnostics = [], []
    for v in candidates:
        residual = optical_flow_tvl1(reg_image(reference[..., v]), reg_image(rigid[..., v]),
                     attachment=15, tightness=0.3, num_warp=5, num_iter=20, prefilter=True)
        total = residual - shifts[v, :, None, None]
        candidate = resample(moving[..., v], total)
        score = image_score(reference[..., v], candidate, mask)
        folds = folding_fraction(total, mask)
        apply = score < 0.95 * scores[v] and folds == 0
        diagnostics.append({'volume': v, 'rigid_score': float(scores[v]), 'candidate_score': score,
                            'fold_fraction': folds, 'accepted': bool(apply)})
        if apply:
            final[..., v] = candidate
            fields[v] = total
            accepted.append(v)
    return {'rigid': rigid, 'corrected': final, 'alignment_shifts_pixels': shifts,
            'forward_fields_pixels': fields, 'scores': scores, 'threshold': threshold,
            'candidate_volumes': candidates, 'nonrigid_volumes': accepted, 'diagnostics': diagnostics}


def mi_translation(fixed, moving, spacing, mask):
    """Registration uses one b0 image; matched-b targets never enter this fit."""
    a, b = reg_image(fixed), reg_image(moving)
    initial_shift = phase_cross_correlation(a, b, normalization=None, upsample_factor=20)[0]
    fixed_itk = sitk.GetImageFromArray(a.T)
    moving_itk = sitk.GetImageFromArray(b.T)
    mask_itk = sitk.GetImageFromArray(mask.T.astype(np.uint8))
    for image in (fixed_itk, moving_itk, mask_itk):
        image.SetSpacing(tuple(float(x) for x in spacing))
    transform = sitk.TranslationTransform(2)
    transform.SetOffset(tuple((-initial_shift * spacing).tolist()))
    registration = sitk.ImageRegistrationMethod()
    registration.SetNumberOfThreads(1)
    registration.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    registration.SetMetricFixedMask(mask_itk)
    registration.SetMetricSamplingStrategy(registration.NONE)
    registration.SetInterpolator(sitk.sitkLinear)
    registration.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=0.005,
                       numberOfIterations=200, gradientMagnitudeTolerance=1e-7)
    registration.SetOptimizerScalesFromPhysicalShift()
    registration.SetShrinkFactorsPerLevel([2, 1])
    registration.SetSmoothingSigmasPerLevel([1.0, 0.0])
    registration.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    registration.SetInitialTransform(transform)
    fitted = registration.Execute(fixed_itk, moving_itk)
    offset = np.asarray(fitted.GetParameters(), float)
    fallback = not np.isfinite(offset).all() or np.linalg.norm(offset) > 15
    if fallback:
        offset = -initial_shift * spacing
    corrected = resample(moving, np.broadcast_to((offset / spacing)[:, None, None], (2,) + moving.shape))
    return corrected, {'forward_offset_mm': offset.tolist(), 'fallback_to_pcc': bool(fallback),
                       'metric_value': float(registration.GetMetricValue()),
                       'optimizer_stop': registration.GetOptimizerStopConditionDescription()}


def apparent_adc(images, bvals, mask):
    design = np.column_stack([np.ones(len(bvals)), -bvals])
    estimates = np.linalg.lstsq(design, np.log(np.maximum(images[mask].T, 1e-6)), rcond=None)[0]
    result = np.full(mask.shape, np.nan)
    result[mask] = estimates[1]
    return result


def write_nifti(template, data, path, tr_seconds=8.0):
    header = template.header.copy()
    header.set_data_dtype(np.float32)
    image = nib.Nifti1Image(np.asarray(data, np.float32), template.affine, header)
    image.set_qform(template.affine, code=int(template.header['qform_code']))
    image.set_sform(template.affine, code=int(template.header['sform_code']))
    if data.ndim == 4:
        image.header.set_zooms(tuple(template.header.get_zooms()[:3]) + (tr_seconds,))
        image.header.set_xyzt_units('mm', 'sec')
    nib.save(image, path)


def run(input_root, output_root, source=None):
    input_root, output_root = Path(input_root), Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    loaded = {}
    for case in CASES:
        image = nib.load(input_root / case / 'dwi.nii.gz')
        data = np.asarray(image.dataobj)
        bvals = np.loadtxt(input_root / case / 'bvals')
        bvecs = np.loadtxt(input_root / case / 'bvecs')
        assert data.shape == (128, 64, 5, 7) and np.isfinite(data).all()
        assert bvecs.shape == (3, 7)
        loaded[case] = {'image': image, 'data': data.copy(), 'bvals': bvals, 'bvecs': bvecs}
    baseline = loaded['flow_only']
    bvals = baseline['bvals']
    spacing = np.asarray(baseline['image'].header.get_zooms()[:2], float)
    for value in loaded.values():
        np.testing.assert_allclose(value['bvals'], bvals)
        np.testing.assert_allclose(value['image'].affine, baseline['image'].affine)
        np.testing.assert_allclose(value['bvecs'], baseline['bvecs'])
    reference = baseline['data'][:, :, CENTRAL_SLICE, :]
    mask = tissue_mask(reference[..., 0])
    adc_reference = apparent_adc(reference, bvals, mask)
    summary = {'source': source, 'shape_xyzt': list(baseline['data'].shape), 'b_values': bvals.tolist(),
      'corrected_slice_zero_based': CENTRAL_SLICE, 'mask_voxels': int(mask.sum()),
      'reference_assisted_method': 'Matched-volume matched-b flow_only references; PCC translation then residual-gated TV-L1.',
      'b0_only_comparator': 'Mattes mutual information translation to flow_only volume 0 only; no matched DWI used for estimation.',
      'tr_seconds_written': 8.0, 'cases': {},
      'limitations': ['Only central slice 2 contains meaningful phantom anatomy; other slices are copied unchanged.',
        'Primary method requires a matched no-bulk-motion control for every volume and is reference-assisted.',
        'flow_only retains physiological blood flow; it is a control, not physical ADC ground truth.',
        'Acquisition-time motion can cause blur/ghosts/signal loss that image registration cannot undo.',
        'Only in-plane translations/deformations are modelled; this is not slice-to-volume correction.',
        'Input motion-case headers have TR=1 s, while sequence/documentation specify 8 s; output headers record 8 s.']}
    all_results = {}
    for case, bundle in loaded.items():
        print('Correcting', case, flush=True)
        moving = bundle['data'][:, :, CENTRAL_SLICE, :]
        paired = paired_correction(moving, reference, mask)
        mi = np.empty_like(moving)
        mi_diagnostics = []
        for v in range(moving.shape[-1]):
            if case == 'flow_only':
                # Negative-control diagnostic only: never deform the no-motion input.
                _, diagnostic = mi_translation(reference[..., 0], moving[..., v], spacing, mask)
                mi[..., v] = moving[..., v]
            else:
                mi[..., v], diagnostic = mi_translation(reference[..., 0], moving[..., v], spacing, mask)
            mi_diagnostics.append(diagnostic)
        methods = {'before': moving, 'paired_rigid': paired['rigid'],
                   'paired_hybrid': paired['corrected'], 'b0_MI_rigid': mi}
        case_summary = {'input_header_tr_seconds': float(bundle['image'].header.get_zooms()[3]),
                        'alignment_shifts_pixels': paired['alignment_shifts_pixels'].tolist(),
                        'forward_translation_mm': (-paired['alignment_shifts_pixels'] * spacing).tolist(),
                        'residual_scores': paired['scores'].tolist(), 'residual_threshold': paired['threshold'],
                        'nonrigid_candidates': paired['candidate_volumes'], 'nonrigid_applied': paired['nonrigid_volumes'],
                        'nonrigid_diagnostics': paired['diagnostics'], 'b0_MI_diagnostics': mi_diagnostics,
                        'metrics': {}, 'adc_control_agreement': {}}
        adc_maps = {}
        for method, corrected in methods.items():
            values = [metrics(reference[..., v], corrected[..., v], mask) for v in range(7)]
            case_summary['metrics'][method] = {'by_volume': values,
                'mean': {key: float(np.mean([x[key] for x in values])) for key in values[0]}}
            adc = apparent_adc(corrected, bvals, mask)
            adc_maps[method] = adc
            case_summary['adc_control_agreement'][method] = {
                'rmse_mm2_s': float(np.sqrt(np.mean((adc[mask] - adc_reference[mask]) ** 2))),
                'negative_adc_voxels': int(np.sum(adc[mask] < 0))}
        for directory, corrected in [('paired_reference', paired['corrected']), ('b0_only_MI', mi)]:
            out = output_root / directory / case
            out.mkdir(parents=True, exist_ok=True)
            full = bundle['data'].copy(); full[:, :, CENTRAL_SLICE, :] = corrected
            write_nifti(bundle['image'], full, out / 'dwi.nii.gz')
            for name in ['bvals', 'bvecs']:
                shutil.copyfile(input_root / case / name, out / name)
            (out / 'motion_correction.json').write_text(json.dumps(case_summary, indent=2) + '\n')
            saved = nib.load(out / 'dwi.nii.gz')
            np.testing.assert_allclose(saved.affine, bundle['image'].affine)
            assert saved.shape == bundle['data'].shape and np.isfinite(saved.get_fdata()).all()
            np.testing.assert_array_equal(np.asarray(saved.dataobj)[:, :, [0, 1, 3, 4], :], bundle['data'][:, :, [0, 1, 3, 4], :])
            if case == 'flow_only':
                np.testing.assert_array_equal(np.asarray(saved.dataobj), bundle['data'])
            if directory == 'paired_reference':
                rigid_full = bundle['data'].copy(); rigid_full[:, :, CENTRAL_SLICE, :] = paired['rigid']
                write_nifti(bundle['image'], rigid_full, out / 'dwi_rigid_only.nii.gz')
                np.savez_compressed(out / 'motion_fields.npz', alignment_shifts_pixels=paired['alignment_shifts_pixels'],
                    forward_fields_pixels=paired['forward_fields_pixels'], pixel_size_mm=spacing,
                    selected_nonrigid_volumes=paired['nonrigid_volumes'])
        summary['cases'][case] = case_summary
        all_results[case] = {'moving': moving, 'paired': paired, 'mi': mi, 'adc': adc_maps}
    from matplotlib import pyplot as plt
    figures = []
    def save(fig, name):
        fig.tight_layout(); fig.savefig(output_root / name, dpi=140, bbox_inches='tight'); plt.close(fig); figures.append(name)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    v = 3
    vmax = np.percentile(reference[..., v], 99.5)
    for row, case in enumerate(CASES[1:]):
        result = all_results[case]
        for col, (title, image) in enumerate([('matched flow-only reference', reference[..., v]),
              ('before', result['moving'][..., v]), ('paired rigid', result['paired']['rigid'][..., v]),
              ('paired rigid + gated non-rigid', result['paired']['corrected'][..., v])]):
            axes[row, col].imshow(image.T, origin='lower', cmap='gray', vmin=0, vmax=vmax)
            axes[row, col].set_title(f'{case}\n{title}; b=500'); axes[row, col].axis('off')
    save(fig, '01_b500_before_after.png')
    fig, axes = plt.subplots(2, 1, figsize=(11, 7))
    for case in CASES[1:]:
        translations = np.asarray(summary['cases'][case]['forward_translation_mm'])
        axes[0].plot(range(7), translations[:, 1], 'o-', label=case)
        axes[1].plot(range(7), summary['cases'][case]['residual_scores'], 'o-', label=case)
        axes[1].axhline(summary['cases'][case]['residual_threshold'], linestyle='--', alpha=.5)
    axes[0].set(ylabel='forward y translation (mm)', title='Paired-reference translation estimates')
    axes[1].set(xlabel='volume index (0-based)', ylabel='image residual after rigid', title='Image-only residual gate; dashed = threshold')
    for ax in axes: ax.legend()
    save(fig, '02_translations_and_gate.png')
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    labels = ['before', 'paired_rigid', 'paired_hybrid', 'b0_MI_rigid']
    for ax, metric in zip(axes, ['nrmse', 'ssim']):
        x = np.arange(2)
        for j, label in enumerate(labels):
            values = [summary['cases'][case]['metrics'][label]['mean'][metric] for case in CASES[1:]]
            ax.bar(x + (j - 1.5) * .18, values, width=.18, label=label)
        ax.set_xticks(x, CASES[1:]); ax.set_ylabel(metric); ax.set_title('Agreement with matched flow-only control'); ax.legend(fontsize=8)
    save(fig, '03_control_agreement.png')
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    result = all_results['all_motion']
    limit = np.percentile(np.abs(result['moving'][..., v] - reference[..., v]), 99)
    for ax, (label, image) in zip(axes, [('before', result['moving']), ('paired rigid', result['paired']['rigid']), ('paired hybrid', result['paired']['corrected'])]):
        im = ax.imshow((image[..., v] - reference[..., v]).T, origin='lower', cmap='RdBu_r', vmin=-limit, vmax=limit)
        ax.set_title(f'all_motion, b=500\n{label} minus control'); ax.axis('off'); fig.colorbar(im, ax=ax, fraction=.046)
    save(fig, '04_b500_residuals.png')
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    differences = [(all_results[case]['adc'][method] - adc_reference) * 1000 for case in CASES[1:] for method in ['before', 'paired_hybrid']]
    limit = max(float(np.nanpercentile(np.abs(np.stack(differences)), 98)), 1e-6)
    for ax, difference, title in zip(axes.flat, differences, ['breathing before', 'breathing corrected', 'all-motion before', 'all-motion corrected']):
        im = ax.imshow(np.ma.masked_invalid(difference.T), origin='lower', cmap='coolwarm', vmin=-limit, vmax=limit)
        ax.set_title(title + '\nADC minus control (10^-3 mm²/s)'); ax.axis('off'); fig.colorbar(im, ax=ax, fraction=.046)
    save(fig, '05_apparent_adc_control_differences.png')
    summary['figures'] = figures
    (output_root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), baseline['image'].affine), output_root / 'evaluation_mask_2d.nii.gz')
    print('Saved and verified:', output_root, flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--team-dir', type=Path, default=Path.home() / 'team')
    parser.add_argument('--input-root', type=Path)
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--fetch-inputs', action='store_true')
    args = parser.parse_args()
    provenance = fetch_inputs(args.team_dir) if args.fetch_inputs else None
    result = run(args.input_root or args.team_dir / 'day2/reconstruction/outputs',
                 args.output_root or args.team_dir / 'day3/results/day2_dwi_motion_correction', provenance)
    print(json.dumps({case: value['metrics']['paired_hybrid']['mean'] for case, value in result['cases'].items()}, indent=2))
