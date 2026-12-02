"""Simulation evaluation performed only after the selective pass is saved."""
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from iterative_day2_moco import CENTRAL_SLICE, metrics, mi_translation, resample, sha256


def score_case(case, control, output):
    case, control, output = map(Path, (case, control, output))
    decision = json.loads((output / 'decision.json').read_text())
    frozen = decision['frozen_nifti_sha256']
    assert frozen == {name: sha256(output / name) for name in frozen}
    assert decision['input_sha256'] == {name: sha256(case / name) for name in decision['input_sha256']}
    assert np.array_equal(decision['bvals'], np.loadtxt(control / 'bvals'))
    raw = nib.load(case / 'dwi.nii.gz')
    truth = nib.load(control / 'dwi.nii.gz')
    np.testing.assert_allclose(raw.affine, truth.affine)

    def central(image):
        return np.asarray(image.dataobj)[:, :, CENTRAL_SLICE, :]

    original = central(raw)
    reference = central(truth)
    with np.load(output / 'screening_maps.npz') as maps:
        mask, spacing = maps['mask'], maps['spacing_mm']
    anchor = decision['anchor_volume']
    _, pose = mi_translation(original[..., anchor], reference[..., anchor], spacing, mask)
    field = np.broadcast_to((np.asarray(pose['forward_offset_mm']) / spacing)[:, None, None],
                            (2, *mask.shape))
    reference = np.stack([resample(reference[..., v], field) for v in range(original.shape[-1])], axis=-1)
    scores = {}
    for stage, pixels in [('raw', original)] + [(Path(name).name.split('.')[0], central(nib.load(output / name)))
                                                for name in frozen]:
        values = [metrics(reference[..., v], pixels[..., v], mask) for v in range(original.shape[-1])]
        scores[stage] = {'mean_nrmse': float(np.mean([p['nrmse'] for p in values])), 'by_volume': values}
    assert frozen == {name: sha256(output / name) for name in frozen}
    report = {'case': case.name, 'scores': scores, 'control_pose_offset_mm': pose['forward_offset_mm'],
              'verified_saved_nifti_unchanged': True}
    (output / 'simulation_evaluation.json').write_text(json.dumps(report, indent=2) + '\n')
    return report
