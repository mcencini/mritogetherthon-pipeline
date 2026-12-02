"""Within-run 2D DWI translation correction; control data is evaluation-only.

correct_case accepts exactly one acquisition directory, with no control input.
The first b0 of that acquisition defines the output pose. No rotation or local
warp is estimated. evaluate_frozen may read a control only after correction.
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import numpy as np
import nibabel as nib
from scipy import ndimage
from skimage.registration import phase_cross_correlation
from skimage.metrics import structural_similarity
import SimpleITK as sitk

CENTRAL_SLICE = 2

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

def metrics(reference, image, mask):
    fixed, moving = reference[mask], image[mask]
    rmse = np.sqrt(np.mean((fixed - moving) ** 2))
    nrmse = rmse / max(np.sqrt(np.mean(fixed ** 2)), 1e-8)
    correlation = float(np.corrcoef(fixed, moving)[0, 1])
    span = max(float(np.percentile(reference, 99.9) - reference.min()), 1e-8)
    _, ssim_map = structural_similarity(reference, image, data_range=span, full=True)
    return {'nrmse': float(nrmse), 'ncc': correlation, 'ssim': float(ssim_map[mask].mean()),
            'mean_signal_ratio': float(moving.mean() / max(fixed.mean(), 1e-8))}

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


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def correct_case(input_dir, output_dir):
    """Estimate corrections solely from this run's signals, b-table and geometry."""
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    image = nib.load(input_dir / 'dwi.nii.gz')
    data = np.asarray(image.dataobj)
    bvals = np.atleast_1d(np.loadtxt(input_dir / 'bvals'))
    bvecs = np.loadtxt(input_dir / 'bvecs')
    if data.shape != (128,64,5,len(bvals)) or not np.isfinite(data).all():
        raise ValueError('Expected finite Day 2 data with shape (128,64,5,n_volumes)')
    if bvecs.shape != (3,len(bvals)):
        raise ValueError('Expected 3 x n_volumes b-vectors')
    zeros = np.flatnonzero(np.isclose(bvals,0))
    if len(zeros) == 0:
        raise ValueError('A b0 in this acquisition is required')
    anchor = int(zeros[0])
    central = data[:,:,CENTRAL_SLICE,:]
    fixed = central[...,anchor]
    # All estimation inputs, including the mask, belong to this run.
    mask = tissue_mask(fixed)
    spacing = np.asarray(image.header.get_zooms()[:2],float)
    corrected = data.copy()
    diagnostics = []
    for v in range(len(bvals)):
        if v == anchor:
            result = central[...,v].copy()
            info = {'forward_offset_mm':[0.,0.], 'fallback_to_pcc':False,
                    'optimizer_stop':'anchor copied exactly; no transform estimated'}
        else:
            result, info = mi_translation(fixed,central[...,v],spacing,mask)
        corrected[:,:,CENTRAL_SLICE,v] = result
        diagnostics.append({'volume':v,'b_s_mm2':float(bvals[v]),**info})
    output_dir.mkdir(parents=True,exist_ok=True)
    write_nifti(image,corrected,output_dir/'dwi.nii.gz')
    for filename in ('bvals','bvecs'):
        shutil.copyfile(input_dir/filename,output_dir/filename)
    nib.save(nib.Nifti1Image(mask.astype(np.uint8),image.affine),output_dir/'registration_mask.nii.gz')
    record = {'method':'within-run Mattes MI translation; first b0 reference',
              'uses_external_control':False,'reference_input':str(input_dir/'dwi.nii.gz'),
              'reference_volume':anchor,'corrected_slice_zero_based':CENTRAL_SLICE,
              'registration_mask_source':'this run reference volume only',
              'shape_xyzt':list(data.shape),'b_values':bvals.tolist(),
              'input_sha256':{f:sha256(input_dir/f) for f in ('dwi.nii.gz','bvals','bvecs')},
              'input_header_tr_s':float(image.header.get_zooms()[3]),'output_header_tr_s':8.,
              'transforms':diagnostics,
              'limitations':['Translation only, no rotation/non-rigid/through-plane correction.',
                             'Output pose is this run first b0 pose, not a known no-motion pose.',
                             'Only central phantom slice is processed; other planes unchanged.',
                             'Within-readout artifacts and local kicks may remain.']}
    saved=nib.load(output_dir/'dwi.nii.gz'); actual=np.asarray(saved.dataobj)
    np.testing.assert_array_equal(actual[:,:,CENTRAL_SLICE,anchor],fixed)
    np.testing.assert_array_equal(actual[:,:,[0,1,3,4],:],data[:,:,[0,1,3,4],:])
    np.testing.assert_allclose(saved.affine,image.affine)
    assert actual.shape==data.shape and np.isfinite(actual).all()
    assert all(sha256(input_dir/f)==digest for f,digest in record['input_sha256'].items())
    record['output_sha256']=sha256(output_dir/'dwi.nii.gz')
    (output_dir/'motion_correction.json').write_text(json.dumps(record,indent=2)+'\n')
    print('Corrected using this run only:',input_dir.name, '->',output_dir,flush=True)
    return record


def evaluate_frozen(control_dir, case_dir, corrected_dir, output_dir):
    """Read-only evaluation of already frozen corrections against a control.

    A single nuisance translation matches control pose to the case anchor for
    evaluation only. This translation is identical for all control b-values.
    Corrected outputs are never transformed, re-estimated or changed here.
    """
    control_dir,case_dir,corrected_dir,output_dir=map(Path,(control_dir,case_dir,corrected_dir,output_dir))
    frozen={p.name:sha256(p) for p in corrected_dir.iterdir() if p.is_file()}
    record=json.loads((corrected_dir/'motion_correction.json').read_text())
    assert not record['uses_external_control']
    assert frozen['dwi.nii.gz']==record['output_sha256']
    original_img=nib.load(case_dir/'dwi.nii.gz'); control_img=nib.load(control_dir/'dwi.nii.gz')
    original=np.asarray(original_img.dataobj)[:,:,CENTRAL_SLICE,:]
    corrected=np.asarray(nib.load(corrected_dir/'dwi.nii.gz').dataobj)[:,:,CENTRAL_SLICE,:]
    control=np.asarray(control_img.dataobj)[:,:,CENTRAL_SLICE,:]
    bvals=np.loadtxt(case_dir/'bvals')
    np.testing.assert_array_equal(bvals,np.loadtxt(control_dir/'bvals'))
    np.testing.assert_array_equal(np.loadtxt(case_dir/'bvecs'),np.loadtxt(control_dir/'bvecs'))
    np.testing.assert_allclose(original_img.affine,control_img.affine)
    mask=np.asarray(nib.load(corrected_dir/'registration_mask.nii.gz').dataobj)>0
    spacing=np.asarray(original_img.header.get_zooms()[:2],float)
    anchor=record['reference_volume']
    _,pose=mi_translation(original[...,anchor],control[...,anchor],spacing,mask)
    field=np.broadcast_to((np.asarray(pose['forward_offset_mm'])/spacing)[:,None,None],(2,)+mask.shape)
    posed_control=np.stack([resample(control[...,v],field) for v in range(control.shape[-1])],axis=-1)
    def describe(reference,local_mask):
        result={}
        for name,signals in [('before',original),('after',corrected)]:
            values=[metrics(reference[...,v],signals[...,v],local_mask) for v in range(len(bvals))]
            adc=apparent_adc(signals,bvals,local_mask)
            target=apparent_adc(reference,bvals,local_mask)
            result[name]={'by_volume':values,'mean':{k:float(np.mean([d[k] for d in values])) for k in values[0]},
                          'apparent_adc_control_rmse_mm2_s':float(np.sqrt(np.mean((adc[local_mask]-target[local_mask])**2)))}
        return result
    report={'case':case_dir.name,'corrected_output_sha256':frozen['dwi.nii.gz'],
            'control_used_for':'evaluation only, after correction was frozen',
            'pose_matched_evaluation':describe(posed_control,mask),
            'pose_matching_translation':pose,
            'native_coordinate_evaluation':describe(control,tissue_mask(control[...,anchor])),
            'interpretation':['Pose matching moves the control once to the case first-b0 pose, only for scoring.',
                              'Native coordinate scores include the arbitrary first-b0 pose offset.',
                              'No per-DWI registration, tuning or model selection against the control.',
                              'ADC scores compare an apparent log-linear proxy, not physical ADC ground truth.']}
    from matplotlib import pyplot as plt
    output_dir.mkdir(parents=True,exist_ok=True)
    v=3; limit=np.percentile(posed_control[...,v],99.5)
    fig,axes=plt.subplots(1,4,figsize=(15,4))
    for ax,title,pixels in zip(axes,['Control in anchor pose (evaluation only)','Before','Within-run translation','After minus posed control'],
                              [posed_control[...,v],original[...,v],corrected[...,v],corrected[...,v]-posed_control[...,v]]):
        residual='minus' in title
        kwargs={'cmap':'RdBu_r','vmin':-limit*.3,'vmax':limit*.3} if residual else {'cmap':'gray','vmin':0,'vmax':limit}
        im=ax.imshow(pixels.T,origin='lower',**kwargs); ax.set_title(title,fontsize=10); ax.axis('off')
        if residual: fig.colorbar(im,ax=ax,fraction=.046)
    fig.suptitle(case_dir.name+'; volume 3, b=500'); fig.tight_layout()
    fig.savefig(output_dir/'b500_evaluation.png',dpi=140,bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,metric in zip(axes,['nrmse','ssim']):
        for key in ['before','after']:
            ax.plot(range(len(bvals)),[d[metric] for d in report['pose_matched_evaluation'][key]['by_volume']],'o-',label=key)
        ax.set(xlabel='Volume index (0-based)',ylabel=metric,title='Frozen outputs vs pose-matched control');ax.legend()
    fig.tight_layout();fig.savefig(output_dir/'volume_metrics.png',dpi=140);plt.close(fig)
    assert frozen=={p.name:sha256(p) for p in corrected_dir.iterdir() if p.is_file()}
    report['frozen_outputs_unchanged_after_evaluation']=True
    (output_dir/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Evaluated frozen output:',case_dir.name,flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir',type=Path,required=True,help='One moving case directory only')
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    correct_case(args.input_dir,args.output_dir)
