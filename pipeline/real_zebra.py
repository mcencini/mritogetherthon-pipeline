"""Motion-correct and analyse the organiser's preprocessed multi-echo placenta scan."""
import argparse, glob, json, os, re, sys
from pathlib import Path
import numpy as np
import nibabel as nib
import scipy as sp
from scipy import ndimage
from scipy.special import i0e
from skimage.registration import phase_cross_correlation
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser()
p.add_argument('--team',type=Path,required=True);p.add_argument('--input',type=Path,required=True)
p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,default=4)
p.add_argument('--qc-protocol',type=Path);p.add_argument('--max-fit-voxels',type=int,default=0)
p.add_argument('--max-shift-voxels',type=float,default=2.0)
a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
if a.max_fit_voxels<0 or a.threads<1 or a.max_shift_voxels<=0: p.error('invalid analysis settings')
sys.path.insert(0,str(a.team/'day4/qc-segmentation'))
sys.path.insert(0,str(a.team/'day3/process-055T'))
from qc_helpers import write_bids, direction_average
from helpers import make_objective
from real_qc import qc_and_segment, _read_workshop_bids

# Load only the scan and protocol; the expert placenta mask is not used.
hits=sorted(a.input.rglob('grad_echo*.txt'))
if len(hits)!=1:raise ValueError(f'Expected exactly one grad_echo*.txt under {a.input}; got {len(hits)}')
grad=np.loadtxt(hits[0]); folders={}
for folder in a.input.rglob('*'):
 if folder.is_dir():
  m=re.search(r'zebr\w*?_g\d+_(\d+)_cor',folder.name)
  if m:
   b=int(m.group(1)); files=sorted(folder.glob('*.nii'))+sorted(folder.glob('*.nii.gz'))
   if b in folders or len(files)!=1: raise ValueError(f'Ambiguous or missing image series for b={b}: {folder}')
   folders[b]=files[0]
order=list(dict.fromkeys(grad[:,3].astype(int)))
volumes=[];ref_shape=None;affine=None
for b in order:
 if b not in folders:raise ValueError(f'Missing b={b} image series under {a.input}')
 image=nib.load(str(folders[b]));v=np.asarray(image.dataobj,dtype=np.float32)
 if v.ndim==3:v=v[...,None]
 expected=np.count_nonzero(grad[:,3].astype(int)==b)
 if v.ndim!=4 or v.shape[-1]!=expected:raise ValueError(f'Volume count mismatch for b={b}')
 if affine is None:affine=image.affine;ref_shape=v.shape[:3]
 elif v.shape[:3]!=ref_shape or not np.allclose(image.affine,affine):raise ValueError('All real scan volumes must share a grid and affine')
 volumes.append(v)
data=np.concatenate(volumes,axis=-1)
grad=np.concatenate([grad[grad[:,3].astype(int)==b] for b in order])
if not np.isfinite(data).all():raise ValueError('Real scan contains nonfinite voxels')
print(f'Loaded preprocessed real placenta scan {data.shape}',flush=True)

# Translation-only registration compares like b/TE shells, avoiding direct
# registration between widely different diffusion/echo contrasts. The scan was
# already preprocessed; reject large shifts or shifts that worsen correlation.
corrected=data.copy(); shifts=[]
shells=np.unique(grad[:,3:5],axis=0)
for b,te in shells:
 ids=np.flatnonzero((grad[:,3]==b)&np.isclose(grad[:,4],te))
 fixed=ndimage.gaussian_filter(data[...,ids[0]],1.0)
 for j in ids:
  shift=np.zeros(3);accepted=False;before=after=None
  if j!=ids[0]:
   moving=ndimage.gaussian_filter(data[...,j],1.0)
   shift=np.asarray(phase_cross_correlation(fixed,moving,upsample_factor=5,normalization=None)[0],float)
   region=fixed>0.1*np.percentile(fixed,99)
   def correlation(x,y):
    x=x[region];y=y[region];x=x-x.mean();y=y-y.mean(); den=np.linalg.norm(x)*np.linalg.norm(y)
    return float(np.dot(x,y)/den) if den>0 else 0.
   before=correlation(fixed,moving)
   if np.isfinite(shift).all() and np.max(np.abs(shift))<=a.max_shift_voxels:
    trial=ndimage.shift(moving,shift,order=1,mode='constant',cval=0,prefilter=False)
    after=correlation(fixed,trial)
    if after>before+1e-4:
     corrected[...,j]=ndimage.shift(data[...,j],shift,order=1,mode='constant',cval=0,prefilter=False)
     accepted=True
  shifts.append({'input_volume':int(j),'b_s_mm2':float(b),'te_ms':float(te),'reference_input_volume':int(ids[0]),
                 'estimated_shift_voxels':shift.tolist(),'applied':accepted,'correlation_before':before,'correlation_after':after})
shifts.sort(key=lambda row:row['input_volume'])
(a.out/'motion_shifts.json').write_text(json.dumps({'method':'within-(b,TE)-shell 3D translation by phase correlation',
 'max_shift_voxels':a.max_shift_voxels,'steps':shifts,'note':'Already preprocessed scan; no deformation, rotation or ground-truth validation. Correlation-based safeguard is not proof of improvement.'},indent=2)+'\n')
nib.save(nib.Nifti1Image(corrected,affine),a.out/'motion_corrected_dwi.nii.gz')
fig,axs=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
sh=np.array([r['estimated_shift_voxels'] for r in shifts]);
for k in range(3):axs[0].plot(sh[:,k],label=f'axis {k}')
axs[0].axhline(a.max_shift_voxels,color='gray',ls='--');axs[0].axhline(-a.max_shift_voxels,color='gray',ls='--')
axs[0].set(xlabel='Input volume',ylabel='Estimated shift (voxels)',title='Within-shell registration');axs[0].legend()
z=ref_shape[2]//2; delta=np.max(abs(corrected-data),axis=-1)
axs[1].imshow(np.rot90(delta[:,:,z]),cmap='magma');axs[1].set_title('Max absolute change, middle slice');axs[1].axis('off')
fig.savefig(a.out/'motion_correction.png',dpi=150);plt.close(fig)
print(f"Accepted {sum(r['applied'] for r in shifts)} within-shell translations",flush=True)

# Preserve mapping between scanner input order and BIDS/DTIPlayground order.
bids=a.out/'bids';mapping=write_bids(corrected,grad,affine,str(bids))
print('Running DTIPlayground QC and QSIRecon tensor/segmentation...',flush=True)
flagged,mask,metrics=qc_and_segment(bids,protocol_path=a.qc_protocol,threads=a.threads)
nib.save(nib.Nifti1Image(mask.astype(np.uint8),affine),a.out/'placenta_mask.nii.gz')
# The optional expert mask is used only to evaluate the finished segmentation.
refs=sorted(a.input.rglob('*zebra_mask_placenta.nii*'))
if len(refs)>1:raise ValueError('Multiple expert masks found; keep at most one for optional evaluation')
if refs:
 from qc_helpers import dice, surface_distances, voxel_size
 ref_img=nib.load(str(refs[0]))
 if ref_img.shape != mask.shape or not np.allclose(ref_img.affine,affine):
  raise ValueError('Expert mask grid does not match the scan')
 reference=np.asarray(ref_img.dataobj)>0
 if reference.any():
  distances=surface_distances(mask,reference,voxel_size(affine))
  metrics['reference_evaluation']={'source':str(refs[0]),'dice':float(dice(mask,reference)),
      'mean_surface_distance_mm':float(np.mean(distances)), 'hd95_mm':float(np.percentile(distances,95)),
      'note':'Evaluation only; expert mask not used for QC, segmentation or fitting.'}
# qc_and_segment returns volume indices in sorted BIDS-file order.
d_bids,g_bids,_,info,_=_read_workshop_bids(bids)
keep=np.ones(len(g_bids),bool);keep[flagged]=False
baseline=np.flatnonzero(keep & np.isclose(g_bids[:,3],0) & np.isclose(g_bids[:,4],np.min(g_bids[:,4])))
if not len(baseline):raise ValueError('QC removed all shortest-TE baseline volumes')
da,da_grad=direction_average(d_bids,g_bids,keep=keep)
s0=np.mean(d_bids[...,baseline],axis=-1)
# Skip invalid normalization rather than clipping background into apparent tissue.
voxels=np.argwhere(mask & np.isfinite(s0) & (s0>0))
if not len(voxels):raise ValueError('No valid voxels in placenta mask')
if a.max_fit_voxels:voxels=voxels[:a.max_fit_voxels]
b=da_grad[:,3];te=da_grad[:,4];scale=np.array([100.,.001]);bounds=[(10,1000),(.00001,.1)]
grid=np.array([(t,d) for t in np.linspace(50,800,10) for d in np.linspace(.0005,.01,10)])
pred=np.exp(-(te-te.min())/grid[:,:1]-b*grid[:,1:]);objective=make_objective('rician',sigma=1/20);sigma=1/20
maps=np.full(mask.shape+(2,),np.nan,dtype=np.float32);failures=0
print(f'Fitting {len(voxels)} voxels with the Day 3 bounded Rician T2*-ADC model...',flush=True)
for n,(x,y,z) in enumerate(voxels):
 v=da[x,y,z,:]/s0[x,y,z]
 if not np.isfinite(v).all() or np.any(v<0):failures+=1;continue
 residual=pred-v
 score=np.mean(residual**2/(2*sigma**2)-np.log(i0e(pred*v/sigma**2)+1e-12),axis=1)
 fit=sp.optimize.minimize(lambda u:objective(u*scale,v,da_grad),grid[np.argmin(score)]/scale,method='L-BFGS-B',bounds=[(lo/t,hi/t) for (lo,hi),t in zip(bounds,scale)])
 if fit.success and np.isfinite(fit.x).all():maps[x,y,z,:]=fit.x*scale
 else:failures+=1
 if (n+1)%1000==0:print(f'  {n+1}/{len(voxels)}',flush=True)
for k,name in enumerate(('t2star_ms','adc_mm2_s')):nib.save(nib.Nifti1Image(maps[...,k],affine),a.out/f'{name}.nii.gz')
metrics.update({'input':'preprocessed real multi-echo placenta; no expert mask used',
 'registration':'within-shell translation, conditionally applied before QC',
 'motion_applied_count':sum(r['applied'] for r in shifts),
 'fit_model':'direction-averaged monoexponential T2*-ADC; Rician SNR 20',
 'fit_voxels_requested':int(len(voxels)),'fit_voxels_failed':int(failures),
 'fit_max_voxels':a.max_fit_voxels,'flagged_index_note':'Indices refer to metrics.volume_index (BIDS series order), not original input-volume order',
 'original_volume_by_bids_series':{f'{k[0]}:{k[1]}':int(v) for k,v in mapping.items()}})
(a.out/'placenta_metrics.json').write_text(json.dumps(metrics,indent=2,allow_nan=False)+'\n')
z=int(np.argmax(mask.sum(axis=(0,1))))
fig,axs=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
axs[0].imshow(np.rot90(s0[:,:,z]),cmap='gray');axs[0].contour(np.rot90(mask[:,:,z]),[.5],colors='cyan');axs[0].set_title('QC-derived mask')
for ax,k,title,vmax in ((axs[1],0,'T2* (ms)',300),(axs[2],1,'ADC (mm²/s)',.006)):
 im=ax.imshow(np.rot90(maps[:,:,z,k]),cmap='viridis',vmin=0,vmax=vmax);ax.set_title(title);fig.colorbar(im,ax=ax,shrink=.7)
for ax in axs:ax.axis('off')
fig.savefig(a.out/'placenta_analysis.png',dpi=150);plt.close(fig)
print('Saved placenta analysis to',a.out,flush=True)
