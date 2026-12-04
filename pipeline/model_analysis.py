"""Single-echo direction-average ADC and reference-free image QC (research demo)."""
import argparse,json
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy import ndimage
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--sequence',type=Path,required=True);p.add_argument('--recon',type=Path,required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--analysis',type=Path,required=True);p.add_argument('--threshold',type=float,default=.1);a=p.parse_args()
if not 0<a.threshold<1:raise ValueError('Signal threshold must be in (0,1)')
for d in (a.model,a.analysis):d.mkdir(parents=True,exist_ok=True)
enc=json.loads((a.sequence/'pipeline_manifest.json').read_text())['encodings']
z=np.load(a.recon/'images.npz');magnitude=abs(z['images']);nx,ny,fx,fy=z['geometry']; b=np.array([e['b_s_mm2'] for e in enc]); shells=np.unique(b)
if 0 not in shells or len(shells)<2:raise ValueError('Need b=0 and a positive b-value')
s=np.stack([magnitude[:,:,b==v].mean(axis=2) for v in shells],axis=-1)
s0=s[:,:,0];cut=a.threshold*np.percentile(s0,99);foreground=s0>cut
# Morphology is 2D: this simulation has one slice, not a 3D placenta mask.
foreground=ndimage.binary_fill_holes(ndimage.binary_closing(foreground,iterations=2))
labels,n=ndimage.label(foreground)
if not n:raise ValueError('No foreground remains after thresholding')
sizes=np.bincount(labels.ravel());sizes[0]=0; mask=labels==sizes.argmax()
# Fit S(b)/S0=exp(-b*D) by bounded least squares (same model as Day 1).
y=np.divide(s[mask],s0[mask,None],out=np.zeros_like(s[mask]),where=s0[mask,None]>0)
lo=np.zeros(len(y));hi=np.full(len(y),.01);phi=(np.sqrt(5)-1)/2
for _ in range(40):
 x1=hi-phi*(hi-lo);x2=lo+phi*(hi-lo)
 f1=np.sum((np.exp(-x1[:,None]*shells)-y)**2,axis=1);f2=np.sum((np.exp(-x2[:,None]*shells)-y)**2,axis=1)
 choice=f1<f2;hi=np.where(choice,x2,hi);lo=np.where(choice,lo,x1)
adc=np.zeros(s0.shape);adc[mask]=(lo+hi)/2
np.savez_compressed(a.model/'adc_model.npz',adc=adc,s0=s0,shells=shells,direction_averaged=s,mask=mask)
spacing=(float(fx)*1000/int(nx),float(fy)*1000/int(ny),3.)
affine=np.diag([*spacing,1]);nib.save(nib.Nifti1Image(adc[:,:,None].astype('float32'),affine),a.model/'adc_map.nii.gz');nib.save(nib.Nifti1Image(mask[:,:,None].astype('uint8'),affine),a.analysis/'signal_mask.nii.gz')
# Keep the signed two-point diagnostic separate from the non-negative multi-b fit.
high_b=float(shells[-1]); high_signal=s[:,:,-1]
valid_signed=mask & np.isfinite(s0) & np.isfinite(high_signal) & (s0>0) & (high_signal>0)
signed_adc=np.full(s0.shape,np.nan,dtype=float)
signed_adc[valid_signed]=-np.log(high_signal[valid_signed]/s0[valid_signed])/high_b
nib.save(nib.Nifti1Image(signed_adc[:,:,None].astype('float32'),affine),a.model/'signed_two_point_apparent_adc.nii.gz')
negative_fraction=float(np.mean(signed_adc[valid_signed]<0)) if valid_signed.any() else None

# QC uses finite/nonzero checks, not a learned or clinical artifact detector.
volumes=[]
for i,e in enumerate(enc):
 im=magnitude[:,:,i]; good=bool(np.isfinite(im).all() and np.max(im)>0)
 volumes.append({'index':i,'b_s_mm2':e['b_s_mm2'],'finite_nonzero':good,'mean_mask_signal':float(np.mean(im[mask])),'flagged':not good})
metrics={'signal_threshold_fraction':a.threshold,'n_volumes':len(enc),'flagged_volumes':[v['index'] for v in volumes if v['flagged']],'volumes':volumes,'mask_voxels':int(mask.sum()),'mask_area_mm2':float(mask.sum()*spacing[0]*spacing[1]),'median_apparent_adc_mm2_s':float(np.median(adc[mask])),'signed_two_point_b_s_mm2':high_b,'signed_two_point_valid_voxels':int(valid_signed.sum()),'signed_two_point_negative_fraction':negative_fraction,'limitations':['Single-slice connected signal mask, not a validated placenta segmentation.','No expert reference; image-domain QC only checks finite/nonzero images.','No multi-echo T2 ratio, tensor MD, DTIPlayground or clinical acceptance checks.','KomaMRI Bloch simulation here does not simulate Brownian diffusion; fitted ADC may reflect motion, phase and reconstruction effects.']}
(a.analysis/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
fig,axs=plt.subplots(1,2,figsize=(10,4));axs[0].imshow(s0.T,origin='lower',cmap='gray');axs[0].set_title('b=0 reconstruction');im=axs[1].imshow(np.where(mask,adc,np.nan).T,origin='lower',cmap='viridis',vmin=0,vmax=.005);axs[1].set_title('Apparent ADC (mm²/s)');fig.colorbar(im,ax=axs[1]);[ax.axis('off') for ax in axs];fig.tight_layout();fig.savefig(a.model/'model.png',dpi=150)
fig,axs=plt.subplots(1,2,figsize=(10,4));axs[0].imshow(s0.T,origin='lower',cmap='gray');axs[0].contour(mask.T,[.5],colors='cyan',origin='lower');axs[0].set_title('Exploratory signal mask');axs[0].axis('off');axs[1].scatter([v['b_s_mm2'] for v in volumes],[v['mean_mask_signal'] for v in volumes]);axs[1].set(xlabel='b (s/mm²)',ylabel='Mean magnitude in mask',title='Image QC by encoding');fig.tight_layout();fig.savefig(a.analysis/'analysis.png',dpi=150)
fig,axs=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
ratio=np.divide(high_signal,s0,out=np.full_like(s0,np.nan),where=valid_signed)
vlim=max(float(np.nanpercentile(np.abs(signed_adc),98)),1e-6)
for ax,arr,title,cmap,vmin,vmax in zip(axs,[ratio,signed_adc,np.where(mask,adc,np.nan)],['Highest-b / b=0 magnitude','Signed two-point apparent ADC','Non-negative multi-b fit'],['viridis','coolwarm','viridis'],[0,-vlim,0],[2,vlim,.005]):
 im=ax.imshow(arr.T,origin='lower',cmap=cmap,vmin=vmin,vmax=vmax);ax.set_title(title);ax.axis('off');fig.colorbar(im,ax=ax,shrink=.8)
fig.suptitle('Signed diagnostic preserves signal increases; bounded fit imposes ADC ≥ 0')
fig.savefig(a.model/'signed_adc_diagnostic.png',dpi=150)
print(json.dumps(metrics,indent=2))
