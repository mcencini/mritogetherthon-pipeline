#!/usr/bin/env python3
"""Plot intermediate data already produced by an unattended pipeline run."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pypulseq as pp
from scipy import ndimage
from recon import read_mrd, regrid, interpolate_kb, sinc_interpolate, ifft2c

p = argparse.ArgumentParser()
p.add_argument('run', type=Path, help='Completed pipeline output directory')
a = p.parse_args()
r = a.run.resolve()
enc = json.loads((r/'02_sequence/pipeline_manifest.json').read_text())['encodings']
opt = json.loads((r/'01_optimisation/optimisation.json').read_text())
reconstruction = np.load(r/'03_reconstruction/images.npz')
imgs = reconstruction['images']
interpolation = str(reconstruction['interpolation']) if 'interpolation' in reconstruction else 'kaiser'
model = np.load(r/'04_model/adc_model.npz')
metrics = json.loads((r/'05_analysis/metrics.json').read_text())
config = json.loads((r/'02_sequence/config_used.json').read_text())
idx0 = next(i for i, e in enumerate(enc) if np.isclose(e['b_s_mm2'], 0))
idxh = int(np.argmax([e['b_s_mm2'] for e in enc]))

# Illustrate the exact training data-generation procedure; these points are
# regenerated from the saved seed, SNR and prior, not TADRED predictions.
b = np.asarray(opt['candidate_b_s_mm2']); rng = np.random.default_rng(opt['seed'])
d = rng.uniform(*opt['adc_prior_mm2_s'], size=5000)
s = np.exp(-d[:, None]*b); noise = 1/opt['snr']
noisy = np.hypot(s+rng.normal(0,noise,s.shape), rng.normal(0,noise,s.shape))
order=np.argsort(b)
fig,axs=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
for i in (0, 1, 2, 3):
    axs[0].plot(b[order],s[i,order],alpha=.8,label=f'D={d[i]:.4f} mm²/s')
axs[0].set(xlabel='b (s/mm²)',ylabel='Normalised signal',title='Noise-free training model'); axs[0].legend(fontsize=8)
axs[1].scatter(b,noisy[0],label='Rician-noisy samples',s=24)
axs[1].plot(b[order],s[0,order],label='Underlying signal',color='black')
axs[1].set(xlabel='b (s/mm²)',ylabel='Magnitude',title=f'Example training voxel; SNR={opt["snr"]:g}');axs[1].legend(fontsize=8)
fig.savefig(r/'01_optimisation/training_data.png',dpi=150);plt.close(fig)

# Actual exported Pulseq waveforms for one selected high-b encoding.
seq = pp.Sequence(); seq.read(str(r/'02_sequence'/enc[idxh]['file']))
w, excitation, refocusing, adc, _ = seq.waveforms_and_times(append_RF=True)
end = min(float(adc[-1])*1.04 if len(adc) else .1, float(seq.duration()[0]))
fig,axs=plt.subplots(5,1,figsize=(12,8),sharex=True,constrained_layout=True)
for j,(axis,label) in enumerate(zip(axs[:3],['Gx','Gy','Gz'])):
    if w[j].size: axis.plot(w[j][0].real*1000,w[j][1].real/42.576e6*1000,lw=.9)
    axis.set_ylabel(label+'\n(mT/m)');axis.axhline(0,color='0.7',lw=.5)
if len(w)>3 and w[3].size:
    axs[3].plot(w[3][0].real*1000,abs(w[3][1])/42.576e6*1e6,lw=.9)
axs[3].set_ylabel('|RF|\n(µT)')
if len(adc): axs[4].plot(adc*1000,np.ones_like(adc),'|',markersize=4)
axs[4].set(yticks=[],ylabel='ADC',xlabel='Time (ms)',xlim=(0,end*1000))
fig.suptitle(f"Exported Pulseq waveforms, b={enc[idxh]['b_s_mm2']:g} s/mm²; RF magnitude")
fig.savefig(r/'02_sequence/waveforms.png',dpi=150);plt.close(fig)

# Phantom position before simulation, recentered exactly like simulate.jl.
coords=[];rho=[]
for name in ('ivs','outer'):
    with h5py.File(r/'inputs'/f'{name}.phantom','r') as f:
        coords.append(np.column_stack([np.asarray(f[f'position/{k}']).reshape(-1) for k in ('x','y')]))
        rho.append(np.asarray(f['contrast/ρ']).reshape(-1))
xy=np.concatenate(coords); yoffset=(xy[:,1].max()+xy[:,1].min())/2; xy[:,1]-=yoffset
fig,axs=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
for ax,pnt,weights,name in zip(axs,coords,rho,['IVS (flow when enabled)','Outer tissue']):
    ax.scatter(pnt[:,0]*1000,(pnt[:,1]-yoffset)*1000,c=weights,s=1,cmap='viridis',rasterized=True)
    ax.set(xlabel='x (mm)',ylabel='y (mm)',title=name);ax.set_aspect('equal')
fig.suptitle('Organiser phantom spin positions and relative proton density')
fig.savefig(r/'03_raw/phantom.png',dpi=150);plt.close(fig)

# Raw data, nonuniform readout trajectory and interpolated imaging line.
geometry,lines = read_mrd(r/'03_raw'/f"raw_{enc[idxh]['index']:03d}.mrd")
nx,ny,fx,fy=geometry
line=min(lines,key=lambda item: abs(np.mean(item[0][:,1])))
traj,signal=line; grid=(np.arange(nx)-nx//2)/fx
interpolate = interpolate_kb if interpolation == 'kaiser' else sinc_interpolate
uniform=interpolate(traj[:,0],signal,grid,1/fx)
k,ky_mask=regrid(geometry,lines,interpolation=interpolation); zero=ifft2c(k); pocs_image=imgs[:,:,idxh]
fig,axs=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
for t,_ in lines: axs[0,0].plot(t[:,0],t[:,1],'.',ms=.6,alpha=.5)
axs[0,0].set(xlabel='kx (cycles/m)',ylabel='ky (cycles/m)',title='Acquired imaging trajectories')
axs[0,1].plot(traj[:,0],'.-',ms=2);axs[0,1].set(xlabel='Sample index',ylabel='kx (cycles/m)',title='One readout: nonuniform kx positions')
axs[1,0].plot(abs(signal));axs[1,0].set(xlabel='Sample index',ylabel='Signal magnitude',title='Same raw imaging readout')
axs[1,1].scatter(traj[:,0],signal.real,s=12,alpha=.55,label='Raw real samples');axs[1,1].plot(grid,uniform.real,lw=1,label=f'{interpolation} interpolated real signal')
axs[1,1].set(xlabel='kx (cycles/m)',ylabel='Real signal',title='Ramp-sampling interpolation');axs[1,1].legend(fontsize=8)
fig.suptitle(f"Raw and regridded data; b={enc[idxh]['b_s_mm2']:g} s/mm²")
fig.savefig(r/'03_reconstruction/raw_and_regridding.png',dpi=150);plt.close(fig)

fig,axs=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
axs[0].imshow(np.log1p(abs(k)).T,origin='lower',cmap='magma',aspect='auto');axs[0].set_title(f'log(1+|k|), {ky_mask.sum()}/{len(ky_mask)} ky lines')
vmax=np.percentile(abs(pocs_image),99)
for ax,image,title in zip(axs[1:],[zero,pocs_image],['Zero-filled inverse FFT','POCS reconstruction']):
    ax.imshow(abs(image).T,origin='lower',cmap='gray',vmin=0,vmax=vmax);ax.set_title(title)
for ax in axs: ax.set(xlabel='readout index',ylabel='phase-encode index')
fig.savefig(r/'03_reconstruction/partial_fourier.png',dpi=150);plt.close(fig)

# Show every shell, direction-averaged exactly as in model_analysis.py.
shells=model['shells']; averaged=model['direction_averaged']; mask=model['mask'].astype(bool)
vmax=np.percentile(averaged[:,:,0],99);n=len(shells);cols=min(n,4);rows=int(np.ceil(n/cols))
fig,axs=plt.subplots(rows,cols,figsize=(3.6*cols,3.2*rows),squeeze=False,constrained_layout=True)
for i,ax in enumerate(axs.ravel()):
    if i<n: ax.imshow(averaged[:,:,i].T,origin='lower',cmap='gray',vmin=0,vmax=vmax);ax.set_title(f'b={shells[i]:g} s/mm²')
    ax.axis('off')
fig.suptitle('Direction-averaged magnitude by shell; common display scale')
fig.savefig(r/'04_model/shell_images.png',dpi=150);plt.close(fig)

# Representative voxel selected from the signal mask near the median ADC.
adc_map=model['adc']; indices=np.argwhere(mask)
median=np.median(adc_map[mask]); pixel=indices[np.argmin(abs(adc_map[mask]-median))]; x,y=pixel
s0=model['s0'][x,y]; observed=averaged[x,y,:]/s0 if s0>0 else np.zeros(n)
bfine=np.linspace(0,shells.max(),200)
fig,axs=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
axs[0].imshow(model['s0'].T,origin='lower',cmap='gray');axs[0].plot(x,y,'r+',ms=12,mew=2);axs[0].set_title('Example voxel: median fitted ADC');axs[0].axis('off')
axs[1].scatter(shells,observed,label='Measured direction-averaged magnitude');axs[1].plot(bfine,np.exp(-bfine*adc_map[x,y]),label=f'Fit: D={adc_map[x,y]:.3g} mm²/s')
axs[1].set(xlabel='b (s/mm²)',ylabel='Signal / b=0',title=f'Voxel ({x}, {y}); monoexponential model');axs[1].legend(fontsize=8)
fig.savefig(r/'04_model/voxel_fit.png',dpi=150);plt.close(fig)

# Expose each stage of the exact 2D mask construction.
s0map=model['s0']; threshold=float(metrics.get('signal_threshold_fraction', .1))
initial=s0map>threshold*np.percentile(s0map,99)
clean=ndimage.binary_fill_holes(ndimage.binary_closing(initial,iterations=2))
labels,n=ndimage.label(clean); sizes=np.bincount(labels.ravel()); sizes[0]=0
largest=labels==sizes.argmax() if n else np.zeros_like(initial)
if not np.array_equal(largest,mask):
    raise ValueError('Mask diagnostics do not reproduce the saved mask; check threshold metadata')
fig,axs=plt.subplots(1,4,figsize=(15,4),constrained_layout=True)
for ax,data,title in zip(axs,[s0map,initial,clean,mask],['b=0 magnitude',f'Threshold > {threshold:g} × p99','Closing + hole fill','Largest component']):
    ax.imshow(data.T,origin='lower',cmap='gray');ax.set_title(title);ax.axis('off')
fig.suptitle('Exploratory 2D signal mask; not a placenta-specific segmentation')
fig.savefig(r/'05_analysis/mask_steps.png',dpi=150);plt.close(fig)
print('Intermediate plots generated for',r)
