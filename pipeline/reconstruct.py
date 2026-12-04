"""Read each simulated MRD and reconstruct by Kaiser-Bessel interpolation + POCS."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from recon import read_mrd,regrid,pocs
p=argparse.ArgumentParser();p.add_argument('--sequence',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--pocs',type=int,default=24);p.add_argument('--interpolation',choices=['kaiser','sinc'],default='kaiser');a=p.parse_args()
if a.pocs<1: raise ValueError('POCS iterations must be positive')
a.out.mkdir(parents=True,exist_ok=True)
manifest=json.loads((a.sequence/'pipeline_manifest.json').read_text()); images=[];masks=[];geom0=None
for e in manifest['encodings']:
 path=a.raw/f"raw_{e['index']:03d}.mrd"
 geom,lines=read_mrd(path)
 if geom0 is None:geom0=geom
 if geom!=geom0:raise ValueError('Inconsistent geometry in MRD files')
 k,mask=regrid(geom,lines,interpolation=a.interpolation); image=pocs(k,mask,a.pocs);images.append(image);masks.append(mask)
 print('Reconstructed',path,flush=True)
images=np.stack(images,axis=-1)
np.savez_compressed(a.out/'images.npz',images=images,ky_masks=np.stack(masks),geometry=geom0,interpolation=a.interpolation)
ind0=next(i for i,e in enumerate(manifest['encodings']) if e['b_s_mm2']==0)
indh=int(np.argmax([e['b_s_mm2'] for e in manifest['encodings']]))
fig,axs=plt.subplots(1,2,figsize=(9,4)); vmax=np.percentile(abs(images[:,:,ind0]),99)
for ax,idx in zip(axs,[ind0,indh]):
 ax.imshow(abs(images[:,:,idx]).T,origin='lower',cmap='gray',vmin=0,vmax=vmax);ax.set_title(f"b={manifest['encodings'][idx]['b_s_mm2']:g} s/mm²");ax.axis('off')
fig.suptitle(f'{a.interpolation.upper()} interpolation and POCS');fig.tight_layout();fig.savefig(a.out/'reconstruction.png',dpi=150)
