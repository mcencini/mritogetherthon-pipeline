"""Build a thin synthetic fat layer just outside the Day 2 phantom boundary."""
from pathlib import Path
import os
import h5py
import numpy as np
from scipy import ndimage
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(os.environ.get('FAT_COMPARE_DIR','/tmp/fat_methods_study'))
PHANTOMS=Path(os.environ.get('PHANTOM_DIR','/home/mri/material/data/phantoms'))
OUT.mkdir(parents=True,exist_ok=True)
coords=[]
for name in ('ivs.phantom','outer.phantom'):
    with h5py.File(PHANTOMS/name,'r') as h:
        coords.append((h['position/x'][:],h['position/y'][:]))
x=np.concatenate([p[0] for p in coords]); y=np.concatenate([p[1] for p in coords])
y_center=(y.max()+y.min())/2
y=y-y_center
# 1-mm grid covering the sequence's 240 x 120-mm FOV.
step=0.001
x_edges=np.linspace(-.120,.120,241)
y_edges=np.linspace(-.060,.060,121)
x_centers=(x_edges[:-1]+x_edges[1:])/2
y_centers=(y_edges[:-1]+y_edges[1:])/2
count,_,_=np.histogram2d(x,y,bins=(x_edges,y_edges))
occupied=count>0
# Fill small holes/voids in the sampled projection to recover a continuous outline.
outline=ndimage.binary_fill_holes(ndimage.binary_closing(occupied,structure=np.ones((3,3),bool)))
lab,n=ndimage.label(outline)
if n==0: raise ValueError('No projected phantom outline')
sizes=np.bincount(lab.ravel());sizes[0]=0
outline=lab==sizes.argmax()
# Do not place fat on any grid cell containing an original spin, even if that
# cell was disconnected from the largest component.
outline |= occupied
outside_dist=ndimage.distance_transform_edt(~outline,sampling=(step,step))
fat_layer=(outside_dist>0)&(outside_dist<=0.004)
# Stay inside the FOV: coarse grid excludes cells outside it by construction.
xx,yy=np.meshgrid(x_centers,y_centers,indexing='ij')
points=np.column_stack((xx[fat_layer],yy[fat_layer]))
if len(points)<50: raise ValueError('The projected boundary produced too few fat points')
np.savetxt(OUT/'interface_fat_xy_m.csv',points,delimiter=',',header='x_m,y_m',comments='')
np.savez_compressed(OUT/'interface_geometry.npz',x_m=x_centers,y_m=y_centers,
                    original_projection=outline,fat_layer=fat_layer)
fig,ax=plt.subplots(figsize=(10,5),constrained_layout=True)
rgb=np.zeros((*outline.shape,3),float)
rgb[outline]=(.75,.75,.75)
rgb[fat_layer]=(1,.65,.12)
ax.imshow(rgb.transpose(1,0,2),origin='lower',extent=(-120,120,-60,60),interpolation='nearest',aspect='equal')
ax.set(xlabel='Physical x / readout (mm)',ylabel='Physical y / phase encode (mm)',
       title='Phantom geometry: original tissue (gray), added synthetic fat layer (orange)')
fig.savefig(OUT/'phantom_interface_geometry.png',dpi=170)
print(f'Layer: {len(points)} in-plane positions; 32 sub-slice samples -> {len(points)*32} spins.')
print(f'Original phantom y centering offset: {y_center:.6f} m')
