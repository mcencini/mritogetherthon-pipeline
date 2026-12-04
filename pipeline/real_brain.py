"""Reconstruct the organiser's real multicoil brain EPI/DWI excerpt."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib

p=argparse.ArgumentParser()
p.add_argument('--team',type=Path,required=True)
p.add_argument('--input',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(a.team/'day2/reconstruction'))
import brain_dwi as scanner
import brain_steps as steps
brain=scanner.load_brain_data(a.input)
geometry=scanner.readout_geometry(brain)
fit=scanner.fit_b0_navigators(brain,geometry)
cartesian,acs=scanner.correct_and_regrid(brain,geometry,fit)
full=np.asarray(scanner.reconstruct_r2(cartesian,acs))
# Match the notebook's partial-Fourier exercise and keep its full-band reference.
retained=np.arange(int(brain['nky']))<=96
band=steps.keep_band(cartesian,retained)
grappa=steps.grappa_in_band(band,acs,retained)
partial=np.asarray(steps.partial_fourier_rss(grappa,retained))
if not np.isfinite(full).all() or not np.isfinite(partial).all():raise ValueError('Nonfinite reconstructed brain images')
bvals=np.asarray(brain['b_values']).reshape(-1)
np.savez_compressed(a.out/'brain_reconstruction.npz',full_band=full,partial_fourier=partial,b_values=bvals)
# Preserve orientation in a compact diagnostic array; scanner-space geometry was
# not supplied as a NIfTI affine with this pre-extracted 2D excerpt.
metrics={'source':str(a.input),'input_type':'organiser real brain multicoil raw ADC excerpt; separate from placenta data',
         'b_values_s_mm2':bvals.tolist(),'navigator_delay_us':float(fit.delay_us),
         'navigator_even_odd_phase_rad':float(fit.phase_rad),'navigator_coherence':float(fit.coherence),
         'partial_fourier':'BART homodyne after matched ACS GRAPPA',
         'relative_difference_to_full_band':[float(np.linalg.norm(partial[i]-full[i])/np.linalg.norm(full[i])) for i in range(len(full))]}
(a.out/'brain_metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
fig,axs=plt.subplots(len(full),2,figsize=(8,4*len(full)),squeeze=False,constrained_layout=True)
for i in range(len(full)):
 vmax=np.percentile(full[i],98.5)
 for j,(img,title) in enumerate(((full[i],'Full-band GRAPPA'),(partial[i],'Partial Fourier + GRAPPA'))):
  axs[i,j].imshow(img.T,cmap='gray',origin='lower',vmin=0,vmax=vmax);axs[i,j].set_title(f'b={bvals[i]:g}: {title}');axs[i,j].axis('off')
fig.suptitle('Organiser real brain EPI/DWI excerpt; not placenta data')
fig.savefig(a.out/'brain_reconstruction.png',dpi=150);plt.close(fig)
print('Saved real brain reconstruction to',a.out,flush=True)
