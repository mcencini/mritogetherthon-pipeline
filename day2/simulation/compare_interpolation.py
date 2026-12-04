"""Compare KB and global sinc on the same two raw datasets and POCS settings."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'pipeline'))
from phantom_reconstruction import load_mrd, reconstruct
from recon import pocs

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--raw-dir', type=Path, default=HERE)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--slice', type=int, default=2)
p.add_argument('--pocs', type=int, default=24)
a = p.parse_args()
if a.pocs < 1: p.error('--pocs must be positive')
a.output.mkdir(parents=True, exist_ok=True)
results = {}; metrics = {}
for b, name in ((0, 'raw_2_flowonly.mrd'), (500, 'raw_1_flowonly.mrd')):
    raw = load_mrd(a.raw_dir / name)
    for method in ('kaiser','sinc'):
        k, _, mask = reconstruct(raw, raw, a.slice, signal_mode='original', interpolation=method)
        results[(b,method)] = pocs(k,mask,a.pocs)
    ref, test = results[(b,'kaiser')], results[(b,'sinc')]
    denom=np.linalg.norm(ref)
    metrics[str(b)] = {'complex_relative_l2_to_kaiser':float(np.linalg.norm(test-ref)/denom),
                       'magnitude_relative_l2_to_kaiser':float(np.linalg.norm(np.abs(test)-np.abs(ref))/np.linalg.norm(np.abs(ref)))}
fig,axs=plt.subplots(2,3,figsize=(13,7),constrained_layout=True)
for row,b in enumerate((0,500)):
    k=abs(results[(b,'kaiser')]);s=abs(results[(b,'sinc')]); scale=np.percentile(k,99.5)
    for ax,image,title in zip(axs[row],[k,s,abs(s-k)],['Kaiser–Bessel','Full sinc','Absolute magnitude difference']):
        ax.imshow(image.T,origin='lower',cmap='gray' if title!='Absolute magnitude difference' else 'magma',vmin=0,vmax=scale)
        ax.set_title(f'b={b}: {title}');ax.axis('off')
fig.suptitle(f'Same nominal flow-only raw data and {a.pocs} POCS iterations; common 99.5th-percentile Kaiser scale within each row')
fig.savefig(a.output/'interpolation_comparison.png',dpi=160)
(a.output/'interpolation_comparison.json').write_text(json.dumps({'slice':a.slice,'pocs_iterations':a.pocs,'sinc_rcond':1e-6,'results':metrics,'note':'Difference relative to Kaiser–Bessel; neither reconstruction is ground truth.'},indent=2)+'\n')
print(json.dumps(metrics,indent=2))
