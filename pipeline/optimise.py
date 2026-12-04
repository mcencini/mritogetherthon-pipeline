"""Run the completed Day 1 notebook's optimiser without an interactive kernel."""
import argparse, json, os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from edmri.optimise import optimise_experiment
from tadred import utils
import torch

p = argparse.ArgumentParser()
p.add_argument('--out', type=Path, required=True)
p.add_argument('--candidates', type=Path)
p.add_argument('--keep', type=int, default=3)
p.add_argument('--seed', type=int, default=42)
p.add_argument('--snr', type=float, default=30)
p.add_argument('--threads', type=int, default=2)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
b = np.loadtxt(a.candidates).reshape(-1) if a.candidates else np.array([0,20,30,50,70,100,120,150,300,500,750,1000.], float)
if len(b)<4 or not np.isfinite(b).all() or (b<0).any() or not 1<=a.keep<len(b) or a.snr<=0:
    raise ValueError('Invalid candidate b-values, keep count, or SNR')
rng=np.random.default_rng(a.seed)
d=rng.uniform(.0002,.003,5000)
s=np.exp(-d[:,None]*b)
s=np.hypot(s+rng.normal(0,1/a.snr,s.shape),rng.normal(0,1/a.snr,s.shape))
np.random.seed(a.seed); torch.manual_seed(a.seed); torch.set_num_threads(a.threads)
args=utils.load_base_args()
args.other_options.random_seed_value=a.seed
args.network.num_units_score=[128,128]; args.network.num_units_task=[128,128]
args.train_pytorch.optimizer_params.lr=.001
args.train_pytorch.dataloader_params.batch_size=256
args.tadred_train_eval.epochs=35
args.tadred_train_eval.epochs_decay=5
args.tadred_train_eval.epochs_fix_sigma=5
args.tadred_train_eval.epochs_decay_sigma=5
_,_,selected,indices=optimise_experiment(input_data=s.astype('float32'),target_data=(d[:,None]/.001).astype('float32'),superdesign=b,opt_protocol_size=(a.keep+1e-8)/len(b),n_iterations_tadred=min(3,len(b)-a.keep+1),random_state=a.seed,output_dir=a.out/'tadred',tadred_args=args)
selected=np.asarray(selected).reshape(-1); indices=np.asarray(indices).reshape(-1)
# The scanner needs b=0 even though the optimiser assumes S0 is known.
acquisition=np.unique(np.r_[0,selected])
json.dump({'candidate_b_s_mm2':b.tolist(),'selected_indices':indices.tolist(),'selected_b_s_mm2':selected.tolist(),'acquisition_b_s_mm2':acquisition.tolist(),'seed':a.seed,'snr':a.snr,'adc_prior_mm2_s':[.0002,.003], 'note':'S0 is assumed known in TADRED; b=0 added for acquisition.'},open(a.out/'optimisation.json','w'),indent=2)
fig,ax=plt.subplots(figsize=(8,2.8)); ax.scatter(b,np.zeros(len(b)),marker='|',s=240,label='Candidates'); ax.scatter(selected,np.ones(len(selected)),s=70,label='TADRED subset'); ax.scatter(acquisition,np.full(len(acquisition),2),s=70,label='Acquired (b=0 added)'); ax.set_yticks([0,1,2],['Candidates','Selected','Acquired']); ax.set_xlabel('b (s/mm²)'); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(a.out/'optimisation.png',dpi=150)
print('Selected:',selected,'acquisition:',acquisition)
