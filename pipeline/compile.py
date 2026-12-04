import argparse, copy, json, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
p=argparse.ArgumentParser()
p.add_argument('--team',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
p.add_argument('--config',type=Path,required=True);p.add_argument('--bvals',type=Path,required=True)
p.add_argument('--te-ms',type=float,default=60, help='Fixed TE in milliseconds')
p.add_argument('--fat',choices=['none','chess','spir','spair','stir'],default='none')
p.add_argument('--directions',choices=['single','six'],default='single')
a=p.parse_args();sys.path.insert(0,str(a.team/'day1/pulseq'))
from tools.compile_sequence import compile_protocol
c=json.loads(a.config.read_text()); opt=json.loads(a.bvals.read_text()); c['diffusion']['b_values_s_mm2']=opt['acquisition_b_s_mm2']
if not any(v > 0 for v in opt['acquisition_b_s_mm2']): raise ValueError('The selected protocol has no positive b-value; choose other candidates or increase --keep')
if a.directions=='single': c['diffusion']['directions']=c['diffusion']['directions'][:1]
c['geometry']['n_slices']=1
c['timing']['te_ms']=a.te_ms
c['fat_suppression']['method']=a.fat;c['fat_suppression']['enabled']=a.fat!='none'
a.out.mkdir(parents=True,exist_ok=True);c['output']['directory']=str(a.out.resolve());c['output']['prefix']='pipeline'
(a.out/'config_used.json').write_text(json.dumps(c,indent=2)+'\n')
result=compile_protocol(c,overwrite=False)
manifest=json.loads(Path(result['manifest']).read_text()); enc=manifest['encodings']
(a.out/'sequence_list.tsv').write_text(''.join(f"{(a.out/e['file']).resolve()}\t{e['index']}\n" for e in enc))
fig,ax=plt.subplots(figsize=(8,3)); ax.scatter([e['b_s_mm2'] for e in enc],range(len(enc)),s=45); ax.set(xlabel='Nominal b (s/mm²)',ylabel='Encoding index',title=f'Pulseq encodings; fat preparation: {a.fat}');fig.tight_layout();fig.savefig(a.out/'sequence.png',dpi=150)
print('Compiled',len(enc),'encodings:',result['manifest'])
