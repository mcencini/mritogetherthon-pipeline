"""Generate one-slice b=0 sequences for validate_fat_methods.jl."""
import contextlib, copy, io, os, sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.compile_sequence import DEFAULT_CONFIG, compile_protocol
out=os.environ.get('FAT_VALIDATION_DIR','/tmp/fat_method_validation')
for method in ('none','chess','spir','spair','stir'):
    c=copy.deepcopy(DEFAULT_CONFIG)
    c['geometry']['n_slices']=1
    c['diffusion']['b_values_s_mm2']=[0]
    c['fat_suppression']['method']=method
    c['fat_suppression']['enabled']=method!='none'
    c['output']['directory']=out
    c['output']['prefix']=method
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        compile_protocol(c,overwrite=True)
    print('Generated',method)
