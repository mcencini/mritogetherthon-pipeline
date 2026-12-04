"""Generate the matched b=0 sequences using the study's pinned config."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import sys

PULSEQ_ROOT=Path(os.environ.get('PULSEQ_ROOT','/home/mri/team/day1/pulseq')).resolve()
sys.path.insert(0,str(PULSEQ_ROOT))
from tools.compile_sequence import compile_protocol

OUT=Path(os.environ.get('FAT_COMPARE_DIR','/tmp/fat_methods_study'))
config=json.loads((Path(__file__).parent/'study_config.json').read_text())
for method in ('none','chess','spir','spair','stir'):
    c=copy.deepcopy(config)
    c['fat_suppression']['method']=method
    c['fat_suppression']['enabled']=method!='none'
    c['output']['directory']=str(OUT/'sequences')
    c['output']['prefix']=method
    with contextlib.redirect_stdout(io.StringIO()):
        result=compile_protocol(c,overwrite=True)
    print('Generated',method,result['manifest'])
