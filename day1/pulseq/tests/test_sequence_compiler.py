"""Run with: python -m unittest discover -s tests -p 'test_sequence_compiler.py'."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
import warnings

import numpy as np
import pypulseq as pp

from tools.compile_sequence import DEFAULT_CONFIG, _validate, compile_protocol


class SequenceCompilerTests(unittest.TestCase):
    def test_direction_validation_and_rank(self):
        config=copy.deepcopy(DEFAULT_CONFIG)
        self.assertEqual(_validate(config)[3],6)
        config['diffusion']['directions']=[[0,0,0]]
        with self.assertRaises(ValueError):
            _validate(config)
        config['diffusion']['directions']=[[1,0,0],[0,1,0],[0,0,1]]
        with warnings.catch_warnings(record=True) as found:
            warnings.simplefilter('always')
            self.assertEqual(_validate(config)[3],3)
        self.assertTrue(any('rank' in str(w.message) for w in found))

    def test_compile_fat_dti_and_protect_existing_files(self):
        config=copy.deepcopy(DEFAULT_CONFIG)
        config['geometry']['n_slices']=1
        config['fat_suppression']['enabled']=True
        with tempfile.TemporaryDirectory() as tmp:
            config['output']['directory']=tmp
            with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                warnings.simplefilter('ignore')
                result=compile_protocol(config)
            self.assertEqual(len(result['encodings']),7)
            manifest=json.loads(Path(result['manifest']).read_text())
            self.assertEqual(manifest['tensor_design_rank'],6)
            bvec=np.loadtxt(Path(tmp)/'placenta_dti.bvec')
            self.assertEqual(bvec.shape,(3,7))
            np.testing.assert_allclose(bvec[:,0],0)
            np.testing.assert_allclose(np.linalg.norm(bvec[:,1:],axis=0),1)
            seq=pp.Sequence()
            seq.read(str(Path(tmp)/manifest['encodings'][1]['file']))
            ok, errors=seq.check_timing()
            self.assertTrue(ok,str(errors))
            self.assertAlmostEqual(seq.duration()[0],config['timing']['tr_s'],places=4)
            uses=[seq.get_block(k).rf.use for k in seq.block_events if seq.get_block(k).rf is not None]
            self.assertEqual(uses.count('saturation'),1)
            self.assertAlmostEqual(float(seq.definitions['FatOffsetHz']),-220.33,places=1)
            with self.assertRaises(FileExistsError):
                compile_protocol(config)


if __name__=='__main__':
    unittest.main()
