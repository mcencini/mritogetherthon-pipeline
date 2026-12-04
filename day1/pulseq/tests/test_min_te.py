"""Common-minimum-TE compiler regression checks."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
import warnings
import pypulseq as pp
from tools.compile_sequence import DEFAULT_CONFIG, _validate, compile_protocol, parse_te

class MinimumTE(unittest.TestCase):
    def test_common_minimum_te_with_fat_preparation(self):
        config=copy.deepcopy(DEFAULT_CONFIG)
        config['geometry']['n_slices']=1
        config['timing']['te_ms']='min'
        config['diffusion']['b_values_s_mm2']=[0,1000]
        config['diffusion']['directions']=[[1,0,0]]
        config['fat_suppression'].update(method='chess',enabled=True)
        with tempfile.TemporaryDirectory() as tmp:
            config['output']['directory']=tmp
            with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                warnings.simplefilter('ignore')
                result=compile_protocol(config)
            manifest=json.loads(Path(result['manifest']).read_text())
            tes=[]
            for entry in manifest['encodings']:
                seq=pp.Sequence();seq.read(str(Path(tmp)/entry['file']))
                self.assertTrue(seq.check_timing()[0])
                self.assertEqual(seq.definitions['FatSuppressionMethod'],'chess')
                tes.append(float(seq.definitions['TE'])*1000)
                self.assertAlmostEqual(entry['te_ms'],tes[-1],places=5)
            self.assertAlmostEqual(tes[0],tes[1],places=5)
            self.assertAlmostEqual(manifest['common_te_ms'],tes[0],places=5)
            self.assertEqual(manifest['config']['timing']['te_ms'],'min')
            self.assertGreater(tes[0],47)

    def test_te_input_validation(self):
        for bad in ('minimum',0,-1,True,None,float('nan')):
            c=copy.deepcopy(DEFAULT_CONFIG); c['timing']['te_ms']=bad
            with self.subTest(value=bad), self.assertRaises(ValueError):_validate(c)
        self.assertEqual(parse_te(' MIN '),'min')
        self.assertEqual(parse_te('60'),60.0)

if __name__=='__main__':unittest.main()
