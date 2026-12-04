"""Fat-preparation timing and configuration regression tests."""
import contextlib
import copy
import io
from pathlib import Path
import tempfile
import unittest
import warnings
import pypulseq as pp
from tools.compile_sequence import DEFAULT_CONFIG, _validate, compile_protocol


class FatMethodsTests(unittest.TestCase):
    def test_each_method_preserves_tr_and_inversion_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            for method in ('none','chess','spir','spair','stir'):
                with self.subTest(method=method):
                    c=copy.deepcopy(DEFAULT_CONFIG)
                    c['geometry']['n_slices']=2
                    c['diffusion']['b_values_s_mm2']=[0]
                    c['fat_suppression']['enabled']=method!='none'
                    c['fat_suppression']['method']=method
                    c['output']['directory']=tmp
                    c['output']['prefix']=method
                    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        result=compile_protocol(c)
                    seq=pp.Sequence();seq.read(str(Path(tmp)/result['encodings'][0]['file']))
                    ok, errors=seq.check_timing();self.assertTrue(ok,str(errors))
                    self.assertAlmostEqual(seq.duration()[0],8,places=4)
                    self.assertEqual(seq.definitions['FatSuppressionMethod'],method)
                    centers=[];time=0
                    for idx in seq.block_events:
                        block=seq.get_block(idx)
                        if block.rf is not None:
                            centers.append((block.rf.use,time+block.rf.delay+pp.calc_rf_center(block.rf)[0]))
                        time+=block.block_duration
                    inversions=[i for i,v in enumerate(centers) if v[0]=='inversion']
                    if method in ('spir','spair','stir'):
                        self.assertEqual(len(inversions),2)
                        for i in inversions:
                            self.assertEqual(centers[i+1][0],'excitation')
                            self.assertAlmostEqual(centers[i+1][1]-centers[i][1],.243,places=5)
                    else:
                        self.assertEqual(len(inversions),0)

    def test_legacy_boolean_maps_to_chess(self):
        for enabled in (False,True):
            c=copy.deepcopy(DEFAULT_CONFIG)
            del c['fat_suppression']['method']
            c['fat_suppression']['enabled']=enabled
            self.assertEqual(_validate(c)[0]['fat_suppression']['method'],'chess' if enabled else 'none')

    def test_impossibly_short_ti_fails(self):
        c=copy.deepcopy(DEFAULT_CONFIG)
        c['geometry']['n_slices']=1
        c['diffusion']['b_values_s_mm2']=[0]
        c['fat_suppression']['method']='stir'
        c['fat_suppression']['inversion_time_ms']=1
        with tempfile.TemporaryDirectory() as tmp:
            c['output']['directory']=tmp
            with self.assertRaisesRegex(ValueError,'Inversion time'):
                with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    compile_protocol(c)
            self.assertFalse(list(Path(tmp).glob('*.seq')))


if __name__=='__main__':
    unittest.main()
