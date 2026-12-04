import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phantom_reconstruction import sinc_interpolate

class SincInterpolationTests(unittest.TestCase):
    def test_uniform_samples_and_reversed_order(self):
        x=np.arange(-8.,9.)
        values=np.exp(0.4j*x) + 0.2*np.cos(x)
        np.testing.assert_allclose(sinc_interpolate(x,values,x,1),values,atol=1e-9)
        np.testing.assert_allclose(sinc_interpolate(x[::-1],values[::-1],x,1),values,atol=1e-9)

    def test_nonuniform_constant_and_no_extrapolation(self):
        x=np.array([-3.,-2.2,-1.1,0.,1.1,2.2,3.])
        target=np.array([-4.,-2.5,0.,2.5,4.])
        result=sinc_interpolate(x,np.full(len(x),2+3j),target,1)
        np.testing.assert_allclose(result[1:-1],2+3j,atol=1e-9)
        np.testing.assert_equal(result[[0,-1]],0)

    def test_nonuniform_bandlimited_complex_signal(self):
        x=np.arange(-12.,13.)
        x[1:-1] += .12*np.sin(x[1:-1])
        grid=np.arange(-9.5,10,.5)
        truth=np.exp(.2j*grid)
        result=sinc_interpolate(x,np.exp(.2j*x),grid,1)
        np.testing.assert_allclose(result,truth,atol=.03,rtol=0)

    def test_duplicate_positions_rejected(self):
        with self.assertRaisesRegex(ValueError,'distinct'):
            sinc_interpolate(np.array([0,0]),np.array([1,2]),np.array([0]),1)

if __name__=='__main__': unittest.main()
