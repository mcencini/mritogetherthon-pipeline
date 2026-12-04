"""Compare matched KomaMRI fat-saturation simulations (research use)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "day2" / "simulation"))
from phantom_reconstruction import sinc_interpolate
import json, os
import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.linalg import cho_factor, cho_solve
import xml.etree.ElementTree as ET

OUT = Path(os.environ.get('FAT_COMPARE_DIR', '/tmp/fat_methods_study'))
NAV_FLAG = 1 << 22


def read_mrd(path):
    with h5py.File(path, 'r') as f:
        records = f['dataset/data'][:]
        xml = ET.fromstring(f['dataset/xml'][0])
    ns = {'m': 'http://www.ismrm.org/ISMRMRD'}
    def val(p):
        return float(xml.find('.//m:encoding/m:encodedSpace/' + p, ns).text)
    nx, ny = int(val('m:matrixSize/m:x')), int(val('m:matrixSize/m:y'))
    fx, fy = val('m:fieldOfView_mm/m:x') / 1000, val('m:fieldOfView_mm/m:y') / 1000
    params = {e.find('m:name',ns).text: float(e.find('m:value',ns).text)
              for e in xml.findall('.//m:userParameterDouble',ns)}
    scale = np.array([params['KomaTrajectoryScaleX'],params['KomaTrajectoryScaleY'],params['KomaTrajectoryScaleZ']])
    lines = []
    for record in records:
        h = record['head']
        if int(h['flags']) & NAV_FLAG:
            continue
        n, d, nc = int(h['number_of_samples']), int(h['trajectory_dimensions']), int(h['active_channels'])
        if d != 3 or nc != 1 or int(h['idx']['slice']) != 0:
            raise ValueError('Expected one slice, one receive channel and 3-D Koma trajectory')
        traj = record['traj'].reshape(n,d) * scale
        v = record['data'].reshape(n,2)
        signal = v[:,0] + 1j * v[:,1]
        lines.append((traj, signal))
    return (nx,ny,fx,fy), lines


def kaiser_bessel(u, width=4.0, beta=8.6):
    z = 2*np.abs(u)/width
    out = np.zeros_like(z,dtype=float)
    valid = z < 1
    out[valid] = np.i0(beta*np.sqrt(1-z[valid]**2))/np.i0(beta)
    return out


_cache = {}
def interpolate_kb(x, signal, grid, step):
    order = np.argsort(x)
    x, signal = x[order], signal[order]
    key = (np.round(x/step,5).tobytes(), np.round(grid/step,5).tobytes())
    if key not in _cache:
        native, target = x/step, grid/step
        matrix = kaiser_bessel(native[:,None]-native[None,:])
        matrix.flat[::len(x)+1] += 1e-10
        factor = cho_factor(matrix, lower=True)
        eval_matrix = kaiser_bessel(target[:,None]-native[None,:])
        denominator = eval_matrix @ cho_solve(factor, np.ones(len(x)))
        valid = (grid>=x[0]) & (grid<=x[-1]) & (np.abs(denominator)>1e-8)
        _cache[key] = factor, eval_matrix, denominator, valid
    factor, eval_matrix, denominator, valid = _cache[key]
    result = np.zeros(len(grid),complex)
    result[valid] = (eval_matrix[valid] @ cho_solve(factor,signal)) / denominator[valid]
    return result


def fft2c(im):
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(im),norm='ortho'))


def ifft2c(k):
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(k),norm='ortho'))


def regrid(geometry, lines, interpolation='kaiser'):
    if interpolation not in ('kaiser', 'sinc'):
        raise ValueError('interpolation must be kaiser or sinc')
    nx,ny,fx,fy = geometry
    grid = (np.arange(nx)-nx//2)/fx
    k = np.zeros((nx,ny),complex)
    mask = np.zeros(ny,bool)
    for traj,signal in lines:
        row = int(np.rint(np.mean(traj[:,1])*fy))+ny//2
        if not 0 <= row < ny or mask[row]:
            raise ValueError(f'Unexpected or duplicate ky row {row}')
        interpolate = interpolate_kb if interpolation == 'kaiser' else sinc_interpolate
        k[:,row] = interpolate(traj[:,0],signal,grid,1/fx)
        mask[row] = True
    return k,mask


def pocs(k, mask, iterations=24):
    ny = k.shape[1]; center=ny//2
    if not mask[center]:
        raise ValueError('No central ky line')
    radius=0
    while (center-radius-1>=0 and center+radius+1<ny and
           mask[center-radius-1] and mask[center+radius+1]):
        radius += 1
    if radius < 2:
        raise ValueError('Insufficient central overlap for POCS')
    low=np.zeros_like(k)
    low[:,center-radius:center+radius+1]=k[:,center-radius:center+radius+1]
    phase=np.exp(1j*np.angle(ifft2c(low)))
    image=ifft2c(k)
    for _ in range(iterations):
        updated=fft2c(phase*np.real(phase.conj()*image))
        updated[:,mask]=k[:,mask]
        image=ifft2c(updated)
    return image
