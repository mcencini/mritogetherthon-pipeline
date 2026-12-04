"""Shared ISMRMRD and EPI reconstruction routines for the team phantom."""

import xml.etree.ElementTree as ET

import h5py
import numpy as np
from scipy.linalg import cho_factor, cho_solve


NAV_FLAG = 1 << 22


def load_mrd(path):
    with h5py.File(path) as f:
        records=f['dataset/data'][:]
        header=ET.fromstring(f['dataset/xml'][0])
    ns={'m':'http://www.ismrm.org/ISMRMRD'}
    def read(tag): return float(header.find('.//m:encoding/m:encodedSpace/'+tag,ns).text)
    params={e.find('m:name',ns).text: float(e.find('m:value',ns).text)
            for e in header.findall('.//m:userParameterDouble',ns)}
    geometry=(int(read('m:matrixSize/m:x')),int(read('m:matrixSize/m:y')),
              read('m:fieldOfView_mm/m:x')/1000,read('m:fieldOfView_mm/m:y')/1000)
    return records,geometry,np.array([params['KomaTrajectoryScaleX'],params['KomaTrajectoryScaleY'],params['KomaTrajectoryScaleZ']])

def data_and_trajectory(rec, scale):
    head = rec["head"]
    samples = int(head["number_of_samples"])
    dimensions = int(head["trajectory_dimensions"])
    if int(head["active_channels"]) != 1 or dimensions not in (2, 3):
        raise ValueError("Expected one channel and a two- or three-dimensional trajectory")
    values = rec["data"].reshape(samples, 2)
    signal = values[:, 0] + 1j * values[:, 1]
    return signal, rec["traj"].reshape(samples, dimensions) * scale[:dimensions]

def signal_only(rec):
    h=rec['head']; n=int(h['number_of_samples'])
    if int(h['active_channels'])!=1: raise ValueError('Expected one channel')
    values=rec['data'].reshape(n,2)
    return values[:,0]+1j*values[:,1]

def validate_pair(original,delayed):
    a,geo,_=original; b,geo2,_=delayed
    if geo != geo2 or len(a) != len(b): raise ValueError('Geometry or acquisition count differs')
    for i,(u,v) in enumerate(zip(a,b)):
        h,g=u['head'],v['head']
        for key in ('idx','flags','number_of_samples','active_channels','trajectory_dimensions','sample_time_us'):
            if not np.array_equal(h[key],g[key]): raise ValueError(f'Acquisition {i} differs: {key}')
    print(f'Validated {len(a)} paired acquisitions; geometry, labels and flags match.')


def phase_encode_row(trajectory, ny, fov_y):
    return int(np.rint(np.mean(trajectory[:, 1]) * fov_y)) + ny // 2


def ifft2c(k):
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(k),norm='ortho'))

def kaiser_bessel(u,width=4.0,beta=8.6):
    # Compact radial basis kernel in units of Cartesian k-space grid spacing.
    z=2*np.abs(u)/width; out=np.zeros_like(z,dtype=float); inside=z<1
    out[inside]=np.i0(beta*np.sqrt(1-z[inside]**2))/np.i0(beta)
    return out

_interpolation_cache={}
def kb_interpolate(x,signal,grid,dx):
    # x must be increasing. K c = signal; interpolation is K(target, x) c.
    # A tiny relative ridge protects against near-coincident sampling locations.
    key=(np.round(x/dx,5).tobytes(),np.round(grid/dx,5).tobytes())
    if key not in _interpolation_cache:
        native=x/dx; targets=grid/dx
        matrix=kaiser_bessel(native[:,None]-native[None,:])
        matrix.flat[::len(x)+1] += 1e-10
        fact=cho_factor(matrix,lower=True,check_finite=True)
        eval_matrix=kaiser_bessel(targets[:,None]-native[None,:])
        norm=eval_matrix@cho_solve(fact,np.ones(len(x)))
        valid=(grid>=x[0]) & (grid<=x[-1]) & (np.abs(norm)>1e-8)
        _interpolation_cache[key]=(fact,eval_matrix,norm,valid)
    fact,eval_matrix,norm,valid=_interpolation_cache[key]
    out=np.zeros(len(grid),complex)
    out[valid]=(eval_matrix[valid]@cho_solve(fact,signal))/norm[valid]
    return out


_sinc_cache = {}
def sinc_interpolate(x, signal, grid, dx, rcond=1e-6):
    """Global sinc-kernel interpolation for nonuniform samples.

    A truncated-SVD pseudoinverse stabilises the dense nonuniform sinc
    system. All acquired samples contribute; this is not a finite-window
    sinc or a NUFFT. No values are extrapolated beyond the measured support.
    """
    x = np.asarray(x, dtype=float)
    signal = np.asarray(signal)
    grid = np.asarray(grid, dtype=float)
    if x.ndim != 1 or signal.shape != x.shape or len(x) < 2 or dx <= 0:
        raise ValueError('Expected matching one-dimensional samples and positive spacing')
    order = np.argsort(x)
    x, signal = x[order], signal[order]
    if np.any(np.diff(x) <= 0):
        raise ValueError('Sinc interpolation requires distinct kx positions')
    key = (np.round(x/dx, 5).tobytes(), np.round(grid/dx, 5).tobytes(), float(rcond))
    if key not in _sinc_cache:
        native, targets = x/dx, grid/dx
        matrix = np.sinc(native[:, None] - native[None, :])
        inverse = np.linalg.pinv(matrix, rcond=rcond, hermitian=True)
        weights = np.sinc(targets[:, None] - native[None, :]) @ inverse
        norm = weights @ np.ones(len(x))
        valid = (grid >= x[0]) & (grid <= x[-1]) & (np.abs(norm) > 1e-8)
        _sinc_cache[key] = weights, norm, valid
    weights, norm, valid = _sinc_cache[key]
    out = np.zeros(len(grid), dtype=complex)
    out[valid] = (weights[valid] @ signal) / norm[valid]
    return out

def ifft1c(x): return np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(x),norm='ortho'))
def fft1c(x): return np.fft.fftshift(np.fft.fft(np.fft.ifftshift(x),norm='ortho'))

def reconstruct(original,delayed,slice_id,signal_mode='delayed',phase_correction=None,interpolation='kaiser'):
    if interpolation not in ('kaiser', 'sinc'): raise ValueError('interpolation must be kaiser or sinc')
    orig,geometry,scale=original; delayed_records=delayed[0]
    nx,ny,fx,fy=geometry; grid=(np.arange(nx)-nx//2)/fx
    xx=(np.arange(nx)-nx//2)/nx
    k=np.zeros((nx,ny),complex); mask=np.zeros(ny,bool)
    for old,new in zip(orig,delayed_records):
        h=old['head']
        if int(h['idx']['slice'])!=slice_id or int(h['flags']) & NAV_FLAG: continue
        s0,t0=data_and_trajectory(old,scale)
        signal=s0 if signal_mode=='original' else signal_only(new)
        tx=t0[:,0]; polarity=1 if tx[-1]>tx[0] else -1
        row=phase_encode_row(t0, ny, fy)
        if not (0<=row<ny) or mask[row]: raise ValueError(f'Unexpected/duplicate ky row {row}')
        order=np.argsort(tx); x=tx[order]
        if np.any(np.diff(x)<=0): raise ValueError('Nonmonotonic kx')
        interpolate = kb_interpolate if interpolation == 'kaiser' else sinc_interpolate
        line=interpolate(x,signal[order],grid,1/fx)
        if phase_correction is not None:
            slope, offset = phase_correction
            line=fft1c(ifft1c(line)*np.exp(-0.5j*polarity*(slope*xx+offset)))
        k[:,row]=line; mask[row]=True
    if not mask.any(): raise ValueError('No imaging echoes in this slice')
    return k,ifft2c(k),mask
