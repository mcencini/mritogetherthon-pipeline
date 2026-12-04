"""Compare matched KomaMRI fat-saturation simulations (research use)."""
from pathlib import Path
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


def regrid(geometry, lines):
    nx,ny,fx,fy = geometry
    grid = (np.arange(nx)-nx//2)/fx
    k = np.zeros((nx,ny),complex)
    mask = np.zeros(ny,bool)
    for traj,signal in lines:
        row = int(np.rint(np.mean(traj[:,1])*fy))+ny//2
        if not 0 <= row < ny or mask[row]:
            raise ValueError(f'Unexpected or duplicate ky row {row}')
        k[:,row] = interpolate_kb(traj[:,0],signal,grid,1/fx)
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


METHODS = ('none','chess','spir','spair','stir')
NAMES = ('original','boundary_fat')
raw = {(phantom,method):read_mrd(OUT / f'raw_{phantom}_{method}.mrd')
       for phantom in NAMES for method in METHODS}
reference_geometry, reference_lines = raw[('original','none')]
for key,(geometry,lines) in raw.items():
    if geometry != reference_geometry or len(lines) != len(reference_lines):
        raise ValueError(f'{key}: acquisition geometry differs')
    for (a,_),(b,_) in zip(reference_lines,lines):
        if not np.allclose(a,b,atol=1e-3,rtol=1e-6):
            raise ValueError(f'{key}: ADC trajectories differ')

zero={}; pocs_images={}; ky_mask=None
for key,(geometry,lines) in raw.items():
    k,mask=regrid(geometry,lines)
    if ky_mask is not None and not np.array_equal(mask,ky_mask):
        raise ValueError(f'{key}: mismatched ky mask')
    ky_mask=mask
    zero[key]=ifft2c(k)
    pocs_images[key]=pocs(k,mask)
    np.testing.assert_allclose(fft2c(pocs_images[key])[:,mask],k[:,mask],rtol=1e-9,atol=1e-7)

fat={method:zero[('boundary_fat',method)]-zero[('original',method)] for method in METHODS}
fat_baseline=np.linalg.norm(fat['none'])
water_baseline=np.linalg.norm(zero[('original','none')])
if min(fat_baseline,water_baseline)<=0:
    raise ValueError('Baseline signal is zero')
results={method:{'fat_relative_l2':float(np.linalg.norm(fat[method])/fat_baseline),
                 'water_relative_l2':float(np.linalg.norm(zero[('original',method)])/water_baseline)}
         for method in METHODS}
print('Method   fat L2/no-prep  original-phantom L2/no-prep')
for method,metrics in results.items():
    print(f"{method:7s}  {metrics['fat_relative_l2']:.5f}          {metrics['water_relative_l2']:.5f}")

# POCS is nonlinear: display these images but derive signal ratios from the
# linear zero-filled complex reconstructions above. All image panels share a scale.
fig,axes=plt.subplots(2,len(METHODS),figsize=(18,6.2),constrained_layout=True)
scale=np.percentile(np.abs(pocs_images[('original','none')]),99.7)
for row,phantom in enumerate(NAMES):
    for col,method in enumerate(METHODS):
        ax=axes[row,col]; im=np.abs(pocs_images[(phantom,method)])
        ax.imshow(im.T,origin='lower',cmap='gray',vmin=0,vmax=scale,aspect='equal')
        ax.set_title(f"{method.upper()}\n{'original' if row==0 else 'boundary fat'}",fontsize=10)
        ax.set_xlabel('Readout pixel')
        if col==0: ax.set_ylabel('Phase-encode pixel')
fig.suptitle('Simulated b=0 magnitude images: common display window; POCS reconstruction')
fig.savefig(OUT/'all_methods_reconstruction.png',dpi=170)

fig2,axes2=plt.subplots(1,len(METHODS),figsize=(18,3.5),constrained_layout=True)
fat_scale=np.percentile(np.abs(fat['none']),99.7)
for ax,method in zip(axes2,METHODS):
    ax.imshow(np.abs(fat[method]).T,origin='lower',cmap='magma',vmin=0,vmax=fat_scale,aspect='equal')
    ax.set_title(f"{method.upper()} | ratio {results[method]['fat_relative_l2']:.3f}")
    ax.set_xlabel('Readout pixel')
axes2[0].set_ylabel('Phase-encode pixel')
fig2.suptitle('Synthetic fat only: complex subtraction before POCS, common scale')
fig2.savefig(OUT/'all_methods_fat_component.png',dpi=170)

info={'field_t':1.5, 'b_s_mm2':0, 'te_ms':47, 'tr_s':8,
      'inversion_time_ms':243, 'fat_t1_ms':350, 'outer_t1_ms':1510,
      'original_spins':65295, 'synthetic_fat_spins':63648, 'fat_offresonance_hz':-220.3308,
      'results':results,
      'metric_note':'Norm ratios are calculated from complex, zero-filled images before nonlinear POCS. Fat component = boundary-fat minus original complex image for the same method.',
      'simulation_note':'Static phantom; 32 through-slice fat samples; no noise, uniform B0/B1 and perfect single-frequency fat.'}
(OUT/'comparison_metrics.json').write_text(json.dumps(info,indent=2)+'\n')
np.savez_compressed(OUT/'reconstructed_images.npz',
    **{f'{p}_{m}_zero':v for (p,m),v in zero.items()},
    **{f'{p}_{m}_pocs':v for (p,m),v in pocs_images.items()},
    **{f'fat_component_{m}':v for m,v in fat.items()},ky_mask=ky_mask)
print('Saved comparisons and metrics to',OUT)
