"""In vivo placenta DWI processing: Nottingham (IVIM, 19 b) and Hannover ZEBRA 0.55T (T2*-ADC, T2*-IVIM).

Run:  python3 -I process.py      -> writes invivo_results.npz next to this file
Nottingham models (S/S0 vs b):
  mono   : exp(-b D)
  ivim   : f exp(-b D*) + (1-f) exp(-b D)
  gamma  : (1 + theta b)^-k            (Gamma-mixed Brownian, the winner on the phantom)
Hannover (b, TE) models, direction-averaged:
  adc    : S0 exp(-TE/T2s) exp(-b D)
  ivim2c : S0 [ f exp(-TE/T2b - b D*) + (1-f) exp(-TE/T2t - b D) ]
"""
import glob, os, numpy as np, nibabel as nb
from scipy.optimize import least_squares
from multiprocessing import Pool

import sys, glob as _glob, zipfile
OUT_NPZ = sys.argv[1] if len(sys.argv) > 1 else 'invivo_results.npz'
def _first(*cands):
    for c in cands:
        hit = _glob.glob(os.path.expanduser(c), recursive=True)
        if hit: return hit[0]
    raise FileNotFoundError(cands)
NOT = _first('~/data/placenta-dwi/placenta_DWI.nii.gz', '~/inVivo/Nottingham/placenta_DWI.nii.gz', os.environ.get('NOTTINGHAM', '/nonexistent'))
def _zebra():
    d = _first('~/data/zebra-placenta/scan', '~/inVivo/Hannover/scan', os.environ.get('ZEBRA_SCAN', '/nonexistent'), '~/inVivo/Hannover/zebra-placenta.zip')
    if d.endswith('.zip'):                                                # unpack once next to the output
        dest = os.path.join(os.path.dirname(os.path.abspath(OUT_NPZ)), 'zebra_unpacked'); 
        if not os.path.isdir(dest): zipfile.ZipFile(d).extractall(dest)
        d = os.path.join(dest, 'scan')
    return d
HAN = _zebra()
B_NOT = np.array([0,1,3,9,18,32,54,88,110,147,180,200,230,270,300,350,400,450,500], float)

# ---------------------------------------------------------------- Nottingham
def f_mono(p, b):  return p[0]*np.exp(-b*p[1]*1e-3)                  # p = S0, D[1e-3 mm2/s]
def f_ivim(p, b):  return p[0]*(p[1]*np.exp(-b*p[3]*1e-3) + (1-p[1])*np.exp(-b*p[2]*1e-3))  # S0,f,D,D*
def f_gam(p, b):   return p[0]*(1+p[1]*1e-3*b)**(-p[2])               # S0,theta[1e-3 mm2/s],k

def fit_not(y):
    s0 = max(y[0], 1.0)
    out = {}
    def run(fun, p0, lo, hi):
        r = least_squares(lambda p: fun(p, B_NOT) - y, p0, bounds=(lo, hi), x_scale=np.abs(p0)+1e-3)
        return r.x, np.sqrt(np.mean(r.fun**2))
    # mono, all b
    p, e = run(f_mono, [s0, 1.5], [0, 0], [3*s0, 6]);                    out['mono'] = (p, e)
    # IVIM: segmented init (D from b>=200 log-linear), then full NLLS (best of two starts)
    hi = B_NOT >= 200
    c = np.polyfit(B_NOT[hi], np.log(np.maximum(y[hi], 1e-3)), 1)
    D0 = np.clip(-c[0]*1e3, 0.2, 3); f0 = np.clip(1-np.exp(c[1])/s0, 0.02, 0.6)
    best = None
    for Ds in (20, 60):
        p, e = run(f_ivim, [s0, f0, D0, Ds], [0, 0, 0, 3], [3*s0, 0.8, 4, 300])
        if best is None or e < best[1]: best = (p, e)
    out['ivim'] = best
    # Gamma-mixed Brownian
    best = None
    for k0 in (0.5, 3.0):
        p, e = run(f_gam, [s0, 1.5/k0, k0], [0, 0, 0.05], [3*s0, 200, 200])
        if best is None or e < best[1]: best = (p, e)
    out['gamma'] = best
    return out

def process_nottingham():
    d = nb.load(NOT).get_fdata().astype(float)
    mask = d[..., 0] > 0
    idx = np.argwhere(mask)
    with Pool() as pool:
        res = pool.map(fit_not, [d[i, j] for i, j in idx])
    nx, ny = mask.shape
    maps = {k: np.full((nx, ny), np.nan) for k in
            ['mono_D', 'ivim_f', 'ivim_D', 'ivim_Dstar', 'gam_theta', 'gam_k', 'rmse_mono', 'rmse_ivim', 'rmse_gam',
             'aic_mono', 'aic_ivim', 'aic_gam', 'best', 'adc_mean', 'mono_S0', 'ivim_S0', 'gam_S0']}
    n = len(B_NOT)
    for (i, j), r in zip(idx, res):
        maps['mono_D'][i, j] = r['mono'][0][1]
        maps['mono_S0'][i, j], maps['ivim_S0'][i, j], maps['gam_S0'][i, j] = r['mono'][0][0], r['ivim'][0][0], r['gamma'][0][0]
        maps['ivim_f'][i, j], maps['ivim_D'][i, j], maps['ivim_Dstar'][i, j] = r['ivim'][0][1:]
        maps['gam_theta'][i, j], maps['gam_k'][i, j] = r['gamma'][0][1:]
        for nm, kp in (('mono', 2), ('ivim', 4), ('gam', 3)):
            e = r[nm if nm != 'gam' else 'gamma'][1]
            maps['rmse_' + nm][i, j] = e
            maps['aic_' + nm][i, j] = n*np.log(max(e, 1e-9)**2) + 2*kp
        a = np.array([maps['aic_mono'][i, j], maps['aic_ivim'][i, j], maps['aic_gam'][i, j]])
        maps['best'][i, j] = np.argmin(a)
        # mean-signal-free ADC: classic 2-point b=0 / b=200 ... use b in [0,200]
        maps['adc_mean'][i, j] = -np.polyfit(B_NOT[:12], np.log(np.maximum(d[i, j, :12], 1e-3)), 1)[0]*1e3
    # mean-ROI fit
    ym = d[mask].mean(0)
    roi = fit_not(ym)
    return d, mask, maps, roi, ym

# ---------------------------------------------------------------- Hannover
def load_han():
    prot = np.loadtxt(f'{HAN}/grad_echo_scan.txt')
    files = sorted(glob.glob(f'{HAN}/scan_*/*.nii'), key=lambda f: int(f.split('scan_')[-1].split('_')[0]))
    vols = np.concatenate([nb.load(f).get_fdata(dtype=np.float32) for f in files], axis=-1)
    assert vols.shape[-1] == len(prot), (vols.shape, prot.shape)
    mask = nb.load(f'{HAN}/scan_zebra_mask_placenta.nii.gz').get_fdata() > 0
    return prot, vols, mask

def han_average(prot, vols):
    bs = np.unique(prot[:, 3]); tes = np.unique(prot[:, 4])
    out = np.zeros(vols.shape[:3] + (len(bs), len(tes)), np.float32)
    for a, b in enumerate(bs):
        for c, te in enumerate(tes):
            sel = (prot[:, 3] == b) & (prot[:, 4] == te)
            out[..., a, c] = vols[..., sel].mean(-1)
    return bs, tes, out

def fit_han(args):
    y, bs, tes = args            # y shape (nb, nte), normalised by max
    B, T = np.meshgrid(bs, tes, indexing='ij')
    yy = y.ravel()
    # ADC + T2*
    def m1(p):  return p[0]*np.exp(-T/p[1])*np.exp(-B*p[2]*1e-3)
    r1 = least_squares(lambda p: (m1(p) - y).ravel(), [min(y[0, 0]*1.3, 4.9), 150, 1.5],
                       bounds=([0, 10, 0], [5, 2000, 6]), x_scale=[1, 100, 1])
    # two compartments (blood-like pseudo-diffusing fraction with its own T2*)
    def m2(p):
        S0, f, D, Ds, T2t, T2b = p
        return S0*(f*np.exp(-T/T2b - B*Ds*1e-3) + (1-f)*np.exp(-T/T2t - B*D*1e-3))
    best = None
    for Ds0, f0 in ((30, .2), (80, .4)):
        r2 = least_squares(lambda p: (m2(p) - y).ravel(), [min(y[0, 0]*1.3, 4.9), f0, min(r1.x[2], 3.9), Ds0, r1.x[1], r1.x[1]],
                           bounds=([0, 0, 0, 3, 10, 10], [5, .9, 4, 500, 2000, 2000]), x_scale=[1, .3, 1, 30, 100, 100])
        if best is None or r2.cost < best.cost: best = r2
    return r1.x, np.sqrt(np.mean(r1.fun**2)), best.x, np.sqrt(np.mean(best.fun**2))

def process_hannover():
    prot, vols, mask = load_han()
    bs, tes, avg = han_average(prot, vols)
    scale = avg[mask][:, 0, 0].mean()
    idx = np.argwhere(mask)
    jobs = [(avg[tuple(i)] / scale, bs, tes) for i in idx]
    with Pool() as pool:
        res = pool.map(fit_han, jobs, chunksize=64)
    sh = mask.shape
    names = ['S0', 'T2s', 'ADC', 'rmse1', 'S0b', 'f', 'D', 'Dstar', 'T2t', 'T2b', 'rmse2']
    maps = {k: np.full(sh, np.nan, np.float32) for k in names}
    for i, (p1, e1, p2, e2) in zip(idx, res):
        i = tuple(i)
        maps['S0'][i], maps['T2s'][i], maps['ADC'][i], maps['rmse1'][i] = p1[0]*scale, p1[1], p1[2], e1
        (maps['S0b'][i], maps['f'][i], maps['D'][i], maps['Dstar'][i],
         maps['T2t'][i], maps['T2b'][i]) = p2[0]*scale, p2[1], p2[2], p2[3], p2[4], p2[5]
        maps['rmse2'][i] = e2
    return bs, tes, avg, mask, maps, scale

if __name__ == '__main__':
    d, mask, nm, roi, ym = process_nottingham()
    print('Nottingham ROI fits:', {k: (np.round(v[0], 3), round(v[1], 2)) for k, v in roi.items()})
    print('voxels best model [mono, ivim, gamma]:', np.bincount(nm['best'][mask].astype(int), minlength=3))
    bs, tes, avg, hmask, hm, scale = process_hannover()
    print('Hannover median:', {k: float(np.nanmedian(v[hmask])) for k, v in hm.items()})
    np.savez_compressed(OUT_NPZ, not_data=d, not_mask=mask, not_b=B_NOT, not_roi_mean=ym,
                        **{'not_' + k: v for k, v in nm.items()},
                        **{'notroi_' + k: v[0] for k, v in roi.items()}, **{'notroi_rmse_' + k: v[1] for k, v in roi.items()},
                        han_b=bs, han_te=tes, han_avg=avg, han_mask=hmask, han_scale=scale,
                        **{'han_' + k: v for k, v in hm.items()})
