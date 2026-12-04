"""Analysis stage: dwi.nii.gz, bvals -> adc.nii.gz (mm2/s), ivim_f / ivim_D / ivim_Dstar, flow_fraction, metrics.json

Per voxel: (1) ADC = mono-exponential fit on b >= 200 s/mm2 (insensitive to the fast, flow-driven part of the decay),
(2) segmented IVIM with bounded NLLS (S0, f, D, D*), (3) Gamma-mixed Brownian model (1 + theta b)^-k as an alternative,
BIC to choose between mono / IVIM / Gamma. D* is reported but flagged when it sits at its bound (not identifiable).
usage: python analyze.py DWI.nii.gz BVALS OUT_DIR
"""
import sys, os, json
import numpy as np, nibabel as nib
from scipy.optimize import least_squares
from multiprocessing import Pool

dwi_path, bvals_path, out_dir = sys.argv[1:4]
os.makedirs(out_dir, exist_ok=True)
img = nib.load(dwi_path); d = img.get_fdata(dtype=np.float64)[:, :, :, :]
b_all = np.loadtxt(bvals_path).ravel(); nv_all = len(b_all)
assert d.shape[3] == nv_all
# optional: flow-compensated volumes (file `flowcomp` next to bvals) and the effective waveforms of every volume (diffusion_waveforms.npz)
fc_path = os.path.join(os.path.dirname(os.path.abspath(bvals_path)), 'flowcomp'); wf_path = os.path.join(os.path.dirname(os.path.abspath(bvals_path)), 'diffusion_waveforms.npz')
fc = np.loadtxt(fc_path).ravel().astype(bool) if os.path.exists(fc_path) else np.zeros(nv_all, bool)
nc = ~fc
d_all = d; d = d_all[..., nc]; b = b_all[nc]; nv = len(b)            # the classic models (mono, IVIM, Gamma) use the non-compensated volumes only
DSMAX = 1000.0                                                           # D* upper bound, 1e-3 mm2/s units

mono = lambda p, b: p[0] * np.exp(-b * p[1] * 1e-3)
ivim = lambda p, b: p[0] * (p[1] * np.exp(-b * p[3] * 1e-3) + (1 - p[1]) * np.exp(-b * p[2] * 1e-3))
gam = lambda p, b: p[0] * (1 + p[1] * 1e-3 * b) ** (-p[2])

def fit(y):
    s0 = max(y[0], 1e-6); out = {}
    hi = b >= 200
    # ADC on the high b-values (flow-insensitive)
    ok = y[hi] > 0
    if ok.sum() >= 2:
        c = np.polyfit(b[hi][ok], np.log(y[hi][ok]), 1); adc = max(-c[0] * 1e3, 0.0); D0 = np.clip(adc, .05, 3.5)
        f0 = np.clip(1 - np.exp(c[1]) / s0, .02, .8)
    else: adc, D0, f0 = np.nan, 1.5, .3
    out['adc'] = adc
    r = least_squares(lambda p: mono(p, b) - y, [s0, 1.5], bounds=([0, 0], [4 * s0, 6]), x_scale=[s0, 1]); out['mono_rss'] = np.sum(r.fun ** 2)
    best = None
    for Ds in (15., 80., 300.):
        p0 = np.clip([s0, f0, D0, max(Ds, D0 + 1)], [1e-9, 1e-3, .06, 3.1], [1e9, .95, 3.9, DSMAX - 1])
        r = least_squares(lambda p: ivim(p, b) - y, p0, bounds=([0, 0, .05, 3], [4 * s0, .95, 4, DSMAX]), x_scale=[s0, .3, 1, 30])
        if best is None or r.cost < best.cost: best = r
    out['ivim'] = best.x; out['ivim_rss'] = np.sum(best.fun ** 2)
    bg = None
    for k0 in (.5, 3.):
        r = least_squares(lambda p: gam(p, b) - y, [s0, 1.5 / k0, k0], bounds=([0, 0, .05], [4 * s0, 500, 200]), x_scale=[s0, 1, 1])
        if bg is None or r.cost < bg.cost: bg = r
    out['gam'] = bg.x; out['gam_rss'] = np.sum(bg.fun ** 2)
    return out

b0 = d[..., b == 0].mean(-1)
thr = 0.3 * np.percentile(b0, 99)
mask = b0 > thr
idx = np.argwhere(mask)
print(f'{mask.sum()} voxels in the mask (b=0 > 30 % of the 99th percentile)')
with Pool() as P: res = P.map(fit, [d[tuple(i)] for i in idx], chunksize=32)
maps = {k: np.full(mask.shape, np.nan, np.float32) for k in ['adc', 'f', 'D', 'Dstar', 'k', 'theta', 'best', 'dBIC_ivim_mono']}
bic = lambda rss, k: nv * np.log(max(rss, 1e-12) / nv) + k * np.log(nv)
for i, r in zip(idx, res):
    i = tuple(i)
    maps['adc'][i] = r['adc'] * 1e-3                                       # mm2/s
    maps['f'][i], maps['D'][i], maps['Dstar'][i] = r['ivim'][1], r['ivim'][2] * 1e-3, r['ivim'][3] * 1e-3
    maps['theta'][i], maps['k'][i] = r['gam'][1] * 1e-3, r['gam'][2]
    bs = [bic(r['mono_rss'], 2), bic(r['ivim_rss'], 4), bic(r['gam_rss'], 3)]
    maps['best'][i] = int(np.argmin(bs)); maps['dBIC_ivim_mono'][i] = bs[0] - bs[1]

# ---------------- flow analysis with flow-compensated volumes ----------------
flow = {}
if fc.any() and os.path.exists(wf_path):
    W = np.load(wf_path); dtw = float(W['dt']); GAM = 2 * np.pi          # waveforms in Hz/m: phase = 2 pi ∫ g x
    from scipy.signal import lfilter
    TAUS = np.logspace(np.log10(1e-3), np.log10(1.0), 40)
    def lam1(g, tau):                                                     # Lambda for sigma_v = 1 m/s, OU velocity correlation time tau
        M = np.cumsum(g.astype(float)) * dtw; y = lfilter([dtw], [1, -np.exp(-dtw / tau)], M)
        return 0.5 * GAM ** 2 * np.sum(M * (2 * y - M * dtw)) * dtw
    LAM = np.array([[lam1(W[f'g{i}'], t) if b_all[i] > 0 else 0.0 for t in TAUS] for i in range(nv_all)])      # (volumes, taus)
    ib0 = np.where((b_all == 0) & nc)[0][0]
    S0v = d_all[..., ib0]
    # (1) model-free: signal recovered by compensation at matched b, and the loss that compensation does not remove
    low = [i for i in range(nv_all) if fc[i]]
    rec, ncs, fcs = [], [], []
    for i in low:
        j = np.where((b_all == b_all[i]) & nc)[0][0]
        rec.append((d_all[..., i] - d_all[..., j]) / np.maximum(S0v, 1e-9)); fcs.append(d_all[..., i] / np.maximum(S0v, 1e-9))
    flow['coherent_fraction'] = np.mean(rec, 0); flow['incoherent_loss'] = 1 - np.mean(fcs, 0)
    # (2) joint model: S/S0 = (1-f) e^{-bD} + f (1 + theta Lambda1_i(tau))^-k   (OU velocity, Gamma-distributed speed variance, tissue Gaussian)
    def model(p, lam_i):
        f, D, lth, k, ltau = p
        L = np.array([np.interp(ltau, np.log(TAUS), lam_i[i]) for i in range(nv_all)])
        return (1 - f) * np.exp(-b_all * D * 1e-3) + f * (1 + np.exp(lth) * L) ** (-k)
    def fit_ou(yy):
        best = None
        for lt0 in (np.log(5e-3), np.log(30e-3), np.log(200e-3)):
            for lth0 in (np.log(1e-6), np.log(1e-5)):
                r = least_squares(lambda p: model(p, LAM) - yy, [0.5, 1.0, lth0, 1.0, lt0],
                                  bounds=([0, 0, np.log(1e-9), 0.2, np.log(1.05e-3)], [0.98, 4, np.log(1e-2), 20, np.log(0.99)]))
                if best is None or r.cost < best.cost: best = r
        return best.x, np.sqrt(np.mean(best.fun ** 2))
    Y = d_all[mask] / np.maximum(S0v[mask][:, None], 1e-9)
    with Pool() as P: ou = P.map(fit_ou, list(Y), chunksize=16)
    for key in ('f', 'D', 'theta', 'k', 'tau', 'rmse', 'mean_speed'): flow[key] = np.full(mask.shape, np.nan, np.float32)
    for i, (p, e) in zip(idx, ou):
        i = tuple(i); flow['f'][i], flow['D'][i] = p[0], p[1] * 1e-3
        flow['theta'][i], flow['k'][i], flow['tau'][i], flow['rmse'][i] = np.exp(p[2]), p[3], np.exp(p[4]), e
        flow['mean_speed'][i] = np.sqrt(p[3] * np.exp(p[2]))                      # rms speed per component (m/s)
    for k_, n_ in (('coherent_fraction', 'flow_coherent_fraction'), ('incoherent_loss', 'flow_incoherent_loss'), ('f', 'flow_f'), ('D', 'flow_D'), ('tau', 'flow_tau'), ('k', 'flow_k'), ('mean_speed', 'flow_speed_rms'), ('rmse', 'flow_fit_rmse')):
        arr = np.where(mask, flow[k_], np.nan).astype(np.float32); flow[k_] = arr
        nib.save(nib.Nifti1Image(arr, img.affine), os.path.join(out_dir, n_ + '.nii.gz'))

names = {'adc': 'adc', 'f': 'ivim_f', 'D': 'ivim_D', 'Dstar': 'ivim_Dstar', 'k': 'gamma_k', 'theta': 'gamma_theta', 'best': 'best_model', 'dBIC_ivim_mono': 'dBIC_ivim_vs_mono'}
for k, n in names.items(): nib.save(nib.Nifti1Image(maps[k], img.affine), os.path.join(out_dir, n + '.nii.gz'))
m = mask
corner = np.concatenate([d[:8, :8, 0, :].ravel(), d[-8:, :8, 0, :].ravel()])
sigma = float(corner.mean() / np.sqrt(np.pi / 2))
dstar = maps['Dstar'][m] * 1e3
metrics = {'n_voxels': int(m.sum()), 'n_volumes': int(nv), 'noise_sigma': sigma, 'snr_b0': float(np.median(b0[m]) / sigma) if sigma > 0 else None,
           'adc_median_mm2s': float(np.nanmedian(maps['adc'][m])), 'ivim_f_median': float(np.nanmedian(maps['f'][m])),
           'ivim_D_median_mm2s': float(np.nanmedian(maps['D'][m])), 'ivim_Dstar_median_mm2s': float(np.nanmedian(maps['Dstar'][m])),
           'frac_voxels_Dstar_at_bound': float(np.mean(dstar >= 0.98 * DSMAX)),
           'frac_voxels_ivim_preferred_bic': float(np.mean(maps['dBIC_ivim_mono'][m] > 0)),
           'frac_best_mono': float(np.mean(maps['best'][m] == 0)), 'frac_best_ivim': float(np.mean(maps['best'][m] == 1)), 'frac_best_gamma': float(np.mean(maps['best'][m] == 2)),
           'signal_drop_b0_to_lowest_b': float(1 - np.median(d[..., np.where(b == np.sort(b[b > 0])[0])[0]][m] / b0[m])) if nv > 1 else None, 'lowest_nonzero_b': float(np.sort(b[b > 0])[0])}
if flow:
    metrics.update({'n_flow_compensated_volumes': int(fc.sum()), 'flow_coherent_fraction_median': float(np.nanmedian(flow['coherent_fraction'][m])),
                    'flow_incoherent_loss_median': float(np.nanmedian(flow['incoherent_loss'][m])), 'flow_tau_median_s': float(np.nanmedian(flow['tau'][m])),
                    'flow_f_median': float(np.nanmedian(flow['f'][m])), 'flow_speed_rms_median_m_s': float(np.nanmedian(flow['mean_speed'][m])),
                    'flow_fit_rmse_median': float(np.nanmedian(flow['rmse'][m]))})
json.dump(metrics, open(os.path.join(out_dir, 'metrics.json'), 'w'), indent=1)
print(json.dumps(metrics, indent=1))
