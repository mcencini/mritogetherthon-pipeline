"""Day 3, workstream 3: classical denoising (PCA denoising + noise-floor correction) on the Hannover ZEBRA scan.

Run inside the container, from ~/team/day3/denoising (export OMP_NUM_THREADS=1 first):

    python mppca_hannover.py denoise      # noise sigma and coil count from the background; MP-PCA; genpca; correction
    python mppca_hannover.py compare      # 7 fit variants of the real scan (T2*-ADC all voxels, T2*-IVIM one slice)
    python mppca_hannover.py validate     # synthetic T2*-ADC placenta, known truth, independent + correlated noise
    python mppca_hannover.py validate2c   # synthetic T2*-IVIM placenta (two compartments), correlated noise
    python mppca_hannover.py all          # all four, in order

Everything that holds patient data (images, maps, figures) is written OUTSIDE ~/team, to
~/data/zebra-placenta/day3_denoising (Data Use Statement). Only code and text live in the team folder.

Methods (literature in LITERATURE.md):
- MP-PCA (Veraart et al. 2016): PCA of 5x5x5-voxel x 102-volume patches, noise components removed by the
  Marchenko-Pastur threshold, sigma estimated from the data. Fails with spatially correlated noise
  (Henriques et al. 2023), as on this scan.
- genpca (Henriques et al. 2023 idea, DIPY `genpca`): the same PCA, thresholded with a sigma measured elsewhere.
- Noise model: multi-coil magnitude data follow a non-central chi distribution with L coils (Rician when L = 1;
  St-Jean et al. 2020). E[M] = sigma sqrt(2) G(L+1/2)/G(L) 1F1(-1/2; L; -A^2 / 2 sigma^2), E[M^2] = A^2 + 2 L sigma^2.
  sigma comes from volume differences in the air (robust to L and to spatial correlation); L from the mean of the
  air signal (the noise floor).
- Correction after PCA denoising: the denoised value estimates E[M], so invert the first moment for A
  (as Koay & Basser 2006 do for L = 1). Correction without denoising: average M^2 over the three directions and
  subtract 2 L sigma^2 (second moment). Averaging magnitudes does NOT lower the noise floor (it stays E[M]), only
  the spread, so a fit of direction-averaged magnitudes must model the floor at the per-volume sigma.
- Never correct twice: corrected data + least squares, OR uncorrected data + a noise-floor model in the fit.
"""
import functools
import glob
import json
import os
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import scipy as sp  # noqa: E402
from scipy.ndimage import binary_dilation, gaussian_filter  # noqa: E402
from scipy.special import gammaln, hyp1f1  # noqa: E402

HERE = Path(__file__).resolve().parent
# the organisers' helpers: their copy in ~/material (always there), else a team copy next to this folder
for _p in (Path.home() / 'material' / 'handson' / 'day3' / 'process-055T', HERE.parent / 'process-055T'):
    if (_p / 'helpers.py').exists():
        sys.path.insert(0, str(_p))
        break
from helpers import direction_average, normalise  # noqa: E402

ROOT = Path.home() / 'data' / 'zebra-placenta'
OUT = ROOT / 'day3_denoising'
FIG = OUT / 'figures'
FOLDER_REGEX = r'zebr\w*?_g\d+_(\d+)_cor'
PATCH = 2                                    # patch radius: 5 x 5 x 5 = 125 voxels per patch, 102 volumes

# fit settings: the organisers' notebook (sections 4 and 6)
BOUNDS = [(10, 1000), (0.00001, 0.1)]
T2_GRID = np.linspace(50, 800, 10)
ADC_GRID = np.linspace(0.0005, 0.01, 10)
SCALE_1C = np.array([100.0, 0.001])
BOUNDS_2C = [(0, 1), (10, 1000), (0.005, 0.5), (10, 1000), (0.00001, 0.005)]
SCALE_2C = np.array([1, 100, 0.1, 100, 0.001])
NAMES_2C = ['f', 'T2*_p (ms)', 'D_p (mm²/s)', 'T2*_t (ms)', 'D_t (mm²/s)']
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, INK, INK2 = '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#191919', '#666666'


# ----------------------------------------------------------------------------- data

def load_hannover():
    """Same steps as the notebook's section 1: 12 series stacked in protocol order."""
    series = {}
    for folder in sorted(glob.glob(str(ROOT / '**' / '*'), recursive=True)):
        m = re.search(FOLDER_REGEX, os.path.basename(folder))
        if os.path.isdir(folder) and m:
            series[int(m.group(1))] = sorted(glob.glob(os.path.join(folder, '*.nii*')))[0]
    protocol = np.loadtxt(glob.glob(str(ROOT / '**' / 'grad_echo*.txt'), recursive=True)[0])
    b_order = list(dict.fromkeys(protocol[:, 3].astype(int)))
    vols = []
    for b in b_order:
        img = nib.load(series[b])
        d = img.get_fdata()
        vols.append(d[..., None] if d.ndim == 3 else d)
    data = np.concatenate(vols, axis=3).astype(np.float32)
    grad = np.concatenate([protocol[protocol[:, 3].astype(int) == b] for b in b_order])
    mask = nib.load(glob.glob(str(ROOT / '**' / '*zebra_mask_placenta.nii*'), recursive=True)[0]).get_fdata() > 0
    s = int(np.argmax(mask.sum(axis=(0, 1))))
    return data, grad, mask, img.affine, s


def ref_index(grad):
    b, te = grad[:, 3], grad[:, 4]
    return np.where((b == b.min()) & (te == te[b == b.min()].min()))[0]


def shells(grad):
    """(b, TE) shells in the order direction_average() uses (np.unique), and the volumes of each."""
    table = np.column_stack((grad[:, 3], grad[:, 4]))
    uniq, inv = np.unique(table, axis=0, return_inverse=True)
    return uniq, [np.nonzero(inv == i)[0] for i in range(len(uniq))]


# ----------------------------------------------------------------------------- noise model (non-central chi)

from noise_floor import _table, chi_mean, chi_mean_over_sigma, estimate_L, first_moment_correct  # noqa: E402,F401


def background(data, grad):
    """In-FOV air: non-zero in every volume, outside the (dilated) body. Excludes the zero-filled FOV border."""
    ref = data[..., ref_index(grad)[0]]
    body = binary_dilation(ref > 60, iterations=6)
    return np.all(data > 0, axis=3) & ~body


def background_noise(data, grad):
    bg = background(data, grad)
    x = data[bg]
    sigma_vd = float(np.sqrt(np.median([np.var(x[:, i] - x[:, i + 1]) for i in range(x.shape[1] - 1)])
                             / 2 / (2 - np.pi / 2)))        # Rician variance factor; L = 2 changes it by ~4 %
    sigma_2nd = float(np.median(np.sqrt((x ** 2).mean(0) / 2)))   # assumes L = 1: overestimates by sqrt(L)
    mean_air = float(np.median(x.mean(0)))
    L = estimate_L(mean_air, sigma_vd)
    xx = data[..., -1]
    corr = []
    for ax in range(3):
        y = np.roll(xx, 1, axis=ax)
        sel = bg & np.roll(bg, 1, axis=ax)
        corr.append(float(np.corrcoef(xx[sel], y[sel])[0, 1]))
    return {'sigma_volume_differences': sigma_vd, 'sigma_second_moment_rayleigh': sigma_2nd,
            'air_mean (noise floor)': mean_air, 'air_mean_over_std (Rayleigh 1.91)': float(np.median(x.mean(1) / x.std(1))),
            'L_eff (from air mean and sigma)': L, 'noise_floor_check': float(chi_mean(0, sigma_vd, L)),
            'rician_floor_if_L=1': float(chi_mean(0, sigma_vd, 1.0)), 'background_voxels': int(bg.sum()),
            'neighbour_correlation_xyz': corr}, bg


def noise_params():
    n = json.loads((OUT / 'denoise_summary.json').read_text())['noise']
    return n['sigma_volume_differences'], n['L_eff (from air mean and sigma)']


# ----------------------------------------------------------------------------- PCA diagnostics

def patch_ranks(arr, mask, sigma, rng, n=600):
    """Components kept by genpca's rule in n random placenta patches: eigenvalues of the centred patch covariance
    above (tau_factor sigma)^2, tau_factor = 1 + sqrt(volumes / patch voxels) (DIPY's default)."""
    r = PATCH
    nx, ny, nz, nv = arr.shape
    pts = np.argwhere(mask)
    pts = pts[(pts[:, 0] >= r) & (pts[:, 0] < nx - r) & (pts[:, 1] >= r) & (pts[:, 1] < ny - r)
              & (pts[:, 2] >= r) & (pts[:, 2] < nz - r)]
    pts = pts[rng.choice(len(pts), min(n, len(pts)), replace=False)]
    m = (2 * r + 1) ** 3
    tau = ((1 + np.sqrt(nv / m)) * sigma) ** 2
    ranks = []
    for x, y, z in pts:
        X = arr[x - r:x + r + 1, y - r:y + r + 1, z - r:z + r + 1].reshape(-1, nv).astype(float)
        X -= X.mean(0)
        ranks.append(int(np.sum(np.linalg.eigvalsh(X.T @ X / m) > tau)))
    return {'median': float(np.median(ranks)), 'p10_p90': [float(np.percentile(ranks, 10)), float(np.percentile(ranks, 90))],
            'of_volumes': int(nv)}


# ----------------------------------------------------------------------------- fits (notebook models)

def t2adc_signal(t2, adc, b, te, te_min):
    return np.exp(-(te - te_min) / t2) * np.exp(-b * adc)


def t2ivim_signal(x, b, te, te_min):
    f, t2p, dp, t2t, dt = x
    return (f * np.exp(-(te - te_min) / t2p) * np.exp(-b * dp)
            + (1 - f) * np.exp(-(te - te_min) / t2t) * np.exp(-b * dt))


def cost(y, s, sig, kind):
    """'mse' (notebook); 'rician' (notebook: Rician likelihood with one sigma, sig = scalar);
    'floor' (sig = (sigma_n per measurement, n averaged, L)): weighted least squares of y against the
    non-central-chi MEAN of the model, i.e. the noise floor at the per-volume sigma, spread sigma/sqrt(n)."""
    if kind == 'mse':
        return np.mean((y - s) ** 2, axis=-1)
    if kind == 'rician':
        y = np.maximum(y, 1e-12)
        s = np.maximum(s, 1e-12)
        z = y * s / sig ** 2
        ll = np.log(y) - 2 * np.log(sig) - (y ** 2 + s ** 2) / (2 * sig ** 2) + np.log(sp.special.i0e(z) + 1e-12) + z
        return -np.mean(ll, axis=-1)
    sn, n, L = sig
    return np.mean(((y - chi_mean(s, sn, L)) * np.sqrt(n) / sn) ** 2, axis=-1)


def fit_1c(args):
    """Grid search over T2_GRID x ADC_GRID, then L-BFGS-B within BOUNDS on scaled parameters (unscaled, the T2*
    gradient is ~1e5 smaller than the ADC one and L-BFGS-B leaves T2* on its grid point)."""
    y, b, te, te_min, sig, kind = args
    if not np.all(np.isfinite(y)):
        return [np.nan, np.nan]
    T, A = np.meshgrid(T2_GRID, ADC_GRID, indexing='ij')
    grid = t2adc_signal(T[..., None], A[..., None], b, te, te_min)
    c = cost(y, grid, sig, kind)
    i, j = np.unravel_index(np.argmin(c), c.shape)
    bs = [(lo / s_, hi / s_) for (lo, hi), s_ in zip(BOUNDS, SCALE_1C)]
    res = sp.optimize.minimize(lambda p: cost(y, t2adc_signal(p[0] * SCALE_1C[0], p[1] * SCALE_1C[1], b, te, te_min), sig, kind),
                               x0=np.array([T2_GRID[i], ADC_GRID[j]]) / SCALE_1C, method='L-BFGS-B', bounds=bs)
    return list(res.x * SCALE_1C)


def fit_2c(args):
    """Notebook's fit_2c: four starts around the one-compartment result, scaled parameters."""
    y, b, te, te_min, sig, kind, t2_1c, adc_1c = args
    if not (np.all(np.isfinite(y)) and np.isfinite(t2_1c) and np.isfinite(adc_1c)):
        return [np.nan] * 5
    lo, hi = np.array(BOUNDS_2C).T
    bs = [(l_ / sc, h / sc) for (l_, h), sc in zip(BOUNDS_2C, SCALE_2C)]
    best = None
    for f0 in (0.1, 0.3):
        for dp0 in (0.02, 0.1):
            x0 = np.clip([f0, t2_1c, dp0, t2_1c, min(max(adc_1c, 1e-4), 0.004)], lo, hi)
            res = sp.optimize.minimize(lambda xs: cost(y, t2ivim_signal(xs * SCALE_2C, b, te, te_min), sig, kind),
                                       x0=x0 / SCALE_2C, method='L-BFGS-B', bounds=bs)
            if best is None or res.fun < best.fun:
                best = res
    return list(best.x * SCALE_2C)


def prepare(data4d, grad, mask):
    """Notebook section 3: normalise to the b = 0, shortest-TE volume, then direction-average the magnitudes."""
    norm = normalise(data4d, grad)
    da, da_grad = direction_average(norm, grad)
    return da[mask], da_grad


def prepare_power(data4d, grad, mask, sigma, L):
    """Noise-floor correction WITHOUT denoising: per (b, TE), A = sqrt(max(mean_directions(M^2) - 2 L sigma^2, 0))
    (E[M^2] = A^2 + 2 L sigma^2), then normalise by the corrected b = 0, shortest-TE amplitude."""
    uniq, groups = shells(grad)
    m = data4d[mask].astype(float)
    a = np.stack([np.sqrt(np.maximum((m[:, g] ** 2).mean(1) - 2 * L * sigma ** 2, 0)) for g in groups], axis=1)
    ref = np.where((uniq[:, 0] == uniq[:, 0].min()) & (uniq[:, 1] == uniq[uniq[:, 0] == uniq[:, 0].min(), 1].min()))[0][0]
    y = a / np.clip(a[:, [ref]], 1e-8, None)
    da_grad = np.zeros((len(uniq), 5))
    da_grad[:, 3:5] = uniq
    return y, da_grad


def floor_sigmas(ref_vox, sigma, grad, da_grad, L):
    """Per voxel: (sigma / S_ref per measurement, n volumes averaged per measurement, L) for cost(kind='floor')."""
    n = np.array([np.sum((grad[:, 3] == bb) & (grad[:, 4] == tt)) for bb, tt in da_grad[:, 3:5]], float)
    return [(np.full(len(n), sigma / max(r, 1e-8)), n, L) for r in ref_vox]


def run_fits(y, da_grad, sigma, kind, pool, two_c_rows=None):
    """sigma: one value for all voxels, or a list with one entry per voxel."""
    b, te = da_grad[:, 3], da_grad[:, 4]
    te_min = te.min()
    sig = sigma if isinstance(sigma, list) else [sigma] * len(y)
    p1 = np.array(pool.map(fit_1c, [(y[i], b, te, te_min, sig[i], kind) for i in range(len(y))], chunksize=64))
    if two_c_rows is None:
        return p1
    rows = np.nonzero(two_c_rows)[0]
    p2 = np.full((len(y), 5), np.nan)
    if len(rows):
        p2[rows] = pool.map(fit_2c, [(y[i], b, te, te_min, sig[i], kind, *p1[i]) for i in rows], chunksize=8)
    return p1, p2


# ----------------------------------------------------------------------------- denoise

def denoise_all(data, region, sigma, L):
    """MP-PCA (sigma from the data), genpca (measured sigma), and genpca + first-moment correction."""
    from dipy.denoise.localpca import genpca, mppca
    mp, mp_sigma = mppca(data, mask=region, patch_radius=PATCH, return_sigma=True)
    g = genpca(data, sigma=np.full(data.shape[:3], sigma, np.float32), mask=region, patch_radius=PATCH)
    mp = np.where(region[..., None], mp, data).astype(np.float32)
    g = np.where(region[..., None], g, data).astype(np.float32)
    gc = np.where(region[..., None], first_moment_correct(g, sigma, L), g).astype(np.float32)
    return mp, np.where(region, mp_sigma, np.nan), g, gc


def cmd_denoise():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(exist_ok=True)
    data, grad, mask, affine, s = load_hannover()
    region = binary_dilation(mask, iterations=4)            # placenta + 4 voxels: patches see its surroundings
    noise, bg = background_noise(data, grad)
    sigma, L = noise['sigma_volume_differences'], noise['L_eff (from air mean and sigma)']
    print('noise:', json.dumps(noise, indent=1))
    t = time.time()
    mp, mp_sigma, g, gc = denoise_all(data, region, sigma, L)
    print(f'MP-PCA + genpca + correction: {time.time() - t:.0f} s')
    for name, arr in (('dwi_mppca', mp), ('sigma_mppca', mp_sigma.astype(np.float32)), ('dwi_gpca', g),
                      ('dwi_gpca_biascorr', gc)):
        nib.save(nib.Nifti1Image(arr, affine), OUT / f'{name}.nii.gz')
    np.savetxt(OUT / 'grad_combined.txt', grad, fmt='%.5f')
    ref = data[..., ref_index(grad)[0]]
    rng = np.random.default_rng(1)
    summary = {
        'noise': noise,
        'mppca_sigma_placenta_median': float(np.nanmedian(mp_sigma[mask])),
        'placenta_ref_signal_median': float(np.median(ref[mask])),
        'snr_ref_placenta_median': float(np.median(ref[mask]) / sigma),
        'residual_std_placenta': {'mppca': float(np.std((data - mp)[mask])), 'genpca': float(np.std((data - g)[mask]))},
        'genpca_components_kept_real_scan': patch_ranks(data, mask, sigma, rng),
    }
    (OUT / 'denoise_summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != 'noise'}, indent=1))
    figure_denoise(data, mp, g, gc, mp_sigma, noise, grad, mask, s, bg)


def show(ax, img, title, vmax, cmap='gray', vmin=0):
    im = ax.imshow(np.rot90(img), cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=9, color=INK)
    ax.axis('off')
    return im


def clean_axes(a):
    for sp_ in ('top', 'right'):
        a.spines[sp_].set_visible(False)


def figure_denoise(data, mp, g, gc, mp_sigma, noise, grad, mask, s, bg):
    b, te = grad[:, 3], grad[:, 4]
    sigma = noise['sigma_volume_differences']
    picks = [(0, te.min()), (150, te.min()), (1000, te.min()), (1000, te.max())]
    rows = [('raw', data), ('MP-PCA (σ from data)', mp), ('genpca (measured σ)', g),
            ('residual raw − MP-PCA', data - mp), ('residual raw − genpca', data - g),
            ('noise-floor correction (corr − genpca)', gc - g)]
    fig, ax = plt.subplots(len(rows), len(picks), figsize=(3.1 * len(picks), 3.0 * len(rows)))
    lim = 3 * sigma
    for c, (bb, tt) in enumerate(picks):
        v = np.where((b == bb) & (te == tt))[0][0]
        vmax = np.percentile(data[..., s, v][mask[..., s]], 99) * 1.3
        for r, (name, arr) in enumerate(rows):
            if r < 3:
                show(ax[r, c], arr[..., s, v], f'{name}\nb={bb:g}, TE={tt:.0f}' if r == 0 else name, vmax)
            else:
                l_ = lim if r < 5 else lim / 2
                show(ax[r, c], arr[..., s, v], name, l_, cmap='RdBu_r', vmin=-l_)
            ax[r, c].contour(np.rot90(mask[..., s]), [0.5], colors=[ORANGE], linewidths=0.8)
    fig.suptitle(f'Hannover slice {s}. Residual rows (red/blue, ±{lim:.0f}) should look like noise, without anatomy',
                 fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(FIG / '2a_denoise_images.png', dpi=105)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    show(ax[0], data[..., s, -1], 'b=1000, TE=205: air used for σ and L (green)', np.percentile(data[..., s, -1], 99))
    ax[0].contour(np.rot90(bg[..., s]), [0.5], colors=[AQUA], linewidths=0.8)
    ax[1].hist(mp_sigma[mask], bins=60, color=BLUE, edgecolor='white', linewidth=0.5, label='MP-PCA σ, placenta voxels')
    ax[1].axvline(sigma, color=INK, ls='--', lw=1.5, label=f'σ from air (volume differences) = {sigma:.1f}')
    ax[1].axvline(noise['sigma_second_moment_rayleigh'], color=INK2, ls=':', lw=1.5,
                  label=f'σ from air (2nd moment, assumes L=1) = {noise["sigma_second_moment_rayleigh"]:.1f}')
    ax[1].set_xlabel('noise σ (scanner units)', color=INK2)
    ax[1].legend(frameon=False, fontsize=8)
    clean_axes(ax[1])
    fig.tight_layout()
    fig.savefig(FIG / '2a_sigma.png', dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------- compare (real scan)

VARIANTS = ('V0', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6')


def load_denoised():
    get = lambda n: nib.load(OUT / f'{n}.nii.gz').get_fdata().astype(np.float32)  # noqa: E731
    return get('dwi_mppca'), get('dwi_gpca'), get('dwi_gpca_biascorr')


def variants(data, mp, g, gc, grad, mask, sigma, L, label_sigma=None):
    """The fit variants; the same list is used for the real scan and the synthetic data."""
    ref = data[..., ref_index(grad)[0]][mask]
    y_raw, da_grad = prepare(data, grad, mask)
    ls = label_sigma or f'σ={sigma:.1f}, L={L:.2f}'
    return da_grad, [
        ('V0', 'raw, Rician σ=1/20 (notebook default)', y_raw, 'rician', 1 / 20),
        ('V1', 'raw, least squares', y_raw, 'mse', 0),
        ('V2', f'raw, noise-floor model ({ls})', y_raw, 'floor', floor_sigmas(ref, sigma, grad, da_grad, L)),
        ('V3', 'raw, M² correction, least squares', prepare_power(data, grad, mask, sigma, L)[0], 'mse', 0),
        ('V4', 'MP-PCA, least squares', prepare(mp, grad, mask)[0], 'mse', 0),
        ('V5', 'genpca, least squares', prepare(g, grad, mask)[0], 'mse', 0),
        ('V6', 'genpca + correction, least squares', prepare(gc, grad, mask)[0], 'mse', 0),
    ]


def bound_counts(p):
    return {name: int(np.sum((p[:, k] <= lo * 1.01) | (p[:, k] >= hi * 0.99)))
            for k, (name, (lo, hi)) in enumerate(zip(('t2s', 'adc'), BOUNDS))}


def summarise(label, p1, p2, rows):
    q = lambda v: [round(float(x), 6) for x in np.nanpercentile(v, [25, 50, 75])]  # noqa: E731
    r = {'label': label, 't2s_q25_q50_q75': q(p1[:, 0]), 'adc_q25_q50_q75': q(p1[:, 1]), 'at_bound': bound_counts(p1)}
    pp = p2[rows]
    r['slice_2c_median'] = {n: round(float(np.nanmedian(pp[:, k])), 6) for k, n in enumerate(NAMES_2C)}
    r['slice_2c_f_iqr'] = round(float(np.subtract(*np.nanpercentile(pp[:, 0], [75, 25]))), 4)
    r['slice_2c_f_at_0_or_1'] = int(np.sum((pp[:, 0] < 0.01) | (pp[:, 0] > 0.99)))
    return r


def cmd_compare():
    data, grad, mask, affine, s = load_hannover()
    mp, g, gc = load_denoised()
    sigma, L = noise_params()
    da_grad, vs = variants(data, mp, g, gc, grad, mask, sigma, L)
    rows = np.nonzero(mask)[2] == s
    results = {}
    with Pool(max(1, os.cpu_count() - 2)) as pool:
        for key, label, y, kind, sig in vs:
            t = time.time()
            p1, p2 = run_fits(y, da_grad, sig, kind, pool, two_c_rows=rows)
            np.savez_compressed(OUT / f'fit_{key}.npz', p1=p1, p2=p2, label=f'{key} {label}')
            results[key] = summarise(f'{key} {label}', p1, p2, rows)
            print(f'{key} {label}: {time.time() - t:.0f} s', json.dumps(results[key]), flush=True)
    (OUT / 'compare_summary.json').write_text(json.dumps(results, indent=1))
    figure_compare(data, grad, mask, s)


def to_img(vals, mask):
    img = np.full(mask.shape, np.nan)
    img[mask] = vals
    return img


def figure_compare(data, grad, mask, s):
    fits = {k: np.load(OUT / f'fit_{k}.npz') for k in VARIANTS}
    anat = data[..., s, ref_index(grad)[0]]
    rows = [('T2* (ms)', lambda f: f['p1'][:, 0], 200), ('ADC (mm²/s)', lambda f: f['p1'][:, 1], 0.02),
            ('f (2-comp.)', lambda f: f['p2'][:, 0], 0.6)]
    fig, ax = plt.subplots(3, len(fits), figsize=(3.2 * len(fits), 10))
    for r, (name, get, vmax) in enumerate(rows):
        for c, (k, f) in enumerate(fits.items()):
            show(ax[r, c], anat, '', np.percentile(anat, 99.5))
            im = ax[r, c].imshow(np.rot90(to_img(get(f), mask)[..., s]), cmap='jet', vmin=0, vmax=vmax, alpha=0.75)
            ax[r, c].set_title(f'{name}\n{str(f["label"]).replace(", ", chr(10))}', fontsize=7, color=INK)
            if c == len(fits) - 1:
                fig.colorbar(im, ax=ax[r, c], fraction=0.046)
    fig.tight_layout()
    fig.savefig(FIG / '3_maps.png', dpi=100)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(15, 3.9))
    sl = np.nonzero(mask)[2] == s
    for a, (name, get, vmax), rowsel in zip(ax, rows, (slice(None), slice(None), sl)):
        for k, col, ls in (('V1', INK2, '-'), ('V2', BLUE, '-'), ('V3', YELLOW, '-'), ('V5', ORANGE, '-'), ('V6', AQUA, '--')):
            v = get(fits[k])[rowsel]
            v = v[np.isfinite(v)]
            a.hist(v, bins=60, range=(0, vmax), histtype='step', color=col, ls=ls, lw=1.5,
                   label=f'{str(fits[k]["label"])[:44]}: median {np.median(v):.3g}')
        a.set_xlabel(name, color=INK2)
        a.legend(frameon=False, fontsize=6.5)
        clean_axes(a)
    ax[0].set_ylabel('voxels', color=INK2)
    fig.tight_layout()
    fig.savefig(FIG / '3_histograms.png', dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------- validation helpers

def correlated_noise(rng, shape, corr_xyz):
    """Complex Gaussian noise (unit std per channel), smoothed per axis so that neighbouring voxels correlate as in
    the real air. A Gaussian kernel of width w gives a neighbour correlation exp(-1 / (4 w^2))."""
    widths = [np.sqrt(-1 / (4 * np.log(min(max(c, 1e-3), 0.99)))) for c in corr_xyz] + [0]
    out = []
    for _ in range(2):
        n = gaussian_filter(rng.standard_normal(shape, dtype=np.float32), widths)
        out.append(n / n.std())
    return out[0] + 1j * out[1]


def make_noise(kind, rng, shape):
    if kind == 'independent':
        return rng.standard_normal(shape, dtype=np.float32) + 1j * rng.standard_normal(shape, dtype=np.float32)
    corr = json.loads((OUT / 'denoise_summary.json').read_text())['noise']['neighbour_correlation_xyz']
    return correlated_noise(rng, shape, corr)


def ssim_slice(clean, arr, mask2d, vols):
    """Mean SSIM over the given volumes on one slice, in the placenta's bounding box (+3 voxels)."""
    from skimage.metrics import structural_similarity
    xs, ys = np.nonzero(mask2d)
    box = (slice(max(xs.min() - 3, 0), xs.max() + 4), slice(max(ys.min() - 3, 0), ys.max() + 4))
    vals = []
    for v in vols:
        c, a = clean[box + (v,)], arr[box + (v,)]
        vals.append(structural_similarity(c, a, data_range=float(c.max() - c.min())))
    return round(float(np.mean(vals)), 4)


def rel_errors(p, truth, names):
    out = {}
    for k, (pn, tv) in enumerate(zip(names, truth)):
        if pn == 'f':                                    # absolute error for the fraction
            e = p[:, k] - tv
            out[pn] = {'median_bias': round(float(np.nanmedian(e)), 4), 'median_abs_err': round(float(np.nanmedian(np.abs(e))), 4)}
        else:
            rel = (p[:, k] - tv) / tv
            out[pn] = {'median_bias_%': round(100 * float(np.nanmedian(rel)), 2),
                       'median_abs_err_%': round(100 * float(np.nanmedian(np.abs(rel))), 2),
                       'p90_abs_err_%': round(100 * float(np.nanpercentile(np.abs(rel), 90)), 2)}
    return out


# ----------------------------------------------------------------------------- validate (one compartment)

def cmd_validate():
    data, grad, mask, affine, s = load_hannover()
    _, g, _ = load_denoised()
    sigma, _ = noise_params()
    truth = np.load(OUT / 'fit_V2.npz')['p1']                # noise-floor-model fit of the real scan
    t2 = np.clip(np.nan_to_num(truth[:, 0], nan=150), 20, 400)
    adc = np.clip(np.nan_to_num(truth[:, 1], nan=0.003), 2e-4, 0.01)
    te_min = grad[:, 4].min()
    s0 = g[..., ref_index(grad)[0]][mask]
    clean = g.copy()                                         # outside the placenta: the denoised scan
    clean[mask] = s0[:, None] * t2adc_signal(t2[:, None], adc[:, None], grad[None, :, 3], grad[None, :, 4], te_min)
    region = binary_dilation(mask, iterations=4)
    rng = np.random.default_rng(2026)
    hi = grad[:, 3] >= 500
    results = {'truth': 'T2*-ADC model in every placenta voxel; T2*/ADC from fit V2 of the real scan (clipped to '
                        '20-400 ms, 2e-4-0.01 mm²/s); S0 from the genpca b=0 image; outside the placenta the genpca '
                        'image. Rician noise (L = 1) with the sigma measured in the real air.',
               'sigma': sigma, 'snr_ref_placenta_median': float(np.median(s0 / sigma))}
    with Pool(max(1, os.cpu_count() - 2)) as pool:
        for noise_kind in ('independent', 'correlated'):
            t = time.time()
            noisy = np.abs(clean + sigma * make_noise(noise_kind, rng, clean.shape)).astype(np.float32)
            mp, mp_sigma, gg, gc = denoise_all(noisy, region, sigma, 1.0)
            r = {'mppca_sigma_estimate_median': float(np.nanmedian(mp_sigma[mask])),
                 'genpca_components_kept': patch_ranks(noisy, mask, sigma, rng),
                 'image_error_placenta': {}, 'fits': {}}
            for name, arr in (('noisy', noisy), ('MP-PCA', mp), ('genpca', gg), ('genpca + correction', gc)):
                e = (arr - clean)[mask]
                r['image_error_placenta'][name] = {
                    'rmse_over_sigma': round(float(np.sqrt(np.mean(e ** 2)) / sigma), 3),
                    'mean_bias_b>=500_over_sigma': round(float(np.mean(e[:, hi]) / sigma), 3),
                    'ssim_slice_all_volumes': ssim_slice(clean[..., s, :], arr[..., s, :], mask[..., s], range(len(grad))),
                    'ssim_slice_b>=500': ssim_slice(clean[..., s, :], arr[..., s, :], mask[..., s], np.nonzero(hi)[0])}
            da_grad, vs = variants(noisy, mp, gg, gc, grad, mask, sigma, 1.0, label_sigma='σ known, L=1')
            for key, label, y, kind, sig in vs:
                p = run_fits(y, da_grad, sig, kind, pool)
                r['fits'][f'{key} {label}'] = rel_errors(p, (t2, adc), ('t2s', 'adc'))
                print(noise_kind, key, label, json.dumps(r['fits'][f'{key} {label}']), flush=True)
            results[noise_kind] = r
            print(noise_kind, json.dumps(r['image_error_placenta']), f'{time.time() - t:.0f} s', flush=True)
            np.savez_compressed(OUT / f'validate_example_{noise_kind}.npz', clean=clean[..., s, :], noisy=noisy[..., s, :],
                                mppca=mp[..., s, :], genpca=gg[..., s, :], genpca_bc=gc[..., s, :], mask=mask[..., s])
    (OUT / 'validate_summary.json').write_text(json.dumps(results, indent=1))
    figure_validate(results, grad)


def bar_panel(a, cases, vals, cols, title):
    bars = a.bar(range(len(cases)), vals, color=cols, width=0.65, edgecolor='white', linewidth=2)
    for bar, v in zip(bars, vals):
        a.text(bar.get_x() + bar.get_width() / 2, v, f'{v:.2g}', ha='center', va='bottom', fontsize=7.5, color=INK)
    a.set_xticks(range(len(cases)), [c.split(' ', 1)[0] for c in cases], fontsize=8, color=INK2)
    a.set_title(title, fontsize=9.5, color=INK)
    a.grid(axis='y', color='#e5e5e5')
    a.set_axisbelow(True)
    clean_axes(a)


CASE_COLS = [INK2, '#a0a0a0', BLUE, YELLOW, MAGENTA, ORANGE, AQUA]


def case_legend(cases, per_line=4):
    return '\n'.join('     '.join(cases[i:i + per_line]) for i in range(0, len(cases), per_line))


def figure_validate(results, grad):
    keys = ('independent', 'correlated')
    cases = list(results[keys[0]]['fits'])
    fig, ax = plt.subplots(2, 2, figsize=(14, 8.6))
    for i, k in enumerate(keys):
        for j, pn in enumerate(('t2s', 'adc')):
            bar_panel(ax[i, j], cases, [results[k]['fits'][c][pn]['median_abs_err_%'] for c in cases], CASE_COLS,
                      f'{"T2*" if pn == "t2s" else "ADC"}: median |error| (%), {k} noise')
    fig.suptitle(f'Synthetic placenta (known T2*, ADC), σ = {results["sigma"]:.1f}, b=0 SNR ≈ '
                 f'{results["snr_ref_placenta_median"]:.0f}. Lower is better.\n{case_legend(cases)}', fontsize=8.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIG / '4_validation_errors.png', dpi=110)
    plt.close(fig)

    v = int(np.where((grad[:, 3] == 1000) & (grad[:, 4] == grad[:, 4].max()))[0][0])
    fig, ax = plt.subplots(2, 5, figsize=(16, 7))
    for i, k in enumerate(keys):
        ex = np.load(OUT / f'validate_example_{k}.npz')
        vmax = np.percentile(ex['clean'][..., v][ex['mask']], 99) * 1.6
        for a, (name, key) in zip(ax[i], (('truth', 'clean'), ('noisy', 'noisy'), ('MP-PCA', 'mppca'),
                                          ('genpca', 'genpca'), ('genpca + correction', 'genpca_bc'))):
            show(a, ex[key][..., v], f'{name} ({k} noise)\nb=1000, TE={grad[v, 4]:.0f}', vmax)
            a.contour(np.rot90(ex['mask']), [0.5], colors=[ORANGE], linewidths=0.8)
    fig.tight_layout()
    fig.savefig(FIG / '4_validation_images.png', dpi=105)
    plt.close(fig)


# ----------------------------------------------------------------------------- validate (two compartments)

def cmd_validate2c():
    """Truth: T2*-IVIM in every placenta voxel, parameters from a two-compartment fit of the denoised and
    corrected real scan. Correlated noise only (the real case). Fits on the three slices around the plot slice."""
    data, grad, mask, affine, s = load_hannover()
    _, g, gc = load_denoised()
    sigma, _ = noise_params()
    te_min = grad[:, 4].min()
    with Pool(max(1, os.cpu_count() - 2)) as pool:
        t = time.time()
        y_real, da_grad = prepare(gc, grad, mask)
        _, p2_real = run_fits(y_real, da_grad, 0, 'mse', pool, two_c_rows=np.ones(len(y_real), bool))
        print(f'two-compartment truth from the real scan: {time.time() - t:.0f} s', flush=True)
        lo = np.array([0.02, 20, 0.005, 20, 1e-4])
        hi_ = np.array([0.8, 400, 0.2, 400, 0.004])
        med = np.nanmedian(p2_real, axis=0)
        truth = np.clip(np.where(np.isfinite(p2_real), p2_real, med), lo, hi_)
        np.save(OUT / 'validate2c_truth.npy', truth)
        s0 = g[..., ref_index(grad)[0]][mask]
        clean = g.copy()
        clean[mask] = s0[:, None] * t2ivim_signal(truth.T[:, :, None], grad[None, :, 3], grad[None, :, 4], te_min)
        region = binary_dilation(mask, iterations=4)
        rng = np.random.default_rng(7)
        noisy = np.abs(clean + sigma * make_noise('correlated', rng, clean.shape)).astype(np.float32)
        mp, _, gg, gcc = denoise_all(noisy, region, sigma, 1.0)
        rows = np.isin(np.nonzero(mask)[2], [s - 1, s, s + 1])
        results = {'truth': 'T2*-IVIM in every placenta voxel, parameters from a two-compartment least-squares fit '
                            'of the genpca + corrected real scan, clipped (f 0.02-0.8, T2* 20-400 ms, D_p 0.005-0.2, '
                            'D_t 1e-4-0.004 mm²/s); Rician correlated noise, σ as measured.',
                   'sigma': sigma, 'voxels_scored': int(rows.sum()),
                   'truth_median': {n: round(float(np.median(truth[rows, k])), 5) for k, n in enumerate(NAMES_2C)},
                   'fits': {}}
        da_grad, vs = variants(noisy, mp, gg, gcc, grad, mask, sigma, 1.0, label_sigma='σ known, L=1')
        for key, label, y, kind, sig in vs:
            if key == 'V0':
                continue
            sel_sig = [sg for sg, r in zip(sig, rows) if r] if isinstance(sig, list) else sig
            _, p2 = run_fits(y[rows], da_grad, sel_sig, kind, pool, two_c_rows=np.ones(rows.sum(), bool))
            e = rel_errors(p2, truth[rows].T, ['f', 't2p', 'dp', 't2t', 'dt'])
            results['fits'][f'{key} {label}'] = e
            print(key, label, json.dumps(e), flush=True)
    (OUT / 'validate2c_summary.json').write_text(json.dumps(results, indent=1))
    figure_validate2c(results)


def figure_validate2c(results):
    cases = list(results['fits'])
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.6))
    for a, (pn, title) in zip(ax, (('f', 'f: median |error| (absolute)'), ('t2p', 'T2*_p: 90th-percentile |error| (%)'),
                                   ('dp', 'D_p: median |error| (%)'), ('dt', 'D_t: median |error| (%)'))):
        field = 'median_abs_err' if pn == 'f' else ('p90_abs_err_%' if pn == 't2p' else 'median_abs_err_%')
        bar_panel(a, cases, [results['fits'][c][pn][field] for c in cases], CASE_COLS[1:], title)
    fig.suptitle('Synthetic two-compartment placenta, correlated noise, '
                 f'{results["voxels_scored"]} voxels (3 slices). Lower is better.\n{case_legend(cases, 3)}',
                 fontsize=8.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(FIG / '5_validation_2c.png', dpi=110)
    plt.close(fig)


if __name__ == '__main__':
    cmds = {'denoise': cmd_denoise, 'compare': cmd_compare, 'validate': cmd_validate, 'validate2c': cmd_validate2c}
    for c in (list(cmds) if sys.argv[1] == 'all' else [sys.argv[1]]):
        print(f'=== {c}', flush=True)
        cmds[c]()
