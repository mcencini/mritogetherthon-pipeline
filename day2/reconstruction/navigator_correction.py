"""Navigator delay/phase fit using the notebook's complex-coherence approach."""
import numpy as np
from scipy.optimize import minimize_scalar
import epi_recon as epi


def fit_exported_navigators(folder, imaging_geometry):
    path = folder / 'nav.tsv'
    if not path.is_file():
        raise FileNotFoundError(f'{path}: re-export raw data with navigator support, or use --no-ghost-correction')
    rows = np.loadtxt(path, ndmin=2)
    if rows.shape[1] != 7 or not np.isfinite(rows).all():
        raise ValueError(f'Invalid navigator export: {path}')
    ids, counts = np.unique(rows[:, 0], return_counts=True)
    if len(ids) != 3 or min(counts) < 2 or np.ptp(counts) or not np.array_equal(rows[:, 0], np.repeat(ids, counts)):
        raise ValueError('Expected three equal-length navigators in acquisition order')
    _, times, kx, ky, kz, real, imag = rows.reshape(3, counts[0], 7).transpose(2, 0, 1)
    pol = np.sign(kx[:, -1] - kx[:, 0]).astype(int)
    if not np.array_equal(pol, [1, -1, 1]) or np.any(pol[:, None] * np.diff(kx, axis=1) <= 0):
        raise ValueError('Expected +, -, + navigator polarity')
    if np.any(np.diff(times.ravel()) <= 0) or np.max(abs(ky)) > 0.04 / imaging_geometry['fov_m'][1]:
        raise ValueError('Expected increasing navigator times and ky=0')
    data = dict(imaging_geometry, adc_time_s=times, kx_first_cpm=kx[:, 0], pol=pol)
    np.testing.assert_allclose(epi.adc_trajectory(data, 0), kx, rtol=0,
                               atol=0.04 / data['fov_m'][0])
    raw = real + 1j * imag
    if np.max(abs(raw)) == 0:
        return 0., 0., dict(status='zero navigator signal; correction skipped', coherence=None)
    grid = epi.cartesian_kx(data)
    keep = np.ones(len(grid), bool)
    for delay in (-5., 0., 5.):
        coords = epi.adc_trajectory(data, delay)
        keep &= (grid >= coords.min(axis=1).max()) & (grid <= coords.max(axis=1).min())
    grid = grid[keep]
    if len(grid) < 8:
        raise ValueError('Insufficient common navigator kx support')

    def measure(delay):
        coords = epi.adc_trajectory(data, delay)
        aligned = []
        for k, values, p in zip(coords, raw, pol):
            if p < 0:
                k, values = k[::-1], values[::-1]
            aligned.append(np.interp(grid, k, values))
        positive = (aligned[0] + aligned[2]) / 2
        negative = aligned[1]
        norm = np.linalg.norm(negative) * np.linalg.norm(positive)
        if norm <= np.finfo(float).tiny:
            raise ValueError('Navigator signal too weak for phase estimation')
        cross = np.vdot(negative, positive)
        return 1 - np.clip(abs(cross) / norm, 0, 1), float(np.angle(cross))

    # Coarse search avoids selecting an arbitrary local minimum across the full range.
    trials = np.linspace(-5., 5., 41)
    scores = [measure(d)[0] for d in trials]
    best = int(np.argmin(scores))
    result = minimize_scalar(lambda d: measure(d)[0], method='bounded',
                             bounds=(trials[max(0, best-1)], trials[min(40, best+1)]),
                             options={'xatol': 1e-4})
    if not result.success or not np.isfinite(result.x):
        raise RuntimeError('Navigator delay estimation failed')
    error, phase = measure(result.x)
    qc = dict(status='fitted', coherence=float(1-error),
              near_delay_bound=bool(abs(result.x) > 4.95))
    if qc['coherence'] < 0.9 or qc['near_delay_bound']:
        print(f'  WARNING: inspect navigator fit: {qc}')
    return float(result.x), phase, qc
