"""Mask-aware spatial denoising and constrained mono-exponential/IVIM fits."""
import numpy as np
from scipy import ndimage, optimize
from skimage.restoration import denoise_nl_means


def robust_sigma(values):
    values = np.asarray(values)
    if values.size < 8:
        return float("nan")
    return float(np.median(np.abs(values - np.median(values))) / 0.6744897501960817)


def uniform_region(data, mask):
    inner = ndimage.binary_erosion(mask)
    gradient = ndimage.gaussian_gradient_magnitude(data[..., 0], 0.8)
    return inner & (gradient <= np.percentile(gradient[inner], 50))


def noise_from_neighbours(data, region):
    """Robust neighbour-difference proxy; tissue gradients can still contribute."""
    differences = []
    for axis in (0, 1):
        a = [slice(None)] * 2
        b = [slice(None)] * 2
        a[axis], b[axis] = slice(1, None), slice(None, -1)
        pairs = region[tuple(a)] & region[tuple(b)]
        differences.append((data[tuple(a)] - data[tuple(b)])[pairs])
    differences = np.concatenate(differences, axis=0)
    return np.array([robust_sigma(differences[:, j]) / np.sqrt(2)
                     for j in range(data.shape[-1])])


def denoise_methods(data, mask, sigma, spatial_sigma=0.8):
    """Smooth spatial axes only, preserving the b-value axis and mask boundary."""
    weights = ndimage.gaussian_filter(mask.astype(float), spatial_sigma)
    gaussian = ndimage.gaussian_filter(data * mask[..., None], (spatial_sigma, spatial_sigma, 0))
    gaussian = np.divide(gaussian, weights[..., None], out=np.zeros_like(gaussian),
                         where=weights[..., None] > 1e-8)
    gaussian[~mask] = 0
    points = np.argwhere(mask)
    lo = np.maximum(points.min(0) - 5, 0)
    hi = np.minimum(points.max(0) + 6, mask.shape)
    box = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    local_mask = mask[box]
    # Extend the nearest valid tissue value into the zeroed background for NLM patches.
    nearest = ndimage.distance_transform_edt(~local_mask, return_distances=False,
                                            return_indices=True)
    nlm = np.zeros_like(data)
    for j in range(data.shape[-1]):
        local = data[box + (j,)]
        filled = local[tuple(nearest)]
        denoised = denoise_nl_means(
            filled, patch_size=3, patch_distance=3,
            h=0.8 * float(sigma[j]), sigma=float(sigma[j]),
            fast_mode=True, preserve_range=True, channel_axis=None,
        )
        nlm[box + (j,)] = np.where(local_mask, denoised, 0)
    return {"raw": data.copy(), "gaussian": gaussian, "nlm": nlm}


def mono_signal(b, s0, diffusion):
    return s0 * np.exp(-np.asarray(b) * diffusion)


def ivim_signal(b, s0, fraction, diffusion, fast_diffusion):
    b = np.asarray(b)
    return s0 * (fraction * np.exp(-b * fast_diffusion)
                 + (1 - fraction) * np.exp(-b * diffusion))


def fit_mono(signal, bvals, minimum_b=0):
    keep = bvals >= minimum_b
    b, y = bvals[keep], np.asarray(signal, float)[keep]
    scale = max(float(signal[0]), 1e-8)
    slope, intercept = np.polyfit(b, np.log(np.maximum(y / scale, 1e-8)), 1)
    x0 = [np.clip(np.exp(intercept), 0.05, 3), np.clip(-slope * 1000, 0.01, 10)]
    result = optimize.least_squares(
        lambda x: mono_signal(b, x[0], x[1] / 1000) - y / scale,
        x0=x0, bounds=([0.01, 0.01], [5, 10]), x_scale="jac",
    )
    return np.array([result.x[0] * scale, result.x[1] / 1000])


def fit_ivim(signal, bvals, joint_refine=True):
    """Segmented high-b initialisation, then optional bounded joint refinement.

    Parameters are [S0, f, D, Dstar], with Dstar = D + a strictly positive gap.
    D lies in [1e-5, .01] and the positive gap lies in [1e-5, .99] mm²/s.
    """
    signal = np.asarray(signal, float)
    if not np.isfinite(signal).all() or signal[0] <= 0:
        raise ValueError("IVIM needs finite signals and positive b=0 signal")
    scale = float(signal[0])
    y = signal / scale
    high = fit_mono(signal, bvals, minimum_b=200)
    d = high[1]
    f0 = np.clip(1 - high[0] / scale, 0.03, 0.8)
    best = None
    for fraction, fast in [(f0, 0.03), (0.25, 0.2), (0.5, 0.8)]:
        x0 = [1, fraction, np.clip((fast - d) / 0.1, 0.0001, 9.9)]
        fit = optimize.least_squares(
            lambda x: ivim_signal(bvals, x[0], x[1], d, d + x[2] * 0.1) - y,
            x0=x0, bounds=([0.1, 0, 0.0001], [3, 1, 9.9]),
            x_scale="jac", max_nfev=180,
        )
        if best is None or fit.cost < best.cost:
            best = fit
    segmented = np.array([best.x[0] * scale, best.x[1], d, d + best.x[2] * 0.1])
    params = segmented.copy()
    status = bool(best.success)
    if joint_refine:
        initial = [best.x[0], best.x[1], d * 1000, best.x[2]]
        joint = optimize.least_squares(
            lambda x: ivim_signal(bvals, x[0], x[1], x[2] / 1000,
                                   x[2] / 1000 + x[3] * 0.1) - y,
            x0=initial, bounds=([0.1, 0, 0.01, 0.0001], [3, 1, 10, 9.9]),
            x_scale="jac", max_nfev=250,
        )
        if joint.cost <= best.cost and np.isfinite(joint.x).all():
            params = np.array([joint.x[0] * scale, joint.x[1], joint.x[2] / 1000,
                               joint.x[2] / 1000 + joint.x[3] * 0.1])
            status = bool(joint.success)
    return params, {"optimizer_success": status, "segmented_parameters": segmented}


def fit_voxels(data, mask, bvals):
    signals = data[mask]
    parameters = np.full((len(signals), 4), np.nan)
    segmented = np.full_like(parameters, np.nan)
    converged = np.zeros(len(signals), bool)
    for i, signal in enumerate(signals):
        parameters[i], info = fit_ivim(signal, bvals)
        segmented[i] = info["segmented_parameters"]
        converged[i] = info["optimizer_success"]
    return parameters, segmented, converged


def rss_bic(data, prediction, n_parameters):
    rss = float(np.sum((data - prediction) ** 2))
    n = len(data)
    return rss, float(n * np.log(max(rss / n, np.finfo(float).tiny)) + n_parameters * np.log(n))
