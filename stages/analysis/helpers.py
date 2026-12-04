
import numpy as np
from scipy.optimize import minimize
from scipy.special import i0e

SNR = None
BOUNDS = None
BOUNDS_2C = None
SCALE_2C = None
OBJECTIVE = None


def t2adc(s0, d, b):
    return s0*np.exp(-b*d)

def mse_objective(params, data, b):
    """Mean squared error objective."""
    s0, d = params
    model = t2adc(s0, d, b)
    return np.mean((data - model) ** 2)


def rician_objective(params, data, b, sigma, eps=1e-12):
    """Negative mean Rician log-likelihood."""
    s0, d = params
    s = t2adc(s0, d, b)

    data = np.maximum(data, eps)
    s = np.maximum(s, eps)
    sigma = max(sigma, eps)

    z = (data * s) / (sigma ** 2)

    log_likelihood = (
        np.log(data)
        - 2 * np.log(sigma)
        - (data ** 2 + s ** 2) / (2 * sigma ** 2)
        + np.log(i0e(z) + eps) + z  # log I0(z), without I0 overflowing for large z
    )

    return -np.mean(log_likelihood)


def make_objective(obj, sigma=None):
    """Return the requested objective function."""
    if obj == "mse":
        return mse_objective
    if obj == "rician":
        if sigma is None:
            raise ValueError("sigma must be provided for the Rician objective.")

        def objective(params, data, grad):
            return rician_objective(params, data, grad, sigma=sigma)

        return objective

    raise ValueError(f"Unknown objective: {obj}")

def t2ivim_signal(x, b):
    """Two-compartment signal for parameters x = [f, T2*_p, D_p, T2*_t, D_t] and protocol g (rows: gx gy gz b TE)."""
    # TODO
    f, s0_1, d1, s0_2, d2 = x
    s = f*t2adc(s0_1, d1, b) + (1-f)*t2adc(s0_2, d2, b)
    return s

def objective_2c(x, y, b, sigma=1 / SNR):
    s = t2ivim_signal(x, b)
    if OBJECTIVE == "mse":
        return np.mean((y - s) ** 2)
    # Rician negative log-likelihood (i0e avoids overflow)
    z = y * s / sigma**2
    return -np.sum(np.log(y / sigma**2 + 1e-12) - (y**2 + s**2) / (2 * sigma**2) + np.log(i0e(z)) + z)


def fit_2c(y, b, s0_1c, adc_1c):
    # fit the T2*-IVIM model, trying several starting points around the one-compartment result
    bounds_scaled = [(lo / sc, hi / sc) for (lo, hi), sc in zip(BOUNDS_2C, SCALE_2C)]
    best = None
    for f0 in (0.1, 0.3):
        for dp0 in (0.02, 0.1):
            x0 = np.array([f0, s0_1c, dp0, s0_1c, min(max(adc_1c, 1e-4), 0.004)])
            x0 = np.clip(x0, [lo for lo, _ in BOUNDS_2C], [hi for _, hi in BOUNDS_2C])
            res = minimize(lambda xs: objective_2c(xs * SCALE_2C, y, b), x0=x0 / SCALE_2C,
                                       method="L-BFGS-B", bounds=bounds_scaled)
            if best is None or res.fun < best.fun:
                best = res
    best.x = best.x * SCALE_2C
    return best