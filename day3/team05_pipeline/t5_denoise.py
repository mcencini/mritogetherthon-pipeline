"""Team 05 Day 3 denoisers (Q8a/Q8c).

- mppca:        Marchenko-Pastur PCA (DIPY), classical baseline (workstream 3).
- p2s_dipy:     Patch2Self (DIPY, linear OLS), self-supervised ML (workstream 4).
- p2s_mlp:      our Patch2Self variant: the same J-invariant self-supervised regression (predict each volume from
                all the others), but with a small MLP regressor whose hidden activation we choose
                (relu / tanh / logistic=sigmoid / identity=linear). Q8 found no study comparing activations
                for dMRI denoising; this is that test.
All work on raw magnitude data (X,Y,Z,N) and return the same shape.
"""
import numpy as np
from joblib import Parallel, delayed
from scipy import ndimage


def _in_roi(fn, data, mask, margin=4):
    """Run fn on the mask bounding box only (speed); outside the box the data are unchanged."""
    roi = _roi(mask, margin)
    out = data.copy()
    out[roi] = fn(np.ascontiguousarray(data[roi]))
    return out


def mppca(data, mask, patch_radius=2):
    from dipy.denoise.localpca import mppca as _mppca
    return _in_roi(lambda d: _mppca(d, patch_radius=patch_radius).astype(np.float32), data, mask)


def genpca_sigma(data, mask, sigma, patch_radius=2):
    """PCA denoising with a MEASURED noise level (Argya: plain MP-PCA misjudges sigma on correlated noise)."""
    from dipy.denoise.localpca import genpca
    return _in_roi(lambda d: genpca(d, sigma=sigma, patch_radius=patch_radius).astype(np.float32), data, mask)


def p2s_dipy(data, bvals, mask, model="ols"):
    from dipy.denoise.patch2self import patch2self
    f = lambda d: patch2self(d, bvals, model=model, b0_threshold=50, b0_denoising=True,
                             clip_negative_vals=False, shift_intensity=True, verbose=False).astype(np.float32)
    return _in_roi(f, data, mask)


def _roi(mask, margin=4):
    """Bounding box of the dilated mask: the MLP is trained and applied there only (speed)."""
    dm = ndimage.binary_dilation(mask, iterations=margin)
    idx = np.argwhere(dm)
    lo, hi = idx.min(0), idx.max(0) + 1
    return tuple(slice(a, b) for a, b in zip(lo, hi))


def _fit_one(j, X, n_train, activation, hidden, seed):
    from sklearn.neural_network import MLPRegressor
    rng = np.random.default_rng(seed + j)
    feats = np.delete(X, j, axis=1)                    # J-invariance: never see the target volume
    tr = rng.choice(len(X), size=min(n_train, len(X)), replace=False)
    m = MLPRegressor(hidden_layer_sizes=hidden, activation=activation, max_iter=200, early_stopping=True,
                     validation_fraction=0.1, n_iter_no_change=10, learning_rate_init=1e-3, random_state=seed)
    m.fit(feats[tr], X[tr, j])
    return m.predict(feats).astype(np.float32)


def p2s_mlp(data, mask, activation="relu", hidden=(32,), n_train=20000, seed=0, n_jobs=-1):
    """Patch2Self-style denoising with an MLP regressor (patch radius 0) inside the mask bounding box.
    Outside the box the data are returned unchanged."""
    roi = _roi(mask)
    sub = data[roi]
    X = sub.reshape(-1, sub.shape[-1]).astype(np.float64)
    mu, sd = X.mean(0), X.std(0) + 1e-6                # standardise each volume
    Xs = (X - mu) / sd
    cols = Parallel(n_jobs=n_jobs)(delayed(_fit_one)(j, Xs, n_train, activation, hidden, seed)
                                   for j in range(X.shape[1]))
    D = np.stack(cols, axis=1) * sd + mu
    out = data.copy()
    out[roi] = D.reshape(sub.shape).astype(np.float32)
    return out


METHODS = {
    "none": lambda data, bvals, mask: data,
    "mppca": lambda data, bvals, mask: mppca(data, mask),
    "p2s_ols": lambda data, bvals, mask: p2s_dipy(data, bvals, mask),
    "p2s_mlp_linear": lambda data, bvals, mask: p2s_mlp(data, mask, "identity"),
    "p2s_mlp_relu": lambda data, bvals, mask: p2s_mlp(data, mask, "relu"),
    "p2s_mlp_tanh": lambda data, bvals, mask: p2s_mlp(data, mask, "tanh"),
    "p2s_mlp_sigmoid": lambda data, bvals, mask: p2s_mlp(data, mask, "logistic"),
}
