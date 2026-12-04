"""Method B (Antigravity / Carbon): Self-supervised J-invariant PyTorch Patch2Self-MLP.

Trains one small MLP per volume j in {0..M-1} to predict volume j from the other M-1 volumes
inside the mask bounding box (+4 voxels margin), using a 10% held-out voxel split for early stopping.
Strict J-invariance is enforced by zeroing column j of the first linear layer's weights and gradients.
"""
import os
import time
import numpy as np
from scipy import ndimage
from joblib import Parallel, delayed

import torch
import torch.nn as nn

ACTIVATIONS = ["identity", "relu", "leakyrelu", "elu", "gelu", "tanh", "sigmoid"]


def roi_slices(mask, margin=4):
    """Bounding box of the dilated mask (+margin voxels), matching t5_denoise._roi."""
    dm = ndimage.binary_dilation(mask, iterations=margin)
    idx = np.argwhere(dm)
    lo, hi = idx.min(0), idx.max(0) + 1
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def make_activation(name):
    key = name.lower().replace("_", "")
    mapping = {
        "identity": nn.Identity,
        "linear": nn.Identity,
        "relu": nn.ReLU,
        "leakyrelu": lambda: nn.LeakyReLU(negative_slope=0.01),
        "elu": lambda: nn.ELU(alpha=1.0),
        "gelu": nn.GELU,
        "tanh": nn.Tanh,
        "sigmoid": nn.Sigmoid,
    }
    if key not in mapping:
        raise ValueError(f"Unknown activation '{name}'. Valid: {ACTIVATIONS}")
    return mapping[key]()


def build_j_invariant_mlp(n_vols, j, hidden, depth, activation, out_act="linear", seed=0):
    """Build an MLP for volume j whose first-layer weight column j is identically zero."""
    torch.manual_seed(seed)
    layers = []
    fc1 = nn.Linear(n_vols, hidden)
    bound1 = 1.0 / np.sqrt(max(n_vols - 1, 1))
    with torch.no_grad():
        fc1.weight.uniform_(-bound1, bound1)
        fc1.bias.uniform_(-bound1, bound1)
        fc1.weight[:, j] = 0.0
    layers.append(fc1)
    layers.append(make_activation(activation))

    for _ in range(depth - 1):
        layers.append(nn.Linear(hidden, hidden))
        layers.append(make_activation(activation))

    layers.append(nn.Linear(hidden, 1))
    if out_act == "sigmoid":
        layers.append(nn.Sigmoid())
    elif out_act != "linear":
        raise ValueError(f"Unknown out_act '{out_act}'")
    return nn.Sequential(*layers)


def verify_j_invariance(n_vols=102, hidden=32, depth=2, activation="relu", out_act="linear"):
    """Verify machine-precision J-invariance before and after a gradient step."""
    j = 17
    net = build_j_invariant_mlp(n_vols, j, hidden, depth, activation, out_act, seed=42)
    x = torch.randn(32, n_vols)
    y = torch.sigmoid(torch.randn(32, 1)) if out_act == "sigmoid" else torch.randn(32, 1)
    opt = torch.optim.Adam(net.parameters(), lr=5e-3)
    loss = nn.functional.mse_loss(net(x), y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    net[0].weight.grad[:, j] = 0.0
    opt.step()
    with torch.no_grad():
        net[0].weight[:, j] = 0.0
        p0 = net(x)
        x_pert = x.clone()
        x_pert[:, j] += 1e4
        p1 = net(x_pert)
        max_diff = float((p1 - p0).abs().max())
    if max_diff != 0.0:
        raise RuntimeError(f"J-invariance violated: max_diff={max_diff}")
    return True


def _fit_volume_chunk(vol_indices, X_tr_np, Y_tr_np, X_val_np, Y_val_np, X_all_np,
                      activation, hidden, depth, seed, out_act, max_epochs, batch_size, lr, patience):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    M = X_tr_np.shape[1]
    X_tr = torch.from_numpy(X_tr_np.copy())
    Y_tr = X_tr if Y_tr_np is None else torch.from_numpy(Y_tr_np.copy())
    X_val = torch.from_numpy(X_val_np.copy())
    Y_val = X_val if Y_val_np is None else torch.from_numpy(Y_val_np.copy())
    X_all = torch.from_numpy(X_all_np.copy())

    n_tr = len(X_tr)
    preds_chunk = np.empty((len(X_all), len(vol_indices)), dtype=np.float32)
    epochs_used = []

    for pos, j in enumerate(vol_indices):
        y_tr_j = Y_tr[:, j:j + 1].contiguous()
        y_val_j = Y_val[:, j:j + 1].contiguous()

        net = build_j_invariant_mlp(
            n_vols=M, j=int(j), hidden=hidden, depth=depth,
            activation=activation, out_act=out_act, seed=int(seed * 1000 + j)
        )
        opt = torch.optim.Adam(net.parameters(), lr=lr)

        best_val = float("inf")
        best_state = None
        wait = 0
        min_delta = 1e-6 if out_act == "sigmoid" else 1e-5

        for ep in range(max_epochs):
            net.train()
            for i in range(0, n_tr, batch_size):
                pred = net(X_tr[i:i + batch_size])
                loss = nn.functional.mse_loss(pred, y_tr_j[i:i + batch_size])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                net[0].weight.grad[:, j] = 0.0
                opt.step()
                with torch.no_grad():
                    net[0].weight[:, j] = 0.0

            net.eval()
            with torch.no_grad():
                v_loss = float(nn.functional.mse_loss(net(X_val), y_val_j))
            if v_loss < best_val - min_delta:
                best_val = v_loss
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break

        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            preds = []
            for i in range(0, len(X_all), 8192):
                preds.append(net(X_all[i:i + 8192]).squeeze(-1).numpy())
            preds_chunk[:, pos] = np.concatenate(preds, axis=0)
        epochs_used.append(ep + 1)

    return vol_indices, preds_chunk, epochs_used


def denoise_p2s_mlp(data, mask, activation="relu", hidden=32, depth=1, seed=0,
                    out_act="linear", margin=4, n_sample=30000, n_jobs=4,
                    max_epochs=80, batch_size=4500, lr=5e-3, patience=8):
    """Denoise 4D DWI data (X, Y, Z, M) with J-invariant PyTorch Patch2Self-MLP.

    Standardises each volume across the ROI (mask bounding box + margin), trains on n_sample
    voxels (90% train, 10% held-out validation for early stopping), and predicts all ROI voxels.
    """
    t0 = time.time()
    roi = roi_slices(mask, margin=margin)
    sub = data[roi]
    X = sub.reshape(-1, sub.shape[-1]).astype(np.float32)
    n_voxels, n_vols = X.shape

    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True) + 1e-6
    Xs = np.ascontiguousarray((X - mu) / sd)

    if out_act == "sigmoid":
        ymin = X.min(axis=0, keepdims=True)
        ymax = X.max(axis=0, keepdims=True)
        yspan = (ymax - ymin) + 1e-6
        Y_full = np.ascontiguousarray((X - ymin) / yspan)
    else:
        Y_full = None

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_voxels)
    if n_sample is not None and n_sample < n_voxels:
        perm = perm[:n_sample]
    n_val = int(0.1 * len(perm))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    X_tr = np.ascontiguousarray(Xs[tr_idx])
    X_val = np.ascontiguousarray(Xs[val_idx])
    Y_tr = None if Y_full is None else np.ascontiguousarray(Y_full[tr_idx])
    Y_val = None if Y_full is None else np.ascontiguousarray(Y_full[val_idx])

    chunks = [ch for ch in np.array_split(np.arange(n_vols), n_jobs) if len(ch) > 0]
    results = Parallel(n_jobs=len(chunks), prefer="processes")(
        delayed(_fit_volume_chunk)(
            ch, X_tr, Y_tr, X_val, Y_val, Xs,
            activation, hidden, depth, seed, out_act, max_epochs, batch_size, lr, patience
        )
        for ch in chunks
    )

    pred_scaled = np.empty_like(Xs)
    all_epochs = []
    for ch, preds_chunk, eps in results:
        pred_scaled[:, ch] = preds_chunk
        all_epochs.extend(eps)

    if out_act == "sigmoid":
        D = pred_scaled * yspan + ymin
    else:
        D = pred_scaled * sd + mu

    out = data.copy()
    out[roi] = D.reshape(sub.shape).astype(np.float32)
    elapsed = time.time() - t0
    stats = {
        "denoise_s": round(elapsed, 2),
        "mean_epochs": round(float(np.mean(all_epochs)), 1),
        "roi_voxels": int(n_voxels),
        "sample_voxels": int(len(perm)),
    }
    return out, stats
