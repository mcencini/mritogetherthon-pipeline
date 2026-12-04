"""Exploratory KMeans segmentation from precomputed feature maps."""

import numpy as np
from scipy import ndimage
from sklearn.cluster import KMeans
from sklearn.preprocessing import RobustScaler


def segment_kmeans(
    f, body,
    erosion_iterations=1,
    s0_percentile=95,
    s0_fraction=0.25,
    t2_range=(0.4, 0.7),
    target_t2_ratio=0.55,
    n_clusters=4,
    random_state=0,
    n_init=10,
    opening_iterations=1,
    closing_iterations=1,
):
    """Return a Boolean candidate mask without an expert reference."""
    body = np.asarray(body, dtype=bool)
    empty = np.zeros_like(body)
    valid_s0 = body & np.isfinite(f["s0"])
    if not valid_s0.any():
        return empty

    inner = (
        ndimage.binary_erosion(body, iterations=erosion_iterations)
        if erosion_iterations > 0 else body.copy()
    )
    cutoff = s0_fraction * np.percentile(
        f["s0"][valid_s0], s0_percentile
    )
    candidates = (
        inner
        & np.isfinite(f["s0"])
        & np.isfinite(f["t2_ratio"])
        & np.isfinite(f["md"])
        & (f["s0"] > cutoff)
    )
    if candidates.sum() < n_clusters:
        return empty

    raw = np.column_stack([
        f["s0"][candidates],
        f["t2_ratio"][candidates],
        f["md"][candidates],
    ])
    scaler = RobustScaler()
    scaled = scaler.fit_transform(raw)

    target = np.median(raw, axis=0)
    target[1] = target_t2_ratio
    target_scaled = scaler.transform(target[None, :])[0]

    model = KMeans(
        n_clusters=n_clusters, init="k-means++",
        random_state=random_state, n_init=n_init,
    )
    labels = model.fit_predict(scaled)
    centers = scaler.inverse_transform(model.cluster_centers_)

    eligible = (
        (centers[:, 1] >= t2_range[0])
        & (centers[:, 1] <= t2_range[1])
        & (centers[:, 2] > 0)
    )
    if not eligible.any():
        return empty

    distances = np.linalg.norm(
        model.cluster_centers_ - target_scaled, axis=1
    )
    distances[~eligible] = np.inf
    selected = int(np.argmin(distances))

    mask = empty.copy()
    mask[candidates] = labels == selected

    if opening_iterations > 0:
        mask = ndimage.binary_opening(
            mask, iterations=opening_iterations
        )
    components, count = ndimage.label(mask)
    if count == 0:
        return empty

    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    mask = components == np.argmax(sizes)

    if closing_iterations > 0:
        mask = ndimage.binary_closing(
            mask, iterations=closing_iterations
        )
    return ndimage.binary_fill_holes(mask) & inner
