"""Exploratory automatic placenta segmentation; no expert mask required."""

import numpy as np
from scipy import ndimage


def segment(
    f, body,
    erosion_iterations=1,
    s0_percentile=95,
    s0_fraction=0.25,
    t2_range=(0.4, 0.7),
    md_range=(0.003, 0.006),
    opening_iterations=1,
    closing_iterations=1,
):
    """Segment a candidate placenta region without an expert mask."""
    body = np.asarray(body, dtype=bool)
    valid_s0 = body & np.isfinite(f["s0"])

    if not valid_s0.any():
        return np.zeros_like(body)

    inner = ndimage.binary_erosion(
        body, iterations=erosion_iterations
    ) if erosion_iterations > 0 else body.copy()

    threshold = s0_fraction * np.percentile(
        f["s0"][valid_s0], s0_percentile
    )

    candidates = (
        inner
        & np.isfinite(f["s0"])
        & np.isfinite(f["t2_ratio"])
        & np.isfinite(f["md"])
        & (f["s0"] > threshold)
        & (f["t2_ratio"] >= t2_range[0])
        & (f["t2_ratio"] <= t2_range[1])
        & (f["md"] >= md_range[0])
        & (f["md"] <= md_range[1])
    )

    # Cut thin connections
    if opening_iterations > 0:
        candidates = ndimage.binary_opening(
            candidates, iterations=opening_iterations
        )

    # Keep the largest connected component
    labels, count = ndimage.label(candidates)
    if count == 0:
        return np.zeros_like(body)

    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    result = labels == np.argmax(sizes)

    # Smooth small gaps and fill enclosed holes
    if closing_iterations > 0:
        result = ndimage.binary_closing(
            result, iterations=closing_iterations
        )

    result = ndimage.binary_fill_holes(result)
    return result & inner
