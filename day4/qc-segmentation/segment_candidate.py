"""Candidate segmentation for the Day 4 Hannover tutorial."""


def segment_candidate(low_sigma, standard, body, segment):
    """Grow a conservative mask by one voxel where the image features support it.

    low_sigma and standard come from features(..., sigma=0.75) and
    features(..., sigma=1.0), respectively. segment is the frozen baseline
    function with its original defaults.
    """
    import numpy as np
    from scipy import ndimage

    core = segment(low_sigma, body)
    interior = ndimage.binary_erosion(body, iterations=2)
    s0 = standard["s0"]
    t2 = standard["t2_ratio"]
    md = standard["md"]
    support = (
        interior
        & (s0 >= 0.42 * np.percentile(s0[body], 95))
        & (t2 >= 0.38)
        & (t2 <= 0.67)
        & (md >= 0.0021)
        & (md <= 0.0036)
    )
    return core | (ndimage.binary_dilation(core, iterations=1) & support)
