"""2D frame-to-reference registration. Truth fields are used for evaluation only."""
import numpy as np
from scipy import ndimage
from skimage.registration import phase_cross_correlation, optical_flow_tvl1
from skimage.transform import warp


def registration_image(image):
    image = ndimage.gaussian_filter(np.asarray(image, np.float32), 0.7)
    background = np.percentile(image, 5)
    scale = max(float(np.percentile(image, 99) - background), 1e-8)
    return np.maximum(image - background, 0) / scale


def rigid_series(frames, pixel_size, upsample_factor=20):
    """PCC alignment shifts in pixels; forward displacements in metres."""
    fixed = registration_image(frames[0])
    shifts = np.zeros((len(frames), 2), float)
    corrected = np.empty_like(frames, dtype=np.float32)
    corrected[0] = frames[0]
    for k in range(1, len(frames)):
        shifts[k] = phase_cross_correlation(
            fixed, registration_image(frames[k]),
            upsample_factor=upsample_factor, normalization=None,
        )[0]
        corrected[k] = ndimage.shift(frames[k], shifts[k], order=1,
                                     mode="constant", cval=0, prefilter=False)
    return {"corrected": corrected, "alignment_shift_pixels": shifts,
            "forward_displacement_m": -shifts * np.asarray(pixel_size)}


def nonrigid_frame(fixed_frame, moving_frame, attachment=15):
    """Return a forward reference->moving field in pixels and corrected image."""
    flow = optical_flow_tvl1(
        registration_image(fixed_frame), registration_image(moving_frame),
        attachment=attachment, tightness=0.3, num_warp=5,
        num_iter=15, prefilter=True,
    )
    coords = np.indices(fixed_frame.shape, dtype=np.float32)
    corrected = warp(moving_frame, coords + flow, order=1,
                     mode="constant", cval=0, preserve_range=True)
    return flow, corrected.astype(np.float32)


def nonrigid_series(frames, pixel_size):
    corrected = np.empty_like(frames, dtype=np.float32)
    fields = np.zeros(frames.shape + (2,), np.float32)
    corrected[0] = frames[0]
    for k in range(1, len(frames)):
        flow, corrected[k] = nonrigid_frame(frames[0], frames[k])
        fields[k] = np.moveaxis(flow, 0, -1) * np.asarray(pixel_size)
    return {"corrected": corrected, "forward_field_m": fields}


def hybrid_series(frames, pixel_size, region, mad_multiplier=3.0):
    """Rigid first, then gate non-rigid correction by robust image residuals.

    The gate uses images only, with the assumption that most frames do not
    contain a local kick. Ground-truth displacements/times are never inputs.
    """
    rigid = rigid_series(frames, pixel_size)
    fixed = registration_image(frames[0])
    scores = np.array([np.sqrt(np.mean((registration_image(im) - fixed)[region] ** 2))
                       for im in rigid["corrected"]])
    baseline = np.median(scores[1:])
    spread = 1.4826 * np.median(np.abs(scores[1:] - baseline))
    threshold = float(baseline + mad_multiplier * max(spread, 1e-6))
    candidates = np.flatnonzero(scores > threshold)
    corrected = rigid["corrected"].copy()
    all_nonrigid = rigid["corrected"].copy()
    fields = np.broadcast_to(rigid["forward_displacement_m"][:, None, None, :],
                             frames.shape + (2,)).copy()
    all_fields = fields.copy()
    coords = np.indices(frames.shape[1:], dtype=np.float32)
    accepted = []
    for k in range(1, len(frames)):
        residual_flow, _ = nonrigid_frame(frames[0], rigid["corrected"][k])
        # Compose maps and interpolate the original frame only once.
        total_flow = residual_flow - rigid["alignment_shift_pixels"][k, :, None, None]
        candidate = warp(frames[k], coords + total_flow, order=1,
                         mode="constant", cval=0, preserve_range=True).astype(np.float32)
        all_nonrigid[k] = candidate
        all_fields[k] = np.moveaxis(total_flow, 0, -1) * np.asarray(pixel_size)
        candidate_score = np.sqrt(np.mean((registration_image(candidate) - fixed)[region] ** 2))
        if k in candidates and candidate_score < scores[k]:
            corrected[k] = candidate
            fields[k] = all_fields[k]
            accepted.append(int(k))
    return {"corrected": corrected, "forward_field_m": fields,
            "nonrigid_frames": accepted, "candidate_frames": candidates.tolist(),
            "residual_scores": scores, "threshold": threshold,
            "rigid": rigid, "all_nonrigid": all_nonrigid,
            "all_nonrigid_field_m": all_fields}


def image_rmse(frames, reference, region):
    return np.sqrt(np.mean((frames[:, region] - reference[region]) ** 2, axis=1))


def field_endpoint_error(fields, truth, region):
    return np.linalg.norm((fields - truth)[:, region], axis=-1).mean(axis=1) * 1000


def folding_fraction(fields, pixel_size, region):
    values = []
    for field in fields:
        dxx, dxy = np.gradient(field[..., 0], *pixel_size)
        dyx, dyy = np.gradient(field[..., 1], *pixel_size)
        determinant = (1 + dxx) * (1 + dyy) - dxy * dyx
        values.append(float(np.mean(determinant[region] <= 0)))
    return np.asarray(values)
