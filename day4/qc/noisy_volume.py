"""Day 4 §8.1: catch the noisy volume from the background noise.

Outside the body there is only noise. For every volume, a robust noise level (1.4826 x MAD of the background voxels)
is compared with (a) the other volumes of its (b, TE) shell and (b) every volume of the scan.
Noise in a magnitude image does not depend on b, so a volume far above the scan's median is suspicious.
Reads day4_output/damaged.npz written by step1_default_qc.py. No reference mask is used.
"""
import json
import os

import numpy as np
from scipy import ndimage

OUTPUT_DIR = os.path.expanduser("~/data/zebra-placenta/day4_output")
THRESHOLD = 1.5   # a volume is flagged if its noise is > 1.5x the scan's median (decided before scoring)

d = np.load(os.path.join(OUTPUT_DIR, "damaged.npz"), allow_pickle=True)
data, grad, body, idx = d["data"], d["grad"], d["body"], d["idx"]
# background: well outside the body (dilate 3 voxels = 12 mm), and non-zero (skip zero padding)
bg = ~ndimage.binary_dilation(body, iterations=3)


def robust_sigma(x):
    x = x[x != 0]
    return 1.4826 * np.median(np.abs(x - np.median(x)))


sigma = np.array([robust_sigma(data[..., v][bg]) for v in range(data.shape[-1])])
scan_ratio = sigma / np.median(sigma)
shell_ratio = np.array([sigma[v] / np.median(sigma[idx == idx[v]]) for v in range(len(sigma))])
noisy = [int(v) for v in np.where(scan_ratio > THRESHOLD)[0]]

order = np.argsort(-scan_ratio)
print("volume    b   TE   sigma  x scan median  x shell median")
for v in order[:8]:
    print(f"{v:6d} {grad[v, 3]:4.0f} {grad[v, 4]:4.0f} {sigma[v]:7.4f} {scan_ratio[v]:13.2f} {shell_ratio[v]:15.2f}")
print("noisy volumes:", noisy)
with open(os.path.join(OUTPUT_DIR, "noisy_volumes.json"), "w") as fh:
    json.dump({"threshold_x_median": THRESHOLD, "noisy": noisy,
               "sigma": sigma.round(5).tolist(), "ratio": scan_ratio.round(3).tolist()}, fh)
