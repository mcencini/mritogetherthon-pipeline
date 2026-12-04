"""Diagnostic: run t5_motion.correct on the CLEAN synthetic image (no noise, no motion). Any rejection or shift = bug."""
import os, numpy as np, nibabel as nib
import t5_core as c, t5_motion as m
data, grad, mask, aff, s = c.load()
clean = nib.load(os.path.join(c.OUT, "shared", "clean.nii.gz")).get_fdata().astype(np.float32)
from scipy import ndimage
region = ndimage.binary_dilation(mask, iterations=2) & (m.s0_map(clean, grad) > 0)
pred, P = m.predict(clean, grad, region)
fl, z, ratio = m.flag_volumes(clean, pred, mask)
b = grad[:, 3]
print("flagged on clean, iter0:", np.where(fl)[0].tolist())
for bv in np.unique(b):
    i = b == bv
    print(f"b {bv:6.0f}  ratio data/pred median {np.median(ratio[i]):.3f}  z max {z[i].max():.1f}")
# correlation of pred vs clean per volume inside the registration ROI
roi = ndimage.binary_dilation(mask, iterations=3)
cc = [np.corrcoef(clean[..., v][roi], pred[..., v][roi])[0, 1] for v in range(clean.shape[-1])]
print("pred-vs-clean corr in ROI: min %.3f median %.3f" % (np.min(cc), np.median(cc)))
print("ROI voxels outside prediction region (pred = 0):", int((roi & ~region).sum()), "of", int(roi.sum()))
r = [m.register_one(clean[..., v], pred[..., v], roi, (4, 4, 4))[1] for v in (0, 20, 50, 90)]
for v, p in zip((0, 20, 50, 90), r):
    print(f"vol {v}: rot(deg) {np.round(np.rad2deg(p[:3]), 2)}  shift(mm) {np.round(p[3:], 2)}")
