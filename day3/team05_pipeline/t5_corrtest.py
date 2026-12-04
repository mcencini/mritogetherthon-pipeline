"""Correlated-noise test: does 'MP-PCA wins' hold when noise looks like the real scan? Scores to shared/scores.csv."""
import json, os, time
import nibabel as nib, numpy as np
import t5_core as c, t5_denoise as d
from t5_shared import SH, score_file

_, grad, mask, aff, _ = c.load()
st = "corr_snr20"
noisy = nib.load(os.path.join(SH, f"{st}.nii.gz")).get_fdata().astype(np.float32)
sigma = json.load(open(os.path.join(SH, "info.json")))[st]["sigma"]
out = os.path.join(c.OUT, "claude"); os.makedirs(out, exist_ok=True)
runs = [("C_none", lambda: noisy),
        ("C_mppca", lambda: d.mppca(noisy, mask)),
        ("C_genpca_sigma", lambda: d.genpca_sigma(noisy, mask, sigma))]
only = os.environ.get("RUNS")
for tag, fn in runs:
    if only and tag not in only.split(","):
        continue
    t = time.time(); proc = fn(); td = time.time() - t
    p = os.path.join(out, f"{tag}_{st}.nii.gz"); nib.save(nib.Nifti1Image(proc, aff), p)
    print(f"== {tag}: denoise {td:.0f}s", flush=True)
    score_file(p, st, None, tag)
    os.remove(p)
