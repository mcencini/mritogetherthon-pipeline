"""Correlated-noise set: does floor correction (right noise type) + least squares fix the f bias? Scores to shared/scores.csv."""
import json, os, time
import nibabel as nib, numpy as np
import t5_core as c, t5_denoise as d, t5_synth as syn
from t5_shared import SH, score_file

_, grad, mask, aff, _ = c.load()
st = "corr_snr20"
noisy = nib.load(os.path.join(SH, f"{st}.nii.gz")).get_fdata().astype(np.float32)
sigma = json.load(open(os.path.join(SH, "info.json")))[st]["sigma"]
out = os.path.join(c.OUT, "claude"); os.makedirs(out, exist_ok=True)
gp = d.genpca_sigma(noisy, mask, sigma)
runs = [("C_none_mse", noisy, "mse"),
        ("C_none_floorL2_mse", syn.floor_correct(noisy, sigma, 2), "mse"),
        ("C_genpca_mse", gp, "mse"),
        ("C_genpca_floorL2_mse", syn.floor_correct(gp, sigma, 2), "mse"),
        ("C_genpca_floorL1_mse", syn.floor_correct(gp, sigma, 1), "mse")]
for tag, proc, obj in runs:
    p = os.path.join(out, f"{tag}_{st}.nii.gz"); nib.save(nib.Nifti1Image(proc, aff), p)
    score_file(p, st, None, tag, obj)
    os.remove(p)
