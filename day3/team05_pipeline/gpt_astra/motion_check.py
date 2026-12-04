"""Post-run only: paired f and RSS checks at three stages and blind QC against labels."""
import json
from denoise import OUT, SHARED, core, _roi, inputs
import nibabel as nib
import numpy as np


def check():
    name = "motion_snr20"
    base = OUT / name
    raw, grad, mask, _ = inputs(name)
    crop = _roi(mask, 4)
    sample = np.random.default_rng(0).choice(mask.sum(), 256, replace=False)
    truth = nib.load(SHARED / "truth_2c.nii.gz").get_fdata(dtype=np.float32)[mask][sample, 0]
    den = np.load(base / "mppca" / "dwi_crop.npy", mmap_mode="r")
    proc = nib.load(base / "none" / "dwi.nii.gz").get_fdata(dtype=np.float32)
    keep = np.loadtxt(base / "none" / "keep.txt").astype(bool)
    all_vols = np.ones(len(grad), bool)
    stages = [("raw", raw[mask][sample], all_vols),
              ("mppca", den[mask[crop]][sample], all_vols),
              ("mppca_reg_reject", proc[mask][sample], keep)]
    results = {}
    for label, signal, selected in stages:
        da, g = core.prepare(signal[:, None, None, selected], grad[selected])
        y = da[:, 0, 0, :]
        p1 = core.fit_1c(y, g, "rician", .05, n_jobs=4)
        p = core.fit_2c_many(y, g, p1, "rician", .05, n_jobs=4)
        s = np.stack([core.t2ivim_signal(x, g) for x in p])
        results[label] = {"f_medAbsErr%": float(100*np.median(np.abs(p[:, 0]-truth)/truth)),
                          "median_RSS_2c": float(np.median(((y-s)**2).sum(1))), "shells": len(g)}
    labels = json.loads((SHARED / "info.json").read_text())[name]
    dropped, moved = set(labels["dropped"]), set(labels["moved"])
    for variant in ("none", "rician"):
        rejected = set(np.flatnonzero(np.loadtxt(base / variant / "keep.txt") == 0))
        qc = json.loads((base / variant / "qc.json").read_text())
        warped = {i for i, t in enumerate(qc["transforms"]) if not np.allclose(t["matrix"], np.eye(3))
                  or not np.allclose(t["offset"], 0)}
        results[variant] = {"dropouts_rejected": len(rejected & dropped),
                            "moved_rejected": len(rejected & moved),
                            "clean_rejected": len(rejected - dropped - moved),
                            "moved_resampled": len(warped & moved),
                            "clean_resampled": len(warped - dropped - moved)}
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    check()
