"""Run the team's official synthetic scorer or a whole-mask Hannover fit."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from denoise import OUT, SETS, core
import nibabel as nib
import numpy as np


def evaluate(name, variant):
    start = perf_counter()
    dest = OUT / name / variant
    dwi = dest / "dwi.nii.gz"
    keep_file = dest / "keep.txt"
    keep = np.loadtxt(keep_file)
    image = nib.load(dwi)
    ref = core.load()
    grad, mask, affine = ref[1:4]
    del ref
    if (keep.shape != (len(grad),) or not np.isin(keep, [0, 1]).all()
        or image.shape != mask.shape + (len(grad),) or not np.allclose(image.affine, affine)):
        raise ValueError("Output does not match acquisition")
    keep = keep.astype(bool)
    if not np.any(keep & (grad[:,3] == 0) & np.isclose(grad[:,4], grad[:,4].min())):
        raise ValueError("All normalization references rejected")
    if name == "hannover":
        # Magnitude bias was explicitly corrected. Use RSS for both fits.
        data = image.get_fdata(dtype=np.float32)
        da, g = core.prepare(data[..., keep], grad[keep])
        y = da[mask]
        p1 = core.fit_1c(y, g, objective="mse", n_jobs=4)
        p2 = core.fit_2c_many(y, g, p1, objective="mse", n_jobs=4)
        if not np.isfinite(p1).all() or not np.isfinite(p2).all():
            raise ValueError("Nonfinite whole-mask fit")
        s1 = core.t2adc_signal(p1[:, :1], p1[:, 1:2], g[:, 3], g[:, 4])
        s2 = np.stack([core.t2ivim_signal(p, g) for p in p2])
        result = {"T2star_ms": float(np.median(p1[:, 0])), "ADC_mm2_s": float(np.median(p1[:, 1])),
                  "f": float(np.median(p2[:, 0])),
                  "median_voxel_RSS_1c": float(np.median(((y-s1)**2).sum(1))),
                  "median_voxel_RSS_2c": float(np.median(((y-s2)**2).sum(1)))}
    else:
        parent = Path(core.__file__).parent
        subprocess.run([sys.executable, "-B", str(parent / "t5_shared.py"), "score", str(dwi),
                        "--set", name, "--label", "A_"+variant, "--keep", str(keep_file)],
                       cwd=parent, check=True)
        result = {"label": "A_"+variant}
    dwi.unlink()
    (dest / "bvecs").unlink(missing_ok=True)
    result["evaluation_seconds"] = perf_counter() - start
    qc_path = dest / "qc.json"
    if qc_path.exists():
        qc = json.loads(qc_path.read_text())
        result["processing_seconds"] = qc["mppca_s"] + qc["process_s"]
        qc_path.unlink()
    # Stage both variants and run any paired diagnostics before scoring them.
    cache_dir = dest.parent / "mppca"
    for filename in ("timing.json", "dwi_crop.npy", "sigma_crop.npy", ".lock"):
        (cache_dir / filename).unlink(missing_ok=True)
    print(name, variant, result, flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("dataset", choices=SETS)
    args.add_argument("variant", choices=("rician", "none"))
    parsed = args.parse_args()
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    from fcntl import flock, LOCK_EX
    dest = OUT / parsed.dataset / parsed.variant
    with (dest / "keep.txt").open("r") as lock:
        flock(lock, LOCK_EX)
        if not (dest / "dwi.nii.gz").exists():
            args.exit(message="No processed DWI remains to score.\n")
        evaluate(parsed.dataset, parsed.variant)
