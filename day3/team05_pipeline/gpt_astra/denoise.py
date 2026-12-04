"""Crop MP-PCA once per acquisition. Cache the crop and estimated noise under the data root."""
import os
import sys
from pathlib import Path
from time import perf_counter

if hasattr(os, "sched_getaffinity"):
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "4"
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import nibabel as nib
import numpy as np
from dipy.denoise.localpca import mppca
from threadpoolctl import threadpool_limits
import t5_core as core
from t5_denoise import _roi

OUT = Path(core.OUT) / "gpt_astra"
SHARED = Path(core.OUT) / "shared"
SETS = ("hannover", "snr20", "snr10", "motion_snr20")


def inputs(name):
    if name not in SETS:
        raise ValueError(name)
    data, grad, mask, affine, _ = core.load()
    if name != "hannover":
        del data
        image = nib.load(SHARED / f"{name}.nii.gz")
        table = np.loadtxt(SHARED / "grad.txt")
        if not np.allclose(image.affine, affine) or not np.allclose(table, grad, atol=5.1e-5):
            raise ValueError("Shared acquisition geometry or gradient order differs from Hannover")
        data = image.get_fdata(dtype=np.float32)
    if data.shape != mask.shape + (len(grad),):
        raise ValueError("DWI, mask and gradients disagree")
    return data, grad, mask, affine


def cache(name):
    import json
    dest = OUT / name / "mppca"
    dest.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    data, _, mask, _ = inputs(name)
    roi = _roi(mask, margin=4)
    cropped = np.ascontiguousarray(data[roi])
    del data
    with threadpool_limits(limits=1, user_api="blas"):
        den, sigma = mppca(cropped, patch_radius=2, return_sigma=True)
    if not np.isfinite(den).all() or not np.isfinite(sigma[mask[roi]]).all():
        raise ValueError("Nonfinite MP-PCA output")
    np.save(dest / "dwi_crop.npy", den)
    np.save(dest / "sigma_crop.npy", np.nan_to_num(sigma))
    timing = {"seconds": perf_counter() - t0}
    (dest / "timing.json").write_text(json.dumps(timing))
    print(name, "MP-PCA complete", round(timing["seconds"], 1), "s", flush=True)


if __name__ == "__main__":
    from fcntl import flock, LOCK_EX
    name = sys.argv[1]
    if name not in SETS:
        raise ValueError(name)
    dest = OUT / name / "mppca"
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / ".lock").open("a") as lock:
        flock(lock, LOCK_EX)
        if not (dest / "timing.json").exists():
            cache(name)
