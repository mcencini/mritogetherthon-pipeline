#!/usr/bin/env python3
"""Check every stage's output against its contract (stages/*/README.md) after run_pipeline.sh.

    python3 tests/check_contracts.py [--strict] [--root DIR]

Prints one line per check. Without --strict a failed check is only a warning (exit 0); with --strict any failure
makes the exit status 1. The number of volumes is read from the sequence's bvals, nothing is fixed to two b-values.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np

problems = []


def check(name, ok, detail=""):
    print(f"[{'ok' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))
    if not ok:
        problems.append(name)
    return ok


def read_bvals(folder):
    return np.array(Path(folder, "bvals").read_text().split(), dtype=float)


def read_bvecs(folder):
    return np.array([line.split() for line in Path(folder, "bvecs").read_text().strip().splitlines()], dtype=float)


def check_gradients(label, folder, n_vol, bvals):
    """bvals / bvecs of a stage folder agree with the sequence's."""
    if not check(f"{label}: bvals and bvecs exist", Path(folder, "bvals").is_file() and Path(folder, "bvecs").is_file()):
        return
    bv, vec = read_bvals(folder), read_bvecs(folder)
    check(f"{label}: bvals has {n_vol} values, bvecs 3 x {n_vol}", bv.shape == (n_vol,) and vec.shape == (3, n_vol),
          f"bvals {bv.shape}, bvecs {vec.shape}")
    check(f"{label}: bvals equal the sequence's", bv.shape == bvals.shape and np.allclose(bv, bvals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    args = ap.parse_args()
    root, strict = Path(args.root), args.strict

    seq, sim = root / "day1/sequence/output", root / "day2/simulation/output"
    rec, post, ana = root / "day2/reconstruction/output", root / "day3/postprocessing/output", root / "day4/analysis/output"

    # 1 sequence
    check("sequence: sequence.seq is there", (seq / "sequence.seq").is_file() and (seq / "sequence.seq").stat().st_size > 0)
    bvals = read_bvals(seq)
    n_vol = len(bvals)
    vecs = read_bvecs(seq)
    check("sequence: bvecs is 3 x volumes", vecs.shape == (3, n_vol), str(vecs.shape))
    norm = np.linalg.norm(vecs, axis=0)
    check("sequence: unit direction where b > 0, zero where b = 0",
          np.allclose(norm[bvals > 0], 1, atol=1e-3) and np.allclose(norm[bvals == 0], 0, atol=1e-6),
          f"{n_vol} volumes, b = {sorted(set(bvals.tolist()))}")

    # 2 simulation: each volume (idx.repetition, from 0) holds each line (idx.kspace_encode_step_1) once
    raw = sim / "raw.mrd"
    if check("simulation: raw.mrd is there", raw.is_file()):
        with h5py.File(raw) as fh:
            idx = fh["dataset"]["data"]["head"]["idx"]
            rep, line = idx["repetition"], idx["kspace_encode_step_1"]
        reps = np.unique(rep)
        check("simulation: repetitions run from 0 to one per volume", np.array_equal(reps, np.arange(n_vol)),
              f"{len(reps)} repetitions for {n_vol} volumes")
        lines = np.unique(line)
        once = all(np.array_equal(np.sort(line[rep == r]), lines) for r in reps)
        check("simulation: every volume holds every line once", once, f"{len(lines)} lines per volume")
    check_gradients("simulation", sim, n_vol, bvals)

    # 3 reconstruction and 4 post-processing: 4D, finite, volumes in the order of bvals
    shape = None
    for label, folder in (("reconstruction", rec), ("post-processing", post)):
        path = folder / "dwi.nii.gz"
        if check(f"{label}: dwi.nii.gz is there", path.is_file()):
            img = nib.load(path)
            data = np.asarray(img.dataobj)
            check(f"{label}: dwi is 4D with {n_vol} volumes", data.ndim == 4 and data.shape[3] == n_vol, str(data.shape))
            check(f"{label}: dwi is finite", bool(np.isfinite(data).all()))
            shape = img.shape[:3]
        check_gradients(label, folder, n_vol, bvals)

    # 5 analysis
    adc_path = ana / "adc.nii.gz"
    if check("analysis: adc.nii.gz is there", adc_path.is_file()):
        adc = nib.load(adc_path)
        check("analysis: adc is on the voxel grid of dwi.nii.gz", shape is not None and adc.shape[:3] == shape,
              f"adc {adc.shape}, dwi {shape}")
        a = np.asarray(adc.dataobj)
        check("analysis: adc is in mm2/s (NaN where there is no fit)", np.isfinite(a).any() and np.nanmax(np.abs(a)) < 0.1,
              f"{np.isnan(a).mean():.1%} NaN")
    mj = ana / "metrics.json"
    if check("analysis: metrics.json is there", mj.is_file()):
        m = json.loads(mj.read_text())
        named = isinstance(m, dict) and len(m) > 0 and all(
            isinstance(v, str) or (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v))
            for v in m.values())
        check("analysis: metrics.json is one object of named numbers or strings", named, f"{len(m)} entries")

    print(f"{len(problems)} problem(s)" if problems else "all contract checks passed")
    return 1 if problems and strict else 0


if __name__ == "__main__":
    try:
        status = main()
    except Exception as err:        # a missing file or an unreadable one is a failed check, not a crash
        print(f"[FAIL] the checks stopped: {type(err).__name__}: {err}")
        status = 1 if "--strict" in sys.argv else 0
    sys.exit(status)
