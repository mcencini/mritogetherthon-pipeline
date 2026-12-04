"""MRI TogetherThon 2026 · Team 18 · reconstruction stage (day 2).

Reads IN/raw.mrd, sequence.seq, bvals, bvecs and writes OUT/dwi.nii.gz
(stages/reconstruction/README.md): x × y × z × volumes, the volumes in the order of bvals, with
copies of bvals and bvecs: the post-processing stage reads all three from one folder.

The steps are those of day2_dwi_epi_reconstruction.ipynb, "Bring your KomaMRI echoes":
  1. export each volume with the organisers' KomaMRI exporter (export_stage.jl) and read it back
     with preparation/generate_acquisitions.py's reader, which checks the readout geometry;
  2. fit the readout delay and the constant even–odd phase error on the first b = 0 volume by
     minimum image entropy (epi_recon.fit_b0) and apply both to every volume;
  3. place the ramp samples on the Cartesian kx grid (epi_recon.regrid);
  4. partial Fourier by zero filling, as the sequence stage's contract asks (no homodyne).

Run in the TogetherThon container:  python recon_stage.py [IN [OUT]]
Defaults: IN = ../simulation/output, OUT = ./output; with one folder, IN = OUT.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "preparation"))
import epi_recon as epi  # noqa: E402
from generate_acquisitions import physical_kx, read_koma_export  # noqa: E402


def definitions(seq_path):
    """The [DEFINITIONS] section of a Pulseq file, as strings."""
    out, inside = {}, False
    for line in Path(seq_path).read_text().splitlines():
        if line.startswith("["):
            inside = line.strip() == "[DEFINITIONS]"
        elif inside and line.strip() and not line.startswith("#"):
            key, *value = line.split()
            out[key] = value
    return out


def load_volumes(work, bvals):
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["julia", str(HERE / "export_stage.jl"), str(work), tmp], check=True)
        exports = [read_koma_export(Path(tmp) / f"vol{i}") for i in range(len(bvals))]
    for g, _, _ in exports:
        # The exporter's Gx knot times span the whole sequence; over our 64 s of eight volumes, rounding makes a few
        # of them step back by ~1e-15 s, which epi_recon.gradient_integral rejects. Hold them instead (zero-length steps).
        g["gx_time_s"] = np.maximum.accumulate(g["gx_time_s"])
    geometry = exports[0][0]
    for i, (g, _, b) in enumerate(exports):
        for key in ("matrix_xy", "fov_m", "ky_idx", "pol"):
            np.testing.assert_allclose(g[key], geometry[key], err_msg=f"volume {i}: {key}")
        np.testing.assert_allclose(physical_kx(g), physical_kx(geometry), atol=1e-4, err_msg=f"volume {i}: kx")
        assert b == bvals[i], f"volume {i}: exported b = {b}, bvals says {bvals[i]}"
    return dict(geometry, raw=np.stack([raw for _, raw, _ in exports]))


def main():
    args = [Path(a).resolve() for a in sys.argv[1:3]]
    work = args[0] if args else HERE.parent / "simulation" / "output"
    out = args[1] if len(args) > 1 else (work if args else HERE / "output")
    bvals = np.atleast_1d(np.loadtxt(work / "bvals"))
    bvecs = np.loadtxt(work / "bvecs", ndmin=2)
    assert bvecs.shape == (3, len(bvals)), "bvecs: three lines, one column per volume"
    scan = load_volumes(work, bvals)

    reference = int(np.flatnonzero(bvals == 0)[0])
    delay, phase = epi.fit_b0(scan["raw"][reference], scan)
    nx, ny = (int(n) for n in scan["matrix_xy"])
    kx, grid = epi.adc_trajectory(scan, delay), epi.cartesian_kx(scan)
    images = []
    for raw in scan["raw"]:
        k = epi.regrid(epi.correct_native(raw, scan["pol"], phase), kx, grid, scan["ky_idx"], ny)
        images.append(np.abs(epi.ifft2c(k)))       # rows not acquired stay zero: zero-filled partial Fourier

    data = np.stack(images, axis=-1)[:, :, None, :].astype(np.float32)      # x × y × 1 × volumes
    if not np.isfinite(data).all():
        raise ValueError("non-finite values in dwi")
    voxel = [scan["fov_m"][0] / nx * 1e3, scan["fov_m"][1] / ny * 1e3,
             float(definitions(work / "sequence.seq")["SliceThickness"][0]) * 1e3]
    affine = np.diag(voxel + [1.0])
    affine[:3, 3] = [-(nx / 2) * voxel[0], -(ny / 2) * voxel[1], 0.0]
    out.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data, affine), out / "dwi.nii.gz")
    if out != work:
        for name in ("bvals", "bvecs"):
            shutil.copyfile(work / name, out / name)
    print(f"readout delay {delay:+.3f} µs, even–odd phase {phase:+.4f} rad (fitted on volume {reference}); "
          f"wrote {out / 'dwi.nii.gz'} {data.shape}, voxel {[float(round(v, 4)) for v in voxel]} mm")


if __name__ == "__main__":
    main()
