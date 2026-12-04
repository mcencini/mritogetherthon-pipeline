"""Regrid the single-coil EPI readouts and reconstruct by zero-filled FFT."""
from pathlib import Path
import sys

import ismrmrd
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pypulseq as pp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "day2" / "reconstruction"))
from epi_recon import cartesian_kx, ifft2c, regrid


def run(sequence_dir, simulation_dir, output):
    output.mkdir(parents=True, exist_ok=True)
    bvals = np.loadtxt(sequence_dir / "bvals", ndmin=1)
    bvecs = np.loadtxt(sequence_dir / "bvecs", ndmin=2)
    if bvecs.shape != (3, len(bvals)):
        raise ValueError("Gradient table and b-values have different lengths")
    seq = pp.Sequence()
    seq.read(str(sequence_dir / "sequence.seq"))
    nx, ny = (int(seq.get_definition(key)) for key in ("Nx", "Ny"))
    fov = np.asarray(seq.get_definition("FOV"))
    lines = int(seq.get_definition("NyMeasured"))
    k_adc, *_ = seq.calculate_kspace()
    kx, ky = k_adc[:2].reshape(2, len(bvals), lines, -1)
    rows = np.rint(ky.mean(axis=-1) * fov[1]).astype(int) + ny // 2
    if np.any((rows < 0) | (rows >= ny)) or any(len(set(r)) != lines for r in rows):
        raise ValueError("Expected distinct in-grid ky rows in each volume")

    raw = np.empty(kx.shape, dtype=np.complex64)
    seen = np.zeros(raw.shape[:2], dtype=bool)
    with ismrmrd.Dataset(str(simulation_dir / "raw.mrd"), create_if_needed=False) as dataset:
        for i in range(dataset.number_of_acquisitions()):
            acq = dataset.read_acquisition(i)
            vol, line = acq.idx.repetition, acq.idx.kspace_encode_step_1
            if (vol >= len(bvals) or line >= lines or seen[vol, line]
                    or acq.data.shape != (1, raw.shape[-1])):
                raise ValueError(f"Unexpected acquisition layout at index {i}")
            raw[vol, line] = acq.data[0]
            seen[vol, line] = True
    if not seen.all() or not np.isfinite(raw).all():
        raise ValueError("Raw k-space is incomplete or non-finite")

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained")
    vmax = np.log1p(np.abs(raw[0])).max()
    for ax, idx in zip(axes, (0, len(bvals) - 1)):
        ax.imshow(np.log1p(np.abs(raw[idx])), aspect="auto", cmap="magma", vmin=0, vmax=vmax)
        ax.set(title=f"b = {bvals[idx]:g} s/mm²", xlabel="ADC sample", ylabel="Line counter")
    fig.suptitle("KomaMRI simulation · log(1 + |raw signal|)")
    fig.savefig(simulation_dir / "simulation.png", dpi=150)
    plt.close(fig)

    grid = cartesian_kx({"matrix_xy": (nx, ny), "fov_m": fov})
    volumes = [np.abs(ifft2c(regrid(raw[i], kx[i], grid, rows[i], ny)))
               for i in range(len(bvals))]
    dwi = np.stack(volumes, axis=-1).astype(np.float32)[:, :, None, :]
    spacing = 1000 * fov / [nx, ny, 1]
    affine = np.diag([*spacing, 1.])
    affine[:3, 3] = -spacing * [nx // 2, ny // 2, 0]
    image = nib.Nifti1Image(dwi, affine)
    image.header.set_xyzt_units("mm")
    nib.save(image, output / "dwi.nii.gz")

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained")
    vmax = np.percentile(dwi[..., 0], 99)
    for ax, idx in zip(axes, (0, len(bvals) - 1)):
        ax.imshow(dwi[:, :, 0, idx].T, origin="lower", cmap="gray", vmin=0, vmax=vmax)
        ax.set_title(f"b = {bvals[idx]:g} s/mm²")
        ax.set_axis_off()
    fig.suptitle("Ramp-regridded, zero-filled EPI")
    fig.savefig(output / "reconstruction.png", dpi=150)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
