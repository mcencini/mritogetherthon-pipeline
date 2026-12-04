"""MRI TogetherThon 2026 · Team 18 · Day 2 reconstruction, step 2 of 2.

Reconstructs our KomaMRI simulations exactly as day2_dwi_epi_reconstruction.ipynb does in
"Bring your KomaMRI echoes":
  1. pack each b=0 / b=500 export pair (preparation/generate_acquisitions.py --koma-pair);
  2. fit the readout delay and the constant even–odd phase error on the b=0 echoes by minimum
     image entropy (epi_recon.fit_b0) and apply both to the b=500 echoes;
  3. place the ramp samples on the Cartesian kx grid (epi_recon.regrid);
  4. recover the missing partial-Fourier edge with BART homodyne.

Writes output/<scenario>/dwi.nii.gz (x × y × z × volumes, volumes in bvals order), bvals and
bvecs (FSL), output/fits.tsv and output/recon_team18.png.

Run inside the TogetherThon container, from this folder, after `julia export_team18.jl`:
    python recon_team18.py
"""
import subprocess
import sys
from pathlib import Path

import matplotlib
import nibabel as nib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import epi_recon as epi  # noqa: E402
from bart_io import bart  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP, OUT = HERE / "koma_exports", HERE / "output"
SCENARIOS = ["flow", "fullmotion", "flow_hwdelay3us"]
BVALS = [0, 500]
BVECS = [[0, 1], [0, 0], [0, 0]]          # b = 500 along x (DiffusionDirection 1 0 0 in the .seq)
SLICE_MM = 3.0


def pack(name):
    npz = EXP / f"{name}.npz"
    subprocess.run([sys.executable, "preparation/generate_acquisitions.py", "--koma-pair",
                    str(EXP / f"{name}_b0"), str(EXP / f"{name}_b500"), "--pair-output", str(npz)],
                   check=True, cwd=HERE)
    return epi.load_arrays(npz)


def reconstruct(scan, delay_us, phase_rad):
    """Both volumes with one readout calibration. Returns volume × x × y magnitudes."""
    ny, ky = int(scan["matrix_xy"][1]), scan["ky_idx"]
    kx = epi.adc_trajectory(scan, delay_us)
    images = []
    for raw in scan["raw"]:
        k = epi.regrid(epi.correct_native(raw, scan["pol"], phase_rad), kx, epi.cartesian_kx(scan), ky, ny)
        images.append(np.abs(bart(["homodyne", "-C", "1", str(len(ky) / ny)], k)))
    return np.stack(images)


def write_stage_output(name, volumes, scan):
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    data = np.transpose(volumes, (1, 2, 0))[:, :, None, :].astype(np.float32)   # x × y × 1 × volumes
    if not np.isfinite(data).all():
        raise ValueError(f"{name}: non-finite values in dwi")
    nx, ny = (int(n) for n in scan["matrix_xy"])
    fov = scan["fov_m"]
    affine = np.diag([fov[0] / nx * 1e3, fov[1] / ny * 1e3, SLICE_MM, 1.0])
    affine[:3, 3] = [-(nx / 2) * affine[0, 0], -(ny / 2) * affine[1, 1], 0.0]
    nib.save(nib.Nifti1Image(data, affine), folder / "dwi.nii.gz")
    np.savetxt(folder / "bvals", np.array(BVALS)[None], fmt="%d")
    np.savetxt(folder / "bvecs", np.array(BVECS), fmt="%d")


def main():
    OUT.mkdir(exist_ok=True)
    results = {}
    for name in SCENARIOS:
        scan = pack(name)
        delay, phase = epi.fit_b0(scan["raw"][0], scan)
        results[name] = {"fitted": reconstruct(scan, delay, phase), "delay": delay, "phase": phase,
                         "uncorrected": reconstruct(scan, 0.0, 0.0)}
        write_stage_output(name, results[name]["fitted"], scan)
        print(f"{name}: fitted delay {delay:+.3f} µs, even–odd phase error {phase:+.4f} rad -> output/{name}/dwi.nii.gz")

    # ghost-to-signal ratio: mean magnitude where an N/2 copy lands (outside the object) / mean in the object
    ref = results["flow"]["fitted"][0]
    obj = ref > 0.15 * np.percentile(ref, 99.5)
    ghost = np.roll(obj, obj.shape[1] // 2, axis=1) & ~obj

    def gsr(img):
        return img[ghost].mean() / img[obj].mean()

    lines = ["scenario\tdelay_us\tphase_rad\tghost_b0_uncorrected\tghost_b0_corrected\tghost_b500_uncorrected\tghost_b500_corrected"]
    for name, r in results.items():
        g = [gsr(r[v][i]) for i in (0, 1) for v in ("uncorrected", "fitted")]
        lines.append(f"{name}\t{r['delay']:.3f}\t{r['phase']:.4f}\t" + "\t".join(f"{x:.4f}" for x in g))
        print(f"{name}: ghost/signal b0 {100 * g[0]:.1f} % -> {100 * g[1]:.1f} %, b500 {100 * g[2]:.1f} % -> {100 * g[3]:.1f} %")
    (OUT / "fits.tsv").write_text("\n".join(lines) + "\n")

    level = np.percentile(ref, 99.5)
    columns = [("flow", "fitted", "flow · fit"),
               ("flow_hwdelay3us", "uncorrected", "3 µs delay · no correction"),
               ("flow_hwdelay3us", "fitted", "3 µs delay · entropy fit"),
               ("fullmotion", "fitted", "flow + breathing + kick · fit")]
    fig, axes = plt.subplots(2, 4, figsize=(17, 5.4), constrained_layout=True)
    for r, (vol, blabel) in enumerate([(0, "b = 0"), (1, "b = 500")]):
        for c, (name, variant, title) in enumerate(columns):
            img = results[name][variant][vol]
            axes[r, c].imshow(img.T, cmap="gray", vmin=0, vmax=0.3 * level, origin="lower")
            axes[r, c].set_title(f"{blabel} · {title} · ghost {100 * gsr(img):.1f} %", fontsize=9.5)
            axes[r, c].axis("off")
    d = results["flow_hwdelay3us"]
    fig.suptitle(f"Team 18 · Day 2 reconstruction (Lyu pipeline: entropy fit, ramp regridding, BART homodyne) · "
                 f"delay fitted on the 3 µs file: {d['delay']:+.2f} µs, phase {d['phase']:+.3f} rad · "
                 f"window 30 % of the object level", fontsize=10)
    fig.savefig(OUT / "recon_team18.png", dpi=105)
    print("saved output/recon_team18.png")


if __name__ == "__main__":
    main()
