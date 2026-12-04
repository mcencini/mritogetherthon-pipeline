#!/usr/bin/env python3
"""Reconstruct Julia-exported flow/motion echoes into the Day 3 NIfTI handoff.

Run in the workshop Docker environment, after exporting all volumes and slices:
    python day2/reconstruction/reconstruct_dwi.py --team-dir ~/team
    python day2/reconstruction/reconstruct_dwi.py --datasets flow_only

Inputs: day2/reconstruction/koma_exports/<dataset>/volume_XX/slice_N/
        containing adc.tsv, gx.tsv, geometry.tsv; plus Day 1 sequence/bvals/bvecs.
Outputs: day2/reconstruction/outputs/<dataset>/{dwi.nii.gz,bvals,bvecs,
                                             reconstruction.json}

Override inputs with --sequence, --bvals, --bvecs and --exports-dir.
--exports-dir and --output-dir are roots containing a subfolder per dataset.
Relative paths are resolved from the current working directory; absolute paths
and ~ paths are also accepted. Inputs must use the Julia TSV export format.

Uses the workshop epi_recon.py, preparation/generate_acquisitions.py, bart_io.py,
NumPy, SciPy, NiBabel, and the BART executable. Ghost correction uses the notebook
navigator delay/phase fit by default; disable with --no-ghost-correction. No simulation,
motion correction, or per-volume intensity normalization is performed.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

DATASETS = ("flow_only", "flow_breathing", "all_motion")
OUTPUT_FILES = ("dwi.nii.gz", "bvals", "bvecs", "reconstruction.json")


def read_definitions(path):
    definitions = {}
    active = False
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith("["):
            active = line == "[DEFINITIONS]"
        elif active and line and not line.startswith("#"):
            key, value = line.split(maxsplit=1)
            definitions[key] = value
    return definitions


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--team-dir", type=Path, default=Path.home() / "team")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--sequence", type=Path, help="Pulseq file (default: TEAM/day1/sequence.seq)")
    parser.add_argument("--bvals", type=Path, help="b-values file (default: TEAM/day1/bvals)")
    parser.add_argument("--bvecs", type=Path, help="3 x N b-vectors file (default: TEAM/day1/bvecs)")
    parser.add_argument("--exports-dir", type=Path, help="Input root containing dataset/volume_XX/slice_N exports")
    parser.add_argument("--output-dir", type=Path, help="Output root; creates a subfolder per dataset")
    parser.add_argument("--no-ghost-correction", action="store_true",
                        help="Disable default navigator delay/even–odd phase estimation and correction")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing reconstruction outputs")
    args = parser.parse_args()

    import numpy as np
    import nibabel as nib

    team = args.team_dir.expanduser().resolve()
    recon = team / "day2" / "reconstruction"
    source_root = (args.exports_dir or recon / "koma_exports").expanduser().resolve()
    output_root = (args.output_dir or recon / "outputs").expanduser().resolve()
    sys.path.insert(0, str(recon))
    from preparation.generate_acquisitions import read_koma_export
    import epi_recon as epi
    from navigator_correction import fit_exported_navigators
    from bart_io import bart, bart_version

    seq_path = (args.sequence or team / "day1" / "sequence.seq").expanduser().resolve()
    sidecars = {
        "bvals": (args.bvals or team / "day1" / "bvals").expanduser().resolve(),
        "bvecs": (args.bvecs or team / "day1" / "bvecs").expanduser().resolve(),
    }
    for path in (seq_path, *sidecars.values()):
        if not path.is_file():
            raise FileNotFoundError(path)
    defs = read_definitions(seq_path)
    bvals = np.loadtxt(sidecars["bvals"], ndmin=1).reshape(-1)
    bvecs = np.loadtxt(sidecars["bvecs"], ndmin=2)
    nx, ny, nz = (int(defs[k]) for k in ("Nx", "Ny", "NSlices"))
    nv = len(bvals)
    fov_m = np.fromstring(defs["FOV"], sep=" ")
    tr_s = float(defs["TR"])
    thickness_mm = float(defs["SliceThickness"]) * 1000
    # The team's slice centres use thickness * SliceGapFactor, not thickness alone.
    dz = thickness_mm * float(defs["SliceGapFactor"])
    dx, dy = fov_m[:2] * 1000 / np.array([nx, ny])
    expected_lines = int(round(ny * float(defs["PartialFourier"])))
    if min(nx, ny, nz, nv) <= 0 or min(dx, dy, dz, tr_s) <= 0:
        raise ValueError("Invalid sequence dimensions or spatial/timing geometry")
    if int(defs["NVolumes"]) != nv or bvecs.shape != (3, nv):
        raise ValueError("Sequence, bvals and bvecs have inconsistent volume counts")
    if not np.isfinite(bvals).all() or not np.isfinite(bvecs).all() or np.any(bvals < 0):
        raise ValueError("Diffusion metadata must be finite, with nonnegative b-values")
    np.testing.assert_allclose(bvals, np.fromstring(defs["BValues"], sep=" "))
    np.testing.assert_allclose(bvecs[:, bvals == 0], 0, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(bvecs[:, bvals > 0], axis=0), 1, atol=1e-5)

    # Check every requested input and output before starting reconstruction.
    datasets = list(dict.fromkeys(args.datasets))
    for dataset in datasets:
        for rep in range(nv):
            for slc in range(nz):
                folder = source_root / dataset / f"volume_{rep:02d}" / f"slice_{slc}"
                names = ("adc.tsv", "gx.tsv", "geometry.tsv") + (() if args.no_ghost_correction else ("nav.tsv",))
                for name in names:
                    if not (folder / name).is_file():
                        raise FileNotFoundError(folder / name)
        for name in OUTPUT_FILES:
            destination = output_root / dataset / name
            if destination.resolve() in (seq_path, *sidecars.values()):
                raise ValueError(f"Output would overwrite an input: {destination}; choose another --output-dir")
            if destination.exists() and not args.overwrite:
                raise FileExistsError(f"{destination} exists; use --overwrite or a different --output-dir")

    # Synthetic phantom coordinates, not patient anatomical registration.
    affine = np.diag([dx, dy, dz, 1.0])
    affine[:3, 3] = [-(nx // 2) * dx, -(ny // 2) * dy, -(nz - 1) * dz / 2]

    for dataset in datasets:
        print(f"\nReconstructing {dataset}: {nv} volumes, {nz} slices", flush=True)
        source = source_root / dataset
        navigator_fits = []
        dwi = np.empty((nx, ny, nz, nv), dtype=np.float32)
        stats = []
        for rep, expected_b in enumerate(bvals):
            for slc in range(nz):
                folder = source / f"volume_{rep:02d}" / f"slice_{slc}"
                geometry, echoes, exported_b = read_koma_export(folder)
                np.testing.assert_allclose(exported_b, expected_b, err_msg=str(folder))
                np.testing.assert_array_equal(geometry["matrix_xy"], [nx, ny])
                np.testing.assert_allclose(geometry["fov_m"], fov_m[:2])
                if echoes.ndim != 2 or echoes.shape[0] != expected_lines:
                    raise ValueError(f"Unexpected echo dimensions in {folder}: {echoes.shape}")
                if not np.isfinite(echoes).all():
                    raise ValueError(f"Non-finite signal in {folder}")

                # Same sorted-unique convention used by read_koma_export's validation.
                # Fixes tiny backward steps at exported gradient block boundaries.
                times, indices = np.unique(geometry["gx_time_s"], return_index=True)
                geometry["gx_tm"] = geometry["gx_tm"][indices]
                geometry["gx_time_s"] = times
                delay_us, phase_rad = 0.0, 0.0
                if not args.no_ghost_correction:
                    delay_us, phase_rad, qc = fit_exported_navigators(folder, geometry)
                    navigator_fits.append(dict(volume=rep, slice=slc, delay_us=delay_us,
                                               phase_rad=phase_rad, **qc))
                    print(f"  Volume {rep}, slice {slc}: navigator delay {delay_us:.3f} us, phase {phase_rad:.4f} rad", flush=True)
                kx = epi.adc_trajectory(geometry, delay_us=delay_us)
                echoes = epi.correct_native(echoes, geometry["pol"], phase_rad)
                kspace = epi.regrid(echoes, kx, epi.cartesian_kx(geometry),
                                    geometry["ky_idx"], ny)
                missing = ~np.isin(np.arange(ny), geometry["ky_idx"])
                if np.any(kspace[:, missing] != 0):
                    raise ValueError("Unacquired phase-encoding lines must remain zero")
                image = np.abs(bart(["fft", "-iu", "3"], kspace))
                if image.shape != (nx, ny) or not np.isfinite(image).all():
                    raise ValueError(f"Invalid reconstructed image in {folder}")
                dwi[:, :, slc, rep] = image
            stats.append({"volume": rep, "b_s_mm2": float(expected_b),
                          "slice_maxima": dwi[:, :, :, rep].max(axis=(0, 1)).tolist()})
            print(f"  Volume {rep}: b={expected_b:g} s/mm² complete", flush=True)

        if not np.isfinite(dwi).all():
            raise ValueError("Non-finite values after conversion to float32")
        nii = nib.Nifti1Image(dwi, affine)
        nii.set_qform(affine, code=2)
        nii.set_sform(affine, code=2)
        nii.header.set_xyzt_units("mm", "sec")
        nii.header.set_zooms((dx, dy, dz, tr_s))
        nii.header["descrip"] = f"{dataset}; ghost correction={not args.no_ghost_correction}; BART; PF zero fill".encode()
        out = output_root / dataset
        out.mkdir(parents=True, exist_ok=True)
        nib.save(nii, out / "dwi.nii.gz")
        for name in ("bvals", "bvecs"):
            shutil.copyfile(sidecars[name], out / name)

        # Verify the actual saved handoff, including its spatial affine and sidecars.
        loaded = nib.load(out / "dwi.nii.gz")
        np.testing.assert_array_equal(np.asanyarray(loaded.dataobj), dwi)
        np.testing.assert_allclose(loaded.affine, affine, atol=1e-6)
        for name in ("bvals", "bvecs"):
            if (out / name).read_bytes() != sidecars[name].read_bytes():
                raise ValueError(f"Saved {name} does not match the supplied metadata")
        metadata = {
            "dataset": dataset, "shape_xyzt": list(dwi.shape),
            "bvalues_s_mm2": bvals.tolist(), "slice_order": list(range(nz)),
            "voxel_spacing_mm": [float(dx), float(dy), dz],
            "excited_slice_thickness_mm": thickness_mm, "volume_interval_s": tr_s,
            "slice_centres_z_mm": (np.arange(nz) * dz + affine[2, 3]).tolist(),
            "coordinate_convention": "Synthetic phantom x/y/z; centred FFT grid; affine code 2",
            "method": "epi.regrid linear complex interpolation + BART fft -iu 3",
            "partial_fourier": f"{expected_lines}/{ny} lines, zero filling",
            "navigator_fits": navigator_fits,
            "ghost_correction": not args.no_ghost_correction,
            "ghost_correction_method": "navigator coherence delay/constant even-odd phase fit per volume/slice" if not args.no_ghost_correction else "disabled",
            "motion_correction": False, "volume_normalization": False,
            "bart_version": bart_version,
            "sequence_file": str(seq_path),
            "bvals_file": str(sidecars["bvals"]), "bvecs_file": str(sidecars["bvecs"]),
            "sequence_sha256": hashlib.sha256(seq_path.read_bytes()).hexdigest(),
            "input_exports": str(source), "volume_statistics": stats,
            "limitation": "Phantom spins lie at z=0; only the central slice has meaningful anatomy.",
            "verification": "NIfTI read-back, affine, finiteness, b-values and b-vectors passed",
        }
        (out / "reconstruction.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"Verified and saved: {out}", flush=True)


if __name__ == "__main__":
    main()
