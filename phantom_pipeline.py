"""Run the two-volume, flow-only placenta phantom baseline."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import h5py
import nibabel as nib
import numpy as np
import pypulseq as pp

from day2.simulation.phantom_reconstruction import (
    NAV_FLAG,
    data_and_trajectory,
    load_mrd,
    phase_encode_row,
    reconstruct,
)


TEAM_DIR = Path(__file__).resolve().parent
EXPORTS = TEAM_DIR / "day1" / "pulseq" / "tools" / "export"
SIMULATION = TEAM_DIR / "day2" / "simulation"
MRD_NAMESPACE = "http://www.ismrm.org/ISMRMRD"
LAST_IN_MEASUREMENT = 1 << 24


@dataclass(frozen=True)
class Volume:
    sequence: Path
    raw: Path


# KomaMRI saved b=500 first (raw_1) and b=0 second (raw_2).
# The combined acquisition and all downstream files use b=0, b=500 order.
VOLUMES = (
    Volume(EXPORTS / "b_value_0-n_nav_3-n_slices5.seq", SIMULATION / "raw_2_flowonly.mrd"),
    Volume(EXPORTS / "b_value_500-n_nav_3-n_slices5.seq", SIMULATION / "raw_1_flowonly.mrd"),
)


def write_sequence(output):
    """Join the saved Pulseq exports and write FSL diffusion metadata."""
    sources = []
    for volume in VOLUMES:
        sequence = pp.Sequence()
        sequence.read(str(volume.sequence))
        sources.append(sequence)

    first = sources[0]
    common = {key: value for key, value in first.definitions.items()
              if key not in {"BValue", "DiffusionDirection", "TotalDuration"}}
    combined = pp.Sequence(first.system)
    for key, value in common.items():
        combined.set_definition(key, value)

    bvals, bvecs = [], []
    for index, sequence in enumerate(sources):
        for key, value in common.items():
            if not np.array_equal(value, sequence.definitions[key]):
                raise ValueError(f"Sequence definitions differ at {key}")
        bval = float(sequence.definitions["BValue"])
        direction = np.asarray(sequence.definitions["DiffusionDirection"], dtype=float)
        bvals.append(bval)
        bvecs.append(np.zeros(3) if bval == 0 else direction / np.linalg.norm(direction))

        for block_id in sequence.block_events:
            block = sequence.get_block(block_id)
            events = [event for event in (block.rf, block.gx, block.gy, block.gz, block.adc)
                      if event is not None]
            for label in (block.label or {}).values():
                value = index if label.label == "REP" else label.value
                events.append(pp.make_label(label.label, label.type.removeprefix("label").upper(), value))
            # The original block can have padding beyond the last event.
            combined.add_block(*events, pp.make_delay(block.block_duration))

    if bvals[0] != 0 or bvals[1] <= 0 or not np.isfinite(bvecs).all():
        raise ValueError("Expected b=0 followed by one positive b-value with a valid direction")
    valid, errors = combined.check_timing()
    if not valid:
        raise ValueError(f"Combined Pulseq timing check failed: {errors}")
    combined.write(str(output / "sequence.seq"), check_timing=False)
    np.savetxt(output / "bvals", [bvals], fmt="%g")
    np.savetxt(output / "bvecs", np.array(bvecs).T, fmt="%.8g")


def slice_geometry(definitions):
    """Return the nominal slice centres and thickness in millimetres."""
    count = int(definitions["NSlices"])
    thickness = 1000 * float(definitions["SliceThickness"])
    spacing = thickness * float(definitions["SliceGapFactor"])
    return (np.arange(count) - count // 2) * spacing, thickness


def pack_raw(sequence_path, raw_path):
    """Package the saved simulation output as one imaging-only ISMRMRD file."""
    sequence = pp.Sequence()
    sequence.read(str(sequence_path))
    definitions = sequence.definitions
    centres, _ = slice_geometry(definitions)
    expected_lines = int(definitions["NyMeasured"])

    with h5py.File(VOLUMES[0].raw) as first:
        header = ET.fromstring(first["dataset/xml"][0])
    ns = {"m": MRD_NAMESPACE}
    header.find("m:encoding/m:encodingLimits/m:repetition/m:maximum", ns).text = str(len(VOLUMES) - 1)
    ET.register_namespace("", MRD_NAMESPACE)

    reference_geometry = None
    reference_rows = None
    with h5py.File(raw_path, "w") as target:
        group = target.create_group("dataset")
        group.create_dataset("xml", data=[ET.tostring(header, encoding="utf-8", xml_declaration=True)],
                             dtype=h5py.special_dtype(vlen=bytes))
        output_records = None
        for index, volume in enumerate(VOLUMES):
            records, geometry, scale = load_mrd(volume.raw)
            if reference_geometry is None:
                reference_geometry = (geometry, scale)
            if geometry != reference_geometry[0] or not np.array_equal(scale, reference_geometry[1]):
                raise ValueError(f"Raw geometry differs in {volume.raw.name}")
            _, ny, _, fov_y = geometry
            flags = records["head"]["flags"]
            imaging = records[(flags & NAV_FLAG) == 0]
            heads = imaging["head"]
            counters = heads["idx"]
            rows = np.array([
                phase_encode_row(data_and_trajectory(record, scale)[1], ny, fov_y) for record in imaging
            ])
            if set(counters["slice"]) != set(range(len(centres))):
                raise ValueError(f"Unexpected slice labels in {volume.raw.name}")
            for label in range(len(centres)):
                sampled = np.sort(rows[counters["slice"] == label])
                if len(sampled) != expected_lines or len(np.unique(sampled)) != expected_lines:
                    raise ValueError(f"Missing or repeated lines in {volume.raw.name}, slice {label}")
                if sampled[0] < 0 or sampled[-1] >= ny:
                    raise ValueError(f"Phase-encode coordinates outside the matrix in {volume.raw.name}")
                if reference_rows is None:
                    reference_rows = sampled
                if not np.array_equal(sampled, reference_rows):
                    raise ValueError("Phase-encode sampling differs between slices or volumes")

            counters["kspace_encode_step_1"] = rows
            counters["repetition"] = index
            heads["position"] = centres[counters["slice"], None] * heads["slice_dir"]
            start = index * len(imaging)
            heads["scan_counter"] = np.arange(start, start + len(imaging))
            if index < len(VOLUMES) - 1:
                heads["flags"] &= ~np.uint64(LAST_IN_MEASUREMENT)
            if output_records is None:
                output_records = group.create_dataset("data", (len(VOLUMES) * len(imaging),),
                                                      dtype=imaging.dtype)
            output_records[start : start + len(imaging)] = imaging


def reconstruct_dwi(sequence_path, raw_path, dwi_path, bvals_path, interpolation='kaiser'):
    """Read the packed stage inputs and reconstruct all slices with zero filling."""
    sequence = pp.Sequence()
    sequence.read(str(sequence_path))
    centres, thickness = slice_geometry(sequence.definitions)
    bvals = np.loadtxt(bvals_path, ndmin=1)
    records, geometry, scale = load_mrd(raw_path)
    nx, ny, fov_x, fov_y = geometry
    counters = records["head"]["idx"]
    if not np.array_equal(np.unique(counters["repetition"]), np.arange(len(bvals))):
        raise ValueError("Raw volume indices do not match bvals")
    expected_lines = int(sequence.definitions["NyMeasured"])
    dwi = np.empty((nx, ny, len(centres), len(bvals)), dtype=np.float32)
    for index in range(len(bvals)):
        volume = records[counters["repetition"] == index]
        dataset = (volume, geometry, scale)
        for label in range(len(centres)):
            _, image, mask = reconstruct(dataset, dataset, label, signal_mode="original", interpolation=interpolation)
            expected = volume["head"]["idx"]
            stored = np.sort(expected["kspace_encode_step_1"][expected["slice"] == label])
            if mask.sum() != expected_lines or not np.array_equal(np.flatnonzero(mask), stored):
                raise ValueError(f"Raw line counters disagree with the trajectory in volume {index}, slice {label}")
            dwi[:, :, label, index] = np.abs(image)

    if not np.isfinite(dwi).all():
        raise ValueError("Reconstruction produced nonfinite data")
    spacing_x, spacing_y = 1000 * fov_x / nx, 1000 * fov_y / ny
    spacing_z = centres[1] - centres[0] if len(centres) > 1 else thickness
    affine = np.diag([spacing_x, spacing_y, spacing_z, 1.0])
    affine[:3, 3] = [-(nx // 2) * spacing_x, -(ny // 2) * spacing_y, centres[0]]
    image = nib.Nifti1Image(dwi, affine)
    image.header.set_xyzt_units("mm")
    nib.save(image, dwi_path)


def analyse(output, interpolation='kaiser'):
    """Fit a two-point directional ADC in voxels with sufficient baseline signal."""
    image = nib.load(output / "dwi.nii.gz")
    bvals = np.loadtxt(output / "bvals", ndmin=1)
    bvecs = np.loadtxt(output / "bvecs", ndmin=2)
    if bvals.shape != (2,) or bvecs.shape != (3, 2) or image.shape[-1] != 2:
        raise ValueError("Expected a two-volume DWI and matching diffusion metadata")
    b0, weighted = np.moveaxis(image.get_fdata(), -1, 0)
    threshold = 0.05 * float(b0.max())
    valid = (b0 > threshold) & (weighted > 0)
    if not valid.any():
        raise ValueError("No valid voxels for two-point ADC")
    adc = np.full(b0.shape, np.nan, dtype=np.float32)
    adc[valid] = (np.log(b0[valid]) - np.log(weighted[valid])) / (bvals[1] - bvals[0])
    nib.save(nib.Nifti1Image(adc, image.affine, image.header), output / "adc.nii.gz")
    metrics = {
        "input": "saved nominal flow-only KomaMRI simulations",
        "partial_fourier": "zero filling",
        "interpolation": interpolation,
        "postprocessing": "pass-through for the flow-only baseline",
        "adc_model": "two-point directional ADC",
        "b0_mask_threshold_fraction": 0.05,
        "adc_voxels": int(valid.sum()),
        "adc_median_mm2_s": float(np.median(adc[valid])),
        "negative_adc_fraction": float(np.mean(adc[valid] < 0)),
        "weighted_to_b0_mean_signal_ratio": float(weighted[valid].mean() / b0[valid].mean()),
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=TEAM_DIR / "outputs" / "phantom")
    parser.add_argument("--interpolation", choices=("kaiser", "sinc"), default="kaiser")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    # Publish only after all stages succeed, so a failed calculation leaves any prior outputs intact.
    with TemporaryDirectory(prefix=".phantom-", dir=output) as work_dir:
        work = Path(work_dir)
        print("Sequence | Combining the saved Pulseq exports", flush=True)
        write_sequence(work)
        print("Simulation | Packaging the saved KomaMRI volumes", flush=True)
        pack_raw(work / "sequence.seq", work / "raw.mrd")
        print("Reconstruction | Regridding and zero-filling all slices", flush=True)
        reconstruct_dwi(work / "sequence.seq", work / "raw.mrd", work / "reconstructed_dwi.nii.gz", work / "bvals", args.interpolation)
        print("Post-processing | Passing through the flow-only baseline", flush=True)
        shutil.copyfile(work / "reconstructed_dwi.nii.gz", work / "dwi.nii.gz")
        print("Analysis | Fitting directional ADC and writing metrics", flush=True)
        analyse(work, args.interpolation)
        for artifact in work.iterdir():
            artifact.replace(output / artifact.name)
    print(f"Pipeline outputs written to {output}")


if __name__ == "__main__":
    main()
