"""Set the imaging-line counters on a continuous KomaMRI export."""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import h5py
import numpy as np
import pypulseq as pp


def prepare_mrd(source, sequence_path, output):
    sequence = pp.Sequence()
    sequence.read(str(sequence_path))
    labels = sequence.evaluate_labels(evolution="adc")
    ny = int(sequence.get_definition("Ny"))
    measured = int(sequence.get_definition("NyMeasured"))
    navigators = int(sequence.get_definition("NavigatorLines"))
    volumes = int(sequence.get_definition("NVolumes"))
    slices = int(sequence.get_definition("NSlices"))
    with h5py.File(source) as file:
        dataset = file["dataset/data"]
        dtype = dataset.dtype
        records = dataset[:]
        xml = file["dataset/xml"][0]

    headers = records["head"]
    index = headers["idx"]
    nav = (headers["flags"] & (1 << 22)) != 0
    for name, actual in (("REP", index["repetition"]), ("SLC", index["slice"]), ("NAV", nav)):
        np.testing.assert_array_equal(actual, labels[name])
    assert len(records) == volumes * slices * (measured + navigators)
    assert np.isfinite(np.stack(records["data"])).all()
    dimensions = int(headers["trajectory_dimensions"][0])
    trajectory = np.stack(records["traj"]).reshape(len(records), -1, dimensions)
    nominal = sequence.calculate_kspace()[0].T.reshape(len(records), -1, 3)
    fx, fy, _ = sequence.get_definition("FOV")
    nx = int(sequence.get_definition("Nx"))
    np.testing.assert_allclose(trajectory[:, :, :2] * [nx / fx, ny / fy], nominal[:, :, :2],
                               rtol=0, atol=0.01)
    ky = np.rint(trajectory[:, 0, 1] * ny).astype(int) + ny // 2
    index["kspace_encode_step_1"][~nav] = ky[~nav]
    for volume in range(volumes):
        for slc in range(slices):
            group = (index["repetition"] == volume) & (index["slice"] == slc)
            rows = ky[group & ~nav]
            np.testing.assert_array_equal(np.sort(rows), np.arange(measured))
            assert np.count_nonzero(group & nav) == navigators
            index["kspace_encode_step_1"][group & nav] = np.arange(navigators)
    headers["scan_counter"] = np.arange(len(records))

    tag = "http://www.ismrm.org/ISMRMRD"
    ET.register_namespace("", tag)
    ET.register_namespace("xsi", "http://www.w3.org/2001/XMLSchema-instance")
    root = ET.fromstring(xml)
    for key, maximum in (("repetition", volumes - 1), ("kspace_encoding_step_1", measured - 1)):
        node = root.find(f"m:encoding/m:encodingLimits/m:{key}/m:maximum", {"m": tag})
        if node is None:
            raise ValueError(f"The KomaMRI header has no encoding limit for {key}.")
        node.text = str(maximum)

    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.name + ".part")
    with h5py.File(temp, "w") as file:
        group = file.create_group("dataset")
        group.create_dataset("xml", data=[ET.tostring(root, encoding="unicode")],
                             dtype=h5py.string_dtype())
        dataset = group.create_dataset("data", (len(records),), maxshape=(None,), dtype=dtype)
        dataset[:] = records
    temp.replace(output)
    print(f"{output}: {volumes} volumes, {slices} slices, {len(records)} acquisitions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare_mrd(args.source, args.sequence, args.output)
