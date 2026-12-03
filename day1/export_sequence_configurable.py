"""Export the team's seven-volume Day 1 sequence with 1–5 slices in the TogetherThon Docker environment."""

import argparse
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import nbformat
import numpy as np
import pypulseq as pp

DAY1 = Path(__file__).resolve().parent
PULSEQ = DAY1 / "pulseq"
B_VALUES = (0, 0, 400, 500, 600, 700, 800)
TE = 50.5e-3


def export_sequence(output_dir, n_slices=1):
    if n_slices not in range(1, 6):
        raise ValueError("n_slices must be an integer from 1 to 5.")
    sys.path.insert(0, str(PULSEQ))
    notebook = nbformat.read(PULSEQ / "notebooks" / "level1_beginner.ipynb", as_version=4)

    def run_cell(index, state):
        source = compile(notebook.cells[index].source, f"Level 1 notebook cell {index}", "exec")
        exec(source, state)

    setup = {}
    for index in range(6, 25, 2):
        run_cell(index, setup)
        if index == 8:
            # Override before later cells derive slice positions, order and timing.
            setup.update(plot=False, n_slices=n_slices, MILESTONE=3 if n_slices == 1 else 4, te=TE)
    if (setup["n_slices"], setup["n_nav"], setup["n_reps"], setup["diff_axis"]) != (n_slices, 3, 1, "x"):
        raise ValueError("Expected the requested slice count, three navigators, one repetition and x diffusion.")

    # Reuse the notebook's slice assembly, appending each volume to one sequence.
    source = notebook.cells[30].source
    initializer = source.splitlines()[0]
    loop = "for iRep in range(n_reps):"
    if not initializer.startswith("seq = pp.Sequence(system)") or source.count(loop) != 1:
        raise ValueError("Step 11 has changed. Update the volume assembly before exporting.")
    body = source.replace(initializer, "", 1).replace(loop, "for iRep in [volume_index]:")
    append_volume = compile(body, "Step 11 volume assembly", "exec")
    combined = pp.Sequence(setup["system"])

    with TemporaryDirectory(prefix="day1-volume-checks-") as scratch:
        for index, b_value in enumerate(B_VALUES):
            state = dict(setup, te=TE, b_value=b_value, volume_index=index,
                         seq_filename=str(Path(scratch) / f"volume-{index}.seq"),
                         write_seq=True, rfexc=deepcopy(setup["rfexc"]), rfref=deepcopy(setup["rfref"]))
            for cell in (26, 28, 30, 32):
                run_cell(cell, state)
            milestone = (3 if n_slices == 1 else 4) if b_value else 0
            if not state["ok"] or state["run_check"](state["seq_filename"], milestone=milestone):
                raise RuntimeError(f"Volume {index} (b = {b_value}) failed validation.")
            # Keep each individual volume for the Day 2 simulation.
            single_dir = output_dir / "individual_sequences"
            single_dir.mkdir(parents=True, exist_ok=True)
        
            destination = single_dir / f"volume_{index:02d}_b{b_value}.seq"
            destination.write_bytes(Path(state["seq_filename"]).read_bytes())
            
            state.update(seq=combined, rfexc=deepcopy(setup["rfexc"]), rfref=deepcopy(setup["rfref"]))
            exec(append_volume, state)

        single = pp.Sequence()
        single.read(state["seq_filename"])
        for name, value in single.definitions.items():
            if name not in {"BValue", "DiffusionDirection", "TotalDuration"}:
                combined.set_definition(name, value)

        combined.set_definition("BValues", list(B_VALUES))
        combined.set_definition("NVolumes", len(B_VALUES))
        sequence_file = Path(scratch) / "sequence.seq"
        combined.write(str(sequence_file))
        validate_export(sequence_file, setup)

        directions = np.zeros((3, len(B_VALUES)), dtype=int)
        directions[0, np.asarray(B_VALUES) > 0] = 1
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "sequence.seq").write_bytes(sequence_file.read_bytes())
        np.savetxt(output_dir / "bvals", [B_VALUES], fmt="%d")
        np.savetxt(output_dir / "bvecs", directions, fmt="%d")
    print(f"Exported {len(B_VALUES)} volumes, {n_slices} slice(s) per volume to {output_dir}")


def validate_export(path, setup):
    sequence = pp.Sequence()
    sequence.read(str(path))
    ok, errors = sequence.check_timing()
    if not ok:
        raise RuntimeError(f"Combined sequence failed its timing check: {errors}")
        
    if int(sequence.definitions["NSlices"]) != setup["n_slices"]:
        raise RuntimeError("Exported NSlices does not match the requested slice count.")
    expected_positions = (np.arange(setup["n_slices"]) - setup["n_slices"] // 2) * setup["slice_gap_factor"] * setup["slice_thickness"]
    np.testing.assert_allclose(setup["slicePos"], expected_positions, rtol=0, atol=1e-12)
    labels = sequence.evaluate_labels(evolution="adc")
    navigators = setup["n_nav"]
    rows = setup["nYmeas"] + navigators
    slices = setup["n_slices"]
    volumes = len(B_VALUES)
    np.testing.assert_array_equal(labels["REP"], np.repeat(np.arange(volumes), slices * rows))
    np.testing.assert_array_equal(labels["SLC"], np.tile(np.repeat(setup["sliceOrder"], rows), volumes))
    np.testing.assert_array_equal(labels["NAV"], np.tile(np.arange(rows) < navigators, volumes * slices))
    # Each slice's TR delay is rounded to the gradient raster (notably for 3 slices).
    duration_tolerance = volumes * slices * setup["rast"] / 2 + 1e-8
    np.testing.assert_allclose(sequence.duration()[0], volumes * setup["tr"], rtol=0, atol=duration_tolerance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DAY1 / "output",
                        help="Directory for sequence.seq, bvals, bvecs and individual_sequences/ (default: day1/output; existing exports are replaced).")
    parser.add_argument("--n-slices", type=int, choices=range(1, 6), default=1,
                        help="Slices per volume, from 1 to 5 (default: 1).")
    args = parser.parse_args()
    export_sequence(args.output_dir.resolve(), args.n_slices)
