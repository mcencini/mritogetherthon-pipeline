"""Day 1 -> day 2: the team's diffusion protocol as Pulseq files.

Calls the speakers' reference solution, pulseq/tools/solution/tut_dw_se_epi_rs.py,
unchanged, once per volume, and joins the volumes into one file.

Writes, next to this script:
    sequence.seq        all volumes, one after the other (pipeline contract, stages/sequence)
    bvals               FSL format: one line, the b-value of each volume [s/mm^2]
    bvecs               FSL format: three lines, the unit direction of each volume (0 for b = 0)
    volumes/*.seq       one file per volume, for the day-2 KomaMRI notebook
                        (dwi_b0000_1.seq, dwi_b0050_x.seq, dwi_b0050_y.seq, ...)

Run in a terminal of the environment:   cd ~/team/day1 && python make_protocol.py
"""

import contextlib
import copy
import io
import os
import sys
from pathlib import Path

os.environ.setdefault('WORKSHOP_NO_VENV', '1')   # the environment has pypulseq already: no .venv
sys.dont_write_bytecode = True                   # no __pycache__ in the team folder

import numpy as np  # noqa: E402
import pypulseq as pp  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'pulseq'))
from tools.solution.tut_dw_se_epi_rs import main as make_volume  # noqa: E402

# ---- the protocol -----------------------------------------------------------------------
# b-values [s/mm^2]: the example protocol of placenta_b_optimisation.ipynb (low b-values for
# the perfusion part of the placenta signal, up to 2000). Change it here, e.g. to TADRED's subset.
B_VALUES = [0, 0, 50, 100, 150, 200, 300, 400, 500, 600, 700, 800, 1000, 1200, 1500, 2000]
# directions of every b > 0 (x = readout, y = phase encoding, z = slice), as in the organisers' data
DIRECTIONS = {'x': (1, 0, 0), 'y': (0, 1, 0)}
# everything not set here keeps the solution's default (FOV 240 x 120 mm, 128 x 64, 3 mm, ...)
SETTINGS = dict(
    te=58e-3,       # [s] one TE for all volumes; b = 2000 needs at least 57.9 ms
    tr=2.0,         # [s]
    n_slices=1,     # one slice, as in the organisers' DWI series
)


def protocol():
    """(b-value, direction vector, name) of every volume, in acquisition order."""
    volumes, n_b0 = [], 0
    for b in B_VALUES:
        if b == 0:
            n_b0 += 1
            volumes.append((0, (0, 0, 0), f'dwi_b0000_{n_b0}'))
        else:
            volumes += [(b, d, f'dwi_b{b:04d}_{name}') for name, d in DIRECTIONS.items()]
    return volumes


def main():
    volumes = protocol()
    (HERE / 'volumes').mkdir(exist_ok=True)
    seqs = []
    for i, (b, direction, name) in enumerate(volumes):
        with contextlib.redirect_stdout(io.StringIO()):     # the solution prints a lot per call
            seq = make_volume(plot=False, test_report=False, write_seq=True,
                              seq_filename=str(HERE / 'volumes' / f'{name}.seq'),
                              b_value=b, diff_axis=direction if b else 'x', **SETTINGS)
        seqs.append(seq)
        print(f'volume {i:2d}: {name}.seq  b = {b:4d}  dir = {direction}')

    # one file: the blocks of every volume one after the other, label REP = volume number
    combined = pp.Sequence(system=seqs[0].system)
    for i, seq in enumerate(seqs):
        for block_id in seq.block_events:
            block = copy.deepcopy(seq.get_block(block_id))
            for lab in (getattr(block, 'label', None) or {}).values():
                if lab.label == 'REP':
                    lab.value = i
            combined.add_block(block)
    for key, value in seqs[0].definitions.items():
        if key not in ('BValue', 'DiffusionDirection') and 'Raster' not in key:
            combined.set_definition(key, value)
    combined.set_definition('Name', 'epi_se_rs_dwi')
    combined.set_definition('NVolumes', len(volumes))

    ok, errors = combined.check_timing()
    assert ok, errors
    combined.write(str(HERE / 'sequence.seq'))

    bvals = np.array([b for b, _, _ in volumes], float)
    bvecs = np.array([d for _, d, _ in volumes], float).T
    np.savetxt(HERE / 'bvals', bvals[None], fmt='%g')
    np.savetxt(HERE / 'bvecs', bvecs, fmt='%g')

    # checks: the file read back splits into equal volumes, as the contract asks
    check = pp.Sequence()
    check.read(str(HERE / 'sequence.seq'))
    n_adc = [sum(s.get_block(j).adc is not None for j in s.block_events) for s in seqs]
    n_adc_total = sum(check.get_block(j).adc is not None for j in check.block_events)
    assert len(set(n_adc)) == 1 and n_adc_total == n_adc[0] * len(volumes)
    rep = check.evaluate_labels(evolution='adc')['REP']
    assert np.array_equal(rep, np.repeat(np.arange(len(volumes)), n_adc[0]))
    print(f'\nsequence.seq: {len(volumes)} volumes x {n_adc[0]} ADC events '
          f'({check.definitions["NavigatorLines"]:.0f} navigators + {check.definitions["NyMeasured"]:.0f} lines), '
          f'{check.duration()[0]:.1f} s, timing check passed')
    print(f'bvals, bvecs: {len(volumes)} volumes, TE {SETTINGS["te"] * 1e3:.0f} ms')


if __name__ == '__main__':
    main()
