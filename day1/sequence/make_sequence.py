"""Day 1 deliverable: build the multi-volume DW-SE-EPI and write sequence.seq, bvals, bvecs.

Team A owns the sequence (pulseq/level1_beginner.py); Team B owns the protocol (protocol.txt).
This script joins them: one volume per row of the protocol, acquired one after the other,
all with the same TE (the shortest TE that reaches the largest b-value in the protocol).

Before the first volume it plays N_DUMMY dummy TRs: a full b = 0 volume (fat sat, RF, gradients)
with no ADC. Without them the first volume (our only b = 0) starts from full magnetisation while every
later one sits at the T1 steady state (TR 1.5 s vs placental T1 ~1.65 s: ~61 %), which the Day 2
continuous simulation showed makes b = 0 ~1.6x too bright and fakes a large IVIM f.

usage (in the environment, e.g. a JupyterLab terminal):
    cd ~/team/day1/sequence && python make_sequence.py                  # protocol.txt -> output/
    python make_sequence.py --protocol other.txt --out some/folder --tr 2.0

protocol.txt: one volume per row,  b[s/mm^2]  x  y  z   (direction ignored for b = 0).
Directions are in the sequence's own frame: x = readout, y = phase encoding, z = slice.
"""

import argparse
import contextlib
import copy
import io
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PULSEQ = HERE.parent / 'pulseq'
sys.path.insert(0, str(PULSEQ))

import numpy as np  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):
    import level1_beginner as level1  # noqa: E402  (sets up the workshop environment too)
import pypulseq as pp  # noqa: E402
from tools.check_seq import run_check  # noqa: E402

from bmatrix import b_matrices  # noqa: E402

# Switch for spectrally selective fat saturation (-3.4 ppm * gamma * B0 Gaussian + z spoiler) before each 90°.
FAT_SAT = True

# Diffusion encoding (--diffusion). The pipeline uses mono. The others null gradient moments of the effective
# waveform (sign flipped after the 180°), so moving blood picks up less phase: problem 1 of the Day 5 review.
# They also remove most of the flow decay IVIM measures (blood S(b)/S(0) 0.71 -> 0.98 at b = 750), so they are a
# different measurement: a reference / paired acquisition, not a drop-in replacement. Check: check_moments.py.
DIFFUSION_MODES = {
    'mono': 'monopolar Stejskal-Tanner pair (M1 != 0)',
    'fc': 'velocity-compensated bipolar pairs (M1 = 0, M2 != 0)',
    'nc': 'velocity-sensitive bipolar control: same b and timing as fc, M1 != 0',
    'm2': 'velocity- and acceleration-compensated (M1 = M2 = 0), effective [+a,-1 | 180 | +1,-a]',
}

# Dummy TRs (no ADC) before the first volume, so b = 0 is measured at the same T1 steady state as the rest.
N_DUMMY = 2

# Geometry and timing of every volume. One slice: day 2 simulates a 2D placenta phantom.
SEQ_KW = dict(
    fov=240e-3, n_x=64, n_y=64, slice_thickness=3e-3, n_slices=1,
    n_nav=3, part_fourier=0.75, ramp_sampling=30, n_reps=1,
)
MIN_TE = re.compile(r'minimum(?: TE)? is ([\d.]+) ms')


def read_protocol(path):
    rows = np.loadtxt(path, ndmin=2, comments='#')
    if rows.shape[1] != 4 or not len(rows):
        raise ValueError(f'{path}: expected rows of  b x y z')
    b, dirs = rows[:, 0], rows[:, 1:].copy()
    if (b < 0).any():
        raise ValueError(f'{path}: negative b-value')
    for i in np.flatnonzero(b > 0):
        norm = np.linalg.norm(dirs[i])
        if norm == 0:
            raise ValueError(f'{path}: row {i + 1} has b > 0 and a zero direction')
        dirs[i] /= norm
    dirs[b == 0] = 0
    return b, dirs


def build_volume(b, d, te, tr, fat_sat=FAT_SAT):
    """One volume from the level-1 sequence (its output silenced)."""
    axis = tuple(d) if b > 0 else 'x'
    with contextlib.redirect_stdout(io.StringIO()):
        return level1.main(plot=False, write_seq=False, te=te, tr=tr, b_value=float(b),
                           diff_axis=axis, fat_sat=fat_sat, **SEQ_KW)


def matched_volume(b, d, te, tr, tol=0.002, fat_sat=FAT_SAT):
    """Volume whose b along d, measured from ALL its gradients, equals b.

    On the slice axis the crushers add to the diffusion gradient (cross-terms, up to ~4 % here), so
    the requested b is corrected until the measured one matches: then bvals is exactly true."""
    req = b
    for _ in range(6):
        part = build_volume(req, d, te, tr, fat_sat=fat_sat)
        if b == 0:
            return part
        meas = float(d @ b_matrices(part, te)[0] @ d)
        if abs(meas - b) <= tol * b + 0.05:
            return part
        req *= b / meas
    raise RuntimeError(f'b = {b} along {d}: measured {meas:.1f} after correction')


def matched_te(b, dirs, te, tr):
    """Raise TE until every volume also reaches its cross-term-corrected b (matched_volume asks up to ~2 %
    more than the nominal b on the slice axis). Only used for the bipolar modes: mono already fits."""
    for _ in range(20):
        try:
            for bi, di in {(float(x), tuple(y)) for x, y in zip(b, dirs)}:
                matched_volume(bi, np.array(di), te, tr)
            return te
        except ValueError as err:
            m = MIN_TE.search(str(err))
            if not m:
                raise
            te = np.ceil(float(m.group(1)) * 10) / 1e4
    raise RuntimeError('no TE found')


def shortest_te(b, dirs, tr, te=40e-3, fat_sat=FAT_SAT):
    """Smallest TE (0.1 ms steps, from the level-1 error messages) that every volume reaches."""
    for _ in range(20):
        try:
            for bi, di in {(float(x), tuple(y)) for x, y in zip(b, dirs)}:
                build_volume(bi, np.array(di), te, tr, fat_sat=fat_sat)
            return te
        except ValueError as err:
            m = MIN_TE.search(str(err))
            if not m:
                raise
            te = np.ceil(float(m.group(1)) * 10) / 1e4      # ms -> s, up to the next 0.1 ms
    raise RuntimeError('no TE found')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--protocol', default=HERE / 'protocol.txt', type=Path)
    ap.add_argument('--out', default=HERE / 'output', type=Path)
    ap.add_argument('--tr', default=1.5, type=float, help='TR per volume [s] (default 1.5)')
    ap.add_argument('--te', default=None, type=float, help='TE [s] (default: shortest for the largest b)')
    ap.add_argument('--dummy', default=N_DUMMY, type=int, help=f'dummy TRs without ADC first (default {N_DUMMY})')
    ap.add_argument('--diffusion', default='mono', choices=DIFFUSION_MODES,
                    help='diffusion encoding (default mono, the pipeline protocol): ' +
                         '; '.join(f'{k}: {v}' for k, v in DIFFUSION_MODES.items()))
    args = ap.parse_args()
    level1._DIFF_MODE = args.diffusion

    b, dirs = read_protocol(args.protocol)
    te = args.te or shortest_te(b, dirs, args.tr)
    if args.diffusion != 'mono' and not args.te:
        te = matched_te(b, dirs, te, args.tr)
    print(f'{len(b)} volumes, b = {sorted(set(b.tolist()))} s/mm^2, TE = {te * 1e3:.1f} ms, '
          f'TR = {args.tr} s, fat_sat = {"on" if FAT_SAT else "off"}, dummy TRs = {args.dummy}')

    seq = None
    if args.dummy:
        dummy = build_volume(0, np.zeros(3), te, args.tr)
        seq = pp.Sequence(dummy.system)
        seq.definitions = dict(dummy.definitions)
        for _ in range(args.dummy):
            for i in range(1, len(dummy.block_events) + 1):
                blk = dummy.get_block(i)
                rf = blk.rf
                if rf is not None and rf.use in ('excitation', 'refocusing', 'saturation'):
                    # Same pulse, tagged 'preparation': still played, but not counted as an imaging
                    # excitation/refocusing by pypulseq's rf_times, check_seq.py or our bmatrix.py.
                    # Phase + 180°: pypulseq stores identical pulses once (and the tag with them), so the
                    # dummy copies must differ; the phase does not change Mz, which is all dummies are for.
                    rf = copy.copy(rf)
                    rf.use = 'preparation'
                    rf.phase_offset = rf.phase_offset + np.pi
                events = [e for e in (rf, blk.gx, blk.gy, blk.gz) if e is not None]
                seq.add_block(*events, pp.make_delay(blk.block_duration))   # same timing, no ADC, no labels

    for vol, (bi, di) in enumerate(zip(b, dirs)):
        part = matched_volume(bi, di, te, args.tr)
        if seq is None:
            seq = pp.Sequence(part.system)
            seq.definitions = dict(part.definitions)
        for i in range(1, len(part.block_events) + 1):
            blk = part.get_block(i)
            for lab in (getattr(blk, 'label', None) or {}).values():
                if lab.label == 'REP':
                    lab.value = vol                     # REP = volume index (day 2: idx.repetition)
            seq.add_block(blk)

    seq.set_definition(key='Name', value='dw_se_epi_multivolume')
    seq.set_definition(key='TE', value=te)
    seq.set_definition(key='NVolumes', value=len(b))
    seq.set_definition(key='DummyScans', value=args.dummy)
    seq.set_definition(key='BValue', value=0 if b[0] == 0 else float(b[0]))   # 1st volume; all in bvals
    ok, report = seq.check_timing()
    if not ok:
        print(*report, sep='\n')
        sys.exit('timing check failed')

    args.out.mkdir(parents=True, exist_ok=True)
    seq.write(str(args.out / 'sequence.seq'))
    np.savetxt(args.out / 'bvals', b[None, :], fmt='%g')
    np.savetxt(args.out / 'bvecs', dirs.T, fmt='%.6f')
    print(f'written: {args.out}/sequence.seq, bvals, bvecs  ({seq.duration()[0]:.1f} s scan)')

    print()
    fails = run_check(args.out / 'sequence.seq')
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
