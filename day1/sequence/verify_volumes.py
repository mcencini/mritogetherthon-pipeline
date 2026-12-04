"""Check every volume of output/sequence.seq against bvals/bvecs: b-matrix from the waveforms, REP labels."""
import sys
from pathlib import Path

import numpy as np
import pypulseq as pp

from bmatrix import b_matrices, rf_centers

out = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent / 'output')
seq = pp.Sequence()
seq.read(str(out / 'sequence.seq'))
b = np.loadtxt(out / 'bvals', ndmin=1)
g = np.loadtxt(out / 'bvecs', ndmin=2)
te = seq.get_definition('TE')

nDummy = int(float(seq.get_definition('DummyScans') or 0))   # dummy TRs: pulses tagged 'preparation', not counted
bMats = b_matrices(seq, te)
tExc, _ = rf_centers(seq)
labels = seq.evaluate_labels(evolution='adc')
rep = np.asarray(labels['REP'])
nAdc = len(rep) // len(b)

bad = 0
for v in range(len(b)):
    B = bMats[v]
    meas = float(np.trace(B))
    n = g[:, v]
    along = float(n @ B @ n) if b[v] > 0 else meas
    repOk = np.all(rep[v * nAdc:(v + 1) * nAdc] == v)
    ok = abs(meas - b[v]) <= max(5, 0.03 * b[v]) and abs(along - meas) <= max(5, 0.03 * b[v]) and repOk
    bad += not ok
    print(f'vol {v:2d}  bvals {b[v]:6g}  measured trace {meas:7.1f}  along bvec {along:7.1f}  '
          f'REP {"ok" if repOk else "WRONG"}  {"PASS" if ok else "FAIL"}')
print(f'\n{len(b) - bad}/{len(b)} volumes match bvals/bvecs, {len(b)} volumes x {nAdc} ADCs, '
      f'{len(tExc)} excitations (+ {nDummy} dummy TRs before them), duration {seq.duration()[0]:.1f} s')
sys.exit(1 if bad else 0)
