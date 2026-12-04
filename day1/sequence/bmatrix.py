"""b-matrix of each volume from the gradient waveforms (same method as pulseq/tools/check_seq.py)."""
import numpy as np
import pypulseq as pp


def rf_centers(seq):
    """Times of the excitation and refocusing pulse centers, in order."""
    exc, ref, t0 = [], [], 0.0
    for i in range(1, len(seq.block_events) + 1):
        blk = seq.get_block(i)
        if blk.rf is not None:
            t = t0 + blk.rf.delay + pp.calc_rf_center(blk.rf)[0]
            if blk.rf.use == 'excitation':
                exc.append(t)
            elif blk.rf.use == 'refocusing':
                ref.append(t)
        t0 += seq.block_durations[i]
    return exc, ref


def b_matrices(seq, te):
    """One 3x3 b-matrix [s/mm^2] per excitation: k(t) from excitation to echo, sign flipped at the 180°."""
    wave = seq.waveforms()
    exc, ref = rf_centers(seq)
    out = []
    for tE, tR in zip(exc, ref):
        tt = np.arange(tE, tE + te, 1e-6)
        gt = np.array([np.interp(tt, wave[a][0], wave[a][1], left=0, right=0) if wave[a].size else 0 * tt
                       for a in range(3)])
        gt[:, tt > tR] *= -1
        kt = np.cumsum(gt, axis=1) * 1e-6
        out.append((2 * np.pi) ** 2 * (kt @ kt.T) * 1e-12)
    return out
