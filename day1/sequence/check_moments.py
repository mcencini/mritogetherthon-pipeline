"""Gradient moments and b of every volume, from the written sequence (problem 1 check).

Effective waveform = real gradients with the sign flipped after each 180°, from excitation to TE. Prints, for
the main diffusion axis of each volume: the b measured from all gradients, and M0, M1 (velocity), M2
(acceleration). mono: M1 != 0; fc: M1 = 0; m2: M1 = M2 = 0 (up to the imaging gradients).

usage:  python check_moments.py OUT/sequence.seq OUT/bvals OUT/bvecs
"""
import sys
from pathlib import Path

import numpy as np
import pypulseq as pp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bmatrix import rf_centers, b_matrices
seq = pp.Sequence(); seq.read(sys.argv[1]); te = float(seq.get_definition("TE"))
wave = seq.waveforms(); exc, ref = rf_centers(seq); B = b_matrices(seq, te)
bv = np.loadtxt(sys.argv[2]).ravel(); vec = np.loadtxt(sys.argv[3])
gam = 42.576e6
for v, (tE, tR) in enumerate(zip(exc, ref)):
    tt = np.arange(tE, tE + te, 1e-6)
    g = np.array([np.interp(tt, wave[a][0], wave[a][1], left=0, right=0) if wave[a].size else 0 * tt for a in range(3)])
    g[:, tt > tR] *= -1
    m0 = g.sum(1) * 1e-6 / gam * 1e6                          # Hz/m / gam = T/m;  T/m*s -> mT*ms/m (x1e6)
    m1 = (g * (tt - tE)).sum(1) * 1e-6 / gam * 1e9            # T/m*s^2 -> mT*ms^2/m (x1e9)
    m2 = (g * (tt - tE) ** 2).sum(1) * 1e-6 / gam * 1e12      # T/m*s^3 -> mT*ms^3/m (x1e12)
    d = vec[:, v]; ax = int(np.argmax(np.abs(d))) if bv[v] > 0 else 0
    print(f"  vol {v}: b {bv[v]:5.0f} along {'xyz'[ax] if bv[v] > 0 else '-'}  measured b {d @ B[v] @ d if bv[v] > 0 else np.trace(B[v]):7.1f}  "
          f"M0 {m0[ax]:+8.3f} mT*ms/m  M1 {m1[ax]:+10.1f} mT*ms^2/m  M2 {m2[ax]:+12.0f} mT*ms^3/m  (diffusion axis)")
