"""Simulation stage, noise step: raw_clean.mrd -> raw.mrd with complex Gaussian noise added to k-space.

    python3 add_noise.py raw_clean.mrd raw.mrd [--sigma S] [--seed N]

KomaMRI simulates without noise, so the reconstructed images hold none: what the analysis measured as "noise" was
ghosts and ringing (Day 5 problem 4). A scanner adds thermal noise to the received signal: white, complex
Gaussian, the same in every k-space sample (Gudbjartsson & Patz 1995). This step adds exactly that, after the
simulation, so the 15-minute simulation is not repeated to change the noise, and the noise-free file stays as a
ground truth for the post-processing.

- sigma is per real/imaginary channel, in the raw data's units, the same for every sample (imaging lines and
  navigators alike, as on a scanner). It is not the image sigma: the reconstruction's FFT scaling, kx
  interpolation and zero-filling change it. day5/noise/check_noise.py measures the image sigma and SNR it gives.
- sigma = 0 copies the file unchanged (noise-free run, e.g. to test the "static tissue = b0" rule).
- A fixed seed makes every run identical.
Everything else in the file (header, labels, trajectories) is copied untouched.
"""
import argparse
import shutil
import sys

import h5py
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('raw_in')
    ap.add_argument('raw_out')
    ap.add_argument('--sigma', type=float, default=0.0, help='noise sigma per channel, raw-data units (0: copy)')
    ap.add_argument('--seed', type=int, default=5, help='random seed (default 5)')
    args = ap.parse_args()
    if args.sigma < 0:
        sys.exit('--sigma must be >= 0')

    shutil.copyfile(args.raw_in, args.raw_out)
    if args.sigma == 0:
        print(f'noise: sigma 0, {args.raw_in} copied unchanged to {args.raw_out}')
        return

    rng = np.random.default_rng(args.seed)
    with h5py.File(args.raw_out, 'r+') as f:
        acqs = f['dataset/data']
        table = acqs[...]                       # compound rows: head, traj, data (data: interleaved re/im float32)
        data = table['data']                    # object array, one float32 array per acquisition
        peak = 0.0
        for i in range(len(data)):
            d = np.asarray(data[i])
            peak = max(peak, float(np.abs(d).max(initial=0.0)))
            data[i] = (d + rng.normal(0.0, args.sigma, d.shape)).astype(d.dtype)
        table['data'] = data
        acqs[...] = table
    print(f'noise: sigma {args.sigma:g} per channel (seed {args.seed}) on {len(table)} acquisitions; '
          f'largest clean sample {peak:.4g} -> {args.raw_out}')


if __name__ == '__main__':
    main()
