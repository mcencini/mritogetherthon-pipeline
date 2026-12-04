"""Reconstruction stage (Day 2): raw.mrd -> dwi.nii.gz.

Reads the ISMRMRD raw data written by our simulation stage (day2/simulation/make_raw.jl) and
reconstructs one magnitude image per volume:

  1. group the acquisitions by volume (idx.repetition),
  2. skip the navigator lines (ACQ_IS_NAVIGATION_DATA / ACQ_IS_PHASECORR_DATA),
  3. regrid each ramp-sampled EPI line onto an even kx grid (linear interpolation on the
     trajectory stored in the file, or from --seq via pypulseq when acq.traj is empty),
  4. place each line at its ky row; rows we did not measure (partial Fourier 48/64) stay zero,
  5. 2D inverse FFT, magnitude (root-sum-of-squares across coils if multi-coil).

Output: NIfTI, x * y * z * volumes, in the order of bvals, finite values (stage contract).
No ghost (navigator) correction and no partial-Fourier recovery yet: zero-filling only.

usage: python reconstruct_dwi.py raw.mrd dwi.nii.gz [--seq sequence.seq] [--bvals bvals]
                                 [--matrix 64] [--fov-mm 240] [--slice-mm 3]
"""

import argparse
import sys

import ismrmrd
import nibabel as nib
import numpy as np

# ISMRMRD flags are 1-based bits: flag N is bit N-1. KomaMRI marks our 3 navigator echoes with
# flag 23 (ACQ_IS_NAVIGATION_DATA); flag 24 (ACQ_IS_PHASECORR_DATA) is skipped too, for other writers.
NAVIGATOR = (1 << 22) | (1 << 23)


def load_seq_kx(seq_path, n_samples, matrix, fov_mm):
    """Return normalised kx trajectories [n_lines, n_samples] and whether NAV labels were stripped."""
    import pypulseq as pp

    seq = pp.Sequence()
    seq.read(str(seq_path))
    fov_def = seq.get_definition('FOV')
    fov_x = float(np.atleast_1d(fov_def)[0]) if fov_def else fov_mm * 1e-3   # get_definition gives '' if missing
    nx_def = seq.get_definition('Nx')
    nx = int(nx_def) if nx_def else matrix

    ktraj_adc, _, _, _, t_adc = seq.calculate_kspace()
    if t_adc.size == 0 or t_adc.size % n_samples != 0:
        sys.exit(f'--seq {seq_path}: {t_adc.size} ADC samples not divisible by {n_samples} samples/line')

    n_lines = t_adc.size // n_samples
    kx_all = ktraj_adc[0].reshape(n_lines, n_samples) / (nx / fov_x)
    labels = seq.evaluate_labels(evolution='adc')
    if 'NAV' in labels and np.any(labels['NAV']):
        is_nav = np.asarray(labels['NAV'], bool)
        return kx_all[~is_nav], True
    return kx_all, False


def read_lines(path, seq_path=None, matrix=64, fov_mm=240.0):
    """Return a list of (volume, row, kx_array, data_coils_array) for every imaging line."""
    dset = ismrmrd.Dataset(path, 'dataset', False)
    n_acq = dset.number_of_acquisitions()
    seq_kx = None
    seq_nav_stripped = False
    img_idx = 0
    lines = []

    for i in range(n_acq):
        acq = dset.read_acquisition(i)
        if acq.flags & NAVIGATOR:
            continue
        data = np.asarray(acq.data).astype(complex)     # [coils, samples]
        if data.ndim == 1:
            data = data[None, :]

        if acq.traj.size > 0:
            traj = np.asarray(acq.traj)                 # samples * 3, normalised to [-0.5, 0.5)
            row = int(round(float(traj[0, 1]) * matrix)) + matrix // 2
            kx = traj[:, 0].astype(float)
        else:
            if not seq_path:
                dset.close()
                sys.exit(f'{path}: acquisition {i} has no stored trajectory (acq.traj is empty); '
                         'pass --seq sequence.seq')
            if seq_kx is None:
                seq_kx, seq_nav_stripped = load_seq_kx(seq_path, data.shape[1], matrix, fov_mm)
            line_idx = img_idx if seq_nav_stripped else i
            if line_idx >= len(seq_kx):
                dset.close()
                sys.exit(f'--seq {seq_path} has only {len(seq_kx)} lines, cannot match line {line_idx}')
            row = int(acq.idx.kspace_encode_step_1)
            kx = seq_kx[line_idx].astype(float)

        lines.append((int(acq.idx.repetition), row, kx, data))
        img_idx += 1

    dset.close()
    if not lines:
        sys.exit(f'{path}: no imaging acquisitions found')
    return lines


def split_volumes(lines, n_ky):
    """Group lines by volume. Falls back to consecutive chunks if the file has no volume labels."""
    if n_ky <= 1 and len(lines) > 1:
        sys.exit('only 1 unique ky row found (idx.kspace_encode_step_1 missing and acq.traj empty)')
    reps = sorted({v for v, *_ in lines})
    if len(reps) > 1:
        return [[l for l in lines if l[0] == r] for r in reps]
    n = len(lines) // n_ky
    if n * n_ky != len(lines):
        sys.exit(f'cannot split {len(lines)} lines into volumes of {n_ky} lines')
    if n > 1:
        print(f'warning: no volume labels in the file; splitting into {n} chunks of {n_ky} lines')
    return [lines[k * n_ky:(k + 1) * n_ky] for k in range(n)]


def recon_volume(vol_lines, n):
    kx_grid = (np.arange(n) - n // 2) / n
    n_coils = vol_lines[0][3].shape[0]
    k = np.zeros((n_coils, n, n), complex)              # [coil, kx, ky]
    for _, row, kx, data in vol_lines:
        if not 0 <= row < n:
            continue
        order = np.argsort(kx)
        kxs = kx[order]
        for c in range(n_coils):
            d = data[c, order]
            k[c, :, row] = (np.interp(kx_grid, kxs, d.real, left=0, right=0)
                            + 1j * np.interp(kx_grid, kxs, d.imag, left=0, right=0))
    imgs = np.abs(np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(k, axes=(1, 2)), axes=(1, 2)), axes=(1, 2)))
    if n_coils == 1:
        return imgs[0]
    return np.sqrt(np.sum(imgs ** 2, axis=0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('raw')
    ap.add_argument('out')
    ap.add_argument('--seq', help='Pulseq .seq file (fallback for kx when raw.mrd has no acq.traj)')
    ap.add_argument('--bvals', help='bvals file: checks that the volume count matches')
    ap.add_argument('--matrix', type=int, default=64)
    ap.add_argument('--fov-mm', type=float, default=240.0)
    ap.add_argument('--slice-mm', type=float, default=3.0)
    args = ap.parse_args()

    lines = read_lines(args.raw, seq_path=args.seq, matrix=args.matrix, fov_mm=args.fov_mm)
    n_ky = len({row for _, row, *_ in lines if 0 <= row < args.matrix})
    vols = split_volumes(lines, n_ky)
    img = np.stack([recon_volume(v, args.matrix) for v in vols], axis=-1)[:, :, None, :].astype(np.float32)

    if args.bvals:
        nb = len(np.loadtxt(args.bvals, ndmin=1))
        if nb != img.shape[-1]:
            sys.exit(f'{img.shape[-1]} volumes reconstructed but bvals has {nb}')
    if not np.all(np.isfinite(img)):
        sys.exit('non-finite values in the reconstruction')

    dx = args.fov_mm / args.matrix
    affine = np.diag([dx, dx, args.slice_mm, 1.0])
    affine[:3, 3] = [-args.fov_mm / 2, -args.fov_mm / 2, 0.0]
    nib.save(nib.Nifti1Image(img, affine), args.out)
    print(f'{args.out}: {img.shape} ({len(vols)} volumes, {n_ky} measured ky lines each), '
          f'max {img.max():.2f}, mean {img.mean():.3f}')


if __name__ == '__main__':
    main()
