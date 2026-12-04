#!/usr/bin/env python3
"""Team 16, Day 2 reconstruction stage: raw.mrd + sequence.seq -> dwi.nii.gz

Single-shot spin-echo EPI with ramp sampling, partial Fourier and navigator echoes
(day1/build_sequence.py), simulated with KomaMRI (day2/simulation).

For every volume (ISMRMRD idx.repetition):
  1. ramp-sampling correction: each line is interpolated from its non-uniform kx samples
     (taken from the k-space trajectory of sequence.seq) onto a uniform kx grid;
  2. Nyquist ghost correction from that volume's 3 navigators (ACQ_IS_NAVIGATION_DATA):
     the phase difference between the two readout polarities, phi(x) = phi0 + phi1 * x,
     is removed from the lines read in the negative direction;
  3. lines are placed by idx.kspace_encode_step_1; the partial-Fourier edge is missing;
  4. partial Fourier: seam-damped POCS (default, --pf damped-pocs): 10 iterations that project onto
     the smooth image phase of the volume's own symmetric central band and restore the measured
     samples, with a cosine roll-off on the extrapolated edge. --pf zero-fill leaves the edge zero;
  5. 2D inverse FFT, magnitude.

Output: NIfTI x * y * z * volumes, volumes in the order of bvals, float32, finite values.

usage: python recon.py --raw raw.mrd --seq sequence.seq --bvals bvals --bvecs bvecs --out dwi.nii.gz
                       [--no-nav] [--png overview.png] [--pf damped-pocs|zero-fill]
"""

import argparse
import sys
from pathlib import Path

import ismrmrd
import nibabel as nib
import numpy as np
import pypulseq as pp
from scipy.interpolate import CubicSpline


def read_raw(path):
    """All acquisitions of an ISMRMRD file: data (n, samples), repetition, line, navigator flag."""
    dset = ismrmrd.Dataset(str(path), 'dataset', create_if_needed=False)
    acqs = [dset.read_acquisition(i) for i in range(dset.number_of_acquisitions())]
    dset.close()
    if len({a.data.shape for a in acqs}) != 1 or acqs[0].data.shape[0] != 1:
        raise ValueError('expected one receive channel and the same number of samples in every acquisition')
    data = np.stack([a.data[0] for a in acqs]).astype(complex)
    rep = np.array([a.idx.repetition for a in acqs])
    line = np.array([a.idx.kspace_encode_step_1 for a in acqs])
    nav = np.array([a.is_flag_set(ismrmrd.ACQ_IS_NAVIGATION_DATA) for a in acqs])
    return data, rep, line, nav


def read_sequence(path):
    """k-space trajectory of every ADC sample, the NAV label of every ADC, and the geometry."""
    seq = pp.Sequence()
    seq.read(str(path))
    ktraj_adc = seq.calculate_kspace()[0]              # (3, all samples), 1/m
    labels = seq.evaluate_labels(evolution='adc')
    nav = np.asarray(labels.get('NAV', []), dtype=bool)
    fov = np.atleast_1d(seq.get_definition('FOV')).astype(float)
    nx, ny = int(seq.get_definition('Nx')), int(seq.get_definition('Ny'))
    return ktraj_adc, nav, fov, nx, ny


def regrid_lines(data, kx, kgrid):
    """Ramp-sampling correction: cubic interpolation of every line onto the uniform grid kgrid."""
    dk = kgrid[1] - kgrid[0]
    out = np.zeros((len(data), len(kgrid)), complex)
    for i, (d, k) in enumerate(zip(data, kx)):
        order = np.argsort(k)
        k, d = k[order], d[order]
        inside = (kgrid >= k[0] - dk / 2) & (kgrid <= k[-1] + dk / 2)
        out[i, inside] = CubicSpline(k, d.real)(kgrid[inside]) + 1j * CubicSpline(k, d.imag)(kgrid[inside])
    return out


def ifft_c(a, axis):
    return np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(a, axes=axis), axis=axis), axes=axis)


def navigator_phase(hybrid_nav, pol_nav, nx):
    """phi0 + phi1 * x between the negative and the positive readouts, from the navigators in
    hybrid space (x, line). With 3 navigators (- + -) the outer pair is averaged, which cancels
    signal changes that are linear in time (T2*, off-resonance)."""
    pos = hybrid_nav[pol_nav > 0].mean(axis=0)
    neg = hybrid_nav[pol_nav < 0].mean(axis=0)
    cd = neg * np.conj(pos)                                       # magnitude-weighted, no unwrapping
    phi1 = np.angle(np.sum(cd[1:] * np.conj(cd[:-1])))            # rad per pixel
    xi = np.arange(nx) - nx // 2
    phi0 = np.angle(np.sum(cd * np.exp(-1j * phi1 * xi)))
    return phi0, phi1


def damped_pocs(hyb, lines, iterations=10):
    """Partial Fourier by seam-damped POCS on hyb (ky line, x), the missing lines being zero.

    Image phase q from the symmetric central band of the measured lines; each iteration keeps the
    component of the image along q and restores the measured samples. The extrapolated edge is
    rolled off with a half cosine, which removes the ringing seam of plain POCS. The measured
    samples are unchanged by construction. Falls back to zero filling if the result is not finite.
    """
    ny = hyb.shape[0]
    acq = np.zeros(ny, bool)
    acq[np.asarray(lines)] = True
    if acq.all() or acq.sum() < 4:
        return ifft_c(hyb, axis=0)
    c = ny // 2                                                   # k = 0 line
    half = min(c - np.flatnonzero(acq).min(), np.flatnonzero(acq).max() - c)
    if half < 2 or not acq[c]:
        return ifft_c(hyb, axis=0)
    band = np.zeros(ny, bool)
    band[c - half:c + half + 1] = True
    q = np.exp(1j * np.angle(ifft_c(hyb * band[:, None], axis=0)))
    miss = np.flatnonzero(~acq)
    roll = np.ones(ny)
    j = np.arange(1, len(miss) + 1)
    if miss[0] > c:                                               # edge missing at positive ky
        roll[miss] = 0.5 * (1 + np.cos(np.pi * j / (len(miss) + 1)))
    else:                                                         # edge missing at negative ky
        roll[miss] = 0.5 * (1 + np.cos(np.pi * j[::-1] / (len(miss) + 1)))
    fft_y = lambda a: np.fft.fftshift(np.fft.fft(np.fft.ifftshift(a, axes=0), axis=0), axes=0)
    img = ifft_c(hyb, axis=0)
    for _ in range(iterations):
        up = fft_y(q * (q.conj() * img).real) * roll[:, None]
        up[acq] = hyb[acq]
        img = ifft_c(up, axis=0)
    return img if np.isfinite(img).all() else ifft_c(hyb, axis=0)


def reconstruct(raw_path, seq_path, nav_corr=True, verbose=True, pf='damped-pocs'):
    data, rep, line, nav = read_raw(raw_path)
    ktraj_adc, nav_seq, fov, nx, ny = read_sequence(seq_path)

    n_acq, n_samp = data.shape
    if ktraj_adc.shape[1] != n_acq * n_samp:
        raise ValueError(f'{raw_path}: {n_acq} x {n_samp} samples, but {seq_path} has '
                         f'{ktraj_adc.shape[1]} ADC samples: not the raw data of this sequence')
    if len(nav_seq) == n_acq and not np.array_equal(nav_seq, nav):
        raise ValueError('navigator flags in the raw data differ from the NAV labels of the sequence')
    kx = ktraj_adc[0].reshape(n_acq, n_samp)
    ky = ktraj_adc[1].reshape(n_acq, n_samp)

    # the line counters must agree with the trajectory
    dky = 1 / fov[1]
    line_traj = np.round(ky[:, n_samp // 2] / dky).astype(int) + ny // 2
    if not np.array_equal(line_traj[~nav], line[~nav]):
        raise ValueError('idx.kspace_encode_step_1 does not match the ky of the sequence')

    kgrid = (np.arange(nx) - nx // 2) / fov[0]
    pol = np.sign(kx[:, -1] - kx[:, 0])                           # readout direction of each line
    xi = np.arange(nx) - nx // 2

    volumes, phases = [], []
    for v in np.unique(rep):
        sel = rep == v
        hybrid = ifft_c(regrid_lines(data[sel], kx[sel], kgrid), axis=1)   # (lines, x)
        phi = (0.0, 0.0)
        if nav_corr:
            if nav[sel].sum() < 2:
                raise ValueError(f'volume {v}: fewer than 2 navigators')
            phi = navigator_phase(hybrid[nav[sel]], pol[sel][nav[sel]], nx)
            hybrid[pol[sel] < 0] *= np.exp(-1j * (phi[0] + phi[1] * xi))
        phases.append(phi)

        hyb = np.zeros((ny, nx), complex)                         # (ky line, x)
        img_lines = ~nav[sel]
        lines_v = line[sel][img_lines]
        if len(set(lines_v)) != len(lines_v):
            raise ValueError(f'volume {v}: a k-space line is acquired twice')
        hyb[lines_v] = hybrid[img_lines]                          # missing lines stay zero
        if pf == 'damped-pocs':
            volumes.append(damped_pocs(hyb, lines_v).T)           # (x, y)
        else:
            volumes.append(ifft_c(hyb, axis=0).T)

    if verbose:
        print(f'{Path(raw_path).name}: {len(volumes)} volumes, matrix {nx} x {ny}, '
              f'FOV {fov[0] * 1e3:.0f} x {fov[1] * 1e3:.0f} mm, '
              f'{(~nav[rep == rep[0]]).sum()} of {ny} lines (rest: {pf})')
        if nav_corr:
            for v, (p0, p1) in enumerate(phases):
                print(f'  volume {v}: navigator phi0 = {p0:+.3f} rad, phi1 = {p1:+.4f} rad/pixel')
    return np.stack(volumes, axis=-1), fov, (nx, ny), phases


def write_nifti(images, fov, matrix, thickness, path):
    """images (x, y, volumes) complex -> magnitude NIfTI (x, y, 1, volumes), centred at the origin."""
    mag = np.abs(images).astype(np.float32)[:, :, None, :]
    mag[~np.isfinite(mag)] = 0
    vox = np.array([fov[0] / matrix[0], fov[1] / matrix[1], thickness]) * 1e3   # mm
    affine = np.diag([*vox, 1.0])
    affine[:3, 3] = [-vox[0] * (matrix[0] // 2), -vox[1] * (matrix[1] // 2), 0.0]
    img = nib.Nifti1Image(mag, affine)
    img.header.set_xyzt_units('mm', 'sec')
    nib.save(img, str(path))


def save_overview(images, images_nc, bvals, path, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n = images.shape[-1]
    fig, axs = plt.subplots(2, n, figsize=(2.6 * n, 3.6), squeeze=False)
    vmax = np.abs(images[..., 0]).max()
    for v in range(n):
        for r, (im, label) in enumerate([(images_nc, 'no ghost corr.'), (images, 'navigator corr.')]):
            ax = axs[r, v]
            ax.imshow(np.abs(im[..., v]).T, cmap='gray', origin='lower', vmin=0, vmax=vmax)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(f'b = {bvals[v]:g}', fontsize=9)
            if v == 0:
                ax.set_ylabel(label, fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--raw', type=Path, required=True)
    ap.add_argument('--seq', type=Path, required=True)
    ap.add_argument('--bvals', type=Path, required=True)
    ap.add_argument('--bvecs', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True, help='dwi.nii.gz')
    ap.add_argument('--no-nav', action='store_true', help='skip the Nyquist ghost correction')
    ap.add_argument('--pf', choices=['damped-pocs', 'zero-fill'], default='damped-pocs',
                    help='partial Fourier method (default: seam-damped POCS)')
    ap.add_argument('--png', type=Path, help='overview figure: every volume without and with ghost correction')
    args = ap.parse_args(argv)

    bvals = np.loadtxt(args.bvals, ndmin=1)
    bvecs = np.loadtxt(args.bvecs, ndmin=2)
    images, fov, matrix, _ = reconstruct(args.raw, args.seq, nav_corr=not args.no_nav, pf=args.pf)
    if images.shape[-1] != len(bvals) or bvecs.shape != (3, len(bvals)):
        sys.exit(f'{images.shape[-1]} volumes, but {len(bvals)} b-values and bvecs of shape {bvecs.shape}')

    seq = pp.Sequence(); seq.read(str(args.seq))
    thickness = float(seq.get_definition('SliceThickness'))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_nifti(images, fov, matrix, thickness, args.out)
    print(f'wrote {args.out}: {images.shape[0]} x {images.shape[1]} x 1 x {images.shape[-1]}')

    if args.png:
        images_nc = images if args.no_nav else reconstruct(args.raw, args.seq, nav_corr=False, verbose=False, pf=args.pf)[0]
        save_overview(images, images_nc, bvals, args.png, args.raw.name)
        print(f'wrote {args.png}')


if __name__ == '__main__':
    main()
