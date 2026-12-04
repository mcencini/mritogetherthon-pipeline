"""Minimal reconstruction of the KomaMRI raw data (.mrd) of our Day 1 DW-SE-EPI.

KomaMRI stores each sample's k-space position (traj, in cycles/pixel: kx, ky in [-0.5, 0.5)), taken from
the sequence the raw data was attached to. One volume is:
    regrid each imaging line along kx (ramp sampling) onto the 64 Cartesian points
    -> [optional] even/odd (Nyquist ghost) correction from the 3 navigator echoes
    -> place each line at its ky -> zero-fill the unmeasured partial-Fourier lines -> 2D inverse FFT.

    from mrd_recon import reconstruct
    images = reconstruct('flow_b0_b750.mrd')                    # complex, (volumes, ny, nx)
    images = reconstruct('flow_hwdelay3us.mrd', ghost_correction=True)

Ghost correction: a gradient delay shifts every echo along kx, in opposite directions for the two readout
polarities. After a 1D FFT along kx (hybrid x-ky space) that shift is a phase ramp a + b*x between forward
and reverse echoes. The navigators (forward, reverse, forward, before the diffusion gradients, at ky = 0)
measure it per volume; the reverse imaging lines are multiplied by exp(i*(a + b*x)).
"""
import re

import h5py
import numpy as np

ACQ_IS_NAVIGATION_DATA = 1 << 22  # ISMRMRD flag bit 23


def read_mrd(path):
    """All lines of an .mrd file: data (n, samples), traj (n, samples, 3), repetition (n,), is_nav (n,)."""
    with h5py.File(path, 'r') as f:
        acq = f['dataset/data'][()]
        xml = f['dataset/xml'][0].decode()
    nx, ny = (int(re.search(rf'<encodedSpace>.*?<{a}>(\d+)</{a}>', xml, re.S).group(1)) for a in 'xy')
    data = np.stack([a.view(np.complex64) for a in acq['data']]).astype(complex)   # 1 coil: interleaved re/im
    traj = np.stack([t.reshape(-1, 3) for t in acq['traj']])
    is_nav = (acq['head']['flags'] & ACQ_IS_NAVIGATION_DATA) != 0
    return data, traj, acq['head']['idx']['repetition'].astype(int), is_nav, (ny, nx)


def regrid(line, kx, kx_grid):
    """Interpolate one echo (any polarity, ramp samples included) onto the Cartesian kx points."""
    order = np.argsort(kx)
    return (np.interp(kx_grid, kx[order], line[order].real, left=0, right=0)
            + 1j * np.interp(kx_grid, kx[order], line[order].imag, left=0, right=0))


def to_x(rows):
    return np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(rows, axes=-1), axis=-1), axes=-1)


def to_kx(rows):
    return np.fft.fftshift(np.fft.fft(np.fft.ifftshift(rows, axes=-1), axis=-1), axes=-1)


def nav_phase(navs, reverse, nx):
    """Phase a + b*x [rad] that brings reverse echoes onto forward ones, fitted where the object is."""
    p_fwd = to_x(navs[~reverse]).mean(0)
    p_rev = to_x(navs[reverse]).mean(0)
    cross = p_fwd * np.conj(p_rev)
    w = np.abs(cross)
    keep = w > 0.1 * w.max()
    x = np.arange(nx) - nx // 2
    phi = np.unwrap(np.angle(cross[keep]))
    b, a = np.polyfit(x[keep], phi, 1, w=w[keep])
    return a + b * x, (a, b)


def reconstruct(path, ghost_correction=False, verbose=False):
    data, traj, rep, is_nav, (ny, nx) = read_mrd(path)
    kx_grid = (np.arange(nx) - nx // 2) / nx
    reverse = traj[:, -1, 0] < traj[:, 0, 0]          # readout polarity from the sample order
    vols = np.unique(rep)
    images = np.zeros((len(vols), ny, nx), complex)
    for v, r in enumerate(vols):
        sel = rep == r
        rows = np.array([regrid(d, k[:, 0], kx_grid) for d, k in zip(data[sel], traj[sel])])
        nav, rev = is_nav[sel], reverse[sel]
        if ghost_correction:
            phase, (a, b) = nav_phase(rows[nav], rev[nav], nx)
            img_rows = to_x(rows)
            img_rows[rev] *= np.exp(1j * phase)
            rows = to_kx(img_rows)
            if verbose:
                print(f'volume {r}: even/odd phase {a:+.3f} rad, slope {b:+.4f} rad/pixel '
                      f'(= {b * nx / (2 * np.pi) / 2:+.2f} k-space samples shift per polarity)')
        kspace = np.zeros((ny, nx), complex)
        for row, k in zip(rows[~nav], traj[sel][~nav]):
            kspace[int(round(k[:, 1].mean() * ny)) + ny // 2] = row
        images[v] = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(kspace)))
    return images
