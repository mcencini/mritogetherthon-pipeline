"""Reconstruct the Day 2 KomaMRI simulations (team 21). Run from this folder, after run_sims.jl:

    python recon_sims.py

Reads ../simulation/raw_exports/koma/<name>/ and writes to results/:
  dwi.nii.gz, bvals, bvecs   full-motion volumes done so far, x y z volumes, in bvals order (pipeline output)
  full_dwi.png               every reconstructed full-motion volume
  ghosts.png                 Task 4: hardware-delay file, without and with the b=0 delay/phase fit
  attenuation.png            Task 3: flow-only signal vs b in the IVS (flow) and the outer tissue (static)
and ../EXPORTS.md, the note listing every exported raw file. Rerun it as more volumes finish.
"""
import gzip
import struct
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / 'preparation')]
import epi_recon as epi                                   # noqa: E402
from bart_io import bart                                  # noqa: E402
from generate_acquisitions import read_koma_export        # noqa: E402

TEAM = HERE.parents[1]
SIM = HERE.parent / 'simulation' / 'raw_exports'
KOMA = SIM / 'koma'
OUT = HERE / 'results'
VOLUMES = sorted(p.stem for p in (TEAM / 'day1' / 'volumes').glob('*.seq'))   # bvals order
BVALS = np.loadtxt(TEAM / 'day1' / 'bvals')
BVECS = np.loadtxt(TEAM / 'day1' / 'bvecs', ndmin=2)
notes = []


def load(name):
    folder = KOMA / name
    if not (folder / 'adc.tsv').is_file():
        return None
    geometry, raw, _ = read_koma_export(folder)
    return geometry, raw


def recon(geometry, raw, delay_us=0.0, phase=0.0):
    """Even-odd phase and delay correction, ramp regridding, homodyne partial Fourier (BART)."""
    ny = int(geometry['matrix_xy'][1])
    k = epi.regrid(epi.correct_native(raw, geometry['pol'], phase), epi.adc_trajectory(geometry, delay_us),
                   epi.cartesian_kx(geometry), geometry['ky_idx'], ny)
    fraction = len(geometry['ky_idx']) / ny
    return np.abs(bart(['homodyne', '-C', '1', str(fraction)], k))


def save_nifti(path, data, voxel_mm):
    data = np.nan_to_num(np.asarray(data, np.float32))
    try:
        import nibabel as nib
        nib.save(nib.Nifti1Image(data, np.diag([*voxel_mm, 1.0])), str(path))
        return
    except ImportError:
        pass
    header = bytearray(348)
    struct.pack_into('<i', header, 0, 348)
    struct.pack_into('<8h', header, 40, data.ndim, *data.shape, *[1] * (7 - data.ndim))
    struct.pack_into('<2h', header, 70, 16, 32)                       # float32
    struct.pack_into('<8f', header, 76, 1.0, *voxel_mm, *[1.0] * (7 - len(voxel_mm)))
    struct.pack_into('<2f', header, 108, 352.0, 1.0)                  # vox_offset, scl_slope
    header[123] = 2                                                   # mm
    struct.pack_into('<2h', header, 252, 0, 1)                        # sform
    for row in range(3):
        srow = [0.0] * 4
        srow[row] = voxel_mm[row]
        struct.pack_into('<4f', header, 280 + 16 * row, *srow)
    header[344:348] = b'n+1\0'
    with gzip.open(path, 'wb') as f:
        f.write(header + b'\0' * 4 + data.tobytes(order='F'))


def show(ax, image, title, vmax=None):
    ax.imshow(image.T, origin='lower', cmap='gray', vmin=0, vmax=vmax)
    ax.set_title(title, fontsize=8)
    ax.axis('off')


def full_set():
    reference = load('full_b0000_1')
    if reference is None:
        notes.append('- Full motion: not simulated yet.')
        return
    delay, phase = epi.fit_b0(reference[1], reference[0])
    done = [i for i, v in enumerate(VOLUMES) if load('full_' + v[4:]) is not None]
    images = [recon(*load('full_' + VOLUMES[i][4:]), delay, phase) for i in done]
    geometry = reference[0]
    voxel = (*(1e3 * geometry['fov_m'] / geometry['matrix_xy']), 3.0)
    save_nifti(OUT / 'dwi.nii.gz', np.stack(images, -1)[:, :, None, :], voxel)
    np.savetxt(OUT / 'bvals', BVALS[done][None], fmt='%g')
    np.savetxt(OUT / 'bvecs', BVECS[:, done], fmt='%g')
    cols = 6
    fig, axes = plt.subplots(-(-len(done) // cols), cols, figsize=(2.4 * cols, 1.4 * -(-len(done) // cols)), squeeze=False)
    for ax in axes.ravel():
        ax.axis('off')
    for ax, i, image in zip(axes.ravel(), done, images):
        show(ax, image, VOLUMES[i][4:], vmax=np.percentile(image, 99.5))
    fig.tight_layout()
    fig.savefig(OUT / 'full_dwi.png', dpi=120)
    notes.append(f'- Full motion: {len(done)}/{len(VOLUMES)} volumes in `results/dwi.nii.gz` '
                 f'(b=0 fit: delay {delay:.2f} us, phase {phase:.3f} rad).')


def ghosts():
    delayed, reference = load('flow_b0000_1_hwdelay3us'), load('flow_b0000_1')
    if delayed is None:
        notes.append('- Ghost test: hardware-delay file not simulated yet.')
        return
    delay, phase = epi.fit_b0(delayed[1], delayed[0])
    panels = [(recon(*delayed), 'delay 3 us, no correction'),
              (recon(*delayed, delay, phase), f'corrected ({delay:.2f} us, {phase:.2f} rad)')]
    if reference is not None:
        panels.append((recon(*reference), 'no delay, no correction'))
    vmax = 0.15 * max(p[0].max() for p in panels)          # low window: ghosts visible
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 2.6))
    for ax, (image, title) in zip(axes, panels):
        show(ax, image, title, vmax)
    fig.tight_layout()
    fig.savefig(OUT / 'ghosts.png', dpi=120)
    notes.append(f'- Ghost test: fitted delay {delay:.2f} us (3 us simulated), phase {phase:.3f} rad. See `results/ghosts.png`.')


def attenuation():
    names = [n for n in ('flow_b0000_1', 'flow_b0500_x', 'flow_b1000_x') if load(n) is not None]
    if 'flow_b0000_1' not in names or len(names) < 2:
        notes.append('- Attenuation: needs flow-only b=0 and one b>0 volume.')
        return
    delay, phase = epi.fit_b0(*load('flow_b0000_1')[::-1])
    images = {n: recon(*load(n), delay, phase) for n in names}
    s0 = images['flow_b0000_1']
    ivs_count, outer_count = np.loadtxt(SIM / 'mask_ivs.tsv'), np.loadtxt(SIM / 'mask_outer.tsv')
    bright = s0 > 0.2 * s0.max()
    ivs = (ivs_count >= 3) & (outer_count == 0) & bright
    outer = (outer_count >= 3) & (ivs_count == 0) & bright
    b = [int(n.split('_b')[1][:4]) for n in names]
    ratios = {region: [images[n][mask].mean() / s0[mask].mean() for n in names]
              for region, mask in (('IVS (flow)', ivs), ('outer (static)', outer))}
    last = names[-1]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3))
    show(axes[0], s0, 'flow only, b=0: IVS red, outer blue')
    axes[0].contour(ivs.T, [0.5], colors='r', linewidths=0.6)
    axes[0].contour(outer.T, [0.5], colors='b', linewidths=0.6)
    ratio = np.where(bright, images[last] / np.maximum(s0, 1e-12), np.nan)
    im = axes[1].imshow(ratio.T, origin='lower', cmap='viridis', vmin=0, vmax=1.1)
    axes[1].set_title(f'S(b={b[-1]}) / S(0)', fontsize=8)
    axes[1].axis('off')
    fig.colorbar(im, ax=axes[1], fraction=0.03)
    for region, values in ratios.items():
        axes[2].plot(b, values, 'o-', label=region)
    axes[2].set(xlabel='b (s/mm²)', ylabel='S(b) / S(0)', title='Mean signal, flow-only phantom')
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(OUT / 'attenuation.png', dpi=120)
    table = ', '.join(f'{region}: ' + ' / '.join(f'{v:.2f}' for v in values) for region, values in ratios.items())
    notes.append(f'- Attenuation, S/S0 at b = {b}: {table}. See `results/attenuation.png`.')


def describe(name):
    config, rest = name.split('_', 1)
    what = {'flow': 'flow only (ivs + outer)', 'full': 'flow + breathing + kicks'}[config]
    volume = rest.replace('_hwdelay3us', '')
    b = int(volume[1:5])
    direction = volume[6:] if volume[6:] in ('x', 'y') else 'none'
    ghost = 'ADC 3 us early, ideal trajectory attached (N/2 ghosts)' if 'hwdelay' in rest else 'no'
    return f'| `{name}.mrd` | {what} | {b} | {direction} | {ghost} |'


def write_note():
    raws = sorted(p.stem for p in SIM.glob('*.mrd'))
    lines = ['# Day 2 exports (team 21)', '',
             'Raw ISMRMRD files in `simulation/raw_exports/`, simulated in KomaMRI with `simulation/run_sims.jl` '
             'from the Day 1 volumes (`day1/volumes/`). Full-motion volume v starts at (v-1) x TR, '
             'so breathing and kicks change across volumes.', '',
             '| File | Phantom | b (s/mm²) | Direction | Hardware delay |', '|---|---|---|---|---|',
             *map(describe, raws), '',
             'Pipeline: `pipeline/raw.mrd` (full motion, from `run_sims.jl --assemble`), '
             '`reconstruction/results/dwi.nii.gz` with its `bvals` and `bvecs`.', '',
             '## Results', '', *notes, '']
    (HERE.parent / 'EXPORTS.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    for step in (full_set, ghosts, attenuation):
        try:
            step()
        except Exception as err:        # one failing part should not stop the others
            notes.append(f'- {step.__name__} failed: {err}')
            print(f'{step.__name__} failed: {err!r}')
    write_note()
    print('\n'.join(notes))
