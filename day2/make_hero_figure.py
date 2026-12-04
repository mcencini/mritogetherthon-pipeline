"""The one README figure for Day 2, in the style of the Day 1 figures: a row of matplotlib panels
(a)-(f), left to right in pipeline order, joined by arrows. Every panel is our real output.

    python make_hero_figure.py      -> ../docs/figures/day2_overview.png
"""
import sys
from pathlib import Path

import matplotlib
import nibabel as nib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE / 'reconstruction'))
sys.path.insert(0, str(HERE / 'simulation'))
from mrd_recon import read_mrd, reconstruct  # noqa: E402
from flow_attenuation import pixel_maps  # noqa: E402

RAW = HERE / 'simulation' / 'raw_exports'
# same palette as the Day 1 figures (matplotlib/seaborn "deep")
BLUE, ORANGE, RED, GREEN = '#4C72B0', '#DD8452', '#C44E52', '#55A868'
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.linewidth': 0.8})


def panel_sequence(ax):
    import pypulseq as pp
    seq = pp.Sequence()
    seq.read(str(HERE / 'simulation' / 'sequences' / 'test_b0_b750' / 'sequence.seq'))
    wave = seq.waveforms_and_times()[0]
    t0, t1 = 1.5, 1.5 + 0.075                                  # volume 1: b = 750 along x
    offsets = {0: 2.3, 1: 1.15, 2: 0.0}
    for ch, color, lab in ((0, BLUE, 'Gx'), (1, ORANGE, 'Gy'), (2, GREEN, 'Gz')):
        t, g = wave[ch]
        m = (t >= t0) & (t <= t1)
        gg = g[m] / np.abs(g[m]).max()                         # each axis scaled to its own peak
        ax.plot((t[m] - t0) * 1e3, gg * 0.5 + offsets[ch], color=color, lw=0.7)
        ax.text(-1, offsets[ch], lab, ha='right', va='center', fontsize=7, color=color)
    ax.set_xlim(-6, 75)
    ax.set_yticks([])
    ax.set_xlabel('time from volume start (ms)\n(each axis scaled to its own peak)')
    ax.set_title('(a) Day 1 sequence\none volume, b = 750 s/mm² along x')


def panel_phantom(ax, fig):
    n_ivs, n_out, speed = pixel_maps()
    ext = [-12, 12, -12, 12]
    ax.imshow(np.ma.masked_where(n_out == 0, n_out > 0), origin='lower', cmap='Greys', vmin=0, vmax=3, extent=ext)
    im = ax.imshow(np.ma.masked_where(n_ivs == 0, speed), origin='lower', cmap='viridis', vmin=0, vmax=10, extent=ext)
    ax.set_ylim(-3.5, 3.5)
    ax.set_xlabel('x (cm)'), ax.set_ylabel('y (cm)')
    ax.set_title('(b) Placenta phantom\nflow + breathing + fetal kicks')
    cb = fig.colorbar(im, ax=ax, orientation='horizontal', fraction=0.08, pad=0.38)
    cb.set_label('blood speed (mm/s)', fontsize=7)
    cb.ax.tick_params(labelsize=6)


def panel_kspace(ax):
    data, traj, rep, is_nav, (ny, nx) = read_mrd(HERE / 'simulation' / 'output' / 'raw.mrd')
    k = np.full((ny, nx), np.nan)
    grid = (np.arange(nx) - nx // 2) / nx
    sel = (rep == 0) & ~is_nav
    for d, t in zip(data[sel], traj[sel]):
        o = np.argsort(t[:, 0])
        k[int(round(t[:, 1].mean() * ny)) + ny // 2] = np.interp(grid, t[o, 0], np.abs(d[o]), left=0, right=0)
    ax.imshow(np.log10(k / np.nanmax(k) + 1e-4), origin='lower', cmap='gray', extent=[-32, 32, -32, 32])
    ax.axhline(16, color=RED, lw=0.8, ls='--')
    ax.text(0, 24, 'not acquired\n(partial Fourier 0.75)', ha='center', va='center', fontsize=6.5, color=RED)
    ax.set_xlabel('kx (samples)'), ax.set_ylabel('ky (lines)')
    ax.set_title('(c) KomaMRI simulation\nraw.mrd, volume 0, log |k|')


def panel_ghost(axs):
    delayed = RAW / 'flow_hwdelay3us_b0_b750.mrd'
    before = np.abs(reconstruct(delayed))[0]
    after = np.abs(reconstruct(delayed, ghost_correction=True))[0]
    vmax = np.percentile(before, 99.5)
    for ax, img, lab, val in ((axs[0], before, 'no correction', '45.1 %'), (axs[1], after, 'navigator corr.', '1.4 %')):
        ax.imshow(img, origin='lower', cmap='gray', vmin=0, vmax=vmax)
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_xlabel(f'{lab}\nghost {val}', fontsize=7)
    axs[0].text(1.04, 1.04, '(d) Reconstruction\nN/2 ghost from a 3 µs delay', transform=axs[0].transAxes,
                ha='center', va='bottom', fontsize=9)


def panel_fade(axs):
    s0, s750 = np.abs(reconstruct(RAW / 'flow_b0_b750.mrd'))
    vmax = np.percentile(s0, 99.5)
    for ax, img, lab in ((axs[0], s0, 'b = 0'), (axs[1], s750, 'b = 750')):
        ax.imshow(img, origin='lower', cmap='gray', vmin=0, vmax=vmax)
        ax.set_ylim(18, 46)
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_ylabel(lab, fontsize=7)
    axs[0].set_title('(e) Blood signal fades\nflow-only phantom')
    axs[1].set_xlabel('fast / slow IVS: 0.14 / 0.60 = 0.23', fontsize=7)


def panel_kick(axs):
    out = HERE / 'reconstruction' / 'runs' / 'no_dummy_trs'
    d = nib.load(out / 'dwi.nii.gz').get_fdata()[:, :, 0]
    b = np.loadtxt(out / 'bvals')
    vmax = np.percentile(d, 99.5)
    for ax, v in zip(axs.flat, (37, 38, 47, 48)):
        ax.imshow(d[:, :, v].T, origin='lower', cmap='gray', vmin=0, vmax=vmax)
        ax.set_ylim(18, 46)
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(f'vol {v}, b = {b[v]:g}', fontsize=6.5, pad=2)
        if v in (38, 48):
            for s in ax.spines.values():
                s.set_edgecolor(RED), s.set_linewidth(1.6)
    axs[0, 0].text(1.03, 1.45, '(f) dwi.nii.gz, 52 volumes\nfetal kick hits vols 38, 48', transform=axs[0, 0].transAxes,
                   ha='center', va='bottom', fontsize=9)


def arrow(fig, x0, x1, y=0.5):
    fig.patches.append(FancyArrowPatch((x0, y), (x1, y), transform=fig.transFigure, arrowstyle='-|>',
                                       mutation_scale=12, lw=1.0, color='0.35'))


def main():
    fig = plt.figure(figsize=(18, 3.6), facecolor='white')
    fig.suptitle('Day 2 pipeline: Day 1 sequence → KomaMRI simulation (raw.mrd) → reconstruction (dwi.nii.gz)',
                 fontsize=10, y=0.985)
    top, h = 0.16, 0.62
    cols = [(0.03, 0.13), (0.215, 0.135), (0.42, 0.095), (0.56, 0.13), (0.735, 0.1), (0.86, 0.135)]
    arrows = [(0.165, 0.19), (0.355, 0.39), (0.52, 0.55), (0.695, 0.72), (0.84, 0.855)]

    panel_sequence(fig.add_axes([cols[0][0], top, cols[0][1], h]))
    panel_phantom(fig.add_axes([cols[1][0], top + 0.1, cols[1][1], h - 0.1]), fig)
    panel_kspace(fig.add_axes([cols[2][0], top, cols[2][1], h]))
    x, w = cols[3]
    panel_ghost([fig.add_axes([x, top, w / 2 - 0.004, h]), fig.add_axes([x + w / 2 + 0.004, top, w / 2 - 0.004, h])])
    x, w = cols[4]
    panel_fade([fig.add_axes([x, top + h / 2 + 0.03, w, h / 2 - 0.03]), fig.add_axes([x, top, w, h / 2 - 0.03])])
    x, w = cols[5]
    gw, gh = w / 2 - 0.004, h / 2 - 0.05
    axs = np.array([[fig.add_axes([x + c * (gw + 0.008), top + (1 - r) * (gh + 0.07), gw, gh]) for c in (0, 1)]
                    for r in (0, 1)])
    panel_kick(axs)

    for x0, x1 in arrows:
        arrow(fig, x0, x1)
    out = ROOT / 'docs' / 'figures' / 'day2_overview.png'
    fig.savefig(out, dpi=150, facecolor='white')
    print('figure:', out)


if __name__ == '__main__':
    main()
