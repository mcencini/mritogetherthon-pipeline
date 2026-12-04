"""Day 2 Task 3: show that the blood (pseudo-diffusion) signal falls with b more than static tissue.

Reconstructs volume 0 (b = 0) and volume 1 (b = 750) of a KomaMRI raw file, then compares the signal
ratio S(b=750) / S(b=0) in three regions built from the phantom itself:
    high flow : pixels of the intervillous space (IVS) whose spins move fastest (top quarter)
    low flow  : IVS pixels whose spins barely move (bottom quarter)
    static    : pixels of the outer tissue (no motion)

    python flow_attenuation.py [raw_exports/flow_b0_b750.mrd]

Writes figures/flow_attenuation.png and prints the table.
"""
import sys
from pathlib import Path

import h5py
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'reconstruction'))
from mrd_recon import reconstruct  # noqa: E402

PHANTOMS = Path.home() / 'material' / 'data' / 'phantoms'
FOV, N = 0.24, 64


def load(name):
    with h5py.File(PHANTOMS / f'{name}.phantom', 'r') as f:
        x, y = f['position/x'][()], f['position/y'][()]
        speed = np.zeros_like(x)
        if 'motion/motion_1' in f:
            m = f['motion/motion_1']
            t = m['time/t'][()]
            step = np.hypot(np.diff(m['action/dx'][()], axis=0), np.diff(m['action/dy'][()], axis=0))
            speed = np.median(step, axis=0) / np.median(np.diff(t))   # median: ignores the re-entry jumps
    return x, y, speed


def pixel_maps():
    """Per pixel: number of IVS spins, of outer spins, and the mean IVS spin speed [mm/s]."""
    (xi, yi, si), (xo, yo, _) = load('ivs'), load('outer')
    off = (max(yi.max(), yo.max()) + min(yi.min(), yo.min())) / 2      # same centring as the notebook
    edges = (np.arange(N + 1) - N // 2) * FOV / N
    n_ivs, _, _ = np.histogram2d(yi - off, xi, bins=[edges, edges])
    n_out, _, _ = np.histogram2d(yo - off, xo, bins=[edges, edges])
    s_sum, _, _ = np.histogram2d(yi - off, xi, bins=[edges, edges], weights=si * 1e3)
    return n_ivs, n_out, np.divide(s_sum, n_ivs, out=np.zeros_like(s_sum), where=n_ivs > 0)


def main():
    raw = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'raw_exports' / 'flow_b0_b750.mrd'
    s0, s750 = np.abs(reconstruct(raw))[:2]
    n_ivs, n_out, speed = pixel_maps()

    ivs = (n_ivs > 0.9 * (n_ivs + n_out)) & (n_ivs >= np.percentile(n_ivs[n_ivs > 0], 25))
    lo, hi = np.percentile(speed[ivs], [25, 75])
    regions = {
        'high flow (IVS, fastest 25 %)': ivs & (speed >= hi),
        'low flow (IVS, slowest 25 %)': ivs & (speed <= lo),
        'static (outer tissue)': (n_out > 0.9 * (n_ivs + n_out)) & (n_out > 0),
    }

    print(f'{raw.name}: S(b=750) / S(b=0) per region')
    print(f'{"region":32s} {"pixels":>6s} {"speed mm/s":>10s} {"S0":>8s} {"S750":>8s} {"ratio":>6s}')
    rows = []
    for name, mask in regions.items():
        a, b = s0[mask].mean(), s750[mask].mean()
        rows.append((name, b / a))
        print(f'{name:32s} {mask.sum():6d} {speed[mask].mean():10.2f} {a:8.2f} {b:8.2f} {b / a:6.2f}')
    # Volume 1 is T1-saturated relative to volume 0 (TR 1.5 s): every region is dimmer before any diffusion.
    # Fast / slow IVS share the same T1 (1.65 s), so their ratio cancels the saturation exactly.
    print(f'fast / slow IVS = {rows[0][1]:.2f} / {rows[1][1]:.2f} = {rows[0][1] / rows[1][1]:.2f} '
          '(fraction of signal the fast blood keeps, T1 saturation cancelled)')

    fig, ax = plt.subplots(1, 4, figsize=(17, 4.2))
    ext = [-FOV / 2 * 100, FOV / 2 * 100, -FOV / 2 * 100, FOV / 2 * 100]
    vmax = np.percentile(s0, 99.5)
    for a, img, title in [(ax[0], s0, 'b = 0'), (ax[1], s750, 'b = 750 s/mm²')]:
        a.imshow(img, origin='lower', cmap='gray', vmin=0, vmax=vmax, extent=ext)
        a.set_title(title)
    ratio = np.divide(s750, s0, out=np.zeros_like(s0), where=s0 > 0.1 * vmax)
    im = ax[2].imshow(ratio, origin='lower', cmap='magma', vmin=0, vmax=1.1, extent=ext)
    ax[2].set_title('S(750) / S(0): dark = signal lost')
    fig.colorbar(im, ax=ax[2], fraction=0.046)
    colors = ['#C2410C', '#2563A8', '#6B7280']
    for (name, mask), c in zip(regions.items(), colors):
        ax[2].contour(mask, levels=[0.5], colors=[c], linewidths=1, extent=ext)
    ax[3].bar(range(3), [r for _, r in rows], color=colors)
    ax[3].set_xticks(range(3), ['high flow', 'low flow', 'static'])
    ax[3].set_ylabel('S(b=750) / S(b=0)')
    ax[3].set_ylim(0, 1.1)
    ax[3].set_title('Blood fades, static tissue does not')
    for a in ax[:3]:
        a.set_xlabel('x (cm)')
        a.set_ylim(-6, 3)
    fig.tight_layout()
    out = HERE / 'figures' / f'{raw.stem}_attenuation.png'
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=130)
    print('figure:', out)


if __name__ == '__main__':
    main()
