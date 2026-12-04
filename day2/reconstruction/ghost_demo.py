"""Day 2 Task 4: N/2 (Nyquist) ghosts from a gradient delay, and their removal with the navigators.

    python ghost_demo.py ../simulation/raw_exports/flow_hwdelay3us_b0_b750.mrd [../simulation/raw_exports/flow_b0_b750.mrd]

Reconstructs the delayed file twice (no correction, navigator correction), and the ideal file if given,
prints the ghost level (mean signal half a FOV away from the object / mean object signal) and writes
figures/<name>_ghosts.png.
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from mrd_recon import reconstruct  # noqa: E402

HERE = Path(__file__).resolve().parent


def main():
    delayed = Path(sys.argv[1])
    ideal = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    cases = {}
    if ideal:
        cases['ideal (no delay)'] = np.abs(reconstruct(ideal))
    cases['3 µs delay, no correction'] = np.abs(reconstruct(delayed))
    cases['3 µs delay, navigator correction'] = np.abs(reconstruct(delayed, ghost_correction=True, verbose=True))

    ref = next(iter(cases.values()))[0]
    obj = ref > 0.15 * ref.max()
    ghost = np.roll(obj, ref.shape[0] // 2, axis=0) & ~obj     # the object, shifted by half the FOV in y

    vols = next(iter(cases.values())).shape[0]
    fig, ax = plt.subplots(vols, len(cases), figsize=(4.6 * len(cases), 4.4 * vols), squeeze=False)
    print(f'{"case":36s}' + ''.join(f'  ghost/object vol {v}' for v in range(vols)))
    for c, (name, im) in enumerate(cases.items()):
        levels = [im[v][ghost].mean() / im[v][obj].mean() for v in range(vols)]
        print(f'{name:36s}' + ''.join(f'  {lv:18.1%}' for lv in levels))
        for v in range(vols):
            a = ax[v, c]
            a.imshow(im[v], origin='lower', cmap='gray', vmin=0, vmax=np.percentile(im[v], 99.5))
            a.set_title(f'{name}\nvolume {v} (b = {(0, 750)[v] if vols == 2 else v}): ghost {levels[v]:.1%}',
                        fontsize=10)
            a.set_xlabel('x [pixels]')
            a.set_ylabel('y [pixels]')
    fig.tight_layout()
    out = HERE / 'figures' / f'{delayed.stem}_ghosts.png'
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=130)
    print('figure:', out)


if __name__ == '__main__':
    main()
