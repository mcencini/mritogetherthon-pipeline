"""Generate the single-slice diffusion protocol and its gradient table."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "day1" / "pulseq"))
from level2_advanced import main


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    bvals = [0, 0, 50, 200, 500]
    direction = np.array([1., 0., 0.])
    seq = main(
        plot=False, write_seq=False, b_values=bvals, diff_axis="x",
        n_slices=1, n_nav=0, te=56e-3, tr=2,
    )
    ok, errors = seq.check_timing()
    if not ok:
        raise RuntimeError(errors)
    seq.write(str(output / "sequence.seq"))
    np.savetxt(output / "bvals", [bvals], fmt="%g")
    np.savetxt(output / "bvecs", direction[:, None] * (np.asarray(bvals) > 0), fmt="%g")

    k_adc, _, _, _, t_adc = seq.calculate_kspace()
    samples = t_adc >= 4
    samples &= t_adc < 6
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    axes[0].plot((t_adc[samples] - 4) * 1000, k_adc[0, samples], ".", ms=1)
    axes[0].set(xlabel="Time after volume start (ms)", ylabel="kx (cycles/m)")
    axes[1].plot(k_adc[0, samples], k_adc[1, samples], ".", ms=1)
    axes[1].set(xlabel="kx (cycles/m)", ylabel="ky (cycles/m)")
    fig.suptitle("Pulseq spin-echo EPI · b = 50 s/mm²")
    fig.savefig(output / "sequence.png", dpi=150)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
