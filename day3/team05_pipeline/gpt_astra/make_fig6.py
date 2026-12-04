"""Figure 6: real Hannover scan, notebook default vs Team 05 recipe (slice 11). Reads team05_output/final/.
Patient-derived: the PNG goes to team05_output/figures only, never into ~/team or git.
Run in the container:  OMP_NUM_THREADS=1 python make_fig6.py
"""
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, Normalize

from make_figures import INK, MUTED, PALETTE, OUT, Z, core, _roi, heading, paint, save

F = OUT / "final"


def main():
    mask3 = core.load()[2]
    roi = _roi(mask3, margin=4)
    mask = mask3[roi[0], roi[1], Z]
    summ = pd.read_csv(F / "summary.csv").set_index("run")
    cols = [("f", 0, Normalize(0, .7), "viridis", "f", ""),
            ("T2*t", 3, Normalize(50, 300), "magma", "T2*t (ms)", ""),
            ("Dt", 4, Normalize(0, .004), "cividis", "Dt (mm²/s)", "")]
    fig, axs = plt.subplots(2, 4, figsize=(15, 9.2))
    fig.subplots_adjust(left=.1, right=.98, top=.78, bottom=.1, wspace=.06, hspace=.22)
    heading(fig, "Real Hannover placenta: notebook default vs Team 05 recipe",
            "Slice 11  ·  two-compartment T2*-IVIM fit  ·  panel titles give whole-placenta medians (9,771 voxels)")
    rows = [("before", "Notebook default\n(raw, Rician, SNR 20)", PALETTE["raw"]),
            ("after", "Team 05 recipe\n(genpca + floor corr. + LS)", PALETTE["mp"])]
    for r, (tag, label, col) in enumerate(rows):
        m2 = nib.load(F / f"hannover_{tag}_2c.nii.gz").get_fdata(dtype=np.float32)[roi[0], roi[1], Z]
        bic = nib.load(F / f"hannover_{tag}_bic2c_wins.nii.gz").get_fdata(dtype=np.float32)[roi[0], roi[1], Z]
        fig.text(.012, .62 - r * .41, label, color=col, weight="bold", fontsize=14, va="center", rotation=90,
                 ha="left", multialignment="center")
        for c, (name, k, norm, cmap, unit, _) in enumerate(cols):
            plane = np.where(mask, m2[..., k], np.nan)
            cm = plt.get_cmap(cmap).with_extremes(bad="#eff2f3")
            im = paint(axs[r, c], plane, cmap=cm, norm=norm)
            med = summ.loc[tag, f"{name}_med"]
            axs[r, c].set_title(f"{name}  ·  {med:.3g}" if name != "T2*t" else f"{name}  ·  {med:.0f} ms",
                                fontsize=16, weight="bold", color=col, pad=8)
            if r == 1:
                cb = fig.colorbar(im, ax=axs[:, c], orientation="horizontal", fraction=.035, pad=.04, aspect=25)
                cb.outline.set_visible(False)
                cb.set_label(unit, fontsize=13)
                cb.ax.tick_params(labelsize=11)
                cb.locator = plt.MaxNLocator(4)
                cb.update_ticks()
        plane = np.where(mask, bic, np.nan)
        cm = ListedColormap(["#c9d3d8", PALETTE["floor"]]).with_extremes(bad="#eff2f3")
        paint(axs[r, 3], plane, cmap=cm, norm=Normalize(0, 1))
        axs[r, 3].set_title(f"2c wins (BIC)  ·  {summ.loc[tag, '2c_wins_%']:.0f}%", fontsize=16, weight="bold",
                            color=col, pad=8)
    spacer = fig.colorbar(im, ax=axs[:, 3], orientation="horizontal", fraction=.035, pad=.04, aspect=25)
    spacer.ax.set_visible(False)                                    # keeps column 4 aligned with the others
    fig.text(.985, .035, "orange = two-compartment model preferred  ·  "
             f"Dp at a bound: {summ.loc['before', 'Dp_at_bound_%']:.1f}% → {summ.loc['after', 'Dp_at_bound_%']:.1f}%",
             ha="right", fontsize=12, color=MUTED)
    save(fig, "06_hannover_before_after.png")
    print("saved", OUT / "figures" / "06_hannover_before_after.png")


if __name__ == "__main__":
    main()
