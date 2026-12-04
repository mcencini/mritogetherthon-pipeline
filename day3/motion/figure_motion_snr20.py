"""One figure comparing the two motion-correction methods on Sabian's motion_snr20 set
(after the team's MP-PCA): which volumes each rejects, how far each corrected volume is
from the clean truth, and one example image.

Reads the outputs of run_zebra.sh; info.json (the true moved / dropped volumes) is used
here for display only, never by the methods. The figure is derived from the Hannover
scan, so it is written next to the data, not into ~/team.

usage: python figure_motion_snr20.py [--vol 20]
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

S = os.path.expanduser("~/data/zebra-placenta/team05_output")
O = os.path.join(S, "josh_motion")
MASK = os.path.expanduser("~/data/zebra-placenta/scan/scan_zebra_mask_placenta.nii.gz")
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8c8c8c"
INK, INK2 = "#1f1f1f", "#6b6b6b"


def load(p):
    return nib.load(p).get_fdata(dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vol", type=int, default=20, help="example volume for the image row")
    a = ap.parse_args()

    grad = np.loadtxt(os.path.join(S, "shared", "grad.txt"))
    info = json.load(open(os.path.join(S, "shared", "info.json")))["motion_snr20"]
    mask = load(MASK) > 0
    clean = load(os.path.join(S, "shared", "clean.nii.gz"))
    runs = {"MP-PCA only": os.path.join(O, "mppca"),
            "MP-PCA + Josh": os.path.join(O, "mppca_reg"),
            "MP-PCA + Sabian (t5_motion)": os.path.join(O, "mppca_sabian_mc")}
    imgs = {k: load(os.path.join(v, "dwi.nii.gz")) for k, v in runs.items()}
    keep = {k: (np.loadtxt(os.path.join(v, "keep.txt")).astype(bool) if os.path.exists(os.path.join(v, "keep.txt"))
                else np.ones(grad.shape[0], bool)) for k, v in runs.items()}
    nv = grad.shape[0]
    t = clean[mask]
    err = {k: np.sqrt(((im[mask] - t) ** 2).mean(0)) / t.mean(0) for k, im in imgs.items()}

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c8c8c8", "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig = plt.figure(figsize=(12, 8.6))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.6, 2.0], hspace=0.55, wspace=0.05)
    x = np.arange(nv)

    # b-value blocks as light bands (shared by the two top rows)
    b = grad[:, 3]
    starts = [0] + [i for i in range(1, nv) if b[i] != b[i - 1]]
    ends = starts[1:] + [nv]

    def bands(ax, labels=False):
        for k, (s0, e0) in enumerate(zip(starts, ends)):
            if k % 2:
                ax.axvspan(s0 - 0.5, e0 - 0.5, color="#f2f2f2", zorder=0, lw=0)
            if labels:
                ax.text((s0 + e0 - 1) / 2, 1.04, f"{b[s0]:g}", transform=ax.get_xaxis_transform(),
                        ha="center", va="bottom", fontsize=8, color=INK2)

    # row 1: rejections
    ax = fig.add_subplot(gs[0, :])
    bands(ax, labels=True)
    ax.text(-0.01, 1.04, "b (s/mm²)", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=INK2)
    rows = [("true motion", None), ("Josh rejects", "MP-PCA + Josh"), ("Sabian rejects", "MP-PCA + Sabian (t5_motion)")]
    for r, (lab, k) in enumerate(rows):
        y = len(rows) - 1 - r
        if k is None:
            ax.scatter(info["moved"], [y] * len(info["moved"]), marker="^", s=46, color=INK, label="moved")
            ax.scatter(info["dropped"], [y] * len(info["dropped"]), marker="x", s=52, color=INK, lw=2, label="dropout")
        else:
            rej = np.nonzero(~keep[k])[0]
            ax.scatter(rej, [y] * len(rej), marker="s", s=34, color=BLUE if "Josh" in k else ORANGE)
            ax.text(nv + 0.5, y, f"{len(rej)} rejected", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], color=INK)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlim(-1, nv)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.25), ncol=2, frameon=False, fontsize=9)
    ax.set_xticks([])
    ax.set_title("Which volumes are rejected (MP-PCA first, then motion correction)", loc="left",
                 fontsize=11, color=INK, pad=18)

    # row 2: per-volume error vs clean truth
    ax = fig.add_subplot(gs[1, :])
    bands(ax)
    for k, col in [("MP-PCA only", GRAY), ("MP-PCA + Josh", BLUE), ("MP-PCA + Sabian (t5_motion)", ORANGE)]:
        ax.plot(x, err[k], color=col, lw=2, label=k)
    ax.set_xlim(-1, nv)
    ax.set_ylabel("error vs clean truth\n(NRMSE in placenta)")
    ax.set_xlabel("volume index (each band = one b-value: 3 echo times × 3 directions)")
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.set_title("How far each corrected volume is from the truth", loc="left", fontsize=11, color=INK)
    ax.axvline(a.vol, color=INK2, lw=1, ls=":")
    ax.text(a.vol, ax.get_ylim()[1], f" vol {a.vol}", va="top", fontsize=8, color=INK2)

    # row 3: example image
    s = int(np.argmax(mask.sum(axis=(0, 1))))
    panels = [("clean truth", clean), ("MP-PCA + Josh", imgs["MP-PCA + Josh"]),
              ("MP-PCA + Sabian (t5_motion)", imgs["MP-PCA + Sabian (t5_motion)"])]
    vmax = np.percentile(clean[..., s, a.vol][mask[..., s]], 99)
    v = a.vol
    for i, (lab, im) in enumerate(panels):
        ax = fig.add_subplot(gs[2, i])
        ax.imshow(im[..., s, v].T, origin="lower", cmap="gray", vmin=0, vmax=vmax)
        ax.contour(mask[..., s].T, levels=[0.5], colors=[BLUE if "Josh" in lab else ORANGE if "Sabian" in lab else "#ffffff"],
                   linewidths=0.8)
        e = "" if lab == "clean truth" else \
            f"\nerror {err[lab][v]:.2f}, corr {np.corrcoef(im[..., v][mask], clean[..., v][mask])[0, 1]:.2f}"
        ax.set_title(f"{lab}{e}", fontsize=10, color=INK)
        ax.set_xticks([]); ax.set_yticks([])
        if i == 1:
            moved = "moved" if v in info["moved"] else "NOT moved"
            ax.set_xlabel(f"volume {v} (b = {grad[v, 3]:g}, TE = {grad[v, 4]:.0f} ms, {moved}), slice {s}; "
                          f"outline = placenta mask", fontsize=9, color=INK2, labelpad=6)

    out = os.path.join(O, "figures")
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, "motion_snr20_josh_vs_sabian.png")
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor="white")
    print("wrote", p)
    for k in err:
        print(f"{k:30s} median per-volume error {np.median(err[k]):.3f}; kept {keep[k].sum()}")


if __name__ == "__main__":
    main()
