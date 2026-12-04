"""The two Day 4 figures in the root README (summary numbers only, no images of the scan).

    python3 day4/make_readme_figures.py      # host or container, from ~/team

1. docs/figures/day4_interlace_rotation.png: INTERLACE_Check rotation per volume, default vs tuned threshold.
   Reads the default-protocol DTIPlayground run in ~/data/zebra-placenta/day4_output (step1_default_qc.py).
2. docs/figures/day4_segmentation.png: mask volume vs Dice for every segmentation we tried (numbers below,
   from day4/segmentation/*.csv, KMEANS.md and day4/analysis/compare_masks.py).
"""
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import yaml

HOME = os.path.expanduser("~")
DATA = next(p for p in (f"{HOME}/data/zebra-placenta/day4_output",
                        f"{HOME}/mritogetherthon/data/zebra-placenta/day4_output") if os.path.isdir(p))
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "figures")

INK, INK2, GRID = "#1f2a30", "#55626b", "#e3e6e8"
GREY, TEAL, MAGENTA = "#8a9199", "#008aa8", "#a8285a"   # same set as day3_f_error.png
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def rotation_per_volume():
    d = np.load(f"{DATA}/damaged.npz", allow_pickle=True)
    volume_of = {(s, int(i)): int(v) for s, i, v in d["volume_of"]}
    rot = {}
    for f in glob.glob(f"{DATA}/dtiplayground/sub-01/dwi/*/*_dwi/01_INTERLACE_Check/computations/checks.yml"):
        series = f.split("acq-")[1].split("/")[0]
        for c in yaml.safe_load(open(f)):
            if not c.get("isB0"):
                rot[volume_of[(series, int(c["original_gradient_index"]))]] = c["max_rotation_in_degree"]
    return rot


def fig_rotation():
    rot = rotation_per_volume()
    v = np.array(sorted(rot))
    r = np.array([rot[k] for k in v])
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=200)
    ax.set_yscale("log")
    ax.set_ylim(0.03, 15)
    ax.set_xlim(-2, 104)
    ax.grid(axis="y", color=GRID, lw=0.8, which="major")
    ax.set_axisbelow(True)

    for y, ls, txt in ((0.5, (0, (4, 3)), "default 0.5°"), (1.5, "-", "ours 1.5°")):
        ax.axhline(y, color=INK2, lw=1, ls=ls, zorder=1)
        ax.text(-1, y * 1.06, txt, ha="left", va="bottom", color=INK2, fontsize=9)

    ax.scatter(v, r, s=18, color=GREY, edgecolor="white", lw=0.6, zorder=2)
    # what the threshold change decides
    ax.scatter([79], [rot[79]], s=34, color=MAGENTA, edgecolor="white", lw=0.8, zorder=3)
    ax.annotate("79: planted dropout (0.53°), lost at 1.5°", (79, rot[79]), xytext=(77, 1.2), ha="right",
                va="center", fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8, shrinkA=2, shrinkB=4, relpos=(1, 0.5)))
    for k, label, col, dx, dy in ((20, "20: planted noise,\nno rotation check sees it", MAGENTA, 3, 0.25),
                                  (93, "93", TEAL, -4, 1.0), (95, "95", TEAL, -4, 1.0)):
        ax.scatter([k], [rot[k]], s=34, color=col, edgecolor="white", lw=0.8, zorder=3)
        ha = "right" if dx < 0 else "left"
        ax.annotate(label, (k, rot[k]), xytext=(k + dx, rot[k] * (1 + dy) if dy < 1 else rot[k]),
                    ha=ha, va="center", fontsize=9, color=INK)
    ax.text(90, 4.2, "intact b = 1000,\nstill dropped", ha="right", va="center", fontsize=9, color=TEAL)

    ax.set_xlabel("volume (notebook numbering)")
    ax.set_ylabel("odd–even slice rotation (°)")
    ax.set_yticks([0.05, 0.1, 0.5, 1.5, 5])
    ax.set_yticklabels(["0.05", "0.1", "0.5", "1.5", "5"])
    ax.set_title("INTERLACE_Check on the damaged scan: intact volumes reach 0.9°, so 0.5° drops good data",
                 loc="left", fontsize=10.5, color=INK, pad=10)
    fig.tight_layout()
    fig.savefig(f"{FIG}/day4_interlace_rotation.png", facecolor="white")
    print("rotation: %d volumes, %d above 0.5, %d above 1.5" % (len(r), (r > 0.5).sum(), (r > 1.5).sum()))


# volume (mL), Dice vs the experts' mask, who, label offset (points)
SEG = [
    (1064.0, 0.513, "T2 ratio + MD 1.4–3.2: team default, fails stability check", TEAL, (-8, 12)),
    (586.0, 0.332, "MD ≥ 3.0, notebook cell", GREY, (-8, -12)),
    (621.0, 0.319, "MD 3.0–6.0, passes a stability check", GREY, (8, -12)),
    (1722.8, 0.504, "MD 2.0–6.0", GREY, (8, 10)),
    (1554.5, 0.502, "MSK 0.4–0.8", GREY, (-8, -12)),
    (1982.1, 0.455, "no diffusion map", GREY, (-8, -12)),
    (1308.4, 0.525, "KMeans, 4 clusters", GREY, (8, 10)),
    (148.2, 0.064, "MSK + MD filter", GREY, (8, 0)),
]


def fig_segmentation():
    fig, ax = plt.subplots(figsize=(8, 4.4), dpi=200)
    ax.axvline(625.3, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(640, 0.97, "experts' mask, 625 mL", color=INK2, fontsize=9, va="top")
    ax.set_xlim(0, 2150)
    ax.set_ylim(0, 1)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for vol, dice, label, col, off in SEG:
        ax.scatter([vol], [dice], s=40, color=col, edgecolor="white", lw=0.8, zorder=3)
        ax.annotate(label, (vol, dice), xytext=off, textcoords="offset points",
                    ha="left" if off[0] > 0 else "right", va="center", fontsize=8.5, color=INK)
    ax.set_xlabel("mask volume (mL)")
    ax.set_ylabel("Dice vs experts' mask")
    ax.set_title("Placenta masks on the damaged scan (MD in ×10⁻³ mm²/s): right size or good overlap, never both",
                 loc="left", fontsize=10.5, color=INK, pad=10)
    fig.tight_layout()
    fig.savefig(f"{FIG}/day4_segmentation.png", facecolor="white")


if __name__ == "__main__":
    fig_rotation()
    fig_segmentation()
