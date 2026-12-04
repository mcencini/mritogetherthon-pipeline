"""README chart: median f error by denoising method, white vs realistic noise (numbers only, from shared/scores.csv runs).
Palette 'placental' (validated for colour-blind separation): teal = classical PCA, ochre = self-supervised ML,
plum = Team 05 recipe, grey = no denoising.   python make_readme_chart.py  ->  docs/figures/day3_f_error.png
"""
from pathlib import Path

import matplotlib.pyplot as plt

TEAL, OCHRE, PLUM, GREY = "#008BA8", "#C9861A", "#A62A5C", "#8A9399"
INK, MUTED, GRID = "#1E2A30", "#56656C", "#E6EAEC"
OUT = Path(__file__).resolve().parents[2] / "docs" / "figures" / "day3_f_error.png"

panels = [
    ("White Rician noise, SNR 20", [
        ("no denoising", 11.0, GREY), ("MP-PCA", 6.9, TEAL),
        ("Patch2Self", 12.9, OCHRE), ("MLP denoiser (best of 7 activations)", 11.4, OCHRE)]),
    ("Realistic noise (correlated, non-central χ), SNR 20", [
        ("no denoising", 14.5, GREY), ("MP-PCA", 12.4, TEAL), ("genpca (measured σ)", 12.4, TEAL),
        ("genpca + floor correction (1 coil)", 11.7, TEAL),
        ("genpca + floor correction + least squares", 7.7, PLUM)]),
]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
                     "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": INK})
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"wspace": 0.95})
for ax, (title, rows) in zip(axs, panels):
    rows = rows[::-1]
    y = range(len(rows))
    ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.62, edgecolor="white", linewidth=2)
    for i, (lab, v, _) in enumerate(rows):
        ax.text(v + 0.3, i, f"{v:.1f} %", va="center", fontsize=10.5, color=INK,
                weight="bold" if v == min(r[1] for r in rows) else "normal")
    ax.set_yticks(list(y), [r[0] for r in rows])
    ax.set_xlim(0, 17)
    ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=10)
    ax.set_xlabel("median |error| in f (%)", color=MUTED, fontsize=10)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (GREY, TEAL, OCHRE, PLUM)]
fig.legend(handles, ["no denoising", "classical PCA", "self-supervised ML", "Team 05 recipe (Argya's V6)"],
           loc="lower center", ncol=4, frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, -0.13))
fig.suptitle("Perfusion fraction f, median error vs known truth (lower is better) · synthetic placenta built from the Hannover scan, 1,500 voxels",
             x=0.01, ha="left", fontsize=10.5, color=MUTED, y=1.04)
fig.savefig(OUT, dpi=160, bbox_inches="tight", facecolor="white")
print("saved", OUT)
