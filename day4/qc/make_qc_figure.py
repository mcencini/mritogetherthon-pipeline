"""Day 4 QC track: one summary figure for the team (Slack). Shows Hannover images, so the PNG is written to
~/data/zebra-placenta/day4_output/qc_summary.png and must never be committed.
Top: each planted fault (red) next to an intact direction of the same shell. Bottom: the noise check, the scoreboard.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "qc-segmentation"))
OUT = os.path.expanduser("~/data/zebra-placenta/day4_output")
d = np.load(os.path.join(OUT, "damaged.npz"), allow_pickle=True)
data, grad, body, idx = d["data"], d["grad"], d["body"], d["idx"]
noise = json.load(open(os.path.join(OUT, "noisy_volumes.json")))
fl = json.load(open(os.path.join(OUT, "flagged.json")))
X, Y, Z, _ = data.shape
RED, OK, GREY = "#e5484d", "#30a46c", "#8b8d98"

xs, ys = np.where(body.any(axis=2))
x0, x1, y0, y1 = max(xs.min() - 3, 0), min(xs.max() + 4, X), max(ys.min() - 3, 0), min(ys.max() + 4, Y)


def axial(ax, v, z, vmax=None):
    img = np.rot90(data[x0:x1, y0:y1, z, v])
    ax.imshow(img, cmap="gray", vmin=0, vmax=vmax or np.percentile(data[..., v][body], 99.5))
    ax.set_xticks([]); ax.set_yticks([])


def pt(x, y):          # data (x, y) -> imshow (col, row) after the crop and rot90
    return x - x0, (y1 - y0 - 1) - (y - y0)


def sibling(v):
    return [w for w in np.where(idx == idx[v])[0] if w != v][0]


faults = [  # volume, kind, how found, caught?
    (4, "signal dropout", "SLICE_Check", True),
    (79, "signal dropout", "missed (local hole, b = 500)", False),
    (58, "motion mid-volume", "SLICE_Check", True),
    (20, "noisy volume", "our background-noise check", True),
]
fig = plt.figure(figsize=(17, 11), facecolor="white")
gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.05], hspace=0.38, wspace=0.08)
gb = gs[2, :].subgridspec(1, 2, wspace=0.42)
for c, (v, kind, how, ok) in enumerate(faults):
    top, bot = fig.add_subplot(gs[0, c]), fig.add_subplot(gs[1, c])
    w = sibling(v)
    b, te = grad[v, 3], grad[v, 4]
    if v in (4, 79):
        z, (cx, cy) = (25, (58, 24)) if v == 4 else (27, (59, 21))
        vmax = np.percentile(data[..., w][body], 99.5)
        axial(top, v, z, vmax); axial(bot, w, z, vmax)
        top.add_patch(Circle(pt(cx, cy), 9, fill=False, ec=RED, lw=2.5))
        bot.add_patch(Circle(pt(cx, cy), 9, fill=False, ec=GREY, lw=1.5, ls="--"))
        label = f"slice {z}"
    elif v == 58:   # coronal reformat: odd slices shifted -> saw-tooth edges
        ymid = int(np.median(ys))
        zb = np.where(body.any(axis=(0, 1)))[0]
        z0, z1 = zb.min(), zb.max() + 1
        for ax, vol in ((top, v), (bot, w)):
            ax.imshow(np.rot90(data[x0:x1, ymid, z0:z1, vol]), cmap="gray", aspect=1,
                      vmin=0, vmax=np.percentile(data[..., vol][body], 99.5))
            ax.set_xticks([]); ax.set_yticks([])
        top.add_patch(Rectangle((4, 2), x1 - x0 - 9, z1 - z0 - 5, fill=False, ec=RED, lw=2.5))
        top.text(0.5, -0.04, "saw-tooth edges: every other slice shifted", transform=top.transAxes, ha="center",
                 va="top", color=RED, fontsize=11, weight="bold")
        label = "coronal view"
    else:           # noise: window low to show the background
        z = Z // 2
        vmax = 0.25 * np.percentile(data[..., w][body], 99.5)
        axial(top, v, z, vmax); axial(bot, w, z, vmax)
        top.add_patch(Rectangle((1, 1), 14, 14, fill=False, ec=RED, lw=2.5))
        bot.add_patch(Rectangle((1, 1), 14, 14, fill=False, ec=GREY, lw=1.5, ls="--"))
        r = noise["ratio"]
        top.text(0.5, -0.04, f"background σ = {r[v]:.1f}× scan median", transform=top.transAxes, ha="center",
                 va="top", color=RED, fontsize=11, weight="bold")
        bot.text(0.5, 0.03, f"σ = {r[w]:.1f}× median", transform=bot.transAxes, ha="center",
                 va="bottom", color="white", fontsize=10.5)
        label = f"slice {z}, dark window"
    top.set_title(f"volume {v}: {kind}\nb = {b:.0f}, TE = {te:.0f} ms, {label}", fontsize=11.5)
    for s in top.spines.values():
        s.set_edgecolor(RED); s.set_linewidth(3)
    bot.set_title(f"volume {w}: same b and TE, intact direction", fontsize=10.5, color="#444")
    mark = "✓ caught by " if ok else "✗ "
    bot.text(0.5, -0.1, mark + how, transform=bot.transAxes, ha="center", va="top", fontsize=12,
             weight="bold", color=OK if ok else RED)
fig.text(0.015, 0.9, "planted\nfault", fontsize=12, weight="bold", color=RED, va="center")
fig.text(0.015, 0.62, "same shell,\nintact", fontsize=12, weight="bold", color="#444", va="center")

# bottom left: the noise check, every volume
ax = fig.add_subplot(gb[0])
r = np.array(noise["ratio"])
ax.vlines(np.arange(len(r)), 1, r, color=GREY, lw=1)
ax.scatter(np.arange(len(r)), r, s=14, color=GREY, zorder=3)
ax.scatter([20], [r[20]], s=90, color=RED, zorder=4, ec="white", lw=1.5)
ax.annotate("volume 20 (noisy): 4.1×", (20, r[20]), (32, r[20] - 0.3), color=RED, fontsize=11, weight="bold",
            arrowprops=dict(arrowstyle="-", color=RED))
ax.axhline(noise["threshold_x_median"], color="#111", ls="--", lw=1)
ax.text(101, noise["threshold_x_median"] + 0.08, "flag above 1.5×", ha="right", va="bottom", fontsize=10)
ax.set_xlim(-2, len(r) + 1); ax.set_ylim(0.8, r.max() + 0.5)
ax.set_xlabel("volume"); ax.set_ylabel("background noise σ / scan median")
ax.set_title("§8.1 noise check: found the volume every DTIPlayground check missed", fontsize=12, loc="left")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

# bottom right: scoreboard
ax = fig.add_subplot(gb[1])
rows = [("DTIPlayground default", 3, 20), ("DTIPlayground tuned\n(rotation 0.5° → 1.5°)", 2, 6),
        ("noise check alone", 1, 0), ("ours: tuned + noise check", 3, 6)]
yy = np.arange(len(rows))[::-1]
h = 0.36
ax.barh(yy + h / 2, [x[1] for x in rows], h, color=OK, label="planted faults found (of 4)")
ax.barh(yy - h / 2, [x[2] for x in rows], h, color=GREY, label="intact volumes dropped")
for y, (_, f, i) in zip(yy, rows):
    ax.text(f + 0.3, y + h / 2, str(f), va="center", fontsize=10)
    ax.text(i + 0.3, y - h / 2, str(i), va="center", fontsize=10)
ax.set_yticks(yy); ax.set_yticklabels([x[0] for x in rows], fontsize=10.5)
ax.get_yticklabels()[-1].set_weight("bold")
ax.add_patch(Rectangle((-0.4, yy[-1] - 0.48), 23.5, 0.96, fill=False, ec=RED, lw=2, clip_on=False))
ax.set_xlim(0, 23); ax.set_xlabel("volumes")
ax.legend(loc="lower right", frameon=False, fontsize=10)
ax.set_title("Scoreboard (score() after the thresholds were fixed)", fontsize=12, loc="left")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

fig.suptitle("Team 05 · Day 4 volume QC: which volumes to drop    flagged = " + str(fl["flagged"]),
             fontsize=15, weight="bold", x=0.02, ha="left", y=0.985)
p = os.path.join(OUT, "qc_summary.png")
fig.savefig(p, dpi=130, bbox_inches="tight")
print(p)
