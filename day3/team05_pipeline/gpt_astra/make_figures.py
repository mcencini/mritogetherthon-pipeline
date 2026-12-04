"""Render Day 3 slide figures locally. Run in the MRI container with python -B."""
import argparse
import csv
import os
import sys
from pathlib import Path

os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
for var in ("OMP_NUM_THREADS", "LOKY_MAX_CPU_COUNT", "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"):
    os.environ[var] = "2"
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import MaxNLocator
import nibabel as nib
import numpy as np
from dipy.denoise.localpca import mppca
from PIL import Image
import t5_core as core
from t5_denoise import _roi

OUT = Path(core.OUT)
SH = OUT / "shared"
FIG = OUT / "figures"
Z = 11
INK = "#192d3c"
MUTED = "#465d69"
PALETTE = dict(raw="#647481", mp="#007a72", floor="#bf541b", p2s="#376aba",
               mlp="#8253a1", reg="#ae7930")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "text.color": INK,
                     "axes.labelcolor": INK, "axes.titlecolor": INK, "xtick.color": MUTED,
                     "ytick.color": INK, "figure.facecolor": "white", "axes.facecolor": "white",
                     "savefig.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False})


def heading(fig, title, sub):
    fig.text(.045, .945, title, va="top", fontsize=26, weight="bold")
    fig.text(.045, .852, sub, va="top", fontsize=15, color=MUTED)


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.set_dpi(200)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # Keep visible titles, tick labels, and annotations inside the slide.
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text():
            continue
        box = t.get_window_extent(renderer)
        if box.width and box.height and (box.x0 < -2 or box.y0 < -2 or
                box.x1 > fig.bbox.width+2 or box.y1 > fig.bbox.height+2):
            raise ValueError(f"Label outside {name}: {t.get_text()}")
    path = FIG / name
    fig.savefig(path, dpi=200, facecolor="white", transparent=False)
    plt.close(fig)
    with Image.open(path) as im:
        im.verify()
    with Image.open(path) as im:
        assert min(im.size) >= 1000 and all(abs(d-200) < .1 for d in im.info["dpi"])
        assert im.convert("RGB").getpixel((0,0)) == (255,255,255)
    print("Saved", name, flush=True)


def bar_panels(title, subtitle, names, colors, panels, raw_line=False):
    fig, axs = plt.subplots(1,2,figsize=(13.5,6.5), sharey=True)
    fig.subplots_adjust(left=.195,right=.975,bottom=.13,top=.715,wspace=.23)
    heading(fig,title,subtitle)
    y = np.arange(len(names))
    for ax, (label, values, decimals) in zip(axs, panels):
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#dfe6e9",linewidth=.8)
        ax.barh(y,values,color=colors,height=.57,zorder=2)
        if raw_line:
            ax.axvline(values[0], color=PALETTE["raw"], ls=(0,(4,3)), lw=1.6,zorder=3)
        for j, value in enumerate(values):
            ax.annotate(f"{value:.{decimals}f}", (value,j), xytext=(6,0),textcoords="offset points",
                        va="center",fontsize=14,weight="bold",color=INK,
                        bbox=dict(facecolor="white",edgecolor="none",pad=.5))
        ax.set_xlim(0,max(values)*1.26)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_xticks([v for v in ax.get_xticks() if 0 <= v <= ax.get_xlim()[1]])
        ax.set_title(label,loc="left",weight="bold",fontsize=17,pad=12)
        ax.spines[["left","bottom"]].set_visible(False)
        ax.tick_params(axis="both",length=0,pad=6)
        ax.set_yticks(y,names)
    axs[0].set_ylim(len(names)-.5,-.5)
    return fig


def charts():
    with (SH/"scores.csv").open(newline="") as fh:
        rows = {(r["set"],r["label"]):r for r in csv.DictReader(fh)}
    labels = ["baseline_none","A_none","A_rician","C_p2s_ols","C_p2s_mlp_relu"]
    names = ["Raw","MP-PCA","MP-PCA + floor\nsubtraction","Patch2Self","MLP-ReLU"]
    colors = [PALETTE[k] for k in ("raw","mp","floor","p2s","mlp")]
    def metrics(col):
        return [float(rows["snr20",method][col]) for method in labels]
    score = bar_panels("Cleaner images ≠ better f",
                       "Synthetic SNR 20  ·  Lower is better on both axes  ·  Dashed lines mark the raw baseline",
                       names,colors,[("Median absolute relative f error (%)",metrics("f_medAbsErr%"),1),
                                     ("Low-b NRMSE (b ≤ 200 s/mm²)",metrics("nrmse_lowb"),3)],raw_line=True)
    save(score,"01_snr20_scoreboard.png")

    fig, ax = plt.subplots(figsize=(12,6.5))
    fig.subplots_adjust(left=.115,right=.955,top=.685,bottom=.16)
    heading(fig,"Never correct twice",
            "Signed median f bias  ·  Both MP-PCA variants use the shared scorer’s Rician likelihood")
    x = np.arange(2)
    for method,offset,label,col in [("A_none",-.17,"MP-PCA",PALETTE["mp"]),
                                    ("A_rician",.17,"MP-PCA + floor subtraction",PALETTE["floor"])]:
        vals = [float(rows[s,method]["f_bias%"]) for s in ("snr20","snr10")]
        ax.bar(x+offset,vals,.29,color=col,label=label,zorder=3)
        for pos,v in zip(x+offset,vals):
            ax.text(pos,v-1.0,f"{v:.1f}%",ha="center",va="top",weight="bold",fontsize=16)
    ax.set_ylim(-36,1.7)
    ax.set_yticks([-30,-20,-10,0])
    ax.set_xticks(x,["SNR 20","SNR 10"],fontsize=16)
    ax.set_ylabel("Median relative f bias (%)",fontsize=15)
    ax.axhline(0,color=INK,lw=1)
    ax.grid(axis="y",color="#dfe6e9")
    ax.spines[["left","bottom"]].set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.legend(loc="lower left",frameon=False,fontsize=13)
    save(fig,"02_floor_subtraction_bias.png")

    motion = bar_panels("Registration improves fit residuals, not f",
                        "Motion at SNR 20  ·  Same 256 voxels and 36 b/TE combinations across all stages",
                        ["Raw","MP-PCA","MP-PCA + registration\nand rejection"],
                        [PALETTE[k] for k in ("raw","mp","reg")],
                        [("Median absolute relative f error (%)",[10.995964,7.535584,7.746349],2),
                         ("Median two-compartment RSS",[.04198098,.01366407,.00557077],4)])
    save(motion,"05_motion_check.png")


def slice_data():
    # Read the organiser geometry and ordering from the shared loader.
    data, g, mask3, affine, _ = core.load()
    roi = _roi(mask3, margin=4)
    assert roi[2].start <= Z < roi[2].stop
    slab = (*roi[:2], slice(max(roi[2].start, Z-4), min(roi[2].stop, Z+5)))
    center = Z - slab[2].start
    mask = mask3[roi[0],roi[1],Z]
    return data, g, affine, roi[:2], slab, center, mask


def read_synth(name, affine):
    im = nib.load(SH / (name+".nii.gz"))
    assert np.allclose(im.affine, affine)
    return im


def fit_slice(signal, grad, mask, objective):
    da, g = core.prepare(signal[:,:,None,:], grad)
    y = da[:,:,0,:][mask]
    p1 = core.fit_1c(y, g, objective=objective, sigma=.05, n_jobs=2)
    p2 = core.fit_2c_many(y, g, p1, objective=objective, sigma=.05, n_jobs=2)
    assert np.isfinite(p1).all() and np.isfinite(p2).all()
    return p1, p2


def paint(ax, a, **kwargs):
    im = ax.imshow(a.T, interpolation="nearest", origin="lower", **kwargs)
    ax.set_axis_off()
    return im


def map_axes(title, subtitle):
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 6.8))
    fig.subplots_adjust(left=.045, right=.955, top=.68, bottom=.205, wspace=.07)
    heading(fig, title, subtitle)
    return fig, axs


def scale_bar(fig, norm, cmap, label):
    ax = fig.add_axes([.315, .135, .37, .023])
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=ax, orientation="horizontal")
    bar.outline.set_visible(False)
    bar.set_label(label, fontsize=14, labelpad=4)
    bar.ax.tick_params(labelsize=12)
    bar.locator = MaxNLocator(nbins=5)
    bar.update_ticks()


def synthetic():
    real, g, aff, xy, slab, center, mask = slice_data()
    del real
    assert np.allclose(g, np.loadtxt(SH/"grad.txt"), atol=5.1e-5)
    slab_data = np.ascontiguousarray(read_synth("snr20", aff).dataobj[slab], dtype=np.float32)
    # Only patch centers whose 5×5×5 estimates reach z=11 are visited in this slab.
    den = mppca(slab_data, patch_radius=2, return_sigma=False)[:,:,center,:].copy()
    raw = slab_data[:,:,center,:]
    idx = np.flatnonzero((g[:,3] == 1000) & np.isclose(g[:,4], 205.02))[0]
    clean = np.asarray(read_synth("clean", aff).dataobj[(*xy, Z, int(idx))], dtype=np.float32)
    fig, axs = map_axes("High-b signal after MP-PCA",
                        "Synthetic SNR 20  ·  Slice 11  ·  b = 1000 s/mm²  ·  TE = 205.02 ms  ·  First direction")
    frames = [clean, raw[...,idx], den[...,idx]]
    norm = Normalize(0, np.percentile(clean, 99))
    for ax, frame, title, col in zip(axs, frames, ["Clean reference","Noisy SNR 20","MP-PCA"],
                                      [INK, PALETTE["raw"], PALETTE["mp"]]):
        paint(ax, frame, cmap="gray", norm=norm)
        ax.set_title(title, color=col, weight="bold", fontsize=19, pad=12)
    scale_bar(fig, norm, "gray", "Signal (a.u.)")
    save(fig, "03_synthetic_high_b.png")

    truth = np.asarray(read_synth("truth_2c", aff).dataobj[(*xy, Z, 0)])[mask]
    estimates = [truth] + [fit_slice(s, g, mask, "rician")[1][:,0] for s in (raw, den)]
    errors = [np.median(abs(vals-truth)) for vals in estimates]
    fig, axs = map_axes("Placental perfusion fraction on a known-truth slice",
                        "Synthetic SNR 20  ·  Slice 11  ·  Median absolute error in f (fraction units)")
    norm = Normalize(0,.6)
    cmap = plt.get_cmap("viridis").with_extremes(bad="#eff2f3")
    for ax, title, vec, err, col in zip(axs, ["True f","Raw fit","MP-PCA fit"], estimates, errors,
                                         [INK, PALETTE["raw"], PALETTE["mp"]]):
        plane = np.full(mask.shape, np.nan)
        plane[mask] = vec
        paint(ax, plane, cmap=cmap, norm=norm)
        label = title if title == "True f" else f"{title}  ·  {err:.3f}"
        ax.set_title(label, weight="bold", fontsize=19, color=col, pad=12)
    scale_bar(fig, norm, cmap, "Perfusion fraction f")
    save(fig, "04_synthetic_f_maps.png")
    print(f"Slice median absolute f errors: raw {errors[1]:.4f}, MP-PCA {errors[2]:.4f}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["synthetic","charts"])
    mode = cli.parse_args().mode
    if mode == "synthetic":
        synthetic()
    else:
        charts()
