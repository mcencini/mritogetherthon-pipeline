"""The pipeline overview at the top of the README: every input, every stage, and a real picture of what each writes.

Three bands, read top to bottom:
  Inputs      the two protocols (and how TADRED chose the short one), the phantom, the noise level
  Stages 1-6  sequence -> simulation -> noise -> reconstruction -> denoising -> motion correction
  Stages 7-8  analysis (region labels, signal per region, ADC and f maps) and QC

Matplotlib in the SciencePlots "science" + "no-latex" style (rcParams copied below, so the container needs no
extra package). Runs in the team container, after run_pipeline.sh:
    sh ~/team/run_pipeline.sh
    python3 ~/team/day5/make_pipeline_overview.py [RUN_DIR] [OUT_DIR]
RUN_DIR defaults to ~/data/team05_pipeline_run, OUT_DIR to docs/figures/ of this repository.
Writes pipeline_overview.png and pipeline_overview.pdf. Phantom run only: no scan images.
"""
import json
import os
import sys

import h5py
import ismrmrd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pypulseq as pp
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch

HOME = os.path.expanduser("~")
R = sys.argv[1] if len(sys.argv) > 1 else f"{HOME}/data/team05_pipeline_run"
TEAM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the checkout this script sits in
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(TEAM, "docs", "figures")
PH = f"{HOME}/material/data/phantoms"

# SciencePlots: science.mplstyle + misc/no-latex.mplstyle (https://github.com/garrettj403/SciencePlots)
plt.rcParams.update({
    "xtick.direction": "in", "xtick.major.size": 3, "xtick.major.width": 0.5, "xtick.minor.size": 1.5,
    "xtick.minor.width": 0.5, "xtick.minor.visible": True, "xtick.top": True,
    "ytick.direction": "in", "ytick.major.size": 3, "ytick.major.width": 0.5, "ytick.minor.size": 1.5,
    "ytick.minor.width": 0.5, "ytick.minor.visible": True, "ytick.right": True,
    "axes.linewidth": 0.5, "grid.linewidth": 0.5, "lines.linewidth": 1.0, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
    "text.usetex": False, "font.family": "serif", "font.serif": ["STIXGeneral"],
    "axes.formatter.use_mathtext": True, "mathtext.fontset": "cm",
    "font.size": 11, "axes.labelsize": 10.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
})
BLUE, GREY, DARK = "#0C5DA5", "#9e9e9e", "#474747"   # SciencePlots cycle: blue = b0s / blood / guard only
MONO = "DejaVu Sans Mono"
FW, FH = 17.0, 15.0                                   # figure size, inches


def protocol(path):
    with open(path) as fh:
        rows = [l.split() for l in fh if l.strip() and not l.startswith("#")]
    return np.array([float(r[0]) for r in rows])


def kspace_lines(path):
    """First volume of an .mrd file: complex signal of the first coil, one row per acquired line."""
    d = ismrmrd.Dataset(path, "dataset", False)
    out = []
    for i in range(d.number_of_acquisitions()):
        a = d.read_acquisition(i)
        if a.idx.repetition == 0:
            x = np.asarray(a.data)
            out.append(x.reshape(-1, x.shape[-1])[0])
    d.close()
    return np.array(out)


def nii(path):
    return nib.load(path).get_fdata()[:, :, 0]


def crop(m):
    ys, xs = np.nonzero(m > 0.1 * m.max())
    c0, c1 = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    h = int(max(np.ptp(ys), np.ptp(xs)) * 0.6) + 2
    return slice(max(c0 - h, 0), c0 + h), slice(max(c1 - h, 0), c1 + h)


def bare(ax):
    ax.set_xticks([]), ax.set_yticks([])
    ax.minorticks_off()


def tag(ax, s, color="white", loc="bl", size=9.5):
    x, ha = (0.04, "left") if loc[1] == "l" else (0.96, "right")
    y, va = (0.05, "bottom") if loc[0] == "b" else (0.95, "top")
    ax.text(x, y, s, transform=ax.transAxes, color=color, fontsize=size, ha=ha, va=va)


def timing():
    t = {}
    if os.path.exists(f"{R}/timing.log"):
        with open(f"{R}/timing.log") as fh:
            for line in fh:
                p = line.split()
                if len(p) >= 3 and p[2] == "s":
                    t[p[0]] = float(p[1])
    return t


def fmt(s):
    return "" if not s else (f"{s / 60:.1f} min" if s >= 90 else f"{s:.1f} s")


def arrow(fig, pts, dashed=False, color="black"):
    """Orthogonal connector through figure-fraction points; arrowhead on the last segment."""
    ls = (0, (4, 3)) if dashed else "-"
    for p, q in zip(pts[:-2], pts[1:-1]):
        fig.add_artist(Line2D([p[0], q[0]], [p[1], q[1]], transform=fig.transFigure, color=color, lw=0.7, ls=ls))
    fig.add_artist(ConnectionPatch(pts[-2], pts[-1], "figure fraction", "figure fraction", arrowstyle="-|>",
                                   mutation_scale=10, lw=0.7, color=color, ls=ls))


def main():
    b = np.loadtxt(f"{R}/bvals").ravel()
    tm = timing()
    fp = f"{TEAM}/day1/sequence/protocol_full.txt"
    full = protocol(fp) if os.path.exists(fp) else None
    short = protocol(f"{TEAM}/day1/sequence/protocol.txt")
    bmax_all = max(full.max() if full is not None else 0, short.max(), 1)

    fig = plt.figure(figsize=(FW, FH))
    n, gap, left, right = 7, 0.04, 0.02, 0.985       # 7 columns; column 0 holds protocol_full / run box
    w = (right - left - gap * (n - 1)) / n
    xs = left + np.arange(n) * (w + gap)
    sq = w * FW / FH                                  # square panel height in figure units
    yA, yB, yC = 0.775, 0.515, 0.165                   # panel bottoms of the three bands
    cx = lambda c: xs[c] + w / 2

    def A(c, y, span=1):
        return fig.add_axes([xs[c], y, w * span + gap * (span - 1), sq])

    def band(y, title, sub):
        fig.text(xs[0], y, title, fontsize=15, weight="bold", va="bottom")
        fig.text(xs[0], y - 0.004, sub, fontsize=10.5, color=DARK, va="top", linespacing=1.4)

    band(0.965, "Inputs", "what the pipeline reads")
    band(0.700, "Stages 1–6", "run in order by one\ncommand; each writes\nthe file under it")
    band(0.345, "Stages 7–8", "what comes out, scored\nagainst what the\nphantom must give")

    # ====================== band A: inputs ======================
    if full is not None:                              # the full design, with the b-values TADRED kept
        a0 = A(0, yA)
        keep = np.isin(full, np.unique(short))
        a0.vlines(np.flatnonzero(~keep), 0, full[~keep], color=GREY, lw=1.1)
        a0.vlines(np.flatnonzero(keep), 0, full[keep], color="black", lw=1.1)
        a0.set(xlim=(-1, len(full)), ylim=(0, bmax_all * 1.12))
        a0.set_xlabel("volume", labelpad=1)
        a0.set_ylabel("$b$ (s/mm$^2$)", labelpad=1)
        tag(a0, "kept", "black", "tl")
        a0.text(0.04, 0.84, "dropped", transform=a0.transAxes, fontsize=9.5, va="top", color=GREY)
    a1 = A(1, yA)                                     # the protocol that is run
    b0 = short == 0
    a1.vlines(np.flatnonzero(~b0), 0, short[~b0], color="black", lw=1.1)
    a1.plot(np.flatnonzero(b0), np.full(b0.sum(), bmax_all * 0.045), "^", color=BLUE, ms=5)
    a1.set(xlim=(-1, len(short)), ylim=(0, bmax_all * 1.12))
    a1.set_xlabel("volume", labelpad=1)
    a1.tick_params(labelleft=False)
    tag(a1, f"{b0.sum()} $b$ = 0, spread out", BLUE, "tl")

    a2 = A(2, yA)                                     # phantom spins
    with h5py.File(f"{PH}/outer.phantom") as f:
        xo, yo = f["position/x"][()] * 1e3, f["position/y"][()] * 1e3
    with h5py.File(f"{PH}/ivs.phantom") as f:
        xi, yi = f["position/x"][()] * 1e3, f["position/y"][()] * 1e3
    rng = np.random.default_rng(0)
    for x, y, c in ((xo, yo, GREY), (xi, yi, BLUE)):
        k = rng.choice(len(x), min(len(x), 8000), False)
        a2.scatter(x[k], y[k], s=0.3, color=c, lw=0, rasterized=True)
    a2.set_aspect("equal", adjustable="datalim")
    a2.set_xlabel("$x$ (mm)", labelpad=1)
    a2.tick_params(labelleft=False)
    tag(a2, "static tissue", DARK, "tl")
    a2.text(0.04, 0.84, "blood space (flows)", transform=a2.transAxes, fontsize=9.5, va="top", color=BLUE)

    a3 = A(3, yA)                                     # the noise actually added: raw.mrd - raw_clean.mrd
    clean, noisy = kspace_lines(f"{R}/raw_clean.mrd"), kspace_lines(f"{R}/raw.mrd")
    nz = (noisy - clean).real.ravel()
    sig = float(np.std(nz))
    a3.hist(nz, 60, density=True, color=GREY, lw=0)
    xx = np.linspace(-4 * sig, 4 * sig, 200)
    a3.plot(xx, np.exp(-xx ** 2 / (2 * sig ** 2)) / (sig * np.sqrt(2 * np.pi)), color="black", lw=1)
    a3.set_xlabel("added noise, real part", labelpad=1)
    a3.set_yticks([])
    a3.minorticks_off()
    tag(a3, f"$\\sigma$ = {sig:.0f}", "black", "tr")
    tag(a3, "Gaussian", "black", "tl")

    inputs = [
        (0, "protocol_full.txt", f"{len(full) if full is not None else 0} volumes, 16 $b$-values"),
        (1, "protocol.txt", f"{len(short)} volumes ({(~b0).sum()} + {b0.sum()} at $b$ = 0)"),
        (2, "ivs + outer.phantom", f"{(len(xo) + len(xi)) / 1000:.0f}k spins, ~/material"),
        (3, "NOISE_SIGMA", "complex noise in k-space"),
    ]
    for c, name, what in inputs:
        if c == 0 and full is None:
            continue
        fig.text(cx(c), yA + sq + 0.042, name, ha="center", fontsize=10.5, family=MONO)
        fig.text(cx(c), yA + sq + 0.014, what, ha="center", fontsize=10.5, color=DARK)
    ym = yA + sq / 2
    if full is not None:                              # protocol_full -> TADRED -> protocol.txt
        arrow(fig, [(xs[0] + w + 0.004, ym), (xs[1] - 0.004, ym)])
        fig.text(xs[1] - gap / 2, ym + 0.01, "TADRED", ha="center", fontsize=9)
    # how to read the phantom, in the free space of band A
    note = fig.add_axes([xs[4], yA, w * 3 + gap * 2, sq])
    note.axis("off")
    note.text(0.0, 1.0,
              "\n\n"
              "The organisers' phantom has relaxation and maternal blood flow,\n"
              "but no diffusion. So the right answers are known:\n\n"
              "  •  static tissue: signal must not change with $b$, $S(b)/S(0) = 1$, ADC $= 0$\n"
              "  •  blood space: any drop with $b$ comes from the flow alone\n\n"
              "TADRED (Day 1, 5,000 simulated voxels) picked the 8 $b$-values that fit\n"
              "IVIM best; 4 spread $b$ = 0 make a steady reference (problems 2 + 6).\n"
              "Each input arrow points to the stage that reads it.",
              transform=note.transAxes, va="top", fontsize=10.5, linespacing=1.45)
    note.text(0.0, 1.0, "How to read the results", transform=note.transAxes, va="top", fontsize=13,
              weight="bold")

    # ====================== band B: stages 1-6 ======================
    s1 = A(1, yB)                                     # 1 sequence: pulse diagram of one b = max volume
    seq = pp.Sequence()
    seq.read(f"{R}/sequence.seq")
    wave, t_ex, _t_ref, t_adc, _ = seq.waveforms_and_times(append_RF=True)
    n_adc = len(t_adc) // len(b)
    v = int(np.flatnonzero(b == b.max())[0])
    t1 = t_adc[(v + 1) * n_adc - 1] + 2e-3
    t0 = max(t for t in np.ravel(t_ex) if t < t_adc[v * n_adc]) - 2e-3
    chans = [("RF", wave[3], True), ("$G_x$", wave[0], False), ("$G_y$", wave[1], False),
             ("$G_z$", wave[2], False)]
    span = (t1 - t0) * 1e3
    for i, (nm, wv, rf) in enumerate(chans):
        tt = np.real(wv[0])
        aa = np.abs(wv[1]) if rf else np.real(wv[1])
        m = (tt >= t0) & (tt <= t1)
        sc = np.abs(aa[m]).max() if m.any() and np.abs(aa[m]).max() > 0 else 1.0
        off = len(chans) - i
        s1.plot((tt[m] - t0) * 1e3, off + 0.42 * aa[m] / sc, color="black", lw=0.5)
        s1.text(-0.03 * span, off, nm, fontsize=10, va="center", ha="right")
    ta = (t_adc[v * n_adc:(v + 1) * n_adc] - t0) * 1e3
    s1.axvspan(ta.min(), ta.max(), ymin=0.0, ymax=0.07, color=GREY, lw=0)
    s1.text(ta.min(), 0.62, "readout", fontsize=9, color=DARK)
    s1.set(ylim=(0.35, len(chans) + 0.65), xlim=(0, span))
    s1.set_xlabel("time (ms)", labelpad=1)
    s1.tick_params(left=False, right=False, labelleft=False, which="both")
    s1.text(0.97, 0.985, f"$b$ = {b.max():g}", transform=s1.transAxes, fontsize=9.5, va="top", ha="right")

    lo = np.log10(np.abs(clean) + 1e-2 * np.abs(clean).max())   # 2 / 3: k-space without and with noise
    for c, data, t in ((2, clean, "no noise"), (3, noisy, "with noise")):
        ax = A(c, yB)
        ax.imshow(np.log10(np.abs(data) + 1e-2 * np.abs(clean).max()), cmap="gray", aspect="auto",
                  vmin=lo.min(), vmax=lo.max(), interpolation="nearest")
        bare(ax)
        tag(ax, f"$k$-space of volume 1, {t}")

    rec, den = nii(f"{R}/recon/dwi.nii.gz"), nii(f"{R}/denoised/dwi.nii.gz")   # 4 / 5: same image, same window
    cs = crop(rec[..., b == 0].mean(-1))
    kb = int(np.flatnonzero(b == b.max())[0])
    vmax = np.percentile(rec[cs][..., kb], 99.5)
    for c, im in ((4, rec), (5, den)):
        ax = A(c, yB)
        ax.imshow(np.rot90(im[cs][..., kb]), cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
        bare(ax)
        tag(ax, f"$b$ = {b.max():g}, volume {kb}")

    s6 = A(6, yB)                                     # 6: largest shift registration finds vs the still guard
    t = np.load(f"{R}/post/transforms.npz")
    vox = float(abs(nib.load(f"{R}/recon/dwi.nii.gz").affine[0, 0]))
    d95 = t["d95_found"] if "d95_found" in t.files else np.zeros(len(b))
    still = bool(t["still"]) if "still" in t.files else False
    guard = 0.25 * vox
    s6.vlines(np.arange(len(d95)), 0, d95, color=DARK, lw=1.6)
    s6.axhline(guard, color=BLUE, lw=1, ls="--")
    s6.text(len(d95) - 0.5, guard * 0.97, f"guard {guard:.2f} mm", color=BLUE, ha="right", va="top", fontsize=9)
    s6.set(ylim=(0, guard * 1.6), xlim=(-1, len(d95)))
    s6.set_xlabel("volume", labelpad=1)
    s6.set_ylabel("shift found (mm)", labelpad=2)
    s6.yaxis.set_label_position("right")
    s6.tick_params(labelleft=False, labelright=True)
    s6.text(0.04, 0.97, ("all below the guard:\nstill, copied as is" if still else
                         "above the guard:\nvolumes resampled"), transform=s6.transAxes, fontsize=9.5, va="top")

    stagesB = [
        (1, "Sequence", "sequence.seq", ["Pulseq DW spin-echo EPI", f"{len(b)} volumes, TE 44 ms"],
         fmt(tm.get("sequence"))),
        (2, "Simulation", "raw_clean.mrd", ["KomaMRI Bloch simulation", "of the phantom, no noise"],
         fmt(tm.get("simulation"))),
        (3, "Noise", "raw.mrd", ["complex Gaussian noise added", "to k-space, SNR ≈ 25 at $b$ = 0"],
         fmt(tm.get("noise"))),
        (4, "Reconstruction", "recon/dwi.nii.gz", ["2D FFT of every volume,", "magnitude images"],
         fmt(tm.get("reconstruction"))),
        (5, "Denoising", "denoised/dwi.nii.gz", ["PCA over all volumes at once,", "before motion correction"],
         fmt(tm.get("denoising"))),
        (6, "Motion correction", "post/dwi.nii.gz", ["register every volume to $b$ = 0;", "still data kept as is"],
         fmt(tm.get("postprocessing"))),
    ]
    for c, name, file, what, sec in stagesB:
        fig.text(cx(c), yB + sq + 0.018, f"({c})  {name}", ha="center", va="bottom", fontsize=13, weight="bold")
        fig.text(cx(c), yB - 0.04, file, ha="center", va="top", fontsize=10.5, family=MONO)
        for k, line in enumerate(what):
            fig.text(cx(c), yB - 0.06 - 0.017 * k, line, ha="center", va="top", fontsize=10.5)
        if sec:
            fig.text(cx(c), yB - 0.098, sec, ha="center", va="top", fontsize=10, color=DARK)
    for c in range(1, 6):                             # stage to stage
        arrow(fig, [(xs[c] + w + 0.004, yB + sq / 2), (xs[c + 1] - 0.004, yB + sq / 2)])
    for c in (1, 2, 3):                               # input to the stage that reads it
        arrow(fig, [(cx(c), yA - 0.04), (cx(c), yB + sq + 0.035)])

    # run box in column 0 of band B
    total = sum(tm.values())
    box = A(0, yB)
    bare(box)
    for sp in box.spines.values():
        sp.set_visible(False)
    box.text(0.0, 1.0, "Run it", transform=box.transAxes, fontsize=13, weight="bold", va="top")
    box.text(0.0, 0.84, "sh team/run_pipeline.sh", transform=box.transAxes, fontsize=9, va="top", family=MONO)
    box.text(0.0, 0.72, "no arguments; writes\n~/data/team05_pipeline_run\n\nDIFFUSION=m2: optional\nflow-compensated run (P1)",
             transform=box.transAxes, fontsize=10, va="top", linespacing=1.4)
    if total:
        box.text(0.0, 0.08, f"{len(b)} volumes\n{total / 60:.1f} min end to end\n"
                 f"simulation: {100 * tm.get('simulation', 0) / total:.0f} % of it", transform=box.transAxes,
                 fontsize=10.5, va="top", linespacing=1.45)

    # ====================== band C: stages 7-8 ======================
    lab = np.asarray(nib.load(f"{R}/labels.nii.gz").dataobj)[:, :, 0]
    c0 = A(1, yC)                                     # labels from the spin positions
    rgb = np.ones(lab[cs].shape + (3,))
    for v_, c in ((1, (0.62, 0.62, 0.62)), (2, (0.047, 0.365, 0.647)), (3, (0.86, 0.86, 0.86))):
        rgb[lab[cs] == v_] = c
    c0.imshow(np.rot90(rgb), interpolation="nearest")
    bare(c0)
    tag(c0, "static", DARK, "tl")
    tag(c0, "blood", BLUE, "tr")
    tag(c0, "edge (mixed)", DARK, "bl")

    c1 = A(2, yC)                                     # mean signal vs b per region
    post = nii(f"{R}/post/dwi.nii.gz")
    bp = np.loadtxt(f"{R}/post/bvals").ravel()
    bu = np.unique(bp)
    curves = {}
    for v_, c in ((1, DARK), (2, BLUE)):
        sel = lab == v_
        curves[v_] = np.array([post[sel][:, bp == x].mean() for x in bu]) / post[sel][:, bp == 0].mean()
        c1.plot(bu, curves[v_], "o-", color=c, ms=3.5, lw=1)
    c1.axhline(1, color=GREY, lw=0.8, ls="--")
    j = len(bu) // 2
    c1.text(bu[j], curves[1][j] - 0.012, "static", color=DARK, fontsize=9.5, ha="center", va="top")
    c1.text(bu[j], curves[2][j] + 0.012, "blood", color=BLUE, fontsize=9.5, ha="center", va="bottom")
    c1.text(bu[-1], 1.0 - 0.006, "target", color=GREY, fontsize=9, ha="right", va="top")
    c1.set_xlabel("$b$ (s/mm$^2$)", labelpad=1)
    c1.set_ylabel("$S(b)\\,/\\,S(0)$", labelpad=2)
    c1.yaxis.set_label_position("right")
    c1.tick_params(labelleft=False, labelright=True)

    adc = np.nan_to_num(nii(f"{R}/analysis/adc.nii.gz"), nan=0.0) * 1e3
    f = np.nan_to_num(nii(f"{R}/analysis/f.nii.gz"), nan=0.0)
    for c, img, lo_, hi_, lab_ in ((3, adc, -0.3, 0.3, "ADC ($\\times 10^{-3}$ mm$^2$/s)"),
                                   (4, f, -0.25, 0.25, "$f$")):
        ax = A(c, yC)
        im = ax.imshow(np.rot90(img[cs]), cmap="gray", vmin=lo_, vmax=hi_, interpolation="nearest")
        bare(ax)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cb.ax.tick_params(labelsize=8.5)
        cb.outline.set_linewidth(0.5)
        tag(ax, lab_)
    met = {}
    with open(f"{R}/analysis/metrics.json") as fh:
        met = json.load(fh)

    q = A(5, yC, span=2)                              # QC table
    bare(q)
    qc = {}
    if os.path.exists(f"{R}/analysis/qc.json"):
        with open(f"{R}/analysis/qc.json") as fh:
            qc = json.load(fh)
        qc = qc.get("checks", qc)
    word = {"pass": "pass", "flag": "FLAG", "not_applicable": "n/a", "missing": "MISSING"}
    rows = list(qc.items())
    q.text(0.04, 0.95, "check", transform=q.transAxes, fontsize=10, va="top", color=DARK)
    q.text(0.38, 0.95, "value", transform=q.transAxes, fontsize=10, va="top", color=DARK)
    q.text(0.60, 0.95, "limit", transform=q.transAxes, fontsize=10, va="top", color=DARK)
    q.text(0.96, 0.95, "status", transform=q.transAxes, fontsize=10, va="top", ha="right", color=DARK)
    q.plot([0.04, 0.96], [0.86, 0.86], transform=q.transAxes, color="black", lw=0.5)
    for i, (k_, c_) in enumerate(rows):
        y_ = 0.79 - i * 0.105
        st = c_.get("status", "")
        val, lim = c_.get("value"), c_.get("limit")
        q.text(0.04, y_, k_.replace("_", " "), transform=q.transAxes, fontsize=10.5, va="center")
        q.text(0.38, y_, "" if val is None else f"{val:.3g}", transform=q.transAxes, fontsize=10, va="center",
               family=MONO)
        q.text(0.60, y_, "" if lim is None else (f"{lim[0]:g}–{lim[1]:g}" if isinstance(lim, list) else f"{lim:g}"),
               transform=q.transAxes, fontsize=10, va="center", family=MONO)
        q.text(0.96, y_, word.get(st, st), transform=q.transAxes, fontsize=10.5, va="center", ha="right",
               color=BLUE if st in ("flag", "missing") else "black",
               weight="bold" if st in ("flag", "missing") else "normal")
    if not rows:
        q.text(0.5, 0.5, "no qc.json in this run", transform=q.transAxes, ha="center", va="center")

    stagesC = [
        (1, "Region labels", "labels.nii.gz", ["phantom_labels.py, from the same", "spin positions; scoring only"],
         fmt(tm.get("labels"))),
        (2, "Signal per region", "metrics.json", [f"static S(b)/S(0) max deviation",
                                                  f"{met.get('static_signal_ratio_max_deviation', float('nan')):.3f}"
                                                  " (target 0)"], ""),
        (3, "ADC map", "analysis/adc.nii.gz", [f"static median {met.get('static_adc_median', 0) * 1e5:.1f}"
                                               " $\\times 10^{-5}$ mm$^2$/s", f"check passes: {met.get('static_adc_ok')}"],
         fmt(tm.get("analysis"))),
        (4, "$f$ map", "analysis/f.nii.gz", ["IVIM perfusion fraction,", "also writes d.nii.gz"], ""),
    ]
    for c, name, file, what, sec in stagesC:
        fig.text(cx(c), yC + sq + 0.014, name, ha="center", va="bottom", fontsize=11.5, weight="bold")
        fig.text(cx(c), yC - 0.042, file, ha="center", va="top", fontsize=10, family=MONO)
        for k, line in enumerate(what):
            fig.text(cx(c), yC - 0.062 - 0.016 * k, line, ha="center", va="top", fontsize=10)
    # stage headers spanning their panels
    fig.text((xs[1] + xs[4] + w) / 2, yC + sq + 0.045, "(7)  Analysis", ha="center", fontsize=13, weight="bold")
    fig.add_artist(Line2D([xs[1], xs[4] + w], [yC + sq + 0.04] * 2, transform=fig.transFigure, color="black",
                          lw=0.5))
    qx = (xs[5] + xs[6] + w) / 2
    fig.text(qx, yC + sq + 0.045, "(8)  QC", ha="center", fontsize=13, weight="bold")
    fig.add_artist(Line2D([xs[5], xs[6] + w], [yC + sq + 0.04] * 2, transform=fig.transFigure, color="black",
                          lw=0.5))
    fig.text(qx, yC + sq + 0.014, "analysis/qc.json, also inside metrics.json", ha="center", va="bottom",
             fontsize=10, family=MONO)
    fig.text(qx, yC - 0.042, f"7 checks; flags a bad run but never stops it ({fmt(tm.get('qc')) or '–'})",
             ha="center", va="top", fontsize=10)

    # post/ (end of stage 6) -> analysis: down from motion correction, left along a free lane, down into band C
    lane = yB - 0.135
    hx = (xs[1] + xs[4] + w) / 2
    arrow(fig, [(cx(6), yB - 0.115), (cx(6), lane), (hx, lane), (hx, yC + sq + 0.068)])
    fig.text((hx + cx(6)) / 2, lane - 0.004, "post/dwi.nii.gz  →  analysis", ha="center", va="top", fontsize=10,
             family=MONO)
    arrow(fig, [(xs[1] + w + 0.004, yC + sq / 2), (xs[2] - 0.004, yC + sq / 2)], dashed=True, color=BLUE)

    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"pipeline_overview.{ext}"), dpi=200)
    print(json.dumps({"timing": tm, "still": still, "max_shift_mm": float(np.max(d95)), "noise_sigma": sig,
                      "qc": {k: v.get("status") for k, v in qc.items()}}))


if __name__ == "__main__":
    main()
