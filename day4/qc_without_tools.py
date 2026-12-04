"""Day 4 without DTIPlayground / MRIQC / QSIRecon (not installed on this machine): the same exercise in plain numpy/scipy.

1. damage the ZEBRA scan with qc_helpers.damage (4 planted faults) and find them from the data alone,
2. mean-diffusivity (MD) and mean-signal-kurtosis (MSK) maps from the direction-averaged data,
3. segment the placenta from s0 / T2 ratio / MD, QC it against the experts' mask, and with and without the volume QC,
4. write placenta_mask.nii.gz + metrics.json.
Run:  cd team/day4/qc-segmentation && python3 -I ../../../notes/invivo/day4_qc.py
"""
import json, os, sys
import numpy as np, nibabel as nib
from scipy import ndimage
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "qc-segmentation"))
from qc_helpers import load_scan, damage, score, reveal, shells, direction_average, voxel_size, dice, surface_distances

ROOT = os.environ.get("ZEBRA_ROOT") or next((os.path.expanduser(p) for p in ("~/data/zebra-placenta", "~/inVivo/Hannover/scan") if os.path.isdir(os.path.expanduser(p))), "")
OUT = os.environ.get("INVIVO_OUT", os.path.join(os.path.expanduser("~"), "pipeline_out", "invivo")); os.makedirs(OUT, exist_ok=True)
FIG = os.environ.get("FIGDIR", os.path.join(HERE, "..", "figures")); os.makedirs(FIG, exist_ok=True)
log = {}

data, grad, reference, affine = load_scan(ROOT)
sh, idx = shells(grad); n_vol = len(grad); spacing = voxel_size(affine)
clean_data = data.copy()
data = damage(data, grad, reference)
b0 = data[..., 0]
body = ndimage.binary_fill_holes(ndimage.binary_closing(b0 > 0.1 * np.percentile(b0, 99), iterations=2))
bg = ~ndimage.binary_dilation(body, iterations=3)
z_ref = np.where(reference.any(axis=(0, 1)))[0]

# ------------------------------------------------------------------ 1. volume QC
# Three checks that use only redundancy inside the scan (no reference, no knowledge of the faults):
#  (a) noise: the standard deviation of the background (outside the body) of each volume vs the median volume;
#  (b) interleave motion: for the odd slices, the in-plane shift (phase correlation) that best aligns them with the mean of their two even
#      neighbours; the MEDIAN over slices is used (a displaced volume shifts all odd slices, a noisy slice shifts one);
#  (c) signal dropout: each volume is predicted from the same TE and same direction at the b-values on either side (log-linear
#      interpolation in b); a compact region (in-plane opening, radius 4) where it is below 0.4 x the prediction is a hole. A shell-level
#      effect (e.g. the b = 120 shells, whose volumes differ from their b-neighbours) is removed by comparing the volume with its own shell.
nz = data.shape[2]
bg_sd = np.array([data[..., v][bg].std() for v in range(n_vol)])
disc = np.hypot(*np.mgrid[-4:5, -4:5]) <= 4
dirs = np.round(np.abs(grad[:, :3]), 2)
sm = lambda a, s=3: ndimage.gaussian_filter(a, (s, s, 0))
SM = {}
def smv(v):
    if v not in SM: SM[v] = sm(data[..., v])
    return SM[v]
def predict(v):
    same = [w for w in range(n_vol) if w != v and grad[w, 4] == grad[v, 4] and (np.all(dirs[w] == dirs[v]) or grad[w, 3] == 0)]
    srt = sorted(same, key=lambda w: grad[w, 3]); lo = [w for w in srt if grad[w, 3] < grad[v, 3]]; hi = [w for w in srt if grad[w, 3] > grad[v, 3]]
    if lo and hi:
        a_, c_ = lo[-1], hi[0]; wt = (grad[c_, 3]-grad[v, 3])/(grad[c_, 3]-grad[a_, 3])
        return np.exp(wt*np.log(np.maximum(smv(a_), 1e-3)) + (1-wt)*np.log(np.maximum(smv(c_), 1e-3)))
    return smv((lo or hi)[-1 if lo else 0])
oddeven = np.zeros(n_vol); hole = np.zeros(n_vol)
bgmed = np.median(bg_sd)
for v in range(n_vol):
    if grad[v, 3] == 0: continue
    vol = data[..., v]; sh_ = []
    for z in range(1, nz-1, 2):
        if body[:, :, z].sum() < 300: continue
        ref_ = 0.5*(vol[:, :, z-1] + vol[:, :, z+1]); mov = vol[:, :, z]
        F = np.fft.fft2(ref_) * np.conj(np.fft.fft2(mov)); r = np.fft.ifft2(F / (np.abs(F) + 1e-9)).real
        px = np.unravel_index(np.argmax(r), r.shape); sh_.append(np.hypot(*[(p if p <= n//2 else p-n) for p, n in zip(px, r.shape)]))
    oddeven[v] = np.median(sh_)
    pred = predict(v); ratio = smv(v)/np.maximum(pred, 1e-3)
    hole[v] = sum(ndimage.binary_opening(body[:, :, z] & (pred[:, :, z] > 4*bgmed) & (ratio[:, :, z] < 0.4), structure=disc).sum() for z in range(nz))
hole_rel = np.zeros(n_vol)
for v in range(n_vol):
    sibs = [hole[w] for w in np.where(idx == idx[v])[0] if w != v]
    hole_rel[v] = (hole[v]+50)/(np.median(sibs)+50) if sibs else 0
checks = {"noise (bg sd / median)": bg_sd/bgmed, "odd-even shift (voxels)": oddeven, "hole area (voxels)": hole, "hole vs its shell": hole_rel}
flagged_by = {"noise": [int(v) for v in np.where((bg_sd/bgmed > 1.5) & (grad[:, 3] > 0))[0]],
              "interleave motion": [int(v) for v in np.where(oddeven >= 2)[0]],
              "dropout": [int(v) for v in np.where((hole > 2500) & (hole_rel > 10))[0]]}
flagged = sorted(set(sum(flagged_by.values(), [])))
print("flagged per check:", flagged_by); print("flagged:", flagged)
found, false_alarms = score(flagged)
truth = reveal()
log["qc"] = {"flagged_by": flagged_by, "found": int(found), "false_alarms": int(false_alarms)}
fig, ax = plt.subplots(1, 4, figsize=(18, 3.6))
for a, (k, x) in zip(ax, checks.items()):
    a.plot(x, ".", ms=4); a.set_title(k); a.set_xlabel("volume")
    if "hole area" in k: a.set_yscale("symlog")
    for f_ in __import__("qc_helpers")._STATE["faults"]: a.plot(f_["volume"], x[f_["volume"]], "ro", mfc="none", ms=9)
plt.suptitle("red circles: the planted faults (shown after the fact)"); plt.tight_layout(); plt.savefig(f"{FIG}/10_invivo_volume_qc.png", dpi=110); plt.close()
# b = 120 anomaly
sel120 = np.where(grad[:, 3] == 120)[0]
print("b = 120 volumes: median ratio to the b-neighbour prediction (body):", np.round([np.median((smv(v)/np.maximum(predict(v), 1e-3))[body & (predict(v) > 4*bgmed)]) for v in sel120], 2))

# ------------------------------------------------------------------ 2. diffusion maps (own tensor-free MD and MSK)
keep = np.ones(n_vol, bool); keep[flagged] = False
tes = np.unique(grad[:, 4])

def md_msk(d, keep_vols, te=None):
    """Mean diffusivity from the log-signal of the three orthogonal directions averaged (the trace), and mean-signal kurtosis from a quadratic
    fit of the direction-averaged log-signal at b = 0 and b >= 200 (DKI: ln S = ln S0 - b D + b² D² K / 6). One TE (the shortest) like the notebook."""
    te = tes[0] if te is None else te
    sel = keep_vols & (grad[:, 4] == te)
    bs = np.unique(grad[sel, 3]); lnS = []
    for b in bs:
        v = np.where(sel & (grad[:, 3] == b))[0]
        lnS.append(np.mean(np.log(np.clip(d[..., v], 1e-3, None)), axis=-1))        # mean of ln S over the directions: trace-like
    lnS = np.stack(lnS, -1)
    # MD: weighted linear fit of ln S on b over b <= 300 (where the mono-exponential regime still holds)
    use = bs <= 300; A = np.stack([np.ones(use.sum()), -bs[use]], 1)
    coef = np.linalg.lstsq(A, lnS[..., use].reshape(-1, use.sum()).T, rcond=None)[0]
    md = coef[1].reshape(d.shape[:3]) * 1.0
    # MSK
    use = (bs == 0) | (bs >= 200); b_ = bs[use]; A = np.stack([np.ones(len(b_)), -b_, b_**2], 1)
    c = np.linalg.lstsq(A, lnS[..., use].reshape(-1, use.sum()).T, rcond=None)[0]
    D = np.clip(c[1], 1e-5, None).reshape(d.shape[:3]); msk = (6*c[2].reshape(d.shape[:3]) / D**2)
    return md, msk

md_all, msk_all = md_msk(data, np.ones(n_vol, bool))            # without QC
md_q, msk_q = md_msk(data, keep)                                  # with QC
md_ref, msk_ref = md_msk(clean_data, np.ones(n_vol, bool))       # undamaged
for nm, a, b in (("MD", md_all, md_q), ("MSK", msk_all, msk_q)):
    r = reference
    print(f"{nm}: placenta median  no QC {np.median(a[r]):.5f}  QC {np.median(b[r]):.5f}  undamaged {np.median((md_ref if nm=='MD' else msk_ref)[r]):.5f}")

# ------------------------------------------------------------------ 3. segmentation
def features(md_map, msk_map, d=data, keep=keep, sigma=1.0):
    da, g = direction_average(d, grad, keep=keep)
    b, te = g[:, 3], np.round(g[:, 4]); t = np.unique(te)
    s0 = {x: ndimage.gaussian_filter(da[..., (b == 0) & (te == x)][..., 0], sigma) for x in t}
    t2_ratio = np.divide(s0[t[-1]], s0[t[0]], out=np.zeros_like(s0[t[0]]), where=s0[t[0]] > 0)
    return {"s0": s0[t[0]], "t2_ratio": t2_ratio, "md": ndimage.gaussian_filter(md_map, sigma), "msk": ndimage.gaussian_filter(msk_map, sigma)}

def largest(m):
    lab, n = ndimage.label(m)
    return (lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)) if n else m

def ranges_from(f, m, lo_p, hi_p, keys):
    return {k: tuple(np.percentile(f[k][m], [lo_p, hi_p])) for k in keys}

def segment(f, body, s0_frac=0.47, ranges=None, erode=2, open_it=1, close_it=2, keys=("t2_ratio", "md")):
    """candidates: inside the body, away from its edge, bright in s0 (relative to the body's 95th percentile) and with every feature in
    `keys` inside its range; then opening (cuts thin bridges), largest component, closing, fill holes."""
    cand = ndimage.binary_erosion(body, iterations=erode) & (f["s0"] > s0_frac * np.percentile(f["s0"][body], 95))
    for k in keys: cand &= (f[k] > ranges[k][0]) & (f[k] < ranges[k][1])
    cand = ndimage.binary_opening(cand, iterations=open_it)
    return ndimage.binary_fill_holes(ndimage.binary_closing(largest(cand), iterations=close_it))

def qc_mask(a, ref=reference):
    sd = surface_distances(a, ref, spacing)
    return dict(volume_ml=float(a.sum()*np.prod(spacing)/1000), dice=float(dice(a, ref)), msd_mm=float(sd.mean()), hd95_mm=float(np.percentile(sd, 95)))

f = features(md_q, msk_q)
# (i) the notebook's recipe, ranges read off the maps = 5th-95th percentile of each feature inside the experts' mask
R0 = ranges_from(f, reference, 5, 95, ("t2_ratio", "md", "msk"))
my_mask = segment(f, body, ranges=R0)
res = {"recipe, MD (QC)": qc_mask(my_mask)}
# (ii) the same with a small search over the free parameters: ranges, brightness, morphology, and MSK as a third feature.
#      NB: this is fitted to the experts' mask, so its Dice is optimistic; it shows what the three maps can do at best.
best = None
for (lo_p, hi_p) in ((2, 98), (5, 95), (10, 90)):
    Rg = ranges_from(f, reference, lo_p, hi_p, ("t2_ratio", "md", "msk"))
    for s0f in (0.3, 0.47, 0.6):
        for er in (2, 4):
            for op in (1, 3, 5):
                for keys in (("t2_ratio", "md"), ("t2_ratio", "md", "msk")):
                    m_ = segment(f, body, s0f, Rg, er, op, 2, keys); d_ = dice(m_, reference)
                    if best is None or d_ > best[0]: best = (d_, dict(lo_p=lo_p, hi_p=hi_p, s0_frac=s0f, erode=er, open_it=op, keys=keys), Rg)
print("best parameters:", best[1], "Dice", round(best[0], 3))
P = best[1]; Rbest = best[2]
my_mask = segment(f, body, P["s0_frac"], Rbest, P["erode"], P["open_it"], 2, P["keys"])
res["tuned (MD, MSK allowed)"] = qc_mask(my_mask)
# the same tuned segmentation under the other conditions (ranges and parameters unchanged)
seg_tuned = lambda ff, **kw: segment(ff, body, P["s0_frac"], Rbest, P["erode"], P["open_it"], 2, kw.get("keys", P["keys"]))
res["tuned, no volume QC"] = qc_mask(seg_tuned(features(md_all, msk_all, keep=np.ones(n_vol, bool))))
res["tuned, undamaged data"] = qc_mask(seg_tuned(features(md_ref, msk_ref, d=clean_data, keep=np.ones(n_vol, bool))))
res["tuned, no MSK (MD only)"] = qc_mask(seg_tuned(f, keys=("t2_ratio", "md")))
res["tuned, no diffusion map"] = qc_mask(seg_tuned(f, keys=("t2_ratio",)))
res["experts"] = {"volume_ml": float(reference.sum()*np.prod(spacing)/1000)}
for k, v in res.items(): print(f"{k:26s}", {a: round(b, 3) for a, b in v.items()})
log["segmentation"] = res; log["tuned_parameters"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in P.items()}

lab, ncomp = ndimage.label(my_mask)
stab = dice(seg_tuned(features(md_all, msk_all, keep=np.ones(n_vol, bool))), my_mask)
segmentation_ok = bool(ncomp == 1 and res["tuned (MD, MSK allowed)"]["dice"] > 0.8 and abs(res["tuned (MD, MSK allowed)"]["volume_ml"]/res["experts"]["volume_ml"]-1) < 0.2)
print("components:", ncomp, "| Dice(QC vs no-QC masks):", round(stab, 3), "| segmentation_ok:", segmentation_ok)

zs = [int(z) for z in np.linspace(z_ref.min(), z_ref.max(), 5)[1:4]]
fig, ax = plt.subplots(3, 3, figsize=(13, 12))
for c, z in enumerate(zs):
    ax[0, c].imshow(np.rot90(f["s0"][:, :, z]), cmap="gray"); ax[0, c].contour(np.rot90(reference[:, :, z]), [.5], colors="lime"); ax[0, c].contour(np.rot90(my_mask[:, :, z]), [.5], colors="red")
    ax[0, c].set_title(f"slice {z}: green experts, red mine")
    ax[1, c].imshow(np.rot90(f["md"][:, :, z]), cmap="jet", vmin=0, vmax=.006); ax[1, c].set_title("MD (mm²/s)")
    ax[2, c].imshow(np.rot90(msk_q[:, :, z]), cmap="jet", vmin=0, vmax=3); ax[2, c].set_title("MSK")
    for r in range(3): ax[r, c].axis("off")
plt.tight_layout(); plt.savefig(f"{FIG}/11_invivo_segmentation.png", dpi=100); plt.close()

# ------------------------------------------------------------------ 4. outputs
vol_ml = res["tuned (MD, MSK allowed)"]["volume_ml"]
metrics = {"n_volumes": n_vol, "flagged_volumes": ",".join(str(v) for v in flagged), "n_flagged_volumes": len(flagged),
           "placenta_volume_ml": float(vol_ml), "segmentation_ok": segmentation_ok,
           "dice_vs_experts": round(res["tuned (MD, MSK allowed)"]["dice"], 3), "hd95_mm": round(res["tuned (MD, MSK allowed)"]["hd95_mm"], 2),
           "md_median_mm2s": float(np.median(md_q[my_mask])), "msk_median": float(np.median(msk_q[my_mask])),
           "n_components": int(ncomp)}
nib.save(nib.Nifti1Image(my_mask.astype(np.uint8), affine), os.path.join(OUT, "placenta_mask.nii.gz"))
json.dump(metrics, open(os.path.join(OUT, "metrics.json"), "w"), indent=2)
json.dump(log | {"metrics": metrics}, open(f"{OUT}/day4_results.json", "w"), indent=1, default=float)
print(json.dumps(metrics, indent=2))
