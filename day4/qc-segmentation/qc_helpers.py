"""Helpers for day 4: loading the day-3 placenta ZEBRA scan, damaging a copy of it
for the QC exercise, scoring, and comparing masks.

The faults are drawn from a fixed seed, so every team gets the same ones.
Reading this file tells you what kinds of faults there are, not where they are:
find them from the data, as you would on a scan nobody has checked.
"""

import glob
import os
import re

import nibabel as nib
import numpy as np
from scipy import ndimage

PROTOCOL_PATTERN = "grad_echo*.txt"
MASK_PATTERN = "*zebra_mask_placenta.nii*"
FOLDER_REGEX = r"zebr\w*?_g\d+_(\d+)_cor"


# --------------------------------------------------------------------------- loading
def _find_one(root, pattern):
    hits = glob.glob(os.path.join(root, "**", pattern), recursive=True)
    if len(hits) != 1:
        raise FileNotFoundError(f"Expected 1 file matching '{pattern}' under {root}, found {len(hits)}: {hits}")
    return hits[0]


def load_scan(root):
    """The scan as day 3 combines it: data (x, y, z, volumes), grad (volumes, 5: gx gy gz b TE),
    the experts' placenta mask, and the affine."""
    series = {}
    for folder in sorted(glob.glob(os.path.join(root, "**", "*"), recursive=True)):
        m = re.search(FOLDER_REGEX, os.path.basename(folder))
        if not (os.path.isdir(folder) and m):
            continue
        niis = sorted(glob.glob(os.path.join(folder, "*.nii")) + glob.glob(os.path.join(folder, "*.nii.gz")))
        if len(niis) != 1:
            raise ValueError(f"Expected 1 NIfTI in {folder}, found {len(niis)}")
        b = int(m.group(1))
        if b in series:
            raise ValueError(f"Two series folders for b={b} under {root}")
        series[b] = niis[0]
    if not series:
        raise ValueError(f"No scans found under {root}: unpack the download there, or set ROOT in the first cell")
    protocol = np.loadtxt(_find_one(root, PROTOCOL_PATTERN))
    b_order = list(dict.fromkeys(protocol[:, 3].astype(int)))
    vols = []
    for b in b_order:
        img = nib.load(series[b])
        d = img.get_fdata()
        d = d[..., np.newaxis] if d.ndim == 3 else d
        n_expected = np.sum(protocol[:, 3].astype(int) == b)
        if d.shape[3] != n_expected:
            raise ValueError(f"b={b}: {d.shape[3]} volumes, protocol expects {n_expected}")
        vols.append(d)
    data = np.concatenate(vols, axis=3).astype(np.float32)
    grad = np.concatenate([protocol[protocol[:, 3].astype(int) == b] for b in b_order])
    mask = nib.load(_find_one(root, MASK_PATTERN)).get_fdata() > 0
    return data, grad, mask, img.affine


# -------------------------------------------------------------------- shells, average
def shells(grad):
    """The (b, TE) shells, and for each volume the index of its shell."""
    return np.unique(grad[:, 3:5], axis=0, return_inverse=True)


def direction_average(data, grad, keep=None):
    """Average the volumes of each (b, TE) shell, using only the volumes in `keep`
    (boolean, one per volume; default all). Returns the averaged data and its grad."""
    keep = np.ones(len(grad), bool) if keep is None else np.asarray(keep, bool)
    sh, idx = shells(grad)
    out, g = [], []
    for k, (b, te) in enumerate(sh):
        sel = (idx == k) & keep
        if sel.any():
            out.append(data[..., sel].mean(axis=-1))
            g.append([0, 0, 0, b, te])
    return np.stack(out, -1), np.array(g, float)


# ------------------------------------------------------------------- the QC exercise
_STATE = {}


def damage(data, grad, mask, seed=2026):
    """A copy of the scan with four faults in four different (b, TE) shells, b > 0:
    two volumes with a signal hole in a few slices (motion during the diffusion
    encoding), one volume whose odd slices are displaced in-plane (the mother moved
    half-way through the interleaved acquisition), and one volume with much more
    noise. The b = 0 volumes are left intact."""
    rng = np.random.default_rng(seed)
    sh, idx = shells(grad)
    cand_shells = [k for k, (b, te) in enumerate(sh) if b > 0]
    picked = rng.choice(cand_shells, size=4, replace=False)
    vols = [int(rng.choice(np.where(idx == k)[0])) for k in picked]
    zs = np.where(mask.any(axis=(0, 1)))[0]
    out = data.copy()
    faults = []
    body = data[..., 0] > 0.1 * np.percentile(data[..., 0], 99)
    xx, yy = np.meshgrid(np.arange(data.shape[0]), np.arange(data.shape[1]), indexing="ij")
    for kind, v in zip(("dropout", "dropout", "motion", "noise"), vols):
        if kind == "dropout":
            # a signal hole where the tissue moved during the diffusion encoding
            z0 = int(rng.integers(zs.min(), max(zs.min() + 1, zs.max() - 2)))
            sl = list(range(z0, min(z0 + 3, data.shape[2])))
            cx, cy = np.argwhere(body[:, :, z0])[int(rng.integers(body[:, :, z0].sum()))]
            hole = 1 - 0.85 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 8.0 ** 2))
            out[:, :, sl, v] *= hole[:, :, None]
            faults.append({"volume": v, "kind": kind, "slices": sl, "centre_voxel": (int(cx), int(cy))})
        elif kind == "motion":
            # the mother moved half-way through an interleaved volume: every other slice is displaced
            shift = (float(rng.choice([-1, 1]) * 3), float(rng.choice([-1, 1]) * 2))
            for z in range(1, data.shape[2], 2):
                out[:, :, z, v] = ndimage.shift(data[:, :, z, v], shift, order=1, mode="nearest")
            faults.append({"volume": v, "kind": kind, "odd_slices_shift_voxels": shift})
        else:
            sigma = 0.1 * float(np.median(data[..., 0][mask]))
            noisy = (data[..., v] + rng.normal(0, sigma, data.shape[:3])) + 1j * rng.normal(0, sigma, data.shape[:3])
            out[..., v] = np.abs(noisy)
            faults.append({"volume": v, "kind": kind, "added_sigma": sigma})
    for f in faults:
        f["b"], f["TE"] = float(grad[f["volume"], 3]), float(grad[f["volume"], 4])
    _STATE.update(faults=faults, clean=data)
    return out


def score(flagged_volumes):
    """How many of the damaged volumes `flagged_volumes` found, and how many
    intact volumes it flagged too."""
    if "faults" not in _STATE:
        raise RuntimeError("run damage() first")
    truth = {f["volume"] for f in _STATE["faults"]}
    flagged = {int(v) for v in flagged_volumes}
    found = truth & flagged
    print(f"found {len(found)} of {len(truth)} damaged volumes; {len(flagged - truth)} intact volume(s) flagged as well")
    return len(found), len(flagged - truth)


def reveal():
    """The faults, and the undamaged data, to compare against."""
    for f in _STATE["faults"]:
        detail = {k: v for k, v in f.items() if k not in ("volume", "kind", "b", "TE")}
        print(f"volume {f['volume']:3d}  b={f['b']:6.0f}  TE={f['TE']:.0f} ms  {f['kind']:8s} {detail}")
    return _STATE["clean"]


# ------------------------------------------------------------ the speakers' tools
def write_bids(data, grad, affine, out_dir, keep=None):
    """Write the scan as a BIDS dataset for the command-line tools: one DWI series per echo
    time (sub-01_acq-TE117_dwi, ...), with its .bval, .bvec and .json, using only the volumes
    in `keep` (default all). Returns {(series, index in the series): volume}, to map the
    tools' results back to the volumes of `data`."""
    import json
    keep = np.ones(len(grad), bool) if keep is None else np.asarray(keep, bool)
    d = os.path.join(out_dir, "sub-01", "dwi")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(out_dir, "dataset_description.json"), "w") as fh:
        json.dump({"Name": "Placenta ZEBRA scan, day 4", "BIDSVersion": "1.10.0", "DatasetType": "raw"}, fh, indent=2)
    with open(os.path.join(out_dir, "participants.tsv"), "w") as fh:
        fh.write("participant_id\nsub-01\n")
    mapping = {}
    for te in np.unique(grad[:, 4]):
        vols = np.where(np.isclose(grad[:, 4], te) & keep)[0]
        series = f"TE{int(round(te))}"
        base = os.path.join(d, f"sub-01_acq-{series}_dwi")
        nib.save(nib.Nifti1Image(data[..., vols].astype(np.float32), affine), base + ".nii.gz")
        np.savetxt(base + ".bval", grad[vols, 3][None], fmt="%g")
        np.savetxt(base + ".bvec", grad[vols, :3].T, fmt="%.6f")
        with open(base + ".json", "w") as fh:
            json.dump({"EchoTime": round(float(te) / 1000, 6), "MagneticFieldStrength": 0.55}, fh, indent=2)
        for j, v in enumerate(vols):
            mapping[(series, j)] = int(v)
    return mapping


def start_tool(cmd, log):
    """Start a command-line tool in the background, its output to the file `log`."""
    import subprocess
    import time
    fh = open(log, "w")
    proc = subprocess.Popen([str(c) for c in cmd], stdout=fh, stderr=subprocess.STDOUT)
    proc._log, proc._fh, proc._t0, proc._name = log, fh, time.time(), os.path.basename(str(cmd[0]))
    return proc


def wait_tool(proc):
    """Wait for a tool started with `start_tool`; raise if it failed."""
    import time
    rc = proc.wait()
    proc._fh.close()
    print(f"{proc._name}: finished in {time.time() - proc._t0:.0f} s (log: {proc._log})")
    if rc != 0:
        with open(proc._log) as fh:
            tail = fh.read()[-2000:]
        raise RuntimeError(f"{proc._name} failed (exit {rc}); the end of its log:\n{tail}")


def run_tool(cmd, log):
    """Run a command-line tool and wait for it, its output to the file `log`."""
    wait_tool(start_tool(cmd, log))


def dtiplayground_flags(out_dir, mapping):
    """What DTIPlayground (`dmriprep bids`) found, for every volume of the scan: one dict per
    flagged volume, with the module and the reason. Reads each series' module folders:
    SLICE_Check (slices whose correlation with their neighbours is too low), INTERLACE_Check
    (odd against even slices: correlation, rotation, translation) and, if it ran, DTI_Estimate
    (slices the tensor fits badly)."""
    import glob
    import yaml
    rows = []
    series_names = sorted({s for s, _ in mapping})
    for series in series_names:
        root = glob.glob(os.path.join(out_dir, "sub-01", "dwi", f"sub-01_acq-{series}", f"sub-01_acq-{series}_dwi"))
        if not root:
            raise FileNotFoundError(f"No DTIPlayground output for {series} under {out_dir}")
        root = root[0]
        for f in glob.glob(os.path.join(root, "*_SLICE_Check", "computations", "artifacts.yml")):
            for j, slices in (yaml.safe_load(open(f)) or {}).items():
                rows.append({"volume": mapping[(series, int(j))], "series": series, "index": int(j), "module": "SLICE_Check",
                             "reason": f"{len(slices)} slice(s) badly correlated: {[s['slice'] for s in slices]}"})
        for f in glob.glob(os.path.join(root, "*_INTERLACE_Check", "computations", "checks.yml")):
            for r in yaml.safe_load(open(f)) or []:
                if r.get("excluded"):
                    why = [name for name, key in (("correlation", "check_correlation"), ("rotation", "check_rotation"),
                                                  ("translation", "check_translation")) if r.get(key) is False]
                    j = int(r["original_gradient_index"])
                    rows.append({"volume": mapping[(series, j)], "series": series, "index": j, "module": "INTERLACE_Check",
                                 "reason": f"{'/'.join(why) or 'excluded'}: odd-even correlation {r['correlation']:.3f}, "
                                           f"rotation {r['max_rotation_in_degree']:.2f} deg, translation {r['max_translation']:.2f} mm"})
        for f in glob.glob(os.path.join(root, "*_DTI_Estimate", "fit.tsv")):
            for line in open(f).read().splitlines()[1:]:
                vol, j, b, r2, corr, poor = line.split("\t")
                if int(j) >= 0 and int(poor) > 0:
                    rows.append({"volume": mapping[(series, int(j))], "series": series, "index": int(j), "module": "DTI_Estimate",
                                 "reason": f"{poor} poorly fitted slice(s), fit R2 {float(r2):.2f}"})
    return sorted(rows, key=lambda r: (r["volume"], r["module"]))


def dtiplayground_file(out_dir, series, module, name):
    """A file that a DTIPlayground module wrote for a series, e.g. ('TE117', 'DTI_Estimate', 'tensor_md.nii.gz')."""
    import glob
    hits = glob.glob(os.path.join(out_dir, "sub-01", "dwi", f"sub-01_acq-{series}", f"sub-01_acq-{series}_dwi", f"*_{module}", name))
    if len(hits) != 1:
        raise FileNotFoundError(f"{module}/{name} for {series} under {out_dir}: found {hits}")
    return hits[0]


def mriqc_mask(work_dir):
    """The mask MRIQC computed its foreground metrics in (from its working folder)."""
    import glob
    hits = glob.glob(os.path.join(work_dir, "**", "synthstrip", "*desc-brain_mask.nii*"), recursive=True)
    if not hits:
        raise FileNotFoundError(f"No MRIQC mask under {work_dir}")
    return nib.load(sorted(hits)[0]).get_fdata() > 0


# ------------------------------------------------------------------ comparing masks
def voxel_size(affine):
    """The voxel's edge lengths in mm, from the affine."""
    return np.sqrt((np.asarray(affine)[:3, :3] ** 2).sum(axis=0))


def dice(a, b):
    """Dice overlap of two boolean masks: 1 = identical, 0 = disjoint."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * np.logical_and(a, b).sum() / s


def surface_distances(a, b, spacing):
    """Distances in mm from every boundary voxel of mask `a` to the boundary of mask `b`,
    and from every boundary voxel of `b` to the boundary of `a`, in one array.
    Their mean is the mean surface distance; their 95th percentile, the HD95."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if not a.any() or not b.any():
        return np.array([np.inf])
    edge_a = a & ~ndimage.binary_erosion(a)
    edge_b = b & ~ndimage.binary_erosion(b)
    to_b = ndimage.distance_transform_edt(~edge_b, sampling=spacing)[edge_a]
    to_a = ndimage.distance_transform_edt(~edge_a, sampling=spacing)[edge_b]
    return np.concatenate([to_b, to_a])
