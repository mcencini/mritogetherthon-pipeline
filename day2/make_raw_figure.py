#!/usr/bin/env python3
"""Stage 2 screenshot: what the simulation actually produced.

Reads raw.mrd and draws, per volume, the acquired k-space magnitude (log) with the
navigator lines marked, plus the navigator signal itself. This is the result of
stage 2 - raw data - not a reconstruction.

    python day2/make_raw_figure.py output/raw.mrd day2/figures/raw_kspace.png
"""
import sys

import ismrmrd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

src = sys.argv[1] if len(sys.argv) > 1 else "output/raw.mrd"
dst = sys.argv[2] if len(sys.argv) > 2 else "day2/figures/raw_kspace.png"

def encoded_ky(xml, default):
    """Phase-encode matrix size from the MRD header, tolerant of headers the strict
    schema parser rejects (simulate.jl omits patientPosition)."""
    try:
        import xml.etree.ElementTree as ET

        def tag(e):
            return e.tag.rsplit("}", 1)[-1]

        root = ET.fromstring(xml)
        for enc in (e for e in root.iter() if tag(e) == "encoding"):
            for es in (e for e in enc.iter() if tag(e) == "encodedSpace"):
                for ms in (e for e in es.iter() if tag(e) == "matrixSize"):
                    for y in (e for e in ms.iter() if tag(e) == "y"):
                        return int(y.text)
    except Exception as err:
        print(f"  (header not readable: {type(err).__name__}; using the acquired lines)")
    return default


ds = ismrmrd.Dataset(src, "dataset", create_if_needed=False)
n = ds.number_of_acquisitions()
raw_header = ds.read_xml_header()

lines, navs = {}, {}
for i in range(n):
    acq = ds.read_acquisition(i)
    rep = int(acq.idx.repetition)
    data = np.asarray(acq.data)[0]  # one coil
    if acq.isFlagSet(ismrmrd.ACQ_IS_NAVIGATION_DATA):
        navs.setdefault(rep, []).append(data)
    else:
        lines.setdefault(rep, {})[int(acq.idx.kspace_encode_step_1)] = data
ds.close()

reps = sorted(lines)
n_acquired = max(max(d) for d in lines.values()) + 1
n_ky = max(encoded_ky(raw_header, n_acquired), n_acquired)
n_ro = len(next(iter(lines[reps[0]].values())))
print(f"{src}: {n} acquisitions, {len(reps)} volumes, "
      f"{len(lines[reps[0]])} of {n_ky} image lines, {n_ro} samples, "
      f"{len(navs.get(reps[0], []))} navigators per volume")

fig, axes = plt.subplots(2, len(reps), figsize=(2.0 * len(reps), 4.6))
for col, rep in enumerate(reps):
    k = np.zeros((n_ky, n_ro), dtype=complex)
    for ky, d in lines[rep].items():
        k[ky] = d
    acquired = sorted(lines[rep])

    ax = axes[0, col]
    ax.imshow(np.log1p(np.abs(k)), aspect="auto", cmap="gray")
    ax.axhline(max(acquired) + 0.5, color="tab:orange", lw=0.8)
    ax.set_title(f"vol {rep}", fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([0, n_ky - 1] if col == 0 else [])
    if col == 0:
        ax.set_ylabel("k-space |S| (log)\nky", fontsize=8)

    ax = axes[1, col]
    for d in navs.get(rep, []):
        ax.plot(np.abs(d), lw=0.6)
    ax.set_xticks([])
    ax.set_yticks([])
    if col == 0:
        ax.set_ylabel("navigators |S|", fontsize=8)

fig.suptitle(
    f"raw.mrd - {len(reps)} volumes x ({len(navs.get(reps[0], []))} navigators + "
    f"{len(lines[reps[0]])} of {n_ky} lines), one coil; orange: partial-Fourier edge",
    fontsize=9)
fig.tight_layout()
fig.savefig(dst, dpi=130, bbox_inches="tight")
print("wrote", dst)
