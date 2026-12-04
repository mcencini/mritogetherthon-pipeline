"""Score motion-correction runs against the ground-truth motion (temporary scorer for
stream 2, until stream 1's score.py exists).

For each run folder (written by motion_correct.py) it reports:
- displacement error: RMS over the object mask of |estimated - true| forward
  displacement (mm), per volume, summarised for breathing-only and kicked volumes;
  "none" = no correction, i.e. the true displacement itself;
- rejection: which volumes were rejected, against the kicked volumes in the truth;
- fit residual: median per-volume IVIM residual of the kept volumes.

Motion is measured relative to the reference volume (volume 0), the frame the
registration aligns to: a registration cannot know the phantom's absolute rest position.
"""
import argparse
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", help="run folders with transforms.npz")
    ap.add_argument("--truth", default="output/truth/truth.npz")
    ap.add_argument("--kick-mm", type=float, default=1.0, help="a volume counts as kicked above this")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--ref", type=int, default=0, help="reference volume of the registration")
    a = ap.parse_args()

    tr = np.load(a.truth)
    true = np.stack([tr["total_dx"], tr["total_dy"]], axis=1)  # (nv, 2, Ni, Nj)
    # registration aligns every volume to the reference volume (the first b = 0, volume 0),
    # not to the phantom's rest position, so compare motion relative to that volume
    true = true - true[a.ref]
    kick = np.abs(tr["kicks_dy"]).max(axis=(1, 2)) > a.kick_mm
    nv = true.shape[0]
    rows = []
    for run in a.runs:
        t = np.load(os.path.join(run, "transforms.npz"))
        mask = t["mask"]
        err = np.sqrt(((t["displacement"] - true) ** 2).sum(axis=1))[:, mask]  # (nv, n_vox)
        none = np.sqrt((true ** 2).sum(axis=1))[:, mask]
        per_vol = np.sqrt((err ** 2).mean(axis=1))
        per_vol_none = np.sqrt((none ** 2).mean(axis=1))
        rej = set(t["rejected"].tolist())
        kept = np.array([v not in rej for v in range(nv)])
        res = t["residual"]
        rows.append(dict(
            run=os.path.basename(os.path.normpath(run)),
            rms_before=per_vol_none[~kick].mean(),
            rms_breathing=per_vol[~kick].mean(),
            max_breathing=per_vol[~kick].max(),
            rms_kicked_kept=per_vol[kick & kept].mean() if (kick & kept).any() else np.nan,
            rejected=sorted(rej),
            true_kicked=np.nonzero(kick)[0].tolist(),
            false_reject=sorted(rej - set(np.nonzero(kick)[0].tolist())),
            residual_kept=np.median(res[kept]),
        ))
    print(f"{'run':16s} {'RMS err before':>14s} {'breathing vols':>14s} {'max':>6s} "
          f"{'kicked kept':>11s} {'resid':>7s}  rejected (false)")
    for r in rows:
        print(f"{r['run']:16s} {r['rms_before']:12.2f}mm {r['rms_breathing']:12.2f}mm "
              f"{r['max_breathing']:6.2f} {r['rms_kicked_kept']:9.2f}mm {r['residual_kept']:7.4f}  "
              f"{r['rejected']} ({r['false_reject']})")
    print("truly kicked volumes:", rows[0]["true_kicked"])
    if a.csv:
        import csv
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
