"""Final Hannover maps (Team 05 recipe), plus the notebook-default 'before' maps.

Recipe (confirmed on the correlated-noise known-truth set, f error 14.5% -> 7.7%):
  1. genpca with sigma measured in the air (difference of two directions at b=1000, /sqrt2)
  2. noise-floor correction M = sqrt(max(M^2 - <M^2>_air, 0)): <M^2>_air = 2 L sigma^2 for non-central chi,
     so no need to know the coil number L
  3. least-squares fit (1c T2*-ADC, then 2c T2*-IVIM in every placenta voxel), voxel-wise BIC
Outputs (NIfTI, outside ~/team): team05_output/final/hannover_{before,after}_{1c,2c,bic2c_wins}.nii.gz + summary.csv
"""
import os
import time

import numpy as np
import pandas as pd
from scipy import ndimage

import t5_core as c
import t5_denoise as d

OUTF = os.path.join(c.OUT, "final")


def air_mask(data):
    b0 = data[..., 0]
    air = ~ndimage.binary_dilation(b0 > np.percentile(b0, 60), iterations=4)
    air[:3] = air[-3:] = False
    air[:, :3] = air[:, -3:] = False
    return air


def noise_from_air(data, grad, air):
    hi = np.where(grad[:, 3] == grad[:, 3].max())[0]
    diffs = []
    for te in np.unique(grad[hi, 4]):
        v = hi[np.isclose(grad[hi, 4], te)]
        diffs.append((data[..., v[0]] - data[..., v[1]])[air] / np.sqrt(2))
    sigma = float(np.std(np.concatenate(diffs)))
    floor2 = float(np.mean(data[air].astype(np.float64) ** 2))          # <M^2> in pure noise = 2 L sigma^2
    return sigma, floor2


def fit_all(data, grad, mask, objective, sigma_norm, aff, tag, rows):
    t = time.time()
    da, g = c.prepare(data, grad)
    Y = da[mask]
    P = c.fit_1c(Y, g, objective, sigma_norm)
    P2 = c.fit_2c_many(Y, g, P, objective, sigma_norm)
    n = Y.shape[1]
    s1 = c.t2adc_signal(P[:, :1], P[:, 1:], g[:, 3], g[:, 4])
    s2 = np.stack([c.t2ivim_signal(x, g) if np.all(np.isfinite(x)) else np.full(n, np.nan) for x in P2])
    rss1, rss2 = np.nansum((Y - s1) ** 2, 1), np.nansum((Y - s2) ** 2, 1)
    bic1 = n * np.log(rss1 / n) + 2 * np.log(n)
    bic2 = n * np.log(rss2 / n) + 5 * np.log(n)
    os.makedirs(OUTF, exist_ok=True)
    c.save(c.to_img(P, mask), aff, f"final/hannover_{tag}_1c.nii.gz")
    c.save(c.to_img(P2, mask), aff, f"final/hannover_{tag}_2c.nii.gz")
    c.save(c.to_img((bic2 < bic1).astype(np.float32), mask), aff, f"final/hannover_{tag}_bic2c_wins.nii.gz")
    q = lambda v: (float(np.nanmedian(v)), float(np.subtract(*np.nanpercentile(v, [75, 25]))))
    row = {"run": tag, "fit": objective}
    for name, v in [("T2*", P[:, 0]), ("ADC", P[:, 1]), ("f", P2[:, 0]), ("T2*p", P2[:, 1]), ("Dp", P2[:, 2]),
                    ("T2*t", P2[:, 3]), ("Dt", P2[:, 4])]:
        row[f"{name}_med"], row[f"{name}_IQR"] = q(v)
    row.update({"RSS1_med": float(np.median(rss1)), "RSS2_med": float(np.median(rss2)),
                "2c_wins_%": float(100 * np.mean(bic2 < bic1)),
                "Dp_at_bound_%": float(100 * np.mean((P2[:, 2] <= 0.00505) | (P2[:, 2] >= 0.495))),
                "fit_s": round(time.time() - t)})
    rows.append(row)
    print(pd.DataFrame([row]).round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    data, grad, mask, aff, s = c.load()
    air = air_mask(data)
    sigma, floor2 = noise_from_air(data, grad, air)
    S0 = float(np.median(data[mask][:, 0]))
    print(f"air voxels {air.sum()} | sigma {sigma:.2f} | <M^2>_air {floor2:.1f} (sqrt {np.sqrt(floor2):.2f}) | "
          f"b0 SNR {S0 / sigma:.0f} | implied coils L = {floor2 / (2 * sigma ** 2):.2f}", flush=True)
    rows = []
    # before: notebook default (raw, Rician likelihood with SNR = 20)
    fit_all(data, grad, mask, "rician", 1 / 20, aff, "before", rows)
    # after: Team 05 recipe
    t = time.time()
    den = d.genpca_sigma(data, mask, sigma)
    den = np.sqrt(np.maximum(den.astype(np.float64) ** 2 - floor2, 0)).astype(np.float32)
    print(f"genpca + floor correction {time.time() - t:.0f}s", flush=True)
    fit_all(den, grad, mask, "mse", 1 / 20, aff, "after", rows)
    pd.DataFrame(rows).to_csv(os.path.join(OUTF, "summary.csv"), index=False)
    print("saved", OUTF)
