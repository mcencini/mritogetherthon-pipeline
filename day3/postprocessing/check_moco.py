"""Check the post-processing stage on our day 2 full-motion simulation, against the truth we know:
  - the phantom's true motion between the two volumes (b = 0 at t = 2.147 s, b = 500 at 10.147 s), from the day 3
    moco-phantom helpers: mean displacement error in the placenta, before and after correction;
  - b = 500 simulated at the b = 0 instant (day 2 Task 2, ../../day2/reconstruction/output/fullmotion/dwi.nii.gz).
Writes output/moco_check.png. Run after postprocess_stage.py:  python check_moco.py
"""
import sys
from pathlib import Path

import matplotlib
import nibabel as nib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(Path.home() / "material/handson/day3/moco-phantom")]
import moco_helpers as mh  # noqa: E402
from postprocess_stage import outline, register  # noqa: E402

T1, T2 = 2.147, 10.147         # s, k-space centre of each volume: Delay(2.1) + TE 47 ms, then one TR (8 s) later
before = np.asarray(nib.load(HERE.parents[1] / "day2/reconstruction/output/dwi.nii.gz").dataobj)[:, :, 0, :].astype(float)
after = np.asarray(nib.load(HERE / "output/dwi.nii.gz").dataobj)[:, :, 0, :].astype(float)
same_instant = np.asarray(nib.load(HERE.parents[1] / "day2/reconstruction/output/fullmotion/dwi.nii.gz").dataobj)[:, :, 0, 1]
b0, b500 = before[..., 0], before[..., 1]
obj = outline(b0)

X, Y = mh.grid_coords()
y_center = float(np.mean(mh.load_spins(mh.find_phantoms())["y"]))
x0, y0 = X.copy(), Y.copy()
for _ in range(5):                                  # rest position of the tissue seen at each pixel at T1
    ux, uy = mh.displacement(x0, y0, T1, y_center)
    x0, y0 = X - ux, Y - uy
u1, u2 = mh.displacement(x0, y0, T1, y_center), mh.displacement(x0, y0, T2, y_center)
u_true = np.stack([u2[0] - u1[0], u2[1] - u1[1]], axis=-1)          # m: where that tissue is at T2

_, disp = register(b0, b500)
u_est = disp * np.array(mh.PIXEL)
err_before = mh.endpoint_error(np.zeros_like(u_true), u_true, obj)
err_after = mh.endpoint_error(u_est, u_true, obj)
print(f"true motion in the placenta: mean {np.mean(np.hypot(*u_true[obj].T)) * 1e3:.2f} mm, "
      f"max {np.max(np.hypot(*u_true[obj].T)) * 1e3:.2f} mm")
print(f"displacement error: before {err_before:.2f} mm -> after {err_after:.2f} mm")
assert np.allclose(after[..., 1], register(b0, b500)[0], atol=1e-3), "stage output differs from register()"


def overlay(a, b):
    s = np.percentile(a, 99.5)
    return np.transpose(np.clip(np.stack([a / s, b / s, a / s], axis=-1), 0, 1), (1, 0, 2))


fig, ax = plt.subplots(2, 3, figsize=(17, 7.4), constrained_layout=True)
ax[0, 0].imshow(overlay(b0, b500), origin="lower")
ax[0, 0].set_title(f"Önce: b0 (macenta) + b500 (yeşil)\nhareket hatası {err_before:.2f} mm", fontsize=11)
ax[0, 1].imshow(overlay(b0, after[..., 1]), origin="lower")
ax[0, 1].set_title(f"Sonra: b0 + düzeltilmiş b500\nhareket hatası {err_after:.2f} mm", fontsize=11)
ax[0, 2].imshow(overlay(b0, same_instant), origin="lower")
ax[0, 2].set_title("Hedef: b500, b0 ile aynı anda simüle edilmiş\n(2. gün Görev 2)", fontsize=11)
true_mag = np.where(obj, np.hypot(u_true[..., 0], u_true[..., 1]) * 1e3, np.nan)
est_mag = np.where(obj, np.hypot(u_est[..., 0], u_est[..., 1]) * 1e3, np.nan)
err_mag = np.where(obj, np.hypot(*(u_est - u_true).transpose(2, 0, 1)) * 1e3, np.nan)
for a, m, title in ((ax[1, 0], true_mag, "Gerçek hareket (mm): nefes + 2. tekme"),
                    (ax[1, 1], est_mag, "Tahmin edilen hareket (mm)"),
                    (ax[1, 2], err_mag, "Kalan hata (mm)")):
    im = a.imshow(m.T, origin="lower", cmap="magma", vmin=0, vmax=10 if "hata" not in title else 3)
    fig.colorbar(im, ax=a, shrink=0.8)
    a.set_title(title, fontsize=11)
for a in ax.ravel():
    a.set_xticks([]); a.set_yticks([])
fig.suptitle("3. gün son işleme: hareket düzeltme (katı kaydırma + dış hat üzerinde TV-L1 optik akış) — "
             "Takım 18'in tam hareketli simülasyonu", fontsize=12.5)
fig.savefig(HERE / "output" / "moco_check.png", dpi=95)
print("saved", HERE / "output" / "moco_check.png")
