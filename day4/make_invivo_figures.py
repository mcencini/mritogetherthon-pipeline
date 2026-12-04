"""Figures of the in vivo fits. usage: python make_invivo_figures.py invivo_results.npz FIG_DIR"""
import sys, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
z = np.load(sys.argv[1]); fig_dir = sys.argv[2]

# Nottingham: one slice, 19 b-values
m = z['not_mask']; xs, ys = np.where(m); sl = (slice(xs.min() - 4, xs.max() + 5), slice(ys.min() - 4, ys.max() + 5))
b = z['not_b']; roi = z['not_roi_mean']
fig, ax = plt.subplots(1, 5, figsize=(18, 3.6))
for a, (k, t, vm, sc) in zip(ax[:3], (('not_ivim_f', 'IVIM f', (0, .7), 1), ('not_ivim_D', 'IVIM D (10⁻³ mm²/s)', (0, 3), 1), ('not_ivim_Dstar', 'IVIM D* (10⁻³ mm²/s; bound 200)', (0, 200), 1))):
    im = a.imshow(np.ma.masked_invalid(np.where(m, z[k], np.nan)[sl]).T, vmin=vm[0], vmax=vm[1], cmap='viridis'); a.set_title(t, fontsize=9); a.axis('off'); plt.colorbar(im, ax=a, fraction=.046)
im = ax[3].imshow(np.ma.masked_invalid(np.where(m, z['not_best'], np.nan)[sl]).T, vmin=0, vmax=2, cmap='viridis'); ax[3].set_title('best model by AIC (0 mono, 1 IVIM, 2 Gamma)', fontsize=9); ax[3].axis('off'); plt.colorbar(im, ax=ax[3], fraction=.046)
bb = np.linspace(0, 500, 200)
ax[4].semilogy(b, roi, 'ko', label='mean ROI')
p = z['notroi_mono']; ax[4].semilogy(bb, p[0] * np.exp(-bb * p[1] * 1e-3), label='mono-exponential')
p = z['notroi_ivim']; ax[4].semilogy(bb, p[0] * (p[1] * np.exp(-bb * p[3] * 1e-3) + (1 - p[1]) * np.exp(-bb * p[2] * 1e-3)), label='IVIM')
ax[4].set(xlabel='b (s/mm²)', ylabel='signal', title='Nottingham: the fast fall at b < 10'); ax[4].legend(fontsize=8)
plt.tight_layout(); plt.savefig(f'{fig_dir}/8_invivo_nottingham.png', dpi=100); plt.close()

# Hannover ZEBRA 0.55 T: T2*-ADC and two-compartment maps
hm = z['han_mask']; zi = int(np.argmax(hm.sum((0, 1))))
xs, ys = np.where(hm[:, :, zi]); sl = (slice(max(xs.min() - 3, 0), xs.max() + 4), slice(max(ys.min() - 3, 0), ys.max() + 4))
fig, ax = plt.subplots(1, 5, figsize=(18, 3.6))
for a, (k, t, vm) in zip(ax, (('han_T2s', 'T2* (ms), T2*–mono model', (50, 250)), ('han_ADC', 'ADC (10⁻³ mm²/s), mono', (0, 6)), ('han_f', 'two-compartment f', (0, .8)),
                              ('han_D', 'two-compartment D (10⁻³ mm²/s)', (0, 3)), ('han_Dstar', 'two-compartment D* (10⁻³ mm²/s)', (0, 80)))):
    im = a.imshow(np.ma.masked_invalid(np.where(hm[:, :, zi], z[k][:, :, zi], np.nan)[sl]).T, vmin=vm[0], vmax=vm[1], cmap='viridis'); a.set_title(t, fontsize=9); a.axis('off'); plt.colorbar(im, ax=a, fraction=.046)
plt.suptitle(f'Hannover ZEBRA 0.55 T, slice {zi}', y=1.02); plt.tight_layout(); plt.savefig(f'{fig_dir}/9_invivo_hannover_maps.png', dpi=100, bbox_inches='tight'); plt.close()
print('figures written')
