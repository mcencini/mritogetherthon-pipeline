"""Screenshots of every stage for the README. usage: python make_figures.py OUT_DIR FIG_DIR"""
import sys, os, json
import numpy as np, nibabel as nib, ismrmrd, pypulseq as pp
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
out, fig_dir = sys.argv[1:3]; os.makedirs(fig_dir, exist_ok=True)
b = np.loadtxt(f'{out}/bvals').ravel(); nv = len(b)
vec = np.loadtxt(f'{out}/bvecs')
fc = np.loadtxt(f'{out}/flowcomp').astype(bool) if os.path.exists(f'{out}/flowcomp') else np.zeros(nv, bool)
def save(name): plt.tight_layout(); plt.savefig(f'{fig_dir}/{name}.png', dpi=100); plt.close()

# 1 sequence
seq = pp.Sequence(); seq.read(f'{out}/sequence.seq')
kadc, ktraj, _, _, tadc = seq.calculate_kspace()
per = kadc.shape[1] // nv
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
ax[0].plot(ktraj[0], ktraj[1], 'b-', lw=.3); ax[0].plot(kadc[0, :per], kadc[1, :per], 'r.', ms=1.5)
ax[0].set(xlim=(-1.1 * np.abs(kadc[0]).max(), 1.1 * np.abs(kadc[0]).max()), ylim=(-1.1 * np.abs(kadc[1]).max(), 1.1 * np.abs(kadc[1]).max()), xlabel='kx (1/m)', ylabel='ky (1/m)', title='k-space of one volume (ADC samples in red)')
ax[1].bar(range(nv), b, color=['C0' if v[0] else 'C1' if v[1] else 'gray' for v in vec.T], hatch=None); [ax[1].bar(i, b[i], color='none', edgecolor='k', hatch='//') for i in np.where(fc)[0]]; ax[1].set(xlabel='volume', ylabel='b (s/mm²)', title='b-values (blue x, orange y, grey b = 0; hatched = flow-compensated)')
wf = seq.waveforms_and_times()[0]
t0, t1 = tadc[-per] - 0.075, tadc[-1] + 0.002                       # the last volume: from the excitation to the end of the echo train
for c, n in zip(wf[:3], 'xyz'):
    m = (c[0] >= t0) & (c[0] <= t1)
    ax[2].plot((c[0][m] - t0) * 1e3, c[1][m] / 42.576e6 * 1e3, label=f'G{n}')
ax[2].set(xlabel='t (ms)', ylabel='mT/m', title='gradients of the last volume (b = 1000): diffusion lobes, 180°, EPI'); ax[2].legend()
save('1_sequence')

# 2 simulation
ds = ismrmrd.Dataset(f'{out}/raw.mrd', 'dataset', create_if_needed=False)
acq = [ds.read_acquisition(i) for i in range(ds.number_of_acquisitions())]
rep = np.array([a.idx.repetition for a in acq]); lin = np.array([a.idx.kspace_encode_step_1 for a in acq])
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for j, v in enumerate((0, nv - 1)):
    ks = np.stack([np.abs(acq[i].data[0]) for i in np.where(rep == v)[0][np.argsort(lin[rep == v])]])
    ax[j].imshow(np.log10(ks + 1e-3), aspect='auto', cmap='magma'); ax[j].set(title=f'raw k-space magnitude (log), volume {v}, b = {b[v]:g}', xlabel='readout sample', ylabel='line')
ax[2].semilogy(b, [np.abs(np.concatenate([acq[i].data[0] for i in np.where(rep == v)[0]])).max() for v in range(nv)], 'o-'); ax[2].set(xlabel='b (s/mm²)', ylabel='peak |raw signal|', title='the simulated signal falls with b')
save('2_simulation')

# 3 reconstruction, 4 post-processing
rec = nib.load(f'{out}/dwi_recon.nii.gz').get_fdata()[:, :, 0, :]; pp_ = nib.load(f'{out}/dwi.nii.gz').get_fdata()[:, :, 0, :]
for name, d_ in (('3_reconstruction', rec), ):
    fig, ax = plt.subplots(2, 5, figsize=(16, 5))
    for i, a in enumerate(ax.ravel()[:nv]): a.imshow(d_[..., i].T, cmap='gray', vmin=0, vmax=d_[..., 0].max()); a.set_title(f'b = {b[i]:g}'); a.axis('off')
    save(name)
fig, ax = plt.subplots(1, 4, figsize=(16, 3.4))
for a, (im, t_) in zip(ax, ((rec[..., 0], 'reconstructed b = 0'), (pp_[..., 0], 'post-processed b = 0'), (rec[..., -1], f'reconstructed b = {b[-1]:g}'), (pp_[..., -1], f'post-processed b = {b[-1]:g}'))):
    a.imshow(im.T, cmap='gray', vmin=0, vmax=rec[..., 0].max() if '0' in t_[-3:] else rec[..., -1].max() * 2); a.set_title(t_); a.axis('off')
save('4_postprocessing')

# 5 analysis
m = nib.load(f'{out}/ivim_f.nii.gz').get_fdata()[:, :, 0]; ok = np.isfinite(m)
fig, ax = plt.subplots(2, 3, figsize=(15, 6.5))
for a, (n, lab, vmax, scale) in zip(ax.ravel()[:5], (('adc', 'ADC, b ≥ 200 (10⁻³ mm²/s)', 1.5, 1e3), ('ivim_f', 'IVIM f', 1, 1), ('ivim_D', 'IVIM D (10⁻³ mm²/s)', 1.5, 1e3), ('ivim_Dstar', 'IVIM D* (mm²/s, log10)', None, 1), ('best_model', 'best model by BIC (0 mono, 1 IVIM, 2 Gamma)', 2, 1))):
    x = nib.load(f'{out}/{n}.nii.gz').get_fdata()[:, :, 0] * scale
    if n == 'ivim_Dstar': x = np.log10(x)
    im = a.imshow(np.ma.masked_invalid(x).T, cmap='viridis', vmin=None if vmax is None else 0, vmax=vmax); a.set_title(lab); a.axis('off'); plt.colorbar(im, ax=a, fraction=.046)
d_ = pp_; mean = np.array([d_[..., i][ok].mean() for i in range(nv)])
nc_ = ~fc
ax[1, 2].semilogy(b[nc_], mean[nc_] / mean[0], 'ko-', label='non-compensated')
if fc.any(): ax[1, 2].semilogy(b[fc], mean[fc] / mean[0], 's--', color='C2', label='flow-compensated')
ax[1, 2].legend()
(lambda *a: None)(0)
ax[1, 2].semilogy([], []); ax[1, 2].set(xlabel='b (s/mm²)', ylabel='mean ROI signal / b = 0', title='the decay: a fast flow part, then a slow tissue part')
save('5_analysis')

if fc.any():
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
    for a, (n, lab, vmax) in zip(ax[:3], (('flow_coherent_fraction', 'recovered by compensation', 0.3), ('flow_incoherent_loss', 'lost even if compensated', 1.0), ('flow_tau', 'fitted corr. time τ (s)', 0.4))):
        x = nib.load(f'{out}/{n}.nii.gz').get_fdata()[:, :, 0]; im = a.imshow(np.ma.masked_invalid(x).T, cmap='viridis', vmin=0, vmax=vmax); a.set_title(lab, fontsize=9); a.axis('off'); plt.colorbar(im, ax=a, fraction=.046)
    for bb in np.unique(b[fc]):
        j = np.where((b == bb) & ~fc)[0][0]; i = np.where((b == bb) & fc)[0][0]
        ax[3].plot([bb, bb], [mean[j] / mean[0], mean[i] / mean[0]], 'k-', lw=1)
    ax[3].plot(b[~fc][1:], mean[~fc][1:] / mean[0], 'ko', label='non-compensated'); ax[3].plot(b[fc], mean[fc] / mean[0], 's', color='C2', label='flow-compensated'); ax[3].set(xscale='log', xlabel='b (s/mm²)', ylabel='mean ROI signal / b = 0', title='equal b: compensation keeps signal'); ax[3].legend()
    save('7_flow_compensation')
with open(f'{out}/metrics.json') as fh: met = json.load(fh); print(json.dumps(met, indent=1))
