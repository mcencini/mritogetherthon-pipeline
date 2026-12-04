"""Reconstruction stage without BART: raw.mrd + sequence.seq (+ bvals) -> dwi.nii.gz

Each volume is reconstructed by regularised least squares against the exact k-space trajectory of the sequence
(ramp sampling, bipolar readout, partial Fourier): min_x |E x - s|^2 + lam |x|^2, E[n, r] = exp(-2 pi i k_n . r),
solved with LSQR (single coil, no acceleration, so no coil sensitivities are needed). Partial Fourier is therefore
reconstructed as the minimum-norm solution (zero filling of the missing lines), as the stage contract asks.
usage: python recon_numpy.py RAW.mrd SEQUENCE.seq BVALS OUT_DWI.nii.gz
"""
import sys
import numpy as np, nibabel as nib, ismrmrd, pypulseq as pp
from scipy.sparse.linalg import lsqr, LinearOperator

raw_path, seq_path, bvals_path, out_path = sys.argv[1:5]
seq = pp.Sequence(); seq.read(seq_path)
nx, ny = int(seq.get_definition('Nx')), int(seq.get_definition('Ny'))
fov = np.asarray(seq.get_definition('FOV'), float)                      # m
bvals = np.loadtxt(bvals_path).ravel(); nvol = len(bvals)

ds = ismrmrd.Dataset(raw_path, 'dataset', create_if_needed=False)
acqs = [ds.read_acquisition(i) for i in range(ds.number_of_acquisitions())]
rep = np.array([a.idx.repetition for a in acqs]); lin = np.array([a.idx.kspace_encode_step_1 for a in acqs])
assert rep.max() + 1 == nvol, (rep.max() + 1, nvol)
nline = int(lin.max()) + 1
assert all(((rep == v).sum() == nline) for v in range(nvol)), 'every volume must hold each line once'

# k-space position of every ADC sample (1/m), in the acquisition order of the sequence
ktraj_adc = seq.calculate_kspace()[0]                                    # (3, n_samples_total)
ns = acqs[0].data.shape[1]
assert ktraj_adc.shape[1] == ns * len(acqs), (ktraj_adc.shape, ns, len(acqs))
K = ktraj_adc.reshape(3, len(acqs), ns)

x = (np.arange(nx) - nx // 2) * fov[0] / nx
y = (np.arange(ny) - ny // 2) * fov[1] / ny
X, Y = np.meshgrid(x, y, indexing='ij'); X = X.ravel(); Y = Y.ravel()
img = np.zeros((nx, ny, 1, nvol), np.float32)
for v in range(nvol):
    ids = np.where(rep == v)[0]
    kx = K[0, ids].ravel(); ky = K[1, ids].ravel()
    s = np.concatenate([acqs[i].data[0] for i in ids])
    E = np.exp(-2j * np.pi * (np.outer(kx, X) + np.outer(ky, Y))).astype(np.complex64)
    op = LinearOperator(E.shape, matvec=lambda m: E @ m, rmatvec=lambda r: E.conj().T @ r, dtype=np.complex64)
    sol = lsqr(op, s.astype(np.complex64), damp=1e-3 * np.abs(s).max(), iter_lim=60, atol=1e-8, btol=1e-8)[0]
    img[:, :, 0, v] = np.abs(sol).reshape(nx, ny)
    print(f'volume {v}: b = {bvals[v]:g}, max {img[..., v].max():.4g}', flush=True)
aff = np.diag([fov[0] / nx * 1e3, fov[1] / ny * 1e3, float(seq.get_definition('SliceThickness')) * 1e3, 1])
nib.save(nib.Nifti1Image(img, aff), out_path)
print('written', out_path, img.shape)
