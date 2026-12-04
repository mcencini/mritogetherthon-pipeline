"""Flow versus diffusion: which diffusion protocol makes a moving-blood compartment identifiable?

Model (per voxel, magnitude normalised to S(b=0)=1):
    S = (1-f) exp(-b D)  +  f exp(-Lambda),       Lambda = (1/2) gamma^2 sigma_v^2 ∬ M(t) M(s) exp(-|t-s|/tau) dt ds
with M(t) = ∫_0^t g_eff the running first moment of the effective gradient (180° inversion included), blood velocity a Gaussian
Ornstein–Uhlenbeck process (variance sigma_v^2 per component, correlation time tau = l / v).
  tau -> 0   : Lambda = D* b  with  D* = sigma_v^2 tau   (diffusive, "pseudo-diffusion"; depends on b only)
  tau -> inf : Lambda = (1/2) gamma^2 sigma_v^2 (∫M dt)^2   (ballistic; depends on the first moment, vanishes for flow-compensated waveforms)
Unknown theta = (f, D, sigma_v, tau). Cramér–Rao bound for Gaussian noise 1/SNR from the Fisher information of 10 measurements.
"""
import json, itertools
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

GAMMA = 2.675222e8            # rad s^-1 T^-1
DT = 1e-4                     # s
GMAX = 40e-3                  # T/m, as in our sequence
RISE = 0.7e-3

def trap(t, t0, delta, amp, rise=RISE):
    """trapezoid of total duration delta starting at t0"""
    x = (t - t0)
    up = np.clip(x / rise, 0, 1); down = np.clip((delta - x) / rise, 0, 1)
    return amp * np.minimum(up, down) * ((x >= 0) & (x <= delta))

def waveform(kind, G, delta, Delta, T=0.07):
    """effective gradient g_eff(t) [T/m] on the grid, 180° inversion included"""
    t = np.arange(0, T, DT)
    if kind == 'pgse':          # two same-sign lobes around the 180°  ->  effective +G, -G
        g = trap(t, 0.005, delta, G) - trap(t, 0.005 + Delta, delta, G)
    elif kind == 'fc':          # velocity-compensated: + - - + with symmetric centres (first moment zero)
        c = T / 2; d1, d2 = 9e-3, 27e-3
        g = (trap(t, c - d2 - delta / 2, delta, G) - trap(t, c - d1 - delta / 2, delta, G)
             - trap(t, c + d1 - delta / 2, delta, G) + trap(t, c + d2 - delta / 2, delta, G))
    return t, g

def bval_and_m1(g):
    M = np.cumsum(g) * DT
    b = GAMMA**2 * np.sum(M**2) * DT * 1e-6                  # s/mm2
    return b, M

def lam(M, sigma_v, tau):
    """Lambda = 1/2 gamma^2 sigma_v^2 ∬ M M e^{-|t-s|/tau}  (OU velocity)"""
    a = np.exp(-DT / tau); y = 0.0; acc = 0.0
    # vectorised recursion through lfilter
    from scipy.signal import lfilter
    y = lfilter([DT], [1, -a], M)
    integral = np.sum(M * (2 * y - M * DT)) * DT
    return 0.5 * GAMMA**2 * sigma_v**2 * integral

def make(kind, b_target, delta, Delta):
    """waveform of the given kind with b = b_target (amplitude by scaling), None if the gradient limit is exceeded"""
    t, g1 = waveform(kind, 1e-3, delta, Delta)
    b1, _ = bval_and_m1(g1)
    G = min(1e-3 * np.sqrt(b_target / b1), GMAX)               # clipped to the gradient limit: the protocol then gets the largest reachable b
    t, g = waveform(kind, G, delta, Delta)
    return g

DELTA_PGSE, BIGDELTA = 18.3e-3, 36.4e-3         # our sequence
def protocol(name):
    """list of measurements: (kind, b, delta, Delta)"""
    P = []
    if name == 'A: now (PGSE, 10 b)':
        P = [('pgse', b, DELTA_PGSE, BIGDELTA) for b in (0, 10, 25, 50, 100, 200, 350, 500, 750, 1000)]
    elif name == 'B: b + flow-compensated':
        P = [('pgse', b, DELTA_PGSE, BIGDELTA) for b in (0, 10, 50, 200, 500)] + [('fc', b, 12e-3, 0) for b in (10, 25, 50, 100, 200)]
    elif name == 'C: b + several Delta':
        P = [('pgse', 0, 12e-3, 40e-3)] + [('pgse', b, 12e-3, D) for D in (20e-3, 40e-3, 60e-3) for b in (10, 50, 200)]
    elif name == 'D: b + Delta + flow-comp.':
        P = [('pgse', b, 10e-3, D) for D, b in ((20e-3, 10), (20e-3, 50), (40e-3, 10), (40e-3, 50), (60e-3, 10), (60e-3, 50), (40e-3, 200))] + \
            [('pgse', 0, 10e-3, 40e-3)] + [('fc', b, 12e-3, 0) for b in (10, 50)]
    return P

def signal(theta, meas):
    f, D, sv, tau = theta
    s = []
    for g, b in meas:
        bb, M = bval_and_m1(g) if g is not None else (0, None)
        s.append((1 - f) * np.exp(-bb * D * 1e0) + f * np.exp(-lam(M, sv, tau))) if g is not None else s.append(1.0)
    return np.array(s)

def build(name):
    meas = []
    for kind, b, delta, Delta in protocol(name):
        if b == 0: meas.append((None, 0.0)); continue
        g = make(kind, b, delta, Delta)
        if g is None: return None
        meas.append((g, b))
    return meas

def sig(theta, meas):
    f, D, sv, tau = theta                       # D in mm2/s, sv in m/s, tau in s
    out = []
    for g, b in meas:
        if g is None: out.append(1.0); continue
        bb, M = bval_and_m1(g)
        out.append((1 - f) * np.exp(-bb * D) + f * np.exp(-lam(M, sv, tau)))
    return np.array(out)

def crlb(theta, meas, snr=30.0):
    """relative Cramér–Rao sd of (f, D, sigma_v, tau): Fisher information in log-parameters, inf if numerically singular"""
    th = np.array(theta, float); J = []
    for i in range(4):
        h = 1e-3; tp = th.copy(); tm = th.copy(); tp[i] *= np.exp(h); tm[i] *= np.exp(-h)
        J.append((sig(tp, meas) - sig(tm, meas)) / (2 * h))
    F = np.array(J) @ np.array(J).T * snr**2
    w, V = np.linalg.eigh(F)
    if w[0] <= 1e-9 * w[-1]: return np.full(4, np.inf)
    return np.sqrt(np.diag(V @ np.diag(1 / w) @ V.T))

if __name__ == '__main__':
    names = ['A: now (PGSE, 10 b)', 'B: b + flow-compensated', 'C: b + several Delta', 'D: b + Delta + flow-comp.']
    prot = {n: build(n) for n in names}
    for n, m in prot.items():
        print(n, '| b requested:', [b for _, b in m], '| b reached:', [round(bval_and_m1(g)[0], 1) if g is not None else 0 for g, _ in m])
        if m:
            print('   first moment ∫M dt (T s²/m ×1e6):', [round(float(np.sum(bval_and_m1(g)[1]) * DT * 1e6), 2) if g is not None else 0 for g, _ in m][:10])
    # truth grid: speed sigma_v (mm/s) x correlation time tau (ms); f = 0.4, D = 1.9e-3 mm2/s (in vivo)
    f0, D0 = 0.4, 1.9e-3
    sv_list = np.array([1.0, 2.0, 4.0]) * 1e-3          # m/s
    tau_list = np.array([3.0, 10.0, 30.0, 100.0, 300.0]) * 1e-3
    res = {}
    for n, m in prot.items():
        if m is None: continue
        R = np.zeros((len(sv_list), len(tau_list), 4))
        for i, sv in enumerate(sv_list):
            for j, tau in enumerate(tau_list):
                R[i, j] = crlb((f0, D0, sv, tau), m)
        res[n] = R
    out = {n: {'relative_sd_tau': R[..., 3].tolist(), 'relative_sd_sigma_v': R[..., 2].tolist(), 'relative_sd_f': R[..., 0].tolist(), 'relative_sd_D': R[..., 1].tolist()} for n, R in res.items()}
    json.dump({'sigma_v_mm_s': (sv_list * 1e3).tolist(), 'tau_ms': (tau_list * 1e3).tolist(), 'snr': 30, 'truth_f': f0, 'truth_D': D0, 'protocols': out}, open('crlb_results.json', 'w'), indent=1)
    print('\nrelative CRLB sd of tau (rows: sigma_v = 1, 2, 4 mm/s; cols: tau = 3, 10, 30, 100, 300 ms):')
    for n, R in res.items(): print(n); print(np.round(R[..., 3], 2))
    print('\nrelative CRLB sd of sigma_v:')
    for n, R in res.items(): print(n); print(np.round(R[..., 2], 2))
    print('\nrelative CRLB sd of f:')
    for n, R in res.items(): print(n); print(np.round(R[..., 0], 2))
    # protocol A is singular for (sigma_v, tau): with a fixed waveform shape Lambda = c(sigma_v, tau) * b, so only c is identifiable.
    # CRLB of the identifiable reduced model (f, D, c = D*_app) for A, at the same truths:
    mA = prot['A: now (PGSE, 10 b)']
    def sigA(th):
        f, D, c = th; return np.array([1.0 if g is None else (1 - f) * np.exp(-bval_and_m1(g)[0] * D) + f * np.exp(-bval_and_m1(g)[0] * c) for g, _ in mA])
    redA = np.zeros((len(sv_list), len(tau_list), 3))
    for i, sv in enumerate(sv_list):
        for j, tau in enumerate(tau_list):
            g1 = mA[-1][0]; bb, M = bval_and_m1(g1); c = lam(M, sv, tau) / bb
            th = np.array([f0, D0, c]); J = []
            for k in range(3):
                h = 1e-3; tp = th.copy(); tm = th.copy(); tp[k] *= np.exp(h); tm[k] *= np.exp(-h); J.append((sigA(tp) - sigA(tm)) / (2 * h))
            F = np.array(J) @ np.array(J).T * 30.0**2; w, V = np.linalg.eigh(F)
            redA[i, j] = np.sqrt(np.diag(V @ np.diag(1 / w) @ V.T)) if w[0] > 1e-9 * w[-1] else np.inf
    print('\nprotocol A, identifiable model (f, D, D*_app): relative sd of f and of D*_app (rows sigma_v, cols tau):'); print(np.round(redA[..., 0], 2)); print(np.round(redA[..., 2], 2))
    out['A: now (PGSE, 10 b)'] = {'singular_for_sigma_v_tau': True, 'relative_sd_f_reduced': redA[..., 0].tolist(), 'relative_sd_Dstar_app_reduced': redA[..., 2].tolist()}
    json.dump({'sigma_v_mm_s': (sv_list * 1e3).tolist(), 'tau_ms': (tau_list * 1e3).tolist(), 'snr': 30, 'truth_f': f0, 'truth_D': D0, 'protocols': out}, open('crlb_results.json', 'w'), indent=1)
    # figure: tau and sigma_v precision at sigma_v = 3 mm/s
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for n, R in res.items():
        for a, k, lab in zip(ax, (3, 2, 0), ('τ', 'σ_v', 'f')):
            a.loglog(tau_list * 1e3, np.where(np.isfinite(R[1, :, k]), R[1, :, k], np.nan), 'o-', label=n); a.set(xlabel='true τ (ms)', ylabel=f'relative CRLB sd of {lab}', title=f'{lab}, σ_v = 2 mm/s, f = 0.4, SNR 30')
    for a in ax: a.axhline(1, color='k', ls=':'); a.axhline(0.3, color='gray', ls=':')
    for a in ax[:2]: a.text(0.03, 0.05, 'A (b only): singular,\nτ and σ_v not identifiable', transform=a.transAxes, fontsize=8)
    ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig('crlb_flow.png', dpi=100)
