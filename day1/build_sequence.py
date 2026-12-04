"""Day 1 (sequence): diffusion-weighted spin-echo EPI for the placenta, team 16.

Writes sequence.seq, bvals and bvecs (FSL format) into the output folder,
one volume per entry of PROTOCOL, acquired one after the other.

    python build_sequence.py              # writes into this folder
    python build_sequence.py --out DIR    # writes into DIR
    python build_sequence.py --plot       # also saves figures/sequence.png

Based on the reference solution of the Day 1 Pulseq hands-on
(github.com/pulseq/MRI_together_2026_pypulseq, MIT licence), changed by us:
  - several b-values in one file (one volume each, label REP = volume),
    diffusion timing fixed for the largest b, smaller b by scaling G ~ sqrt(b)
  - TE is the shortest one that reaches the largest b
  - single slice: the Day 2 phantom is 2D
  - our RF choices: 3 ms sinc 90° and 6 ms SLR 180°, both TBW 4
"""

import argparse
from pathlib import Path

import numpy as np
import pypulseq as pp
from pypulseq.make_sigpy_pulse import sigpy_n_seq

# b = 0 plus the 6 b-values TADRED picked for placental IVIM (see placenta_b_optimisation.ipynb).
# One direction, the diagonal: the placenta is close to isotropic, and every extra
# direction would cost a full volume here and simulation time on Day 2.
DIAG = (1 / np.sqrt(3),) * 3
PROTOCOL = [(0, (0, 0, 0))] + [(b, DIAG) for b in (15, 30, 120, 180, 250, 350)]

FOV = (240e-3, 120e-3)      # same FOV as the Day 2 phantom grid [m]
NX, NY = 128, 64
SLICE_THICKNESS = 3e-3
TR = 3.0                    # per volume [s]
RAMP_SAMPLING = 30          # % of the ADC window on the ramps
PART_FOURIER = 0.75
N_NAV = 3                   # navigators for the odd/even correction on Day 2


def build(protocol=PROTOCOL, plot_file=None):
    system = pp.Opts(max_grad=90, grad_unit='mT/m', max_slew=130, slew_unit='T/m/s',
                     rf_ringdown_time=100e-6, rf_dead_time=100e-6)
    seq = pp.Sequence(system)
    rast = system.grad_raster_time

    # --- RF --------------------------------------------------------------------------------
    rfexc, gz_ex, gzr_ex = pp.make_sinc_pulse(flip_angle=np.pi / 2, duration=3e-3, time_bw_product=4,
                                              apodization=0.5, slice_thickness=SLICE_THICKNESS,
                                              delay=system.rf_dead_time, use='excitation',
                                              return_gz=True, system=system)
    # 3 ms SLR needs ~30 uT peak B1, over the 20 uT limit of the hands-on; 6 ms gives 15 uT and less SAR
    rfref, gz_ref, _ = sigpy_n_seq(flip_angle=np.pi, duration=6e-3, time_bw_product=4,
                                   phase_offset=np.pi / 2, slice_thickness=SLICE_THICKNESS,
                                   delay=system.rf_dead_time,
                                   pulse_cfg=pp.SigpyPulseOpts(pulse_type='slr', ptype='se'),
                                   use='refocusing', return_gz=True, system=system, plot=False)
    gz_ref = pp.scale_grad(gz_ref, 0.6)     # refocus a slightly wider slice than we excite
    for name, rf in (('90°', rfexc), ('180°', rfref)):
        print(f'{name}: peak B1 {np.max(np.abs(rf.signal)) / system.gamma * 1e6:.1f} uT')

    # --- EPI readout with ramp sampling ----------------------------------------------------
    roDur = np.round(1 / 1920 / rast) * rast                  # 1920 Hz/pixel
    fovX, fovY = FOV
    dkx, dky = 1 / fovX, 1 / fovY
    byDur = np.ceil(2 * np.sqrt(dky / system.max_slew) / rast / 2) * rast * 2
    by = pp.make_trapezoid(channel='y', area=-dky, duration=byDur, system=system)

    roFlat = np.round(roDur * (1 - RAMP_SAMPLING / 100) / rast) * rast
    sRamp = (roDur - roFlat) / 2
    roAmp = (NX * dkx + system.max_slew * sRamp**2) / roDur
    roRise = max(np.ceil(roAmp / system.max_slew / rast), np.ceil((sRamp + byDur / 2) / rast - 1e-9)) * rast
    roAmp = NX * dkx / (roDur - sRamp**2 / roRise)
    ro = pp.make_trapezoid(channel='x', amplitude=roAmp, rise_time=roRise, flat_time=roFlat, system=system)
    roNeg = pp.scale_grad(ro, -1)
    dRO = pp.calc_duration(ro)

    nAdc = int(np.ceil(roDur / (dkx / ro.amplitude) / 4)) * 4
    dwell = np.floor(roDur / nAdc * 1e7) * 1e-7
    adc = pp.make_adc(num_samples=nAdc, dwell=dwell, system=system)
    adc.delay = round((ro.rise_time + ro.flat_time / 2 - dwell * nAdc / 2) * 1e6) * 1e-6

    byParts = pp.split_gradient_at(grad=by, time_point=byDur / 2, system=system)
    byUp, byDown, _ = pp.align(right=byParts[0], left=[byParts[1], ro])
    byDownUp = pp.add_gradients((byDown, byUp), system=system)

    # partial Fourier: lines from +nYpre down to -NY/2
    nYmeas = int(round(PART_FOURIER * NY))
    nYpre = nYmeas - (NY // 2 + 1)
    roPre = pp.make_trapezoid(channel='x', area=-ro.area / 2, system=system)
    byPre = pp.make_trapezoid(channel='y', area=nYpre * dky, system=system)
    roPre, byPre = pp.align(right=roPre, left=byPre)
    byPre = pp.make_trapezoid(channel='y', area=byPre.area, duration=pp.calc_duration(roPre, byPre), system=system)

    # navigators at ky = 0, then back to kx = 0
    navPre = pp.make_trapezoid(channel='x', area=-ro.area / 2, system=system)
    navRew = pp.make_trapezoid(channel='x', area=-(-ro.area / 2 + (N_NAV % 2) * ro.area), system=system)
    dNav = pp.calc_duration(navPre) + N_NAV * dRO + pp.calc_duration(navRew)

    cr = pp.make_trapezoid(channel='z', area=0.5 * gz_ref.area, system=system)

    # --- timing ----------------------------------------------------------------------------
    dExc, dGzr, dCr = pp.calc_duration(rfexc, gz_ex), pp.calc_duration(gzr_ex), pp.calc_duration(cr)
    dRef, dPre = pp.calc_duration(rfref, gz_ref), pp.calc_duration(roPre, byPre)
    tExc = rfexc.delay + pp.calc_rf_center(rfexc)[0]
    tRef = rfref.delay + pp.calc_rf_center(rfref)[0]
    tExcRef = (dExc - tExc) + dGzr + dNav + dCr + tRef        # 90° centre -> 180° centre, without diffusion
    tRefEcho = (dRef - tRef) + dCr + dPre + (nYpre + 0.5) * dRO

    bvals = np.array([b for b, _ in protocol], float)
    dirs = np.array([np.asarray(d, float) / (np.linalg.norm(d) or 1) for _, d in protocol])
    bMax = bvals.max()

    # The worst direction is the one with the largest component: there one axis runs at max_grad.
    nWorst = np.max(np.abs(dirs[bvals > 0]), axis=1).min() if bMax > 0 else 1
    gMax = system.max_grad / nWorst
    rise = np.ceil(gMax / system.max_slew / rast) * rast

    def diffusion(te):
        gap1, gap2 = te / 2 - tExcRef, te / 2 - tRefEcho
        dDiff = np.floor(min(gap1, gap2) / rast) * rast
        flat = dDiff - 2 * rise
        bigDelta = gap1 + 2 * dCr + dRef
        small = rise + flat
        b = (2 * np.pi * gMax) ** 2 * (small**2 * (bigDelta - small / 3) + rise**3 / 30 - small * rise**2 / 6) * 1e-6
        return dDiff, flat, bigDelta, (b if flat >= 0 else 0)

    te = np.ceil(2 * max(tExcRef, tRefEcho) / 1e-4) * 1e-4   # shortest TE on a 0.1 ms grid ...
    while diffusion(te)[3] < bMax:                          # ... that reaches the largest b
        te += 1e-4
    dDiff, flatDiff, bigDelta, bAtMax = diffusion(te)
    print(f'TE {te * 1e3:.1f} ms, delta {(rise + flatDiff) * 1e3:.2f} ms, Delta {bigDelta * 1e3:.2f} ms')

    delayTE1 = np.round((te / 2 - tExcRef - dDiff) / rast) * rast
    delayTE2 = np.round((te / 2 - tRefEcho - dDiff) / rast) * rast
    dVol = dExc + dGzr + dNav + 2 * dDiff + delayTE1 + 2 * dCr + dRef + delayTE2 + dPre + nYmeas * dRO
    delayTR = np.round((TR - dVol) / rast) * rast
    assert delayTR >= 0, f'TR too short, minimum {dVol * 1e3:.1f} ms'

    # --- the volumes -----------------------------------------------------------------------
    for iVol, (b, n) in enumerate(zip(bvals, dirs)):
        if b > 0:
            g = gMax * np.sqrt(b / bAtMax)
            diff = [pp.make_trapezoid(channel=ch, amplitude=g * c, rise_time=rise, flat_time=flatDiff, system=system)
                    for ch, c in zip('xyz', n) if abs(c) > 1e-6]
        else:
            diff = [pp.make_delay(dDiff)]       # same timing for b = 0, so TE does not change
        print(f'volume {iVol}: b = {b:g} s/mm^2' + (f', G = {g / system.gamma * 1e3:.1f} mT/m' if b > 0 else ''))

        seq.add_block(rfexc, gz_ex)
        seq.add_block(gzr_ex)
        labels = [pp.make_label(label='SLC', type='SET', value=0),
                  pp.make_label(label='REP', type='SET', value=iVol)]
        seq.add_block(navPre)
        for i in range(N_NAV):
            if i == 0:
                seq.add_block(ro, adc, *labels, pp.make_label(label='NAV', type='SET', value=True))
            else:
                seq.add_block(ro if i % 2 == 0 else roNeg, adc)
        seq.add_block(navRew)
        seq.add_block(*diff)
        if delayTE1 > 0:
            seq.add_block(pp.make_delay(delayTE1))
        seq.add_block(cr)
        seq.add_block(rfref, gz_ref)
        seq.add_block(cr)
        seq.add_block(*diff)
        if delayTE2 > 0:
            seq.add_block(pp.make_delay(delayTE2))
        seq.add_block(roPre, byPre)
        for i in range(nYmeas):
            line = ro if i % 2 == 0 else roNeg
            if i == 0:
                seq.add_block(line, byUp, adc, pp.make_label(label='NAV', type='SET', value=False))
            elif i == nYmeas - 1:
                seq.add_block(line, byDown, adc)
            else:
                seq.add_block(line, byDownUp, adc)
        if delayTR > 0:
            seq.add_block(pp.make_delay(delayTR))

    ok, errors = seq.check_timing()
    print('timing check passed' if ok else f'timing check FAILED: {errors[:3]}')

    seq.set_definition(key='Name', value='team16_dwi_se_epi')
    seq.set_definition(key='FOV', value=[fovX, fovY, SLICE_THICKNESS])
    seq.set_definition(key='SliceThickness', value=SLICE_THICKNESS)
    seq.set_definition(key='NSlices', value=1)
    seq.set_definition(key='Nx', value=NX)
    seq.set_definition(key='Ny', value=NY)
    seq.set_definition(key='TE', value=te)
    seq.set_definition(key='TR', value=TR)
    seq.set_definition(key='PartialFourier', value=PART_FOURIER)
    seq.set_definition(key='NyMeasured', value=nYmeas)
    seq.set_definition(key='NyBeforeCenter', value=nYpre)
    seq.set_definition(key='RampSampling', value=RAMP_SAMPLING)
    seq.set_definition(key='ROduration', value=roDur)
    seq.set_definition(key='NavigatorLines', value=N_NAV)
    seq.set_definition(key='NVolumes', value=len(bvals))
    seq.set_definition(key='BValues', value=list(bvals))

    if plot_file:
        plot(seq, dVol, plot_file)
    return seq, bvals, dirs


def plot(seq, dVol, filename):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # last volume (largest b), then the k-space of the first one
    t0 = seq.duration()[0] - TR
    sp = seq.plot(time_range=(t0, t0 + dVol), time_disp='ms', grad_disp='mT/m', show_blocks=False,
                  plot_now=False, stacked=True)
    sp.fig1.set_size_inches(10, 9)
    sp.fig1.suptitle(f'last volume, b = {PROTOCOL[-1][0]} s/mm² (time from the start of the scan)')
    sp.fig1.tight_layout()
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    sp.fig1.savefig(filename, dpi=110)

    kAdc, k, *_ = seq.calculate_kspace()
    nPerVol = kAdc.shape[1] // int(seq.get_definition('NVolumes'))
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(kAdc[0, :nPerVol], kAdc[1, :nPerVol], 'r.', ms=1.5)
    ax.set(xlabel='kx [1/m]', ylabel='ky [1/m]', title='k-space samples, one volume', aspect='equal')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(filename).replace('.png', '_kspace.png'), dpi=110)
    plt.close('all')


def write_fsl(out, bvals, dirs):
    np.savetxt(out / 'bvals', bvals[None, :], fmt='%g')
    np.savetxt(out / 'bvecs', np.where(bvals[None, :] > 0, dirs.T, 0), fmt='%.6f')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument('--plot', action='store_true')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    seq, bvals, dirs = build(plot_file=args.out / 'figures' / 'sequence.png' if args.plot else None)
    seq.write(str(args.out / 'sequence.seq'))
    write_fsl(args.out, bvals, dirs)
    print(f'written: {args.out}/sequence.seq, bvals, bvecs ({len(bvals)} volumes)')
