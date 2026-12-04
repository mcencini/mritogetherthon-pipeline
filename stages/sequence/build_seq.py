import traceback
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pypulseq as pp
from pypulseq.make_sigpy_pulse import sigpy_n_seq

EXPORT = Path('./')  
seq_filename = str(EXPORT / 'sequence.seq')
# ---- geometry ----
fov = (240e-3, 120e-3)                              # (fov_x, fov_y) or one value for a square FOV [m]
n_x = 128
n_y = 64
slice_thickness = 3e-3                              # [m]
n_slices = 1
slice_gap_factor = 3                                # center-to-center distance in units of the slice thickness
# ---- contrast / timing ----
te = 30e-3                                          # [s] ~ 3*T1
tr = 4.0                                            # [s], for all slices together
n_reps = 2
optimal_bvalues = [
    0,
    1,
    3,
    9,
    18,
    32,
    54,
    88,
    147,
    200,
    230,
    450,
    500,
    1000,
    1500,
]
many_bvalues = [
    1,
    3,
    9,
    18,
    32,
    54,
    88,
    110,
    147,
    180,
    200,
    230,
    270,
    300,
    350,
    400,
    450,
    500,
    600,
    800,
    1000,
    1500,
    2000,
]  # [ 300., 600., 1000., 1500., 2000.]          # [s/mm^2], 0 = no diffusion weighting is added automatically


b_values = optimal_bvalues

diff_axes = ['b']#['a', 'b', 'c']                         # 'x', 'y', 'z' or a vector, e.g. (1, 1, 0)
directions = {'a': (1, 1, 1), 'b': (1, -1, 0), 'c': (1, 1, -2)}
# ---- EPI readout ----
ramp_sampling = 30                                  # [%] of the ADC window on the RO ramps, 0 = flat top only
part_fourier = 0.75                                 # fraction of PE lines measured, e.g. 0.75 = 6/8
n_nav = 3


def bValue(g, rise, flat, bigDelta):
    # Stejskal-Tanner for a trapezoid pair, g in Hz/m -> b in s/mm^2
    smallDelta = rise + flat
    b = (2 * np.pi * g)**2 * ( smallDelta**2*(bigDelta - smallDelta/3) + rise**3/30 - smallDelta* rise **2/6 )
    return b * 1e-6

def g_from_b (b, rise, flat, bigDelta):
    # Stejskal-Tanner for a trapezoid pair, g in Hz/m -> b in s/mm^2
    smallDelta = rise + flat
    g = np.sqrt(b * 1e6/( smallDelta**2*(bigDelta - smallDelta/3) + rise**3/30 - smallDelta* rise **2/6 ))/(2 * np.pi)
    return g

system = pp.Opts(
    max_grad=90,
    grad_unit='mT/m',
    max_slew=130,
    slew_unit='T/m/s',
    rf_ringdown_time=100e-6,
    rf_dead_time=100e-6,
)
rast = system.grad_raster_time
apodization = 0.3


rfexc, gz_ex, gzr_ex = pp.make_sinc_pulse(np.pi/2, apodization=apodization, duration=4e-3, time_bw_product=4, slice_thickness=slice_thickness, return_gz=True, use='excitation', system=system)

rfref, gz_ref, _ = sigpy_n_seq(np.pi, duration=4.5e-3, time_bw_product=4, slice_thickness=slice_thickness, return_gz=True, use='refocusing', system=system, pulse_cfg=pp.SigpyPulseOpts(pulse_type='slr', ptype='se'), plot=False)

gzScale = 0.5
gz_ref = pp.scale_grad(gz_ref, gzScale, system=system)

bwPixel = 1800                   # [Hz/pixel]
roDur = 1/bwPixel                       # [s]
roDur = np.ceil(roDur / rast) * rast

fovX, fovY = (fov, fov) if np.isscalar(fov) else fov

xBlip = 1/fovX     # delta k_x
yBlip = 1/fovY     # delta k_y
xRO = n_x*xBlip         # k-space extent of one readout line

byDur = 2 * np.sqrt(yBlip / system.max_slew)
byDur = np.ceil(byDur / rast / 2) * rast * 2          # round up to 2 x raster (given)

by = pp.make_trapezoid('y', area=-yBlip, duration=byDur, system=system)

roFlat = np.round((roDur*(1-ramp_sampling/100)) / rast) * rast
sRamp = (roDur-roFlat)/2
roAmp = (xRO+system.max_slew*sRamp**2)/roDur
roRise = np.ceil(np.max([roAmp / system.max_slew, sRamp + byDur / 2])/ rast - 1e-9) * rast
roAmp = xRO / (roDur - sRamp**2/roRise)
ro = pp.make_trapezoid('x', amplitude=roAmp, rise_time=roRise, flat_time=roFlat, system=system)

roNeg = pp.scale_grad(ro, -1, system=system)

dRO = pp.calc_duration(ro)

adcSamples = int(np.ceil(roDur / (xBlip / ro.amplitude) / 4)) * 4
adcDwell = np.floor(roDur / adcSamples * 1e7) * 1e-7      

adc = pp.make_adc(num_samples=adcSamples, dwell=adcDwell, system=system)

adc.delay = roRise + roFlat/2 - (adcSamples * adcDwell)/2
adc.delay = round(adc.delay * 1e6) * 1e-6
onRamp = max(0, adcSamples * adcDwell - ro.flat_time) / (adcSamples * adcDwell)

byParts = pp.split_gradient_at(grad=by, time_point=byDur / 2, system=system)
byUp, byDown, _ = pp.align(right=byParts[0], left=[byParts[1], ro])

byDownUp = pp.add_gradients([byDown,byUp], system=system)

nYpost = n_y // 2 + 1

nYmeas = int(n_y * part_fourier)
nYpre = nYmeas - nYpost

roPre = pp.make_trapezoid('x', area=-ro.area / 2, system=system)
byPre = None
if nYpre > 0:
    byPre = pp.make_trapezoid('y', area=nYpre * yBlip, system=system)
    roPre, byPre = pp.align(right=roPre, left=byPre)
    byPre = pp.make_trapezoid(channel='y', area=byPre.area, duration=pp.calc_duration(roPre, byPre), system=system)
prePhasers = [g for g in (roPre, byPre) if g is not None]

nNav = n_nav
dNav = 0
if nNav > 0:
    navPre = pp.make_trapezoid('x', area=-ro.area / 2, system=system)
    kxNavEnd = -ro.area / 2 + (nNav % 2) * ro.area
    navRew = pp.make_trapezoid('x', area=-kxNavEnd, system=system)
    dNav = pp.calc_duration(navPre)+nNav*pp.calc_duration(ro)+pp.calc_duration(navRew)


crArea = gz_ref.area/2 #slice_thickness = 3e-3 ---> slice_thickness * crArea = 3
cr = pp.make_trapezoid('z', area=crArea, system=system)


sliceDist = slice_gap_factor * slice_thickness
iCenter = n_slices // 2
if n_slices == 1:
    slicePos, sliceOrder = np.zeros(1), [0]
else:
    slicePos = (np.arange(n_slices) - iCenter)*sliceDist
    sliceOrder = list(range(0, n_slices, 2)) + list(range(1, n_slices, 2))

dExc = pp.calc_duration(rfexc, gz_ex)
dGzr = pp.calc_duration(gzr_ex)

dCr = pp.calc_duration(cr)
dRef = pp.calc_duration(rfref, gz_ref)
dPre = pp.calc_duration(*prePhasers)        
tExc = rfexc.delay + pp.calc_rf_center(rfexc)[0]

tRef = rfref.delay + pp.calc_rf_center(rfref)[0]
tExcRefMin = (dExc - tExc) + dGzr + dNav + dCr + tRef
tRefEchoMin = (dRef - tRef) + dCr + dPre + nYpre * dRO + dRO/2
teMin = 2 * max(tExcRefMin, tRefEchoMin)

# --- fix te ---
if te<teMin:
    print(f"Adjusting {te=} to {teMin=}")
    te = teMin
def diffTiming(teX):
    gap1 = teX / 2 - tExcRefMin
    gap2 = teX / 2 - tRefEchoMin
    dDiff = np.floor(min(gap1, gap2) / rast) * rast
    flatDiff = dDiff - 2 * riseDiff
    bigDelta = gap1 + 2*dCr + dRef
    return dDiff, flatDiff, bigDelta
t_max_dir = []
for k in directions:
    diffDir = np.asarray(directions[k], dtype=float)
    diffDir = diffDir / np.linalg.norm(diffDir)
    t_max_dir.append(np.max(np.abs(diffDir)))
gDiffMax = system.max_grad / max(t_max_dir)
riseDiff = np.ceil(gDiffMax / system.max_slew / rast) * rast
dDiff, flatDiff, bigDelta = diffTiming(te)
bMax = bValue(gDiffMax, riseDiff, flatDiff, bigDelta) if flatDiff >= 0 else 0
if bMax < max(b_values):
    teNeed = te
    while True:
        teNeed += 1e-4
        _, fD, bD = diffTiming(teNeed)
        if fD >= 0 and bValue(gDiffMax, riseDiff, fD, bD) >= max(b_values):
            break
    print(f"Adjusting {te=} to {teNeed=}")
    te = teNeed
    dDiff, flatDiff, bigDelta = diffTiming(te)

delayTE1 = np.round((te / 2 - tExcRefMin - dDiff) / rast) * rast       # before the 180° (after the 1st diffusion gradient)
delayTE2 = np.round((te / 2 - tRefEchoMin - dDiff) / rast) * rast      # after the 180° (after the 2nd diffusion gradient)

dSlice = dExc + dGzr + dNav + 2 * dDiff + delayTE1 + 2 * dCr + dRef + delayTE2 + dPre + nYmeas * dRO
delayTR = np.round((tr/n_slices - dSlice) / rast) * rast

phaseExc0 = rfexc.phase_offset
phaseRef0 = rfref.phase_offset
tCenterExc = pp.calc_rf_center(rfexc)[0]        # pulse center, measured from the start of the RF shape
tCenterRef = pp.calc_rf_center(rfref)[0]


seq = pp.Sequence(system)
volumes = [(0, None)] + [(b, k) for b in b_values for k in diff_axes]
final_bs = [int(a[0]) for a in volumes]
with open(EXPORT/"bvals", "w") as f:
    print(*final_bs, sep=" ", file=f)
with open(EXPORT/"bvecs", "w") as f:
    for i in range(3):
        direct = [directions[a[1]][i] if a[1] is not None else 0 for a in volumes]
        print(*direct, sep=" ", file=f)
for iRep, (b_value, diff_axis) in enumerate(volumes):
    for iSlice in sliceOrder:
        # --- slice position: frequency offset + phase correction ---
        if n_slices > 1:
            rfexc.freq_offset = gz_ex.amplitude * slicePos[iSlice]
            rfexc.phase_offset = phaseExc0 - 2*np.pi* rfexc.freq_offset *tCenterExc     # phaseExc0, tCenterExc
            rfref.freq_offset = gz_ref.amplitude * slicePos[iSlice]
            rfref.phase_offset = phaseRef0 - 2*np.pi* rfref.freq_offset *tCenterRef     # phaseRef0, tCenterRef

        # --- excitation + slice rephaser ---
        seq.add_block(rfexc, gz_ex)
        seq.add_block(gzr_ex)
        # Labels are stored with a block and tell the recon what an ADC is:
        #   SLC = spatial slice index, REP = repetition, NAV = navigator line (True) or image line (False).
        # SET labels keep their value until they are set again, so they are only needed once per slice:
        # on the 1st ADC block of the slice (1st navigator, or 1st EPI line if there are no navigators).
        sliceLabels = [pp.make_label(label='SLC', type='SET', value=iSlice),
                       pp.make_label(label='REP', type='SET', value=iRep)]

        # --- navigators (ky = 0, label NAV), then rewind kx ---
        if nNav > 0:
            seq.add_block(navPre)
            for iNav in range(nNav):
                roNav = roNeg if iNav%2 else ro
                if iNav == 0:
                    seq.add_block(roNav, adc, *sliceLabels, pp.make_label(label='NAV', type='SET', value=True))
                    sliceLabels = []          # already set
                else:
                    seq.add_block(roNav, adc)
            seq.add_block(navRew)
        # --- get diffusion gradient ---
        diffGrads = []
        if b_value > 0:
            diffDir = directions[diff_axis]
            diffDir = np.asarray(diffDir, dtype=float)
            diffDir = diffDir / np.linalg.norm(diffDir)
            gDiff = g_from_b(b_value, riseDiff, flatDiff, bigDelta)
            # one trapezoid per axis (component of diffDir), all with the same timing -> one block
            for ch, n in zip('xyz', diffDir):
                if abs(n) > 1e-6:
                    diffGrads.append(pp.make_trapezoid(ch, amplitude=gDiff*n, flat_time=flatDiff, rise_time=riseDiff, fall_time=riseDiff, system=system))
        else:
            diffGrads.append(pp.make_delay(dDiff))
        # --- 1st diffusion gradient ---
        seq.add_block(*diffGrads)
        if delayTE1 > 0:
            seq.add_block(pp.make_delay(delayTE1))

        seq.add_block(cr)
        seq.add_block(rfref,gz_ref)
        seq.add_block(cr)

        # --- 2nd diffusion gradient (same sign: the 180° inverts the phase) ---
        seq.add_block(*diffGrads)
        if delayTE2 > 0:
            seq.add_block(pp.make_delay(delayTE2))
            
        seq.add_block(*prePhasers)
        for iLine in range(nYmeas):
            roLine = roNeg if iLine%2 else ro

            blip = {0:byUp, nYmeas-1:byDown}.get(iLine, byDownUp)
            if iLine == 0:
                # first line: labels of the slice (if not set by a navigator), navigator flag off
                seq.add_block(roLine, blip, adc, *sliceLabels, pp.make_label(label='NAV', type='SET', value=False))
            else:
                seq.add_block(roLine, blip, adc)

        # --- fill up to TR / n_slices ---
        if delayTR > 0:
            seq.add_block(pp.make_delay(delayTR))

ok, error_report = seq.check_timing()
if ok:
    print('Timing check passed successfully')
else:
    print('Timing check failed. Error listing follows:')
    [print(e) for e in error_report]

# test_report: summary (number of blocks, TE/TR estimate, max gradient and slew rate, ...).
# Note: its TE is the first navigator echo (not the image TE), and its slew rate is the vector norm
# over all axes (can be above the per-axis limit while every axis is fine).
print(seq.test_report())

seq.set_definition(key='Name', value='epi_se_rs')
# geometry / resolution
seq.set_definition(key='FOV', value=[fovX, fovY, slice_thickness])
seq.set_definition(key='SliceThickness', value=slice_thickness)
seq.set_definition(key='NSlices', value=n_slices)
seq.set_definition(key='SliceGapFactor', value=slice_gap_factor)    # center-to-center / thickness
seq.set_definition(key='Nx', value=n_x)
seq.set_definition(key='Ny', value=n_y)
# timing
seq.set_definition(key='TE', value=te)
seq.set_definition(key='TR', value=tr)
# EPI readout
seq.set_definition(key='PartialFourier', value=part_fourier)
seq.set_definition(key='NyMeasured', value=nYmeas)                  # imaging lines per shot
seq.set_definition(key='NyBeforeCenter', value=nYpre)               # lines before ky = 0
seq.set_definition(key='RampSampling', value=ramp_sampling)         # [%] of the ADC window on the RO ramps
seq.set_definition(key='ROduration', value=roDur)
seq.set_definition(key='NavigatorLines', value=nNav)                # ky = 0 lines after the excitation, label NAV
# diffusion
seq.set_definition(key='BValue', value=[0]+list(b_values))                     # [s/mm^2]
seq.set_definition(key='DiffusionDirection', value=[list(directions[k]) for k in directions])   # x = RO, y = PE, z = slice


Path(seq_filename).parent.mkdir(parents=True, exist_ok=True)
seq.write(seq_filename)
print(f'written: {seq_filename}')
