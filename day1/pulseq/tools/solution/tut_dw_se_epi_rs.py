"""
Hands-on tutorial: diffusion-weighted spin-echo EPI with pypulseq
==================================================================

One slice of the sequence (blocks in time order):

|  90°  |gzr| nav +-+ |  diff 1  | delayTE1 |cr| 180° |cr|  diff 2  | delayTE2 |pre|  EPI echo train (blips) ........  |
    ^                                              ^                                              ^
    |<------------------- TE/2 ------------------->|<------------------- TE/2 ------------------->|
  center of 90°                              center of 180°                              echo (ky = 0)

    90°, 180°   excitation / refocusing pulse with slice-select gradient      (STEP 2)
    gzr         slice rephaser                                                (STEP 2)
    nav +-+     navigator lines at ky = 0, alternating RO polarity            (STEP 5)
    diff 1/2    diffusion gradients (Stejskal-Tanner)                         (STEP 9)
    delayTE1/2  fill time so that the 180° is at TE/2 and the echo at TE      (STEP 8, 10)
    cr          crushers                                                      (STEP 6)
    pre         RO / PE prephaser to the first k-space line                   (STEP 4)
    EPI         bipolar readout with ramp sampling and partial Fourier        (STEP 3, 4)

Features
    - bipolar, continuous EPI readout with ramp sampling
    - partial Fourier in phase-encoding direction
    - navigator echoes (ky = 0) for odd/even phase correction
    - Stejskal-Tanner diffusion gradients with a target b-value
    - multi-slice, interleaved, with one slice always at the isocenter

Units (pypulseq works in SI units, gradients already multiplied by gamma):
    time s,  length m,  frequency Hz,  gradient amplitude Hz/m,  slew rate Hz/m/s,
    gradient area = k-space position 1/m.     mT/m = (Hz/m) / gamma * 1e3,  gamma = 42.576e6 Hz/T

The script is split into numbered blocks (STEP 1 ... STEP 12).
Work through them one by one: each block prints what it created.

This is the REFERENCE SOLUTION of the workshop (level1_beginner.py / level2_advanced.py).
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]                         # repository folder
sys.path.insert(0, str(ROOT))
import tools.workshop_env  # noqa: E402,F401  (runs this file in the workshop environment)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pypulseq as pp  # noqa: E402
from pypulseq.make_sigpy_pulse import sigpy_n_seq  # noqa: E402

from tools.rf_profile import compare_ref_profiles, show_or_save  # noqa: E402


def main(
    plot: bool = True,
    test_report: bool = True,
    write_seq: bool = True,
    seq_filename: str = str(ROOT / 'tools' / 'export' / 'solution.seq'),
    *,
    # ---- geometry ----
    fov: float | tuple[float, float] = (240e-3, 120e-3),   # (fov_x, fov_y) or one value for a square FOV [m]
    n_x: int = 128,
    n_y: int = 64,
    slice_thickness: float = 3e-3,                       # [m]
    n_slices: int = 5,
    slice_gap_factor: float = 3,                       # center-to-center distance in units of the slice thickness
    # ---- contrast / timing ----
    te: float | str = 47e-3,                             # [s] or 'min' for this sequence
    tr: float = 8.0,                                     # [s], for all slices together
    n_reps: int = 1,
    b_value: float = 500,                                # [s/mm^2], 0 = no diffusion weighting
    diff_axis: str | tuple[float, float, float] = 'x',   # 'x', 'y', 'z' or a vector, e.g. (1, 1, 0)
    fat_suppression: bool = False,                        # spectral fat-saturation pulse before each excitation
    field_strength_t: float = 1.5,                        # [T], used only for fat resonance frequency
    fat_pulse_duration: float = 0.012,                    # [s]
    fat_time_bandwidth: float = 2.0,                      # Gaussian pulse time-bandwidth product
    fat_flip_angle_deg: float = 90.0,
    fat_chemical_shift_ppm: float = -3.45,                # fat relative to water [ppm]
    fat_spoiler_cycles: float = 4.0,                      # phase cycles across one slice thickness
    fat_suppression_method: str | None = None,            # none, chess, spir, spair, stir
    fat_inversion_time: float = 0.243,                    # [s], inversion-center to excitation-center
    spir_flip_angle_deg: float = 180.0,                    # nonadiabatic spectral inversion
    spair_pulse_duration: float = 0.030,                   # [s], spectrally selective adiabatic inversion
    spair_beta: float = 200.0,                             # [1/s], hyperbolic secant AM parameter
    spair_mu: float = 1.5,                                 # hyperbolic secant FM sweep parameter
    spair_adiabaticity: float = 4.0,
    stir_pulse_duration: float = 0.006,                    # [s], slice-selective inversion
    stir_slice_factor: float = 2.0,                        # inversion thickness / imaging thickness
    stir_time_bandwidth: float = 8.0,                      # broader slice inversion profile
    # ---- EPI readout ----
    ramp_sampling: float = 30,                           # [%] of the ADC window on the RO ramps, 0 = flat top only
    bw_pixel: float = 1920,                              # [Hz/pixel] along readout
    part_fourier: float = 0.75,                          # fraction of PE lines measured, e.g. 0.75 = 6/8
    n_nav: int = 3,                                      # navigator echoes after the excitation, 0 = none
):
    # ======================================================================================
    # STEP 1: system limits
    # ======================================================================================
    # Gradient/RF limits of the scanner. pypulseq checks every event against these values.
    # Use values slightly below the real hardware limits.
    #
    #   max_grad   maximum gradient amplitude per axis          (internally converted to Hz/m)
    #   max_slew   maximum slew rate per axis                   (internally converted to Hz/m/s)
    #   rf_dead_time / rf_ringdown_time: the RF amplifier needs time before and after a pulse,
    #   pypulseq adds them automatically as RF delay and as extra block duration:
    #
    #       block   |<----------------------- duration ------------------------->|
    #       RF      | dead time |~~~~~~~~~~~ RF pulse ~~~~~~~~~~~| ringdown time |
    #               |  100 us   |                                |     100 us    |
    #
    # Raster times (defaults): gradients 10 us, RF 1 us, ADC 100 ns, blocks 10 us.
    # Every gradient timing (ramps, flat top, delays) must be a multiple of the gradient raster.
    system = pp.Opts(
        max_grad=90,
        grad_unit='mT/m',
        max_slew=130,
        slew_unit='T/m/s',
        rf_ringdown_time=100e-6,
        rf_dead_time=100e-6,
    )
    seq = pp.Sequence(system)
    rast = system.grad_raster_time          # 10 us

    # Preparation type. Preserve the previous boolean API: True means CHESS
    # when a method is not explicitly supplied.
    method = (fat_suppression_method or ('chess' if fat_suppression else 'none')).lower()
    if method not in ('none', 'chess', 'spir', 'spair', 'stir'):
        raise ValueError('fat_suppression_method must be none, chess, spir, spair or stir')
    rf_fat = fat_spoiler = gz_inversion = None
    dFat = 0.0
    fat_delay = 0.0
    water_response = None
    fat_offset_hz = system.gamma * field_strength_t * fat_chemical_shift_ppm * 1e-6
    if method != 'none':
        if field_strength_t <= 0 or slice_thickness <= 0 or fat_spoiler_cycles <= 0:
            raise ValueError('Field strength, slice thickness and spoiler strength must be positive')
        if method in ('chess', 'spir'):
            if fat_pulse_duration <= 0 or fat_time_bandwidth <= 0:
                raise ValueError('Spectral pulse duration and time-bandwidth must be positive')
            flip = fat_flip_angle_deg if method == 'chess' else spir_flip_angle_deg
            if not 0 < flip <= 180:
                raise ValueError('Spectral pulse flip angle must be in (0, 180] degrees')
            rf_fat = pp.make_gauss_pulse(
                flip_angle=np.deg2rad(flip), duration=fat_pulse_duration,
                time_bw_product=fat_time_bandwidth, freq_offset=fat_offset_hz,
                system=system, use='saturation' if method == 'chess' else 'inversion')
            # Small-tip estimate; inversion-response accuracy requires Bloch simulation.
            water_response = float(abs(np.sum(rf_fat.signal * np.exp(
                2j * np.pi * fat_offset_hz * rf_fat.t))) / np.sum(np.abs(rf_fat.signal)))
            if water_response > 0.2:
                import warnings
                warnings.warn(f'{method.upper()} pulse has small-tip water response {water_response:.2f}; '
                              'adjust the pulse and validate its Bloch response.', stacklevel=2)
        elif method == 'spair':
            if min(spair_pulse_duration, spair_beta, spair_mu, spair_adiabaticity) <= 0:
                raise ValueError('SPAIR pulse parameters must be positive')
            rf_fat = pp.make_adiabatic_pulse(
                pulse_type='hypsec', duration=spair_pulse_duration, beta=spair_beta,
                mu=spair_mu, adiabaticity=spair_adiabaticity, freq_offset=fat_offset_hz,
                system=system, use='inversion')
            # Approximate sweep width is mu*beta/pi, not a full excitation profile.
            if abs(fat_offset_hz) <= spair_mu * spair_beta / np.pi:
                import warnings
                warnings.warn('SPAIR sweep approaches the water frequency; '
                              'validate fat and water Bloch profiles at the selected field.', stacklevel=2)
        else:  # STIR: slice-selective but non-spectral inversion of fat and water.
            if stir_pulse_duration <= 0 or stir_time_bandwidth <= 0 or stir_slice_factor < 1:
                raise ValueError('STIR duration must be positive and slice factor >= 1')
            rf_fat, gz_inversion, _ = pp.make_sinc_pulse(
                flip_angle=np.pi, duration=stir_pulse_duration,
                slice_thickness=stir_slice_factor*slice_thickness,
                time_bw_product=stir_time_bandwidth, apodization=0.5, return_gz=True,
                system=system, use='inversion')
        fat_spoiler = pp.make_trapezoid(
            channel='z', area=fat_spoiler_cycles / slice_thickness, system=system)
        dFat = pp.calc_duration(rf_fat, gz_inversion) if gz_inversion is not None else pp.calc_duration(rf_fat)
        dFat += pp.calc_duration(fat_spoiler)
        if method == 'stir' and n_slices > 1 and stir_slice_factor >= slice_gap_factor:
            import warnings
            warnings.warn('STIR inversion slabs overlap adjacent slices; '
                          'validate cross-slice saturation and steady state.', stacklevel=2)
        if method in ('spir', 'spair') and n_slices > 1:
            import warnings
            warnings.warn('Spectral inversion is non-slice-selective and is repeated per slice; '
                          'validate cross-slice saturation and steady state for this multislice protocol.', stacklevel=2)

    # pypulseq in one picture: EVENTS and BLOCKS
    #     A sequence is a list of blocks, played one after the other without gaps.
    #     A block holds events: at most one RF, one gradient per axis (gx, gy, gz), one ADC, labels.
    #     All events of a block start at the block start (+ their own .delay), and the block lasts
    #     as long as its longest event (pp.calc_duration(e1, e2, ...) tells you how long):
    #
    #                    block 1                        block 2                    block 3
    #            |<--------------------->|<------------------------------------->|<---------->|
    #       RF   |   /\/\/\/\/\/\/\/\    |                                       |            |
    #       Gz   |  _________________    |                                       |            |
    #            | /                 \   |                                       |            |
    #       Gx   |                       |    ________________________________   |            |
    #            |                       |   /                                \  |            |
    #       ADC  |                       |       | | | | | | | | | | | | | |     |            |
    #            |                       |<----->|                               |            |
    #            |                       | adc.delay                             |            |
    #
    #       seq.add_block(rf, gz)         seq.add_block(gx, adc)                  seq.add_block(pp.make_delay(d))
    #
    #     Everything you create with pp.make_*(..., system=system) is checked against the limits above.


    # ======================================================================================
    # STEP 2: RF pulses
    # ======================================================================================
    # 2a) 90° excitation: windowed sinc
    #     A sinc in time is (nearly) a rectangle in frequency -> rectangular slice profile.
    #     time-bandwidth product TBW = duration * bandwidth  (number of zero crossings, sharper profile
    #     for larger TBW):    bandwidth = TBW / duration = 4 / 3 ms = 1333 Hz
    #     A slice-select gradient G turns frequency into position (f = G * z), so the slice thickness is
    #         thickness = bandwidth / G       ->      G = bandwidth / thickness   [Hz/m]
    #     apodization 0.5 = Hanning window over the sinc: fewer ripples in the slice profile.
    #
    #       RF
    #                                       _________
    #                                      /         \
    #                                     /           \
    #                                    /             \
    #                                   /   main lobe   \
    #                                  /                 \
    #                                 /                   \
    #                                /                     \
    #       _____________           /                       \           _____________
    #                    \_________/                         \_________/
    #                   side lobe (negative)                side lobe (negative)
    #
    #                   |<---------------- RF duration ---------------->|
    #
    #       gz          ________________________________________________
    #                  /                        ^                       \
    #                 /                   pulse center                   \
    #       _________/                                                    \                            ______
    #                                                                      \                          /
    #                                                                       \                        /
    #                                                                        \______________________/
    #
    #                                                                      gzr: area = -1/2 x area of gz
    #                                                                            (slice rephaser)
    #
    #     The RF pulse is played on the flat top of gz, its center in the middle of the flat top.
    #     Spins excited at the pulse center then dephase during the 2nd half of gz (= 1/2 of the gz area,
    #     the ramp down included). The rephaser gzr directly after gz has exactly -1/2 of the gz area and
    #     rephases them. (pypulseq makes gzr as short as possible: a triangle with a higher amplitude than
    #     gz; it is drawn with the same amplitude here so that the areas are easy to compare.)
    #     return_gz=True returns all three: pulse, slice-select gradient, rephaser.
    rfexc, gz_ex, gzr_ex = pp.make_sinc_pulse(
        flip_angle=90 * np.pi / 180,
        duration=3e-3,
        slice_thickness=slice_thickness,
        apodization=0.5,
        time_bw_product=4,
        return_gz=True,
        system=system,
        use='excitation',
    )


    # 2b) 180° refocusing, 1st try: the same sinc recipe with flip angle 180°
    #     phase_offset = pi/2: refocusing axis perpendicular to the excitation axis (CPMG condition).
    #     No rephaser needed: the 180° pulse is symmetric, the gradient areas before and after its
    #     center cancel each other (the 180° inverts the phase in between).
    rfref_sinc, gz_ref_sinc, _ = pp.make_sinc_pulse(
        flip_angle=np.pi,
        duration=6e-3,
        phase_offset=np.pi / 2,
        slice_thickness=slice_thickness,
        apodization=0.5,
        time_bw_product=5,
        return_gz=True,
        system=system,
        use='refocusing',
    )


    # 2c) 180° refocusing, 2nd try: SLR pulse (sigpy)
    #     The sinc idea "slice profile = Fourier transform of the pulse" is the small-tip approximation.
    #     It holds for small flip angles, but fails at 180°: the flip angle is not proportional to B1
    #     any more (sin(flip/2) saturates), so the edges of the slice get rounded and wide.
    #     The SLR (Shinnar-Le Roux) algorithm designs the pulse for the large flip angle directly.
    #     ptype='se' optimises the spin-echo (refocusing) profile. Same duration and TBW as the sinc
    #     -> a fair comparison.
    rfref_slr, gz_ref_slr, _ = sigpy_n_seq(
        flip_angle=np.pi,
        duration=6e-3,
        phase_offset=np.pi / 2,
        slice_thickness=slice_thickness,
        time_bw_product=5,
        system=system,
        return_gz=True,
        pulse_cfg=pp.SigpyPulseOpts(pulse_type='slr', ptype='se'),
        use='refocusing',
        plot=False,   # otherwise sigpy opens its own plots
    )


    # 2d) Wider refocusing slice
    #     The same bandwidth with a weaker slice-select gradient gives a thicker slice (thickness = BW / G).
    #     With gzScale = 0.6 the refocused slice is 1 / 0.6 = 1.67 x thicker than the excited one, so the
    #     edges of the excited slice are fully refocused, too:
    #
    #       refocused (180°)      __________________
    #                            |                  |
    #       excited (90°)        |    __________    |
    #                            |   |          |   |
    #       _____________________|___|__________|___|______________   z
    #
    #     pp.scale_grad scales amplitude AND the stored areas consistently.
    gzScale = 0.6
    gz_ref_sinc = pp.scale_grad(gz_ref_sinc, gzScale)
    gz_ref_slr = pp.scale_grad(gz_ref_slr, gzScale)


    # 2e) Compare the slice profiles (Bloch simulation, tools/rf_profile.py)
    #     refocusing efficiency (1 - Mz)/2: 1 = perfect 180°, 0 = no refocusing.
    #     The echo of a spin at position z is  excitation |Mxy(z)|  x  refocusing (1 - Mz(z))/2.
    #
    #       refocusing efficiency (1 - Mz)/2, same duration and TBW, slice gradient scaled by gzScale:
    #
    #        1 |             __                              1 |       ____________
    #          |           /    \                              |      /            \
    #          |          /      \                             |     |              |
    #          |         /        \                            |     |              |
    #        0 |________/          \_________                0 |_____|              |_____
    #               |<--- designed --->|                             |<- designed ->|
    #                   sinc 180°:                                      SLR 180°:
    #           no flat top, narrower than designed,              flat top, sharp edges,
    #           low peak B1                                       ~2 x the peak B1 of the sinc
    #
    if plot:
        compare_ref_profiles((rfexc, gz_ex, gzr_ex),
                             [(rfref_sinc, gz_ref_sinc, 'sinc 180°'), (rfref_slr, gz_ref_slr, 'SLR 180°')],
                             system=system, slice_thickness=slice_thickness)
    # the winner is used in the sequence:
    rfref, gz_ref = rfref_slr, gz_ref_slr


    # 2f) Peak B1 check: why not simply short pulses with a high bandwidth?
    #     rf.signal is the RF amplitude in Hz (= gamma * B1), divide by gamma for Tesla.
    #     Typical body-coil limit: ~20 uT (and SAR ~ B1^2 x duration limits the power).
    #
    #       change of the pulse            bandwidth = TBW / T    slice gradient = BW / thk    peak B1
    #       T / 2      (shorter pulse)           x 2                     x 2                    x 2
    #       TBW x 2    (sharper profile)         x 2                     x 2                   ~ x 2
    #       flip 90° -> 180°                     x 1                     x 1                    x 2
    #
    #     -> a short 180° with a sharp profile quickly exceeds the B1 limit (and the gradient limit).
    #        That is why the 180° is longer (6 ms) than the 90° (3 ms).
    for name, rf, gz in (('excitation', rfexc, gz_ex), ('refocusing sinc', rfref_sinc, gz_ref_sinc),
                         ('refocusing SLR', rfref_slr, gz_ref_slr)):
        b1Peak = np.max(np.abs(rf.signal)) / system.gamma
        print(f'{name}: peak B1 = {b1Peak * 1e6:.1f} uT, slice gradient {gz.amplitude / system.gamma * 1e3:.1f} mT/m')
        if b1Peak > 20e-6:
            print(f'  WARNING: {name} pulse exceeds 20 uT')


    # ======================================================================================
    # STEP 3: EPI readout (bipolar, continuous, ramp sampling)
    # ======================================================================================
    # EPI acquires all k-space lines after ONE excitation: the readout gradient alternates its sign
    # (one line left -> right, the next right -> left) and a small PE blip moves ky by one line in between:
    #
    #       ky
    #        ^     ---------------------->      line 0   (ro, +)
    #        |                            |     blip
    #        |     <----------------------      line 1   (roNeg, -)
    #        |     |                            blip
    #        |     ---------------------->      line 2   (ro, +)
    #        |                            |
    #        |                 ...
    #        +-------------------------------> kx
    #
    # The k-space grid follows from the field of view:
    #     delta k = 1 / FOV  (Nyquist: no aliasing inside the FOV),   resolution = FOV / N
    #     one line covers N * delta k = N / FOV  (from -N/2 to N/2 - 1 in units of delta k)
    #
    # Readout bandwidth: the ADC window of one line, T = roDur, sets the bandwidth per pixel, BW/px ~ 1 / T.
    # EPI uses a HIGH bandwidth, typically ~1000 - 2500 Hz/pixel: short lines -> short echo spacing ->
    # less distortion and T2* blurring. The price: a stronger readout gradient and more noise
    # (SNR ~ 1 / sqrt(BW)).
    bwPixel = bw_pixel
    roDur = np.round(1 / bwPixel / rast) * rast          # ADC window per line [s], on the gradient raster

    # fov: one value (square) or (fov_x, fov_y)
    fovX, fovY = (fov, fov) if np.isscalar(fov) else fov
    xBlip = 1 / fovX       # delta k_x [1/m]
    yBlip = 1 / fovY       # delta k_y [1/m]
    xRO = n_x / fovX       # k-space extent of one readout line [1/m]


    # 3a) PE blip
    #     The blip moves ky by one line between two readout lines. Its area must be exactly yBlip = 1/fovY.
    #     It should be as short as possible: it sits on the RO ramps (3d), so a short blip allows short
    #     RO ramps and therefore a short echo spacing (less distortion, shorter TE).
    #
    #     Shortest gradient with area A: a triangle that ramps up and down at the maximum slew rate S.
    #
    #                                         peak amplitude  G = S * T/2
    #                    /\                   area            A = 1/2 * T * G = S * T^2 / 4
    #                   /  \
    #                  /    \                 ->   T = 2 * sqrt(A / S)
    #                 /      \
    #       _________/        \__________
    #                |<- T -->|
    #
    #     Units in pypulseq: A in 1/m, S in Hz/m/s  ->  A/S in s^2  ->  T in s.
    #
    #     The duration is rounded UP to a multiple of 2 x the gradient raster (10 us): in 3d the blip
    #     is cut in half, and both halves must again lie on the raster.
    #     Rounding up makes the blip slightly longer -> make_trapezoid with area + duration uses a
    #     slightly lower slew rate, the area stays exactly yBlip.
    #
    #     Sign: negative area, because we start at the top of k-space (+ky) and walk down line by line.
    byDur = 2 * np.sqrt(yBlip / system.max_slew)
    byDur = np.ceil(byDur / rast / 2) * rast * 2
    by = pp.make_trapezoid(channel='y', area=-yBlip, duration=byDur, system=system)
    print(f'blip duration: {byDur * 1e6:.0f} us')


    # 3b) RO gradient with ramp sampling
    #     The ADC window roDur is centered on the RO trapezoid. Without ramp sampling the ADC only samples
    #     the flat top. With ramp sampling the ADC window is longer than the flat top, and the outer
    #     parts of the window lie on the ramps:
    #
    #                                                       v center of ro = rise + flat/2 = center of the ADC window
    #       G                             ____________________________________                        T = roDur  = ADC window = F + 2 s
    #                                    /                  :                 \                       F = roFlat = flat top
    #                                   /                   :                  \                      s = sRamp  = sampled part of ONE ramp
    #                                  /     flat top F     :                   \                     : = start / end of the ADC
    #                                 /      G constant,    :                    \
    #       ramp:                    /   kx step = delta kx :                     \                   1 column = 10 us, 1 row = 1.3 mT/m,
    #       G smaller,              /                       :                      \                  a 45° line = max slew rate
    #       kx steps               /                        :                       \
    #       smaller               /                         :                        \
    #                            /:                         :                         \
    #                           / :                         :                         :\
    #                          /  :                         :                         : \
    #                         /   :                         :                         :  \
    #                        /    :                         :                         :   \
    #                       /     :                         :                         :    \
    #                      /      :                         :                         :     \
    #                     /       :                         :                         :      \
    #                    /        :                         :                         :       \
    #                   /         :                         :                         :        \
    #                  /          :                         :                         :         \
    #       __________/           :                         :                         :          \__________
    #       ADC                    | | | | | | | | | | | | | | | | | | | | | | | | | |                samples evenly spaced in time (dwell)
    #                             |<--s-->|<--------------- F --------------->|<--s-->|
    #                             |<- T = ADC window roDur = adcSamples x adcDwell -->|
    #                 |<----- rise ------>|                                   |<----- rise ------>|
    #                 | adc.delay |
    #                 |<---------- rise + flat/2 ---------->|
    #
    #     ramp_sampling (%) is the fraction of the ADC window on the ramps:  2 s = T * ramp_sampling / 100
    #
    #     Area inside the ADC window (= kx distance covered while sampling), with ramp slope S = G / rise:
    #         flat top:          G * F
    #         sampled ramp part: a trapezoid from G - S*s up to G over the time s  ->  G*s - S*s^2/2  (x 2 ramps)
    #         sum:               G * F + 2*G*s - S*s^2  =  G * T - S * s^2
    #     It must be xRO = n_x / fovX:
    #         G * T - S * s^2 = xRO     ->     G = (xRO + S * s^2) / T
    #
    #     The unsampled part of the ramp (rise - s, at the bottom) is where the half blips go (3d).
    #     Why ramp sampling? For the same k-space line the gradient can be weaker and/or the line shorter
    #     -> shorter echo spacing. Price: non-uniform kx sampling, the recon has to regrid.
    roFlat = np.round(roDur * (1 - ramp_sampling / 100) / rast) * rast   # flat top on the gradient raster
    sRamp = (roDur - roFlat) / 2
    roAmp = (xRO + system.max_slew * sRamp**2) / roDur                   # 1st estimate: ramps at max slew
    # Ramp duration: the longer of
    #   - roAmp / max_slew          the shortest ramp the hardware allows
    #   - sRamp + byDur / 2         the sampled part plus room for half a blip below it
    # rounded up to the gradient raster (the -1e-9 avoids rounding up 30.0000000001 us to 40 us).
    roRise = max(np.ceil(roAmp / system.max_slew / rast), np.ceil((sRamp + byDur / 2) / rast - 1e-9)) * rast
    # If the ramp became longer, its slope S = G / roRise is lower than max_slew -> recompute G exactly:
    #     G * T - (G / roRise) * s^2 = xRO     ->     G = xRO / (T - s^2 / roRise)
    roAmp = xRO / (roDur - sRamp**2 / roRise)
    ro = pp.make_trapezoid(channel='x', amplitude=roAmp, rise_time=roRise, flat_time=roFlat, system=system)
    # every 2nd line runs in the opposite direction: same trapezoid with negative sign
    roNeg = pp.scale_grad(ro, -1)
    # one line = one RO trapezoid. The lines follow each other without gaps, so the duration of one
    # trapezoid is the echo spacing (time between two neighbouring k-space lines).
    dRO = pp.calc_duration(ro)
    print(f'RO: {roAmp / system.gamma * 1e3:.1f} mT/m, rise {roRise * 1e6:.0f} us, flat {roFlat * 1e6:.0f} us, '
          f'echo spacing {dRO * 1e3:.3f} ms')


    # 3c) ADC
    #     Nyquist: two neighbouring samples may be at most delta kx = xBlip apart in k-space.
    #     On the flat top, kx moves with speed G (1/m per s), so the dwell time must be <= xBlip / G.
    #     Number of samples over the whole window roDur:
    #         adcSamples >= roDur / (xBlip / G)        (rounded UP to a multiple of 4, a scanner requirement)
    #     The samples are spread evenly over roDur. On the ramps the gradient is weaker, so these samples
    #     lie closer together in k-space -> non-uniform kx, regridded in the recon (drawing above).
    #
    #     The dwell time must be a multiple of 100 ns: rounded DOWN, so the ADC is never longer than roDur.
    #
    #     kx positions of the samples of ONE line (equal time steps, but G changes on the ramps):
    #
    #       -kx,max                                   kx = 0                                    +kx,max
    #          | |  |  |   |   |   |   |   |   |   |   |   |   |   |   |   |   |   |  |  | |
    #          |<- ramp ->|<------------- flat top: step = dwell * G <= 1/FOVx ------------->|<- ramp ->|
    #           steps grow                                                               steps shrink
    #
    #     after regridding in the recon: n_x points, exactly 1/FOVx apart
    #          |   |   |   |   |   |   |   |   |   |   |   |   |   |   |   |   |   |   |   |
    adcSamples = int(np.ceil(roDur / (xBlip / ro.amplitude) / 4)) * 4
    adcDwell = np.floor(roDur / adcSamples * 1e7) * 1e-7
    adc = pp.make_adc(num_samples=adcSamples, dwell=adcDwell, system=system)
    #     Center the ADC on the RO gradient, so that kx = 0 is in the middle of the samples
    #     (see the drawing in the RO step above: center line, adc.delay):
    #
    #     adc.delay = rise + flat/2 - (adcSamples x adcDwell)/2
    #     Ramp sampling: s = 15 % of the ADC window on each ramp (30 % in total) = 40 % of the ramp duration,
    #     i.e. the ADC starts at 60 % of the ramp height. There G is only ~0.6 x the flat-top value, so the
    #     outermost kx steps are ~0.6 x delta kx and grow linearly with G up to delta kx = 1/FOVx on the
    #     flat top -> non-uniform kx, regridded in the recon.
    #
    #     The delay is rounded to 1 us (RF/ADC raster of the delay).
    adc.delay = ro.rise_time + ro.flat_time / 2 - adcDwell * adcSamples / 2
    adc.delay = round(adc.delay * 1e6) * 1e-6
    onRamp = max(0, adcSamples * adcDwell - ro.flat_time) / (adcSamples * adcDwell)
    print(f'ADC: {adcSamples} samples, dwell {adcDwell * 1e6:.2f} us, {onRamp * 100:.0f} % on ramps')


    # 3d) Blips on the RO ramps
    #     The blip is played where the RO gradient changes its sign, i.e. across the border between two
    #     blocks (one block = one line). A block can only contain what starts in it, so the blip is cut
    #     in two halves:
    #
    #                       block i (ro)                      block i+1 (roNeg)
    #                                               :
    #       RO  __________________________          :
    #                                     \         :
    #                                      \        :  <- ADC on: sampled part of the ramp (80 us)
    #                                       \       :
    #                                        \      :
    #                                         \     :
    #                                          \    :
    #                                           \   :  <- ADC off: unsampled part (120 us)
    #                                            \  :
    #                                             \ :
    #           .  .  .  .  .  .  .  .  .          \:           .  .  .  .  .  .  .  .  . 0
    #                                               \
    #                                               :\
    #           ADC off: unsampled part ->          : \
    #                                               :  \
    #                                               :   \
    #                                               :    \
    #                                               :     \
    #           ADC on: sampled part ->             :      \
    #                                               :       \
    #                                               :        \__________________________
    #                                               :
    #                                               :
    #                                        byUp     byDown
    #       PE  __________________________________    ____________________________________
    #                                             \  /
    #                                              \/
    #
    #       ADC      | | | | | | | | | | | | |             | | | | | | | | | | | | |
    #                                         |< ADC off >|
    #                                             |<>| <- blip (80 us), centered on the zero crossing
    #
    #     byUp     1st half, aligned to the END of a block    (pp.align right=...)
    #     byDown   2nd half, starts at the BEGINNING of a block (pp.align left=...)
    #     byDownUp both halves in one waveform (pp.add_gradients) for all middle lines
    #     Passing ro to pp.align makes all parts exactly as long as one RO trapezoid.
    #     The ADC must be off during the blip (ky would change while sampling) -> the half blip has to
    #     fit on the unsampled part of the RO ramp, which is why roRise >= sRamp + byDur / 2 (3b).
    byParts = pp.split_gradient_at(grad=by, time_point=byDur / 2, system=system)
    byUp, byDown, _ = pp.align(right=byParts[0], left=[byParts[1], ro])
    byDownUp = pp.add_gradients((byDown, byUp), system=system)


    # ======================================================================================
    # STEP 4: phase encoding / partial Fourier
    # ======================================================================================
    # k-space is acquired from top to bottom. With partial Fourier only part of the upper half is
    # measured; the missing lines are filled in the recon (zero-filling, or POCS/homodyne using the
    # conjugate symmetry of k-space):
    #
    #       ky [lines]
    #       +n_y/2 - 1   . . . . . . . . . .     not measured
    #                    . . . . . . . . . .
    #       +nYpre       ===================     1st measured line  <- the prephaser goes here
    #                    ===================
    #        0           ===================     k-space center = echo at TE
    #                    ===================
    #       -n_y/2       ===================     last line
    #
    #   nYpost = n_y/2 + 1  lines from ky = 0 down to -n_y/2 (always measured)
    #   nYpre               lines above ky = 0 (the rest of the measured lines)
    #   example: n_y = 64, part_fourier = 0.75 -> nYmeas = 48, nYpost = 33, nYpre = 15
    #
    # Fewer lines BEFORE the center -> the center is reached earlier -> shorter TE (less T2 decay),
    # and a shorter echo train (less T2* blurring).
    nYmeas = int(round(part_fourier * n_y))
    nYpost = n_y // 2 + 1
    nYpre = nYmeas - nYpost
    if nYpre < 0:
        raise ValueError(f'part_fourier = {part_fourier} too small, minimum is {nYpost / n_y:.3f}')
    print(f'PE lines: {nYmeas} of {n_y} (partial Fourier {part_fourier}), {nYpre} before k-space center')

    # Prephasers: move k from the center (0, 0) to the start of the first line:
    #     kx: -ro.area / 2   (one RO trapezoid moves kx from -area/2 to +area/2, center of the line at kx = 0)
    #     ky: +nYpre * yBlip (top of the measured k-space)
    #     (real proportions of the default parameters: 1 column = 20 us, 1 row = 2.6 mT/m,
    #      i.e. a 45° line = 130 T/m/s = max slew rate; byPre is drawn with 45° ramps, it is relaxed later)
    #
    #
    #
    #                                                                                                       k-space path of the gradients on the left:
    #       Gx                            :         __________________          :
    #                                     :        /                  \         :                           ky = +nYpre * delta ky
    #                                     :       /                    \        :                             *-------------------------------------------------------> line 0 (ro)
    #                                     :      /                      \       :                             ^    o                                                  | blip
    #                                     :     /                        \      :                      byPre  |        o                               ... <----------+ line 1 (roNeg)
    #                                     :    /                          \     :                             |             o
    #                                     :   /         line 0 (ro)        \    :                             |                  o
    #                                     :  /                              \   :                             |                      o      roPre + byPre (same block)
    #                                     : /                                \  :                             <---------------------------x
    #                                     :/                                  \ :                            roPre                      k = 0
    #       ______                        /                                    \:                          kx = -kx,max
    #             \                      /:                                     \
    #              \                    / :                                     :\
    #               \                  /  :                                     : \
    #                \                /   :                                     :  \        line 1 (roNeg)
    #                 \     roPre    /    :                                     :   \
    #                  \            /     :                                     :    \
    #                   \          /      :                                     :     \
    #                    \        /       :                                     :      \
    #                     \      /        :                                     :       \
    #                      \    /         :                                     :        \ ...
    #                       \  /          :                                     :
    #                        \/           :                                     :
    #                                     :                                     :
    #                                     :                                     :
    #                                     :                                     :
    #       Gy        ________________    :                                     :
    #                /                \   :                                     :
    #               /       byPre      \  :                                     :
    #              /                    \ :                                     :
    #       ______/                      \____________________________________  : ____________
    #                                     :                                   \ :/  blip, centered on the zero crossing of Gx
    #                                     :                                    \/
    #
    #       ADC                                  | | | | | | | | | | | | |             | |
    #             |<-------- pre -------->|<------------- line 0 -------------->|
    #             ONE block: roPre and byPre end together
    #
    # Both are played in ONE block. pp.align(right=...) lets them end at the same time; then byPre is
    # recomputed with the full block duration -> lower amplitude and slew rate (less PNS), same area.
    roPre = pp.make_trapezoid(channel='x', area=-ro.area / 2, system=system)
    byPre = None
    if nYpre > 0:
        byPre = pp.make_trapezoid(channel='y', area=nYpre * yBlip, system=system)
        roPre, byPre = pp.align(right=roPre, left=byPre)
        byPre = pp.make_trapezoid(channel='y', area=byPre.area, duration=pp.calc_duration(roPre, byPre), system=system)
    prePhasers = [g for g in (roPre, byPre) if g is not None]


    # ======================================================================================
    # STEP 5: navigators
    # ======================================================================================
    # Why: in EPI, lines measured with + and - RO polarity are slightly shifted against each other
    # (eddy currents, gradient delays). The alternating error produces an N/2 ghost.
    # Navigators are lines at ky = 0 (no blips) with the same RO and ADC, polarity +, -, +, ...
    # They contain the same object information, so any difference between + and - lines is the error.
    # The recon measures it (phase phi(x) = phi0 + phi1 * x in hybrid space) and removes it from the image lines.
    #
    #       Gx                 ______________                              ______________
    #                         /              \                            /              \
    #                        /                \                          /                \
    #                       /                  \                        /                  \
    #       __             /                    \                      /                    \             _____
    #         \           /                      \                    /                      \           /
    #          \         /                        \                  /                        \         /
    #           \       /                          \                /                          \       /
    #            \_____/                            \______________/                            \_____/
    #
    #       ADC              ||||||||||||||||||    ||||||||||||||||||    ||||||||||||||||||
    #          navPre               nav +                 nav -                 nav +           navRew
    #
    #       kx path (here nNav = 3), ky stays 0 the whole time:
    #
    #                    -kx,max                      0                      +kx,max
    #                       :                         :                         :
    #       navPre          <-------------------------x                         :     start at k = 0
    #       nav 0  (ro)     |-------------------------------------------------->|
    #       nav 1  (roNeg)  |<--------------------------------------------------|
    #       nav 2  (ro)     |-------------------------------------------------->|     kxNavEnd
    #       navRew          :                         x<------------------------|     back to k = 0
    #
    #       every line moves kx by +ro.area (ro) or -ro.area (roNeg); navPre by -ro.area/2
    #
    # Placed in the 1st TE/2 interval (right after the excitation): there is idle time anyway, so they
    # do not lengthen TE. Afterwards kx must be back at 0: the 180° inverts k (k -> -k, see STEP 6),
    # a remaining kx offset would shift the whole echo train.
    # kx after nNav lines: starting at -ro.area/2, every line adds +ro.area or -ro.area:
    #     nNav odd  -> +ro.area/2,     nNav even -> -ro.area/2
    nNav = n_nav
    dNav = 0
    if nNav > 0:
        navPre = pp.make_trapezoid(channel='x', area=-ro.area / 2, system=system)          # to -kx_max
        kxNavEnd = -ro.area / 2 + (nNav % 2) * ro.area                                     # kx after the navigators
        navRew = pp.make_trapezoid(channel='x', area=-kxNavEnd, system=system)             # back to kx = 0
        dNav = pp.calc_duration(navPre) + nNav * dRO + pp.calc_duration(navRew)


    # ======================================================================================
    # STEP 6: crushers around the refocusing pulse
    # ======================================================================================
    # An imperfect 180° pulse also creates NEW transverse magnetisation (its own FID) and leaves part of
    # the old one unrefocused. Crushers with the same area on both sides of the 180° separate these paths:
    #
    #       RF                            180°
    #                                     _____
    #                                    /     \
    #                                   /       \
    #                                  /         \
    #       __________________        /           \        ________________________
    #                         \______/             \______/
    #
    #       Gz   ________                                       ________
    #           /        \    _____________________________    /        \
    #          /          \  /                             \  /          \
    #       __/            \/                               \/            \________
    #              cr                    gz_ref                    cr
    #
    #   refocused echo:   phase +phi (cr 1) -> inverted by the 180° (-phi) -> +phi (cr 2) = 0   -> survives
    #   FID of the 180°:  sees only cr 2                                     -> phase phi       -> dephased
    #
    # The same in k-space: the 180° inverts the phase of every spin, i.e. it mirrors k at the origin
    # (k -> -k). This is THE rule of the spin echo, you need it again for the navigator rewinder (STEP 5)
    # and the diffusion gradients (STEP 9).  k(t) along the crusher axis, A = area of one crusher:
    #
    #        k ^
    #       +A |          ____________________                    __________   FID of the 180°: sees only cr 2
    #          |         /                    :                  /             -> ends at +A -> dephased
    #          |        /                     :                 /
    #        0 |________                      :. . . . . . . . .  /_________   spin echo: -A + A = 0 -> refocused
    #          |                              :                  /
    #          |                              :                 /
    #       -A |                              :_________________
    #          +-------------------------------------------------------------> t
    #                   cr 1                 180°           cr 2
    #                                    (k jumps to -k)
    #
    # Area: the crusher must dephase the unwanted signal within a voxel. A gradient area A [1/m] winds the
    # phase by A * slice_thickness cycles across the slice; a few cycles are enough (more = longer TE).
    # Here: crFactor x area of the 180° slice-select gradient (0.5 -> ~1.5 cycles for the defaults).
    # make_trapezoid with ONLY the area gives the shortest waveform within max_grad / max_slew:
    #   a triangle if the peak stays below max_grad, otherwise a trapezoid with flat top at max_grad.
    crFactor = 0.5
    crArea = crFactor * gz_ref.area
    cr = pp.make_trapezoid(channel='z', area=crArea, system=system)
    print(f'crusher: area {crArea:.0f} 1/m, {cr.amplitude / system.gamma * 1e3:.1f} mT/m, '
          f'rise {cr.rise_time * 1e6:.0f} us, flat {cr.flat_time * 1e6:.0f} us')


    # ======================================================================================
    # STEP 7: slice positions (multi-slice, interleaved)
    # ======================================================================================
    # center-to-center distance d = slice_gap_factor * slice_thickness (1.0 = contiguous slices)
    # slice n_slices // 2 is always at the isocenter (z = 0); example n_slices = 5:
    #
    #       z          -2d      -d       0       +d      +2d
    #                 |###|    |###|   |###|    |###|    |###|      ### = slice_thickness
    #       index       0        1       2        3        4        (spatial order, used as label SLC)
    #       acquired   1st      4th     2nd      5th      3rd       sliceOrder = [0, 2, 4, 1, 3]
    #
    # Interleaved: the slice profiles are not perfectly rectangular, a pulse also touches the neighbouring
    # slices. Exciting the neighbours directly after each other would saturate them -> first all even,
    # then all odd spatial indices.
    sliceDist = slice_gap_factor * slice_thickness
    iCenter = n_slices // 2
    slicePos = (np.arange(n_slices) - iCenter) * sliceDist                 # spatial order, bottom -> top
    sliceOrder = list(range(0, n_slices, 2)) + list(range(1, n_slices, 2))
    print(f'slices: {n_slices}, positions {np.round(slicePos * 1e3, 2)} mm, acquisition order {sliceOrder}')


    # ======================================================================================
    # STEP 8: TE timing
    # ======================================================================================
    # Spin echo: the 180° center must be at TE/2, the k-space center (ky = 0, kx = 0) at TE, both measured
    # from the center of the 90° pulse:
    #
    #   |  exc  | gzr |   nav   |  diff 1  |  delayTE1 | cr |  ref  | cr |  diff 2  |delayTE2| pre |  nYpre lines  |  line nYpre | ...
    #       ^                                                   ^                                                   ^
    #       |<--------------------- TE/2 ---------------------->|<--------------------- TE/2 ---------------------->|
    #   90° center                                       180° center                                        echo (ky = 0)
    #
    #   tExcRefMin : center of exc -> center of ref, WITHOUT diffusion gradient and delay
    #   tRefEchoMin: center of ref -> echo,          WITHOUT diffusion gradient and delay
    #   (nav = 0 if there are no navigators)
    #   The larger of the two minimal times limits TE:  TE_min = 2 * max(tExcRefMin, tRefEchoMin).
    #   The free time in both halves is used for the diffusion gradients (STEP 9) and filled with delays (STEP 10).
    #
    #   Zoom 1: where is the pulse center inside its block?
    #
    #       exc block                                   ref block
    #       |<-------------- dExc ------------->|       |<------------------- dRef ------------------->|
    #       | rf.delay |/\/\/\/\/^\/\/\/\/\|    |       | rf.delay  |/\/\/\/\/\/\/^\/\/\/\/\/\/\|      |
    #       |<-------- tExc ---->|              |       |<---------- tRef ------->|                    |
    #       |                    |<------------>|       |                         |<------------------>|
    #                              dExc - tExc                                         dRef - tRef
    #
    #       tExc = rf.delay + pp.calc_rf_center(rf)[0]       (rf.delay: dead time or the gz ramp-up)
    #       Only the part of the exc block AFTER the center counts for TE/2, and only the part of the
    #       ref block BEFORE its center (and vice versa for the 2nd half).
    #
    #   Zoom 2: where is the echo inside the echo train?
    #
    #       |    pre    | line 0 | line 1 | ... | line nYpre-1 |      line nYpre      | line nYpre+1 | ...
    #       |<- dPre -->|<-------------- nYpre * dRO -------->|<- dRO/2 ->^
    #                                                                     echo: kx = ky = 0
    #       (the ADC is centered on each line, kx = 0 is in the middle of the line)

    # block durations
    dExc = pp.calc_duration(rfexc, gz_ex)
    dGzr = pp.calc_duration(gzr_ex)
    dCr = pp.calc_duration(cr)
    dRef = pp.calc_duration(rfref, gz_ref)
    dPre = pp.calc_duration(*prePhasers)

    # RF centers within their blocks: rf.delay (dead time / gradient ramp before the pulse)
    # + center of the pulse shape (pp.calc_rf_center, the peak of the pulse)
    tExc = rfexc.delay + pp.calc_rf_center(rfexc)[0]
    tRef = rfref.delay + pp.calc_rf_center(rfref)[0]

    if method in ('spir', 'spair', 'stir'):
        if fat_inversion_time <= 0:
            raise ValueError('Inversion time must be positive')
        inv_center = rf_fat.delay + pp.calc_rf_center(rf_fat)[0]
        wait = fat_inversion_time - (dFat - inv_center) - tExc
        fat_delay = round(wait / rast) * rast
        if fat_delay < 0:
            raise ValueError(f'Inversion time {fat_inversion_time*1e3:.2f} ms is too short for the preparation')
        dFat += fat_delay
        actual_ti = dFat - inv_center + tExc
        print(f'{method.upper()}: inversion-center to excitation-center TI = {actual_ti*1e3:.3f} ms')

    tExcRefMin = (dExc - tExc) + dGzr + dNav + dCr + tRef
    tRefEchoMin = (dRef - tRef) + dCr + dPre + (nYpre + 0.5) * dRO
    teMin = 2 * max(tExcRefMin, tRefEchoMin)
    print(f'TE min (without diffusion): {teMin * 1e3:.2f} ms')
    auto_te = te == 'min'
    if auto_te:
        # Round the two TE halves up on the block raster.
        te = 2 * np.ceil(teMin / (2 * rast) - 1e-9) * rast
    elif te < teMin:
        raise ValueError(f'TE = {te * 1e3:.1f} ms is too short, minimum is {teMin * 1e3:.2f} ms')


    # ======================================================================================
    # STEP 9: diffusion gradients (Stejskal-Tanner)
    # ======================================================================================
    # Two identical gradients on both sides of the 180°. Static spins: the phase of the 1st gradient is
    # inverted by the 180° and undone by the 2nd. Moving (diffusing) spins are at a different position
    # during the 2nd gradient -> remaining random phase -> signal loss  S = S0 * exp(-b * D).
    # Both gradients have the SAME sign, because the 180° already inverts the phase.
    #
    #       RF
    #                                                                                      /\                                                                         echo
    #          /\                                                                         /  \                                                                          v
    #       __/  \_______________________________________________________________________/    \______________________________________________________________________________
    #          90°                                                                        180°
    #           :                 G                                                         :                  G                                                        :
    #       Gdiff         ________________                                                  :          ________________                                                 :
    #           :        /                \                                                 :         /                \                                                :
    #           :       /                  \                                                :        /                  \                                               :
    #           :      /                    \                                               :       /                    \                                              :
    #           :     /                      \                                              :      /                      \                                             :
    #           :    /                        \                                             :     /                        \   . . . . . . . . . . . . . . . . . . . . .:. . .
    #       ________/                          \_________________________________________________/                          \__                                         :
    #               |<e>|                 |<e>|                                                                                EPI readout
    #               |<------ delta ------>|
    #               |<--------------------------------- Delta ---------------------------------->|
    #               e = ramp time (epsilon), delta = ramp + flat top, Delta = onset to onset
    #
    # b-value of two trapezoids (amplitude G in Hz/m):
    #     b = (2 pi G)^2 * [ delta^2 (Delta - delta/3) + e^3/30 - delta e^2/6 ]       [s/m^2], * 1e-6 -> s/mm^2
    #
    # direction: 'x' / 'y' / 'z' or a vector (x = RO, y = PE, z = slice), normalised to length 1
    if isinstance(diff_axis, str):
        if diff_axis not in ('x', 'y', 'z'):
            raise ValueError('diff_axis must be x, y, z, or a three-element vector')
        diff_axis = {'x': (1, 0, 0), 'y': (0, 1, 0), 'z': (0, 0, 1)}[diff_axis]
    diffDir = np.asarray(diff_axis, dtype=float)
    if diffDir.shape != (3,) or not np.all(np.isfinite(diffDir)) or np.linalg.norm(diffDir) == 0:
        raise ValueError('diff_axis must be a finite, nonzero three-element vector')
    diffDir = diffDir / np.linalg.norm(diffDir)

    # Strongest gradient along diffDir without exceeding max_grad on any axis: the largest component
    # limits it. Example (1, 1, 0)/sqrt(2): each axis at max_grad -> total amplitude sqrt(2) * max_grad.
    # Ramps at max slew rate, rounded up to the gradient raster.
    gDiffMax = system.max_grad / np.max(np.abs(diffDir))
    riseDiff = np.ceil(gDiffMax / system.max_slew / rast) * rast

    # Timing: the 1st diffusion gradient starts right after the navigators, the 2nd right after the
    # 2nd crusher. Both must have the same duration, so the shorter of the two free intervals limits them:
    #     gap1 = TE/2 - tExcRefMin     free time before the 180°
    #     gap2 = TE/2 - tRefEchoMin    free time after the 180°
    #     Delta (onset to onset) = gap1 + cr + ref + cr       (diffusion 1 + delayTE1 fill exactly gap1)
    #
    #       |exc|gzr|nav|<-------- gap1 -------->|cr| ref |cr|<-------- gap2 -------->|pre| lines ...
    #                   | diff 1     | delayTE1  |          | diff 2     | delayTE2  |
    #                   |<- dDiff -->|                      |<- dDiff -->|
    #                   |<------------------ Delta -------->|
    #
    #       gap1 = TE/2 - tExcRefMin,   gap2 = TE/2 - tRefEchoMin,   dDiff = min(gap1, gap2) (on the raster)
    #       the longer gap gets the bigger delay; in the picture gap1 = gap2, so delayTE1 = delayTE2
    def diffTiming(teX):
        gap1 = teX / 2 - tExcRefMin
        gap2 = teX / 2 - tRefEchoMin
        dDiff = np.floor(min(gap1, gap2) / rast + 1e-9) * rast
        flatDiff = dDiff - 2 * riseDiff
        bigDelta = gap1 + 2 * dCr + dRef
        return dDiff, flatDiff, bigDelta

    def bValue(g, rise, flat, bigDelta):
        # Stejskal-Tanner for a trapezoid pair, g in Hz/m -> b in s/mm^2
        smallDelta = rise + flat
        b = (2 * np.pi * g) ** 2 * (smallDelta**2 * (bigDelta - smallDelta / 3) + rise**3 / 30 - smallDelta * rise**2 / 6)
        return b * 1e-6

    # Approach: use the longest possible gradients at full amplitude -> bMax. If bMax >= b_value, keep
    # the timing and lower the amplitude: b ~ G^2  ->  G = gDiffMax * sqrt(b_value / bMax).
    # If bMax < b_value, TE is too short: search the minimal TE (0.1 ms steps) and report it.
    diffGrads = []
    dDiff = 0
    if b_value > 0:
        dDiff, flatDiff, bigDelta = diffTiming(te)
        bMax = bValue(gDiffMax, riseDiff, flatDiff, bigDelta) if flatDiff >= 0 else 0
        if bMax < b_value:
            step = 2 * rast if auto_te else 1e-4
            steps = 0
            while True:
                steps += 1
                teNeed = te + step * steps
                _, fD, bD = diffTiming(teNeed)
                if fD >= 0 and bValue(gDiffMax, riseDiff, fD, bD) >= b_value:
                    break
            if not auto_te:
                raise ValueError(
                    f'b = {b_value} s/mm^2 not reachable at TE = {te * 1e3:.1f} ms '
                    f'(max {bMax:.0f} s/mm^2), minimum TE is {teNeed * 1e3:.1f} ms'
                )
            te = round(teNeed / (2 * rast)) * (2 * rast)
            dDiff, flatDiff, bigDelta = diffTiming(te)
            bMax = bValue(gDiffMax, riseDiff, flatDiff, bigDelta)
        gDiff = gDiffMax * np.sqrt(b_value / bMax)
        # one trapezoid per axis (component of diffDir), all with the same timing -> one block
        for ch, n in zip('xyz', diffDir):
            if abs(n) > 1e-6:
                diffGrads.append(
                    pp.make_trapezoid(channel=ch, amplitude=gDiff * n, rise_time=riseDiff, flat_time=flatDiff, system=system)
                )
        print(f'diffusion: b = {b_value} s/mm^2, dir = {np.round(diffDir, 3)}, '
              f'G = {gDiff / system.gamma * 1e3:.1f} mT/m, delta = {(riseDiff + flatDiff) * 1e3:.2f} ms, '
              f'Delta = {bigDelta * 1e3:.2f} ms')


    # ======================================================================================
    # STEP 10: fill delays (TE and TR)
    # ======================================================================================
    # TE: whatever is left of each TE/2 half after the minimal blocks and the diffusion gradient
    # (see the diagram in STEP 8), rounded to the gradient raster.
    delayTE1 = np.round((te / 2 - tExcRefMin - dDiff) / rast) * rast
    delayTE2 = np.round((te / 2 - tRefEchoMin - dDiff) / rast) * rast

    # TR is shared by all slices: every slice gets TR / n_slices, the rest after its echo train is a delay.
    #
    #       |<----------------------------------- TR ----------------------------------->|
    #       | slice 0 | delayTR | slice 2 | delayTR | slice 4 | delayTR | slice 1 | ...    |
    #       |<---- TR / n_slices --->|
    #
    # The same slice is excited again after exactly TR.
    dSlice = dFat + dExc + dGzr + dNav + 2 * dDiff + delayTE1 + 2 * dCr + dRef + delayTE2 + dPre + nYmeas * dRO
    if tr < n_slices * dSlice:
        raise ValueError(f'TR = {tr * 1e3:.1f} ms is too short for {n_slices} slices, '
                         f'minimum is {n_slices * dSlice * 1e3:.2f} ms')
    delayTR = np.round((tr / n_slices - dSlice) / rast) * rast
    print(f'per slice: {dSlice * 1e3:.2f} ms (+ {delayTR * 1e3:.2f} ms delay), TR {tr * 1e3:.0f} ms')


    # ======================================================================================
    # STEP 11: build the sequence
    # ======================================================================================
    # seq.add_block(event1, event2, ...): all events of a block start together (plus their own delay),
    # the block lasts as long as its longest event. The blocks are played one after the other.
    #
    # Off-center slices: a frequency offset f shifts the excited slice to z = f / G_slice.
    # The RF pulse is then played as  B1(t) * exp(i * (2 pi f t + phase_offset)),  t from the start of the
    # pulse. At the pulse center (t_center) the phase would be 2 pi f t_center, different for every slice.
    # The magnetisation takes the phase of the pulse center, so phase_offset = phase0 - 2 pi f t_center
    # makes it the same (phase0) for all slices:
    #
    #       RF phase^                                                   o
    #               |                           :                   o   :   o  without correction: phase = 2 pi f t
    #               |                           :               o       :      (at t_center: 2 pi f t_center, different for every slice)
    #               |                           :           o           :
    #               |                           :       o               :
    #               |                           :   o                   :   O  with correction: shifted down by 2 pi f t_center
    #       2pi f tc|- - - - - - - - - - - - - -o                       O      -> phase0 (here 0) at t_center, for every slice
    #               |                       o   :                   O   :
    #               |                   o       :               O       :
    #               |               o           :           O           :
    #               |           o               :       O               :
    #               |       o                   :   O                   :
    #       0       |---o-----------------------O----------------------------------> t
    #               |                       O   :                       :
    #               |                   O       :                       :
    #               |               O           :                       :
    #               |           O               :                       :
    #               |       O                   :                       :
    #               pulse start             t_center                 pulse end
    #
    # 90° and 180° have different slice-select gradients -> different frequency offsets.
    phaseExc0 = rfexc.phase_offset
    phaseRef0 = rfref.phase_offset
    tCenterExc = pp.calc_rf_center(rfexc)[0]        # pulse center, measured from the start of the RF shape
    tCenterRef = pp.calc_rf_center(rfref)[0]

    # Blocks of one slice (one line = one seq.add_block call):
    #
    #   rfexc+gz_ex | gzr_ex | navPre | ro+adc | roNeg+adc | ro+adc | navRew | diff 1 | delayTE1 | cr | rfref+gz_ref | cr
    #   | diff 2 | delayTE2 | roPre+byPre | ro+byUp+adc | roNeg+byDownUp+adc | ro+byDownUp+adc | ... | ..+byDown+adc | delayTR
    #
    #   milestone 1 (no navigators, no diffusion): leave out navPre ... navRew and diff 1/2
    for iRep in range(n_reps):
        for iSlice in sliceOrder:
            # --- slice position: frequency offset + phase correction ---
            rfexc.freq_offset = gz_ex.amplitude * slicePos[iSlice]
            rfexc.phase_offset = phaseExc0 - 2 * np.pi * rfexc.freq_offset * tCenterExc
            rfref.freq_offset = gz_ref.amplitude * slicePos[iSlice]
            rfref.phase_offset = phaseRef0 - 2 * np.pi * rfref.freq_offset * tCenterRef

            # Preparation precedes the excitation and is included in the TR.
            if method != 'none':
                if gz_inversion is not None:
                    # STIR inversion is slice-selective; shift its slab with this slice.
                    rf_fat.freq_offset = gz_inversion.amplitude * slicePos[iSlice]
                    rf_fat.phase_offset = -2*np.pi*rf_fat.freq_offset*pp.calc_rf_center(rf_fat)[0]
                    seq.add_block(rf_fat, gz_inversion)
                else:
                    seq.add_block(rf_fat)
                seq.add_block(fat_spoiler)
                if fat_delay > 0:
                    seq.add_block(pp.make_delay(fat_delay))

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
                    roNav = ro if iNav % 2 == 0 else roNeg
                    if iNav == 0:
                        seq.add_block(roNav, adc, *sliceLabels, pp.make_label(label='NAV', type='SET', value=True))
                        sliceLabels = []          # already set
                    else:
                        seq.add_block(roNav, adc)
                seq.add_block(navRew)

            # --- 1st diffusion gradient ---
            if diffGrads:
                seq.add_block(*diffGrads)
            if delayTE1 > 0:
                seq.add_block(pp.make_delay(delayTE1))

            # --- refocusing with crushers ---
            seq.add_block(cr)
            seq.add_block(rfref, gz_ref)
            seq.add_block(cr)

            # --- 2nd diffusion gradient (same sign: the 180° inverts the phase) ---
            if diffGrads:
                seq.add_block(*diffGrads)
            if delayTE2 > 0:
                seq.add_block(pp.make_delay(delayTE2))

            # --- EPI echo train ---
            # one block per line: RO (alternating polarity) + blip halves + ADC
            #
            #       line      0          1            2         ...      nYmeas-1
            #       RO        ro         roNeg        ro                 ro / roNeg
            #       blip      byUp       byDownUp     byDownUp           byDown
            #                 (no blip before the 1st line, no blip after the last one)
            seq.add_block(*prePhasers)
            for iLine in range(nYmeas):
                roLine = ro if iLine % 2 == 0 else roNeg
                if iLine == 0:
                    # first line: only half blip at the end, navigator flag off
                    seq.add_block(roLine, byUp, adc, *sliceLabels, pp.make_label(label='NAV', type='SET', value=False))
                elif iLine == nYmeas - 1:
                    seq.add_block(roLine, byDown, adc)    # last line: only half blip at the start
                else:
                    seq.add_block(roLine, byDownUp, adc)

            # --- fill up to TR / n_slices ---
            if delayTR > 0:
                seq.add_block(pp.make_delay(delayTR))


    # ======================================================================================
    # STEP 12: checks, plots, definitions, export
    # ======================================================================================
    # check_timing: every event on its raster, no event longer than its block, dead/ringdown times kept
    ok, error_report = seq.check_timing()
    if ok:
        print('Timing check passed successfully')
    else:
        print('Timing check failed. Error listing follows:')
        [print(e) for e in error_report]
        raise ValueError('Pulseq timing check failed; sequence was not written')

    # test_report: summary (number of blocks, TE/TR estimate, max gradient and slew rate, ...).
    # Note: its TE is the first navigator echo (not the image TE), and its slew rate is the vector norm
    # over all axes (can be above the per-axis limit while every axis is fine).
    if test_report:
        print(seq.test_report())

    if plot:
        # sequence diagram of the first slice (only the active part, the rest is the TR delay)
        sp = seq.plot(time_range=(0, dSlice), time_disp='ms', grad_disp='mT/m', show_blocks=False,
                      plot_now=False, stacked=True)
        sp.fig1.set_size_inches(10, 10)     # stacked = all channels in one figure, needs some height
        sp.fig1.tight_layout()

        # k-space trajectory (pypulseq calculate_kspace, including the k-inversion by the 180°),
        # plotted like the Pulseq/MATLAB demos: whole path in blue, ADC samples in red
        ktrajAdc, ktraj, _, _, tAdc = seq.calculate_kspace()
        fig, (axT, axK) = plt.subplots(1, 2, figsize=(12, 5))
        axT.plot(tAdc * 1e3, ktrajAdc[0], '.', ms=2, label='kx')
        axT.plot(tAdc * 1e3, ktrajAdc[1], '.', ms=2, label='ky')
        axT.set(xlabel='t [ms]', ylabel='k [1/m]', title='k-space at ADC samples')
        axT.legend()
        axT.grid(True)
        axK.plot(ktraj[0], ktraj[1], 'b-', lw=0.5)
        axK.plot(ktrajAdc[0], ktrajAdc[1], 'r.', ms=2)
        axK.set(xlabel='kx [1/m]', ylabel='ky [1/m]', title='k-space trajectory')
        axK.axis('equal')
        axK.grid(True)
        fig.tight_layout()

        show_or_save('SE-EPI')

    # definitions: free key/value pairs in the [DEFINITIONS] section of the .seq file.
    # The scanner interpreter ignores most of them, but the recon reads them (matrix, FOV, ...).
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
    seq.set_definition(key='EchoSpacing', value=dRO)
    seq.set_definition(key='NavigatorLines', value=nNav)                # ky = 0 lines after the excitation, label NAV
    # diffusion
    seq.set_definition(key='BValue', value=b_value)                     # [s/mm^2]
    seq.set_definition(key='DiffusionDirection', value=list(diffDir))   # x = RO, y = PE, z = slice
    seq.set_definition(key='FatSuppression', value=int(method != 'none'))
    seq.set_definition(key='FatSuppressionMethod', value=method)
    if method != 'none':
        if method != 'stir':
            seq.set_definition(key='FatOffsetHz', value=fat_offset_hz)
            seq.set_definition(key='FatFieldStrengthT', value=field_strength_t)
        if water_response is not None:
            seq.set_definition(key='FatWaterResponseRatio', value=water_response)
        seq.set_definition(key='FatPulseDuration', value=rf_fat.shape_dur)
        if method in ('spir', 'spair', 'stir'):
            seq.set_definition(key='InversionTime', value=actual_ti)

    if write_seq:
        Path(seq_filename).parent.mkdir(parents=True, exist_ok=True)
        seq.write(seq_filename)
        print(f'written: {seq_filename}')

    return seq


if __name__ == '__main__':
    main(plot=True, write_seq=True)
