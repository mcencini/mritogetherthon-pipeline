"""MRI TogetherThon 2026 · Team 18 · sequence stage (day 1).

Writes the stage's files (stages/sequence/README.md) into a work folder:
  sequence.seq   one Pulseq file; its ADC events split into equal volumes, one volume after the other
  bvals, bvecs   FSL format, one column per volume

The volumes come from our level 1 exports, each one full TR, written by our filled-in level 1 notebook
(../pulseq/notebooks/level1_beginner_team18.ipynb, run in Colab):
  level1/my_dwepi_M1.seq   b = 0                    MILESTONE = 1
  level1/my_dwepi_M2.seq   b = 500 s/mm², along x   MILESTONE = 2, the notebook's saved state
Both: spin-echo EPI, TE 47 ms, TR 8 s, 128 × 64 matrix, 48 of 64 lines (partial Fourier 0.75),
ramp sampling, no navigators, one 3 mm slice.

The b-values are the protocol TADRED chose for IVIM on the placenta (../placenta_b_optimisation_team18.ipynb):
b = 0 and seven b-values from 16 candidates between 0 and 600 s/mm², all along x. The b = 0 volume is M1. Every
other volume is M2 with its two diffusion gradients scaled by sqrt(b / 500), the level 1 notebook's own rule
(same timing, amplitude G = Gmax · sqrt(b / bMax), b ~ G²): TE, TR and the readout stay those of the exports.
At TE 47 ms the level 1 gradient limit, 90 mT/m, allows b up to 608 s/mm².

Every block of each volume is copied in order, with its duration. Two labels are set on each ADC,
so that KomaMRI writes the counters the simulation stage's contract asks for into raw.mrd:
  REP = the volume, from 0   -> idx.repetition
  LIN = the k-space row      -> idx.kspace_encode_step_1
LIN is the row of the Ny-line Cartesian grid the readout's ky falls on, round(ky × FOVy) + Ny/2,
the rule of the day 2 reconstruction's KomaMRI exporter. The script checks what it wrote: per-volume
k-space and ADC timing identical to the exports, the labels, and each volume's b-value measured from its
diffusion gradients (Stejskal-Tanner for a trapezoid pair, the level 1 notebook's formula).

Run in the TogetherThon container:  python make_sequence.py [OUT]   (default: ./output, which the
simulation stage reads)
"""
import sys
from pathlib import Path

import numpy as np
import pypulseq as pp

HERE = Path(__file__).resolve().parent
WORK = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE / "output"
B_ZERO, B_DIFF = "level1/my_dwepi_M1.seq", "level1/my_dwepi_M2.seq"     # b = 0 and b = 500 s/mm² exports
B_EXPORT = 500                     # s/mm², the b-value of B_DIFF
B_VALUES = [0, 5, 20, 50, 70, 200, 250, 600]  # s/mm², chosen by TADRED (../placenta_b_optimisation_team18.ipynb)
DIRECTION = (1, 0, 0)              # x, the direction of the level 1 export, for every b > 0
G_MAX = 90e-3 * 42.576e6           # Hz/m, the level 1 notebook's gradient limit (90 mT/m)
PER_VOLUME = ("BValue", "DiffusionDirection", "TotalDuration", "Name")


def read(path):
    seq = pp.Sequence()
    seq.read(str(path))
    return seq


def adc_blocks(seq):
    return [i for i in seq.block_events if seq.get_block(i).adc is not None]


def diffusion_blocks(seq):
    """The two diffusion gradients: trapezoids on x longer than 1 ms, without RF or ADC. Returns their block ids
    and start times (s)."""
    t, found = 0.0, []
    for i in seq.block_events:
        block = seq.get_block(i)
        if block.gx is not None and block.gx.type == "trap" and block.rf is None and block.adc is None \
                and block.gx.flat_time > 1e-3:
            found.append((i, t))
        t += block.block_duration
    return found


def b_values(seq):
    """b (s/mm²) of each pair of diffusion gradients, in order: (2 pi G)^2 [delta^2 (Delta - delta/3) + e^3/30
    - delta e^2/6], e = ramp, delta = ramp + flat top, Delta = onset to onset."""
    found = diffusion_blocks(seq)
    assert len(found) % 2 == 0, "diffusion gradients come in pairs"
    out = []
    for (i1, t1), (i2, t2) in zip(found[0::2], found[1::2]):
        g1, g2 = seq.get_block(i1).gx, seq.get_block(i2).gx
        assert np.isclose(g1.amplitude, g2.amplitude) and np.isclose(g1.flat_time, g2.flat_time), "unequal lobes"
        e, delta, big_delta = g1.rise_time, g1.rise_time + g1.flat_time, (t2 + g2.delay) - (t1 + g1.delay)
        out.append((2 * np.pi * g1.amplitude) ** 2 * (delta ** 2 * (big_delta - delta / 3) + e ** 3 / 30
                                                      - delta * e ** 2 / 6) * 1e-6)
    return out


def with_b(src, b, system):
    """A copy of `src` whose diffusion gradients are scaled by sqrt(b / B_EXPORT)."""
    scale = np.sqrt(b / B_EXPORT)
    diffusion = {i for i, _ in diffusion_blocks(src)}
    out = pp.Sequence(system)
    for i in src.block_events:
        block = src.get_block(i)
        events = [e for e in (block.rf, block.gx, block.gy, block.gz, block.adc) if e is not None]
        if i in diffusion:
            g = block.gx
            assert abs(g.amplitude * scale) <= G_MAX * (1 + 1e-9), f"b = {b}: {g.amplitude * scale / 42.576e3:.1f} mT/m > 90"
            scaled = pp.make_trapezoid(channel="x", amplitude=g.amplitude * scale, rise_time=g.rise_time,
                                       flat_time=g.flat_time, fall_time=g.fall_time, delay=g.delay, system=system)
            events = [scaled if e is g else e for e in events]
        labels = list(block.label.values()) if isinstance(block.label, dict) else list(block.label or [])
        out.add_block(*events, *[label_event(l, l.type) for l in labels], pp.make_delay(block.block_duration))
    for key, value in src.definitions.items():
        out.set_definition(key, value)
    out.set_definition("BValue", b)
    return out


def kspace(seq):
    """k-space (1/m) and times (s) of every ADC sample, one row per ADC."""
    k_adc, _, _, _, t_adc = seq.calculate_kspace()
    n = {seq.get_block(i).adc.num_samples for i in adc_blocks(seq)}
    assert len(n) == 1, "expected equal ADCs"
    n = n.pop()
    return k_adc.reshape(3, -1, n), np.asarray(t_adc).reshape(-1, n)


def grid_rows(seq):
    ny, fov_y = int(seq.definitions["Ny"]), float(seq.definitions["FOV"][1])
    ky = kspace(seq)[0][1]
    rows = np.rint(np.median(ky, axis=1) * fov_y).astype(int) + ny // 2
    assert np.max(np.abs(ky * fov_y - (rows[:, None] - ny // 2))) < 0.04, "readout off the Cartesian grid"
    assert len(set(rows)) == len(rows) and rows.min() >= 0 and rows.max() < ny, "each line once"
    return rows


def label_event(label, kind):
    return pp.make_label(label=label.label, type="SET" if kind == "labelset" else "INC", value=int(label.value))


def main():
    zero, diff = read(HERE / B_ZERO), read(HERE / B_DIFF)
    assert b_values(zero) == [] and np.allclose(b_values(diff), [B_EXPORT], atol=0.5), "the exports' b-values"
    system = pp.Opts(max_grad=100, grad_unit="mT/m", max_slew=200, slew_unit="T/m/s",
                     grad_raster_time=zero.grad_raster_time, rf_raster_time=zero.rf_raster_time,
                     adc_raster_time=zero.adc_raster_time, block_duration_raster=zero.block_duration_raster)
    assert B_VALUES[0] == 0, "the first volume is b = 0: the reconstruction and the motion correction use it"
    sources = [(zero, 0, (0, 0, 0)) if b == 0 else (with_b(diff, b, system), b, DIRECTION) for b in B_VALUES]
    first = sources[0][0]
    out = pp.Sequence(system)
    for volume, (src, _, _) in enumerate(sources):
        rows = iter(grid_rows(src))
        for i in src.block_events:
            block = src.get_block(i)
            assert block.soft_delay is None, "soft delays are not copied"
            events = [e for e in (block.rf, block.gx, block.gy, block.gz, block.adc) if e is not None]
            labels = list(block.label.values()) if isinstance(block.label, dict) else list(block.label or [])
            labels = [label_event(l, l.type) for l in labels if l.label not in ("REP", "LIN")]
            if block.adc is not None:
                labels += [pp.make_label(label="REP", type="SET", value=volume),
                           pp.make_label(label="LIN", type="SET", value=int(next(rows)))]
            out.add_block(*events, *labels, pp.make_delay(block.block_duration))

    for key, value in first.definitions.items():
        if key not in PER_VOLUME and not key.endswith("Raster") and not key.endswith("RasterTime"):
            out.set_definition(key, value)
    out.set_definition("Name", "team18_dwepi")
    out.set_definition("NVolumes", len(sources))
    out.set_definition("BValues", [b for _, b, _ in sources])
    out.set_definition("TotalDuration", out.duration()[0])
    ok, report = out.check_timing()
    if not ok:
        raise RuntimeError("timing errors:\n" + "".join(map(str, report)))

    WORK.mkdir(parents=True, exist_ok=True)
    out.write(str(WORK / "sequence.seq"))
    np.savetxt(WORK / "bvals", [[b for _, b, _ in sources]], fmt="%d")
    np.savetxt(WORK / "bvecs", np.array([d for _, _, d in sources], dtype=float).T, fmt="%g")

    # check what was written: each volume's k-space and ADC timing are its export's, shifted in time, and its
    # diffusion gradients give its b-value
    back = read(WORK / "sequence.seq")
    k, t = kspace(back)
    labels = back.evaluate_labels(evolution="adc")
    measured = iter(b_values(back))                     # one value per b > 0 volume, in order
    assert len(b_values(back)) == sum(b > 0 for b in B_VALUES), "one pair of diffusion gradients per b > 0 volume"
    start, offset = 0, 0.0
    for volume, (src, b, _) in enumerate(sources):
        k_src, t_src = kspace(zero if b == 0 else diff)
        n = t_src.shape[0]
        np.testing.assert_allclose(k[:, start:start + n], k_src, atol=1e-3, err_msg=f"k-space of volume {volume}")
        np.testing.assert_allclose(t[start:start + n], t_src + offset, atol=1e-9, err_msg=f"ADC times of volume {volume}")
        assert np.all(labels["REP"][start:start + n] == volume), f"REP of volume {volume}"
        np.testing.assert_array_equal(labels["LIN"][start:start + n], grid_rows(src), err_msg=f"LIN of volume {volume}")
        b_meas = next(measured) if b > 0 else 0.0
        assert abs(b_meas - b) < 0.5, f"volume {volume}: b = {b_meas:.2f} from the gradients, {b} wanted"
        print(f"volume {volume}: b = {b} (gradients: {b_meas:.1f}), {n} lines, rows {grid_rows(src).min()}-"
              f"{grid_rows(src).max()}, first ADC at {t_src[0, 0] + offset:.4f} s")
        start, offset = start + n, offset + src.duration()[0]
    assert start == t.shape[0]
    print(f"wrote {WORK / 'sequence.seq'} ({len(sources)} volumes, {back.duration()[0]:g} s), bvals, bvecs")


if __name__ == "__main__":
    main()
