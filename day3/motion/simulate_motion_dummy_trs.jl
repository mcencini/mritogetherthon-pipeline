# Full-motion run (flow + breathing + kicks) with the dummy-TR sequence.
#
# Why: day3/shared/truth.nii.gz is the flow-only run *with* 2 dummy TRs, while the
# pipeline's motion run (day2/simulation/output/raw.mrd) has none, so its volume 0 is
# about 1.6x brighter and the timing differs by 3 s. This rebuilds the motion phantom
# exactly as day2_dwi_epi_simulation.ipynb does (cells 5-17 and 37), without KomaUI,
# and simulates it with day2/simulation/runs/flow_only_dummy_trs/sequence.seq.
#
# Writes day2/simulation/runs/motion_dummy_trs/{raw.mrd, sequence.seq, bvals, bvecs}.
# Run in the container:  julia day3/motion/simulate_motion_dummy_trs.jl   (about 15 min)

import Pkg
Pkg.activate("/opt/julia/env")
using KomaMRI

const SIM = normpath(joinpath(@__DIR__, "..", "..", "day2", "simulation"))
const UTILS = joinpath(SIM, "phantom-utils")
const DIR = normpath(joinpath(homedir(), "material", "data", "phantoms"))
include(joinpath(UTILS, "GaussianKick.jl"))
include(joinpath(UTILS, "compile_motion.jl"))

# KomaMRI issue #980: motion on a SpinRange with Nthreads > 1 fails; force one thread
# (same override as day2/simulation/setup.jl)
function default_sim_params(sim_params::Dict{String,Any}=Dict{String,Any}())
    CoreK = KomaMRI.KomaMRICore
    get!(sim_params, "gpu", true)
    get!(sim_params, "gpu_device", nothing)
    get!(sim_params, "gpu_groupsize_precession", CoreK.DEFAULT_PRECESSION_GROUPSIZE)
    get!(sim_params, "gpu_groupsize_excitation", CoreK.DEFAULT_EXCITATION_GROUPSIZE)
    get!(sim_params, "max_block_length", 2 * CoreK.DEFAULT_PRECESSION_GROUPSIZE)
    get!(sim_params, "max_rf_block_length", Inf)
    get!(sim_params, "Δt", 1e-3)
    get!(sim_params, "Δt_rf", 5e-5)
    get!(sim_params, "preserve_samples", (:gradients, :rf_center))
    get!(sim_params, "sim_method", Bloch())
    get!(sim_params, "freq_in_phase", false)
    get!(sim_params, "precision", "f32")
    get!(sim_params, "return_type", "raw")
    sim_params["Nthreads"] = 1
    return sim_params
end
let mod = @__MODULE__
    @eval KomaMRI.KomaMRICore function default_sim_params(sim_params::Dict{String,Any}=Dict{String,Any}())
        return $(mod).default_sim_params(sim_params)
    end
end

# --- phantom (notebook cells 5, 9)
ivs = read_phantom(joinpath(DIR, "ivs.phantom"))
outer = read_phantom(joinpath(DIR, "outer.phantom"))
placenta = ivs + outer
offset_y = (maximum(placenta.y) + minimum(placenta.y)) / 2
placenta.y .-= offset_y
flow = placenta.motion

# --- breathing (cell 11)
breathing_rate = 12
breathing_amp = 0.5e-2
t_breathing = collect(0:0.01:(60 / breathing_rate))
breathing_timecurve = TimeCurve(t=t_breathing, t_unit=sinpi.((breathing_rate / 60) * t_breathing) .^ 2, periodic=true)
breathing = translate(0.0, -breathing_amp, 0.0, breathing_timecurve)

# --- fetal kicks (cell 13)
DIRECTION = (0.0, -1.0)
AMPLITUDE = (8e-3, 7e-3, 9e-3)
SIGMA = 3e-2
KICK_DURATION = 0.4
KICK_TIMES = (0.8, 2.1, 4.3)
CENTER_X = (-6, 5, 0) .* 1e-2
function kick_time(t_peak, duration)
    half = duration / 2
    return TimeCurve(; t=[t_peak - half, t_peak, t_peak + half], t_unit=[0.0, 1.0, 0.0])
end
y_center = sum(placenta.y) / length(placenta)
centers = [(x, y_center) for x in CENTER_X]
fetal_kicks = [gaussian_kick(c, DIRECTION, a, SIGMA, kick_time(t, KICK_DURATION))
               for (c, a, t) in zip(centers, AMPLITUDE, KICK_TIMES)]

# --- compile, periodic (cells 15, 17, 37)
placenta.motion = MotionList(flow, breathing, fetal_kicks...)
sim = copy(placenta)
sim.motion = compile_motion(placenta.motion, placenta.x, placenta.y, placenta.z; t_start=0.0, t_end=t_breathing[end])
m = sim.motion
sim.motion = Motion(m.action, TimeCurve(t=m.time.t, t_unit=m.time.t_unit, periodic=true), m.spins)

# --- simulate with the dummy-TR sequence (cell 38)
src = joinpath(SIM, "runs", "flow_only_dummy_trs")
out = joinpath(SIM, "runs", "motion_dummy_trs")
mkpath(out)
for f in ("sequence.seq", "bvals", "bvecs")
    cp(joinpath(src, f), joinpath(out, f); force=true)
end
seq = read_seq(joinpath(out, "sequence.seq"))
@info "simulating" spins = length(sim) duration_s = dur(seq)
@time raw = simulate(sim, seq, Scanner())
save(ISMRMRDFile(joinpath(out, "raw.mrd")), raw)
@info "wrote" path = joinpath(out, "raw.mrd")
