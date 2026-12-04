import Pkg
Pkg.activate("/opt/julia/env")

using KomaMRI

phantom_utils_dir = normpath(joinpath(@__DIR__, "phantom-utils"))

include(joinpath(phantom_utils_dir, "GaussianKick.jl"))
include(joinpath(phantom_utils_dir, "compile_motion.jl"))
include(joinpath(phantom_utils_dir, "dvf.jl"))

####-------------SEQUENCE-------------
seq = read_seq("/home/mri/team/stages/sequence/sequence.seq")

####-------------SYSTEM-------------
sys = Scanner()


####-------------OBJECT-------------
# 2D placenta phantom
# Placenta with flow motion
DIR = normpath("/home/mri/data/phantoms")
ivs   = read_phantom(joinpath(DIR, "ivs.phantom"));
outer = read_phantom(joinpath(DIR, "outer.phantom"));

max_Δf = 100 # Hz
outer.Δw = 2π * max_Δf * outer.x ./ maximum(outer.x)

# Combine both tissues within the same phantom instance
placenta = ivs + outer
offset_y = (maximum(placenta.y) + minimum(placenta.y)) / 2
placenta.y .-= offset_y
placenta.name = "placenta"
flow = placenta.motion
flow isa Motion || error("ivs + outer should leave a single flow motion")
flow.spins == SpinRange(1:length(ivs)) || error("the flow should cover the IVS spins only, 1:$(length(ivs))")


# ALL MOTIONS => MOTION LIST
if parse(Bool,ARGS[1])
    @info "Simulating without motion"
    @info flow.time
    full_motion = MotionList(
        flow,
        )
    t_breathing = 5.0
    else
        # Rigid motion — breathing
        breathing_rate = 12    # breaths/min
        breathing_amp = 0.5e-2  # m
        t_breathing = collect(0:0.01:(60 / breathing_rate))
        breathing_timecurve = TimeCurve(t=t_breathing, t_unit=sinpi.((breathing_rate / 60) * t_breathing) .^ 2, periodic=true)
        breathing = translate(0.0, -breathing_amp, 0.0, breathing_timecurve)
        
        # Non-rigid motion — fetal kicks
        DIRECTION = (0.0, -1.0)          # in-plane direction; GaussianKick normalises it
        AMPLITUDE = (8e-3, 7e-3, 9e-3)   # peak displacement of each kick, m
        SIGMA = 3e-2                     # width of each bump, m
        KICK_DURATION = 0.4              # s
        KICK_TIMES = (0.8, 2.1, 4.3)     # peak time of each kick, s
        CENTER_X = (-6, 5, 0) .* 1e-2    # x of each kick, m
        
        "Time curve of one kick: unit time 0 at the ends and 1 at the peak."
        function kick_time(t_peak, duration)
            half = duration / 2
            return TimeCurve(; t=[t_peak - half, t_peak, t_peak + half], t_unit=[0.0, 1.0, 0.0])
        end
        
        y_center = sum(placenta.y) / length(placenta)
        centers = [(x, y_center) for x in CENTER_X]
        fetal_kicks = [gaussian_kick(center, DIRECTION, amplitude, SIGMA, kick_time(t_peak, KICK_DURATION))
                 for (center, amplitude, t_peak) in zip(centers, AMPLITUDE, KICK_TIMES)]
        
        for (i, t_peak) in enumerate(KICK_TIMES)
            @info "  kick $i peaks at $t_peak s, center $(round.(centers[i]; digits=4)) m, amplitude $(AMPLITUDE[i]) m"
        end
    @info "Simulating with motion"
    full_motion = MotionList(
        flow,
        breathing,
        fetal_kicks...,
    )
end

placenta.motion = full_motion

obj = copy(placenta)
obj.motion = compile_motion(placenta.motion, placenta.x, placenta.y, placenta.z; t_start=0.0, t_end=t_breathing[end])
tc = obj.motion.time
obj.motion.time = TimeCurve(t=tc.t, t_unit=tc.t_unit, periodic=true)
####-------------SIMULATION-------------
raw = simulate(obj, seq, sys)

####-------------SAVE MRD FILE-------------
using KomaMRI.KomaMRIFiles

mkpath(joinpath(@__DIR__, "raw_exports"))

save(ISMRMRDFile(joinpath(@__DIR__, "raw_exports", "raw.mrd")),raw)
