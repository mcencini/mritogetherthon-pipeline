# MRI TogetherThon 2026 · Team 18 · Day 2 simulation, Tasks 1-2
#
# Our own Day 1 sequences (level 1 pypulseq notebook, run in Colab), copied from
# day1/pulseq/tools/export/, which day1/pulseq/.gitignore keeps out of the repository:
#   ./sequences/my_dwepi_M1.seq   b = 0
#   ./sequences/my_dwepi_M2.seq   b = 500 s/mm^2 along x
# simulated on the 2D placenta phantom of day2_dwi_epi_simulation.ipynb.
#
# The phantom is built exactly as in the notebook (sections 1.1-1.5). KomaUI is left out
# because a batch run has no browser; everything else follows the notebook and setup.jl.
#
# Run inside the TogetherThon container, from this folder:
#     julia tasks_1_2_simulate.jl
# Outputs go to ./raw_exports/: one ISMRMRD .mrd per simulation, previews.mat, EXPORTS.md.

import Pkg
Pkg.activate("/opt/julia/env")

using Downloads, p7zip_jll, Dates

const HERE   = @__DIR__
const DIR    = normpath(joinpath(HERE, "..", "..", "..", "material", "data", "phantoms"))  # setup.jl's rule for a team folder
const ROOT   = joinpath(HERE, "phantom-utils")
const EXPORT = joinpath(HERE, "sequences")   # our Day 1 .seq files
const OUT    = joinpath(HERE, "raw_exports")
mkpath(OUT)

# phantom-utils (GaussianKick.jl, compile_motion.jl, dvf.jl) from the organisers' Zenodo record, as setup.jl fetches it
if !isdir(ROOT)
    @info "Downloading phantom-utils (as setup.jl does)..."
    mktempdir() do tmp
        zip_path = joinpath(tmp, "phantom-utils.zip")
        extract_dir = joinpath(tmp, "extracted")
        Downloads.download("https://zenodo.org/records/24591782/files/phantom-utils.zip?download=1", zip_path)
        run(pipeline(`$(p7zip_jll.p7zip()) x -y -o$extract_dir $zip_path`, stdout=devnull))
        rm(joinpath(extract_dir, "__MACOSX"); recursive=true, force=true)
        entries = readdir(extract_dir)
        src = (length(entries) == 1 && isdir(joinpath(extract_dir, only(entries)))) ?
              joinpath(extract_dir, only(entries)) : extract_dir
        mv(src, ROOT)
    end
end

using KomaMRI
using KomaMRIFiles.MAT
include(joinpath(ROOT, "GaussianKick.jl"))
include(joinpath(ROOT, "compile_motion.jl"))

# ------------------------------------------------------------------ phantom (notebook §1)
ivs   = read_phantom(joinpath(DIR, "ivs.phantom"))
outer = read_phantom(joinpath(DIR, "outer.phantom"))
placenta = ivs + outer                                   # the flow stays on the IVS spins
placenta.y .-= (maximum(placenta.y) + minimum(placenta.y)) / 2
placenta.name = "placenta"
flow = placenta.motion
@info "Phantom" ivs_spins = length(ivs) outer_spins = length(outer)
ivs = nothing; outer = nothing; GC.gc()                  # free the inputs: one run hit the 7.8 GB container limit

breathing_rate = 12      # breaths/min
breathing_amp  = 0.5e-2  # m
t_breathing = collect(0:0.01:(60 / breathing_rate))
breathing = translate(0.0, -breathing_amp, 0.0,
    TimeCurve(t=t_breathing, t_unit=sinpi.((breathing_rate / 60) * t_breathing) .^ 2, periodic=true))

DIRECTION = (0.0, -1.0); AMPLITUDE = (8e-3, 7e-3, 9e-3); SIGMA = 3e-2
KICK_DURATION = 0.4; KICK_TIMES = (0.8, 2.1, 4.3); CENTER_X = (-6, 5, 0) .* 1e-2
kick_time(t_peak, duration) = TimeCurve(; t=[t_peak - duration / 2, t_peak, t_peak + duration / 2], t_unit=[0.0, 1.0, 0.0])
y_center = sum(placenta.y) / length(placenta)
fetal_kicks = [gaussian_kick((x, y_center), DIRECTION, amplitude, SIGMA, kick_time(t_peak, KICK_DURATION))
               for (x, amplitude, t_peak) in zip(CENTER_X, AMPLITUDE, KICK_TIMES)]

"Flow + breathing + kicks, compiled into one displacement path (notebook §1.5): same motion, faster."
function build_full()
    obj = copy(placenta)
    obj.motion = compile_motion(MotionList(flow, breathing, fetal_kicks...), placenta.x, placenta.y, placenta.z;
                                t_start=0.0, t_end=t_breathing[end])
    return obj
end

# ------------------------------------------------------------------ Task 1: our Day 1 sequences
SEQS = [("b0", "my_dwepi_M1.seq"), ("b500", "my_dwepi_M2.seq")]
seqs = Dict{String,Sequence}()
for (tag, file) in SEQS
    s = read_seq(joinpath(EXPORT, file))
    seqs[tag] = s
    @info "Task 1: sequence loaded" tag file BValue = get(s.DEF, "BValue", "?") duration_s = round(dur(s); digits=3) adc_samples = sum(a.N for a in s.ADC)
end

# ------------------------------------------------------------------ Task 2: 2 phantom configurations x 2 b-values
sys = Scanner()
sim_params = KomaMRI.KomaMRICore.default_sim_params()
sim_params["Nthreads"] = 1          # setup.jl's workaround for KomaMRI#980 (SpinRange motion + threads)
sim_params["gpu"] = false
sim_params["return_type"] = "raw"

T_SHIFT = 2.1   # s; in the full-motion run the sequence starts at kick 2's peak (breathing at ~94 % of its amplitude)
CONFIGS = [("flow", 0.0, "flow only (ivs + outer), sequence starts at t = 0"),
           ("fullmotion", T_SHIFT, "flow + breathing + fetal kicks (compiled), sequence starts at t = $(T_SHIFT) s")]
FORCE = get(ENV, "FORCE", "0") == "1"    # FORCE=1 re-simulates files that already exist

sim_full = nothing
for (cname, t0, desc) in CONFIGS, (tag, _) in SEQS
    name = "placenta_$(cname)_$(tag)"
    path = joinpath(OUT, name * ".mrd")
    if isfile(path) && !FORCE
        @info "Task 2: already exported, skipping" name
        continue
    end
    if cname == "flow"
        obj = placenta
    else
        if sim_full === nothing
            global sim_full = build_full()
        end
        obj = sim_full
    end
    seq = seqs[tag]
    if t0 > 0
        shifted = Delay(t0) + seq
        shifted.DEF = copy(seq.DEF)
        seq = shifted
    end
    try
        t = @elapsed raw = simulate(obj, seq, sys; sim_params, verbose=false)
        KomaMRI.save(KomaMRI.ISMRMRDFile(path), raw)
        @info "Task 2: simulated and exported" name seconds = round(t; digits=1)
    catch err
        @error "Task 2 failed" name exception = (err, catch_backtrace())
    end
    GC.gc()
end

# quick direct reconstruction of every export, read back from disk
previews = Dict{String,Any}()
rows = String[]
for (cname, t0, desc) in CONFIGS, (tag, _) in SEQS
    name = "placenta_$(cname)_$(tag)"
    path = joinpath(OUT, name * ".mrd")
    bcol = tag == "b0" ? "0" : "500 (x)"
    if !isfile(path)
        push!(rows, "| `$(name).mrd` | MISSING: $(desc) | $(bcol) |")
        continue
    end
    try
        raw = KomaMRI.RawAcquisitionData(KomaMRI.ISMRMRDFile(path))
        rec = reconstruct_with_labels(raw; rec_params=Dict{Symbol,Any}(:reco => "direct"))
        A = abs.(Array(rec.images[1].image))
        previews[name] = Float64.(reshape(A, size(A, 1), size(A, 2), :)[:, :, 1])
    catch err
        @error "Preview failed" name exception = (err, catch_backtrace())
    end
    push!(rows, "| `$(name).mrd` | $(desc) | $(bcol) |")
    GC.gc()
end
isempty(previews) || matwrite(joinpath(OUT, "previews.mat"), previews)

open(joinpath(OUT, "EXPORTS.md"), "w") do io
    println(io, "# Day 2 simulation exports (team 18)\n")
    println(io, "Generated $(Dates.format(now(), "yyyy-mm-dd HH:MM")) UTC by `../tasks_1_2_simulate.jl`.")
    println(io, "Sequences: our level 1 exports `../sequences/my_dwepi_M1.seq` (b = 0) and `../sequences/my_dwepi_M2.seq` (b = 500 s/mm², x).")
    println(io, "Phantom: 2D placenta of day2_dwi_epi_simulation.ipynb (ivs + outer), KomaMRI $(pkgversion(KomaMRI)).\n")
    println(io, "| File | Phantom configuration | b (s/mm²) |")
    println(io, "|---|---|---|")
    foreach(r -> println(io, r), rows)
    println(io, "\nNo hardware delay in these four files: `../task_4_hw_delay.jl` appends the hardware-delay files (Task 4) in a section of their own. `previews.mat` holds direct-reconstruction magnitudes for a quick look.")
end
@info "Done" OUT
