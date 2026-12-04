# MRI TogetherThon 2026 · Team 18 · Day 2 simulation, Task 4
#
# Flow-only placenta with a 3 µs gradient (hardware) delay, handed to the reconstruction as if
# the scanner had played the ideal sequence:
#   1. the delayed copy comes from Day 1's tool (ADCs 3 µs early = gradients 3 µs late), next to our sequences:
#        cd ~/team/day1/pulseq
#        S=../../day2/simulation/sequences
#        python tools/simulation/make_hw_delay_seq.py $S/my_dwepi_M1.seq $S/my_dwepi_M1_hwdelay3us.seq 3e-6
#        python tools/simulation/make_hw_delay_seq.py $S/my_dwepi_M2.seq $S/my_dwepi_M2_hwdelay3us.seq 3e-6
#   2. simulate with the delayed copy, return_type = "mat";
#   3. attach the IDEAL sequence's trajectory with signal_to_raw_data(signal, seq1), so the
#      reconstruction is lied to, as on a real scanner;
#   4. export .mrd. A direct reconstruction without ghost correction shows N/2 ghosts.
#
# Run inside the TogetherThon container, from this folder:  julia task_4_hw_delay.jl

import Pkg
Pkg.activate("/opt/julia/env")

using Dates

const HERE   = @__DIR__
const DIR    = normpath(joinpath(HERE, "..", "..", "..", "material", "data", "phantoms"))
const EXPORT = joinpath(HERE, "sequences")   # our Day 1 .seq files and their delayed copies
const OUT    = joinpath(HERE, "raw_exports")
mkpath(OUT)

using KomaMRI
using KomaMRIFiles.MAT

# flow-only placenta, as in the notebook §1.1
ivs   = read_phantom(joinpath(DIR, "ivs.phantom"))
outer = read_phantom(joinpath(DIR, "outer.phantom"))
placenta = ivs + outer
placenta.y .-= (maximum(placenta.y) + minimum(placenta.y)) / 2
placenta.name = "placenta_flow"
ivs = nothing; outer = nothing; GC.gc()

sys = Scanner()
sim_params = KomaMRI.KomaMRICore.default_sim_params()
sim_params["Nthreads"] = 1          # setup.jl's workaround for KomaMRI#980 (SpinRange motion + threads)
sim_params["gpu"] = false
sim_params["return_type"] = "mat"   # keep the bare signal; the trajectory is attached below

DELAY_US = 3
previews = Dict{String,Any}()
rows = String[]
for (tag, m) in (("b0", "M1"), ("b500", "M2"))
    name = "placenta_flow_$(tag)_hwdelay$(DELAY_US)us"
    path = joinpath(OUT, name * ".mrd")
    seq1 = read_seq(joinpath(EXPORT, "my_dwepi_$(m).seq"))                       # what the reconstruction believes
    if isfile(path) && get(ENV, "FORCE", "0") != "1"
        @info "Task 4: already exported, skipping the simulation" name
    else
        seq2 = read_seq(joinpath(EXPORT, "my_dwepi_$(m)_hwdelay$(DELAY_US)us.seq"))   # what the "hardware" played
        t = @elapsed signal = simulate(placenta, seq2, sys; sim_params, verbose=false)
        # signal_to_raw_data rewrites the Bools of the dict it gets (1/0 for the MRD header): give it a copy,
        # or the next simulate call fails with "non-boolean (Int64) used in boolean context"
        raw = signal_to_raw_data(signal, seq1; phantom_name=placenta.name, sys, sim_params=copy(sim_params))
        KomaMRI.save(KomaMRI.ISMRMRDFile(path), raw)
        @info "Task 4: delayed sequence simulated, ideal trajectory attached" name seconds = round(t; digits=1)
    end

    # direct reconstructions (no ghost correction) of this file and of the ideal one from Task 2
    for (key, file) in ((name, path), ("placenta_flow_$(tag)", joinpath(OUT, "placenta_flow_$(tag).mrd")))
        isfile(file) || continue
        r = KomaMRI.RawAcquisitionData(KomaMRI.ISMRMRDFile(file))
        rec = reconstruct_with_labels(r; rec_params=Dict{Symbol,Any}(:reco => "direct"))
        A = abs.(Array(rec.images[1].image))
        previews[key] = Float64.(reshape(A, size(A, 1), size(A, 2), :)[:, :, 1])
    end
    push!(rows, "| `$(name).mrd` | flow only (ivs + outer), simulated with `my_dwepi_$(m)_hwdelay$(DELAY_US)us.seq` " *
                "(ADCs $(DELAY_US) µs early = gradients $(DELAY_US) µs late), trajectory of the ideal `my_dwepi_$(m).seq` attached | " *
                "$(tag == "b0" ? "0" : "500 (x)") |")
    GC.gc()
end
matwrite(joinpath(OUT, "previews_task4.mat"), previews)

open(joinpath(OUT, "EXPORTS.md"), "a") do io
    println(io, "\n## Task 4: hardware-delay files (N/2 ghosts)\n")
    println(io, "Generated $(Dates.format(now(), "yyyy-mm-dd HH:MM")) UTC by `../task_4_hw_delay.jl`. A direct reconstruction ",
                "without ghost correction shows N/2 ghosts; the readout-delay and even–odd phase fit of the reconstruction ",
                "stage should remove them.\n")
    println(io, "| File | What it contains | b (s/mm²) |")
    println(io, "|---|---|---|")
    foreach(r -> println(io, r), rows)
end
@info "Done" OUT
