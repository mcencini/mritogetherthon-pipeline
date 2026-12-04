using KomaMRI
using Printf
out, list, phantom_dir, motion = ARGS
mkpath(out)
ivs = read_phantom(joinpath(phantom_dir, "ivs.phantom"))
outer = read_phantom(joinpath(phantom_dir, "outer.phantom"))
phantom = ivs + outer
phantom.y .-= (maximum(phantom.y) + minimum(phantom.y)) / 2
if motion == "static"
    phantom.motion = NoMotion()
elseif motion != "flow"
    error("motion must be static or flow")
end
println("Phantom has $(length(phantom)) spins; motion=$motion")
params = Dict{String,Any}("gpu"=>false, "Nthreads"=>1, "precision"=>"f32", "Δt_rf"=>1e-5)
for line in eachline(list)
    seqfile, idx = split(line, '\t')
    seq = read_seq(seqfile)
    outfile = joinpath(out, @sprintf("raw_%03d.mrd", parse(Int,idx)))
    println("Simulating $seqfile -> $outfile"); flush(stdout)
    raw = simulate(phantom, seq, Scanner(); sim_params=copy(params), verbose=false)
    save(ISMRMRDFile(outfile), raw)
end
