# Simulation stage (Day 2): sequence.seq + phantom -> raw.mrd
#
# Simulates our whole Day 1 sequence as ONE continuous scan (time keeps running from volume to
# volume, so magnetisation history and the phantom's flow phase carry over, as on a scanner),
# then labels every k-space line with its volume (idx.repetition, from 0) and its line
# (idx.kspace_encode_step_1, from 0), as the stage contract asks.
#
# Phantom: the organisers' placenta, ivs + outer, centred in y exactly as in the Day 2 notebook
# (section 1.1.3). The IVS carries the maternal flow (periodic, 1 s cycle); breathing and kicks
# are not included here.
#
# usage (inside the container):
#   julia --project=/opt/julia/env make_raw.jl <sequence.seq> <bvals> <out raw.mrd>

using KomaMRI

seq_path, bvals_path, out_path = ARGS[1], ARGS[2], ARGS[3]
phantom_dir = joinpath(homedir(), "material", "data", "phantoms")

# Phantom (same steps as notebook cell 1.1.3)
ivs   = read_phantom(joinpath(phantom_dir, "ivs.phantom"))
outer = read_phantom(joinpath(phantom_dir, "outer.phantom"))
obj = ivs + outer
obj.y .-= (maximum(obj.y) + minimum(obj.y)) / 2
obj.name = "placenta (ivs + outer, maternal flow)"
println("phantom: $(length(obj)) spins")

seq = read_seq(seq_path)
nvol = length(split(read(bvals_path, String)))
println("sequence: $(round(dur(seq); digits=2)) s, $nvol volumes (from bvals)")

# Nthreads = 1: workaround for KomaMRI issue #980 (motion + several threads), as in setup.jl
sim_params = KomaMRICore.default_sim_params()
sim_params["Nthreads"] = 1
sim_params["gpu"] = false
t = @elapsed raw = simulate(obj, seq, Scanner(); sim_params)
println("simulated in $(round(t / 60; digits=1)) min")

# Label every line with its volume and its ky line
n = length(raw.profiles)
per = n ÷ nvol
per * nvol == n || error("$n lines do not split into $nvol volumes")
Ny = raw.params["reconSize"][2]
for (i, p) in enumerate(raw.profiles)
    p.head.idx.repetition = (i - 1) ÷ per
    p.head.idx.kspace_encode_step_1 = clamp(round(Int, p.traj[2, 1] * Ny) + Ny ÷ 2, 0, Ny - 1)
end

# Check: inside each volume, every imaging line (navigators excluded) appears once
NAV = (UInt64(1) << 22) | (UInt64(1) << 23)
for v in 0:nvol-1
    steps = [p.head.idx.kspace_encode_step_1 for p in raw.profiles if p.head.idx.repetition == v && (p.head.flags & NAV) == 0]
    length(unique(steps)) == length(steps) || error("volume $v repeats a k-space line")
end
println("labels: $nvol volumes x $per lines ($(per - count(p -> (p.head.flags & NAV) != 0, raw.profiles[1:per])) imaging + navigators)")

mkpath(dirname(out_path))
save(ISMRMRDFile(out_path), raw)
println("wrote $out_path")
