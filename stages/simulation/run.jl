using Downloads
using KomaMRI

sequence_dir, output, material_dir = ARGS
mkpath(output)
cache = joinpath(output, "phantoms")
base_url = "https://zenodo.org/records/24591782/files"

function phantom_path(name)
    local_file = joinpath(material_dir, "data", "phantoms", name)
    isfile(local_file) && return local_file
    mkpath(cache)
    cached = joinpath(cache, name)
    if !isfile(cached)
        Downloads.download("$base_url/$name?download=1", cached * ".part")
        mv(cached * ".part", cached; force=true)
    end
    return cached
end

ivs = read_phantom(phantom_path("ivs.phantom"))
outer = read_phantom(phantom_path("outer.phantom"))
phantom = ivs + outer
phantom.y .-= (maximum(phantom.y) + minimum(phantom.y)) / 2
seq = read_seq(joinpath(sequence_dir, "sequence.seq"))
bvals = parse.(Float64, split(read(joinpath(sequence_dir, "bvals"), String)))
raw = simulate(phantom, seq, Scanner(); sim_params=Dict{String,Any}(
    "gpu" => false, "Nthreads" => 1, "precision" => "f32", "return_type" => "raw",
))
lines, extra = divrem(length(raw.profiles), length(bvals))
extra == 0 && lines > 0 || error("Expected equal acquisition counts across volumes")
# The sequence acquires one slice, with consecutive imaging lines and no navigators.
for (i, profile) in enumerate(raw.profiles)
    volume, line = divrem(i - 1, lines)
    profile.head.idx.repetition = UInt16(volume)
    profile.head.idx.kspace_encode_step_1 = UInt16(line)
end
save(ISMRMRDFile(joinpath(output, "raw.mrd")), raw)
