# Team 16, Day 2 simulation stage: sequence.seq + placenta phantom -> raw.mrd (ISMRMRD)
#
#   julia --project=/opt/julia/env simulate.jl --seq sequence.seq --out raw.mrd
#         [--bvals bvals] [--motion full|flow|flow_breathing|flow_kicks] [--b0 HZ]
#
# The same steps as day2_dwi_epi_simulation.ipynb (§1 and Tasks 1-2), without KomaUI:
#   - phantom: ivs.phantom (maternal flow in the intervillous space) + outer.phantom (static),
#     from Zenodo record 24591782, downloaded the way the hands-on's setup.jl does if missing;
#   - motion (default full): flow + breathing (12/min, 5 mm along -y, periodic over the whole
#     sequence) + three fetal kicks, each placed on the centre of one acquired volume
#     (the hands-on's kick times, 0.8-4.3 s, fall between our volumes);
#   - optional linear B0 off-resonance on the outer tissue (--b0, Hz at the edges);
#   - the whole sequence is simulated at once, so every volume sees its own motion state;
#   - idx.kspace_encode_step_1 is filled from the ky of the sequence (KomaMRI fills
#     idx.repetition from the REP label and flags the navigators from the NAV label).

const ZENODO = "https://zenodo.org/records/24591782/files"

function parse_args(args)
    opts = Dict("--motion" => "full", "--b0" => "0")
    i = 1
    while i <= length(args)
        haskey(opts, args[i]) || args[i] in ("--seq", "--out", "--bvals") || error("unknown option $(args[i])")
        opts[args[i]] = args[i + 1]
        i += 2
    end
    haskey(opts, "--seq") && haskey(opts, "--out") || error("usage: simulate.jl --seq sequence.seq --out raw.mrd [--bvals bvals] [--motion full|flow|flow_breathing|flow_kicks] [--b0 HZ]")
    opts["--motion"] in ("full", "flow", "flow_breathing", "flow_kicks") || error("unknown --motion $(opts["--motion"])")
    return opts
end

opts = parse_args(ARGS)
t_total = time()

# --- downloads (as in the hands-on's setup.jl) --------------------------------------------
using Downloads, p7zip_jll

phantom_utils_dir = joinpath(@__DIR__, "phantom-utils")
if !isdir(phantom_utils_dir)
    @info "Downloading phantom-utils from Zenodo"
    mktempdir() do tmp
        zip_path, extract_dir = joinpath(tmp, "phantom-utils.zip"), joinpath(tmp, "extracted")
        Downloads.download("$ZENODO/phantom-utils.zip?download=1", zip_path)
        run(pipeline(`$(p7zip_jll.p7zip()) x -y -o$extract_dir $zip_path`, stdout=devnull))
        rm(joinpath(extract_dir, "__MACOSX"); recursive=true, force=true)
        entries = readdir(extract_dir)
        src = length(entries) == 1 && isdir(joinpath(extract_dir, only(entries))) ?
              joinpath(extract_dir, only(entries)) : extract_dir
        mv(src, phantom_utils_dir)
    end
end

# the phantoms folder of the environment's material, else one beside this script
material = joinpath(homedir(), "material")
phantoms_dir = isdir(material) ? joinpath(material, "data", "phantoms") : joinpath(@__DIR__, "phantoms")
mkpath(phantoms_dir)
for fname in ("ivs.phantom", "outer.phantom")
    dest = joinpath(phantoms_dir, fname)
    isfile(dest) && continue
    @info "Downloading $fname to $phantoms_dir"
    Downloads.download("$ZENODO/$fname?download=1", dest * ".part")
    mv(dest * ".part", dest; force=true)
end

# --- KomaMRI ----------------------------------------------------------------------------------
using KomaMRI
include(joinpath(phantom_utils_dir, "GaussianKick.jl"))

# Nthreads = 1: motion on a SpinRange with several threads fails in this KomaMRI version
# (JuliaHealth/KomaMRI.jl#980); the hands-on's setup.jl forces the same.
sim_params = Dict{String,Any}("gpu" => false, "Nthreads" => 1, "return_type" => "raw")

# --- sequence ----------------------------------------------------------------------------------
seq = read_seq(opts["--seq"])
nvol = Int(seq.DEF["NVolumes"])
fov_y = seq.DEF["FOV"][2]
ny = Int(seq.DEF["Ny"])
if haskey(opts, "--bvals")
    nb = length(split(strip(read(opts["--bvals"], String))))
    nb == nvol || error("$(opts["--bvals"]) has $nb b-values, the sequence $nvol volumes")
end
t_adc = get_adc_sampling_times(seq)
length(t_adc) % nvol == 0 || error("the ADC samples do not split into $nvol equal volumes")
t_vol = [sum(c) / length(c) for c in eachcol(reshape(t_adc, :, nvol))]     # centre of each volume, s
@info "Sequence: $(length(seq)) blocks, $(round(dur(seq); digits=2)) s, $nvol volumes at t = $(round.(t_vol; digits=3)) s"

# --- phantom (§1 of the hands-on notebook) ------------------------------------------------------
ivs = read_phantom(joinpath(phantoms_dir, "ivs.phantom"))
outer = read_phantom(joinpath(phantoms_dir, "outer.phantom"))
placenta = ivs + outer
placenta.y .-= (maximum(placenta.y) + minimum(placenta.y)) / 2
placenta.name = "placenta"
flow = placenta.motion
flow isa Motion || error("ivs + outer should leave a single flow motion")

breathing_rate, breathing_amp = 12, 0.5e-2                                 # 1/min, m
t_breath = collect(0:0.01:(60 / breathing_rate))
breathing = translate(0.0, -breathing_amp, 0.0,
    TimeCurve(t=t_breath, t_unit=sinpi.((breathing_rate / 60) * t_breath) .^ 2, periodic=true))

kick_vols = nvol >= 7 ? (3, 5, 7) : Tuple(unique(round.(Int, range(2, nvol; length=3))))
y_center = sum(placenta.y) / length(placenta)
kicks = [gaussian_kick((x, y_center), (0.0, -1.0), amp, 3e-2,
             TimeCurve(t=[t_vol[v] - 0.2, t_vol[v], t_vol[v] + 0.2], t_unit=[0.0, 1.0, 0.0]))
         for (x, amp, v) in zip((-6e-2, 5e-2, 0.0), (8e-3, 7e-3, 9e-3), kick_vols)]

motion = Dict("flow" => flow,
              "flow_breathing" => MotionList(flow, breathing),
              "flow_kicks" => MotionList(flow, kicks...),
              "full" => MotionList(flow, breathing, kicks...))[opts["--motion"]]
obj = copy(placenta)
obj.motion = motion

b0 = parse(Float64, opts["--b0"])
if b0 != 0
    outer_spins = (length(ivs) + 1):length(obj)
    obj.Δw = copy(placenta.Δw)
    obj.Δw[outer_spins] .= 2π * b0 .* obj.x[outer_spins] ./ maximum(obj.x[outer_spins])
end
@info "Phantom: $(length(obj)) spins ($(length(ivs)) IVS), motion $(opts["--motion"])" *
      (opts["--motion"] in ("full", "flow_kicks") ? ", kicks on volumes $(kick_vols .- 1)" : "") *
      (b0 != 0 ? ", B0 ±$(b0) Hz on the outer tissue" : "")

# --- simulate ----------------------------------------------------------------------------------
t_sim = @elapsed raw = simulate(obj, seq, Scanner(); sim_params)
@info "Simulated $(length(raw.profiles)) acquisitions in $(round(t_sim; digits=1)) s"

# --- line counters from the ky of the sequence -------------------------------------------------
_, kadc = get_kspace(seq)
first_sample = 1
for p in raw.profiles
    n = size(p.data, 1)
    ky = kadc[first_sample + n ÷ 2, 2]
    p.head.idx.kspace_encode_step_1 = UInt16(round(Int, ky * fov_y) + ny ÷ 2)
    global first_sample += n
end
first_sample - 1 == size(kadc, 1) || error("raw data and sequence have different numbers of ADC samples")

# contract: idx.repetition = volume from 0, every image line once per volume
is_nav(p) = (p.head.flags & (UInt64(1) << 22)) != 0                     # ACQ_IS_NAVIGATION_DATA
reps = [Int(p.head.idx.repetition) for p in raw.profiles]
sort(unique(reps)) == collect(0:nvol-1) || error("idx.repetition is not 0:$(nvol-1)")
for v in 0:nvol-1
    lines = [p.head.idx.kspace_encode_step_1 for (p, r) in zip(raw.profiles, reps) if r == v && !is_nav(p)]
    allunique(lines) || error("volume $v holds a k-space line twice")
end

out = opts["--out"]
mkpath(dirname(abspath(out)))
isfile(out) && rm(out)                       # writing into an existing file would append
save(ISMRMRDFile(out), raw)
@info "Wrote $out ($(round(time() - t_total; digits=1)) s in total)"
