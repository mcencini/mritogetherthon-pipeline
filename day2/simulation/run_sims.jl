#=
Day 2 simulations (team 21): placenta phantom x Day 1 DW-SE-EPI volumes -> ISMRMRD raw files.

Run from this folder, in a JupyterLab terminal of the hackathon environment:

  julia --project=/opt/julia/env run_sims.jl --smoke       # 2 volumes; prints the time per volume
  julia --project=/opt/julia/env run_sims.jl 1 4           # worker 1 of 4: start 4 of these in parallel
  julia --project=/opt/julia/env run_sims.jl --assemble    # pipeline raw.mrd from the full-motion volumes done so far

Outputs go to raw_exports/: <config>_<volume>.mrd, plus koma/<name>/ exports read by
../reconstruction/recon_sims.py. Finished volumes are skipped, so a worker can be stopped and restarted.
Jobs run in priority order: the b=0 and b=500 volumes first, then more b-values.

Configs
  flow : ivs + outer, maternal IVS flow only (static otherwise)
  full : flow + breathing + fetal kicks. Volume v starts at (v-1)*TR, so breathing phase and kicks
         differ from volume to volume (kicks peak at 0.8, 2.1, 4.3 s: only the first volumes see one).
  _hwdelay3us : simulated with the ADC 3 us early (Day 1 tool), labelled with the IDEAL trajectory.
=#
using KomaMRI, DelimitedFiles, Printf

const HERE = @__DIR__
const TEAM = normpath(joinpath(HERE, "..", ".."))
const VOLDIR = joinpath(TEAM, "day1", "volumes")
const OUT = joinpath(HERE, "raw_exports")
const PIPE = joinpath(TEAM, "day2", "pipeline")
const PHANTOMS = let c = [joinpath(homedir(), "material", "data", "phantoms"),
                          normpath(joinpath(TEAM, "..", "material", "data", "phantoms"))]
    i = findfirst(d -> isfile(joinpath(d, "ivs.phantom")), c)
    i === nothing && error("ivs.phantom not found in $c: run the notebook's Setup cell once")
    c[i]
end

include(joinpath(HERE, "phantom-utils", "GaussianKick.jl"))
include(joinpath(TEAM, "day2", "reconstruction", "preparation", "export_koma.jl"))   # export_koma_epi

# Motion settings: the same as the notebook (section 1)
const BREATHING_RATE = 12        # breaths/min
const BREATHING_AMP = 0.5e-2     # m
const DIRECTION = (0.0, -1.0)
const AMPLITUDE = (8e-3, 7e-3, 9e-3)
const SIGMA = 3e-2
const KICK_DURATION = 0.4
const KICK_TIMES = (0.8, 2.1, 4.3)
const CENTER_X = (-6, 5, 0) .* 1e-2
const HW_DELAY = 3e-6            # s

# Volumes, in the order of bvals
const VOLUMES = sort(filter(f -> endswith(f, ".seq"), readdir(VOLDIR)))
const BVALS = parse.(Float64, split(strip(read(joinpath(TEAM, "day1", "bvals"), String))))
length(VOLUMES) == length(BVALS) || error("$(length(VOLUMES)) .seq files but $(length(BVALS)) b-values")
for (f, b) in zip(VOLUMES, BVALS)
    parse(Int, f[6:9]) == round(Int, b) || error("volume order differs from bvals at $f")
end

# Phantoms
const IVS = read_phantom(joinpath(PHANTOMS, "ivs.phantom"))
const OUTER = read_phantom(joinpath(PHANTOMS, "outer.phantom"))

function flow_phantom()
    p = copy(IVS) + copy(OUTER)
    p.y .-= (maximum(p.y) + minimum(p.y)) / 2
    p.name = "placenta-flow"
    return p
end

kick_time(t_peak, duration) =
    TimeCurve(; t=[t_peak - duration / 2, t_peak, t_peak + duration / 2], t_unit=[0.0, 1.0, 0.0])

"Flow + breathing + kicks, as seen by a volume that starts at time t0 of the scan."
function full_phantom(t0)
    p = flow_phantom()
    motions = Any[p.motion]
    tb = collect(0:0.01:(60 / BREATHING_RATE))
    tc = TimeCurve(t=tb, t_unit=sinpi.((BREATHING_RATE / 60) .* (tb .+ t0)) .^ 2, periodic=true)
    push!(motions, translate(0.0, -BREATHING_AMP, 0.0, tc))
    yc = sum(p.y) / length(p)
    for (cx, amp, tp) in zip(CENTER_X, AMPLITUDE, KICK_TIMES)
        tk = tp - t0
        abs(tk) < 1.0 && push!(motions, gaussian_kick((cx, yc), DIRECTION, amp, SIGMA, kick_time(tk, KICK_DURATION)))
    end
    p.motion = MotionList(motions...)
    p.name = @sprintf("placenta-full-t%.0fs", t0)
    return p
end

# Sequences
"Sequence up to its last ADC: the rest of the TR adds nothing to the signal."
function trimmed(seq)
    last = findlast(i -> is_ADC_on(seq[i]), 1:length(seq))
    return seq[1:last]
end

"Copy with every ADC HW_DELAY early: Day 1's tool, or the same shift in Julia if Python fails."
function hw_delayed(seq, fname)
    out = joinpath(OUT, replace(fname, ".seq" => "_hwdelay3us.seq"))
    tool = joinpath(TEAM, "day1", "pulseq", "tools", "simulation", "make_hw_delay_seq.py")
    for py in ("python3", "python")
        try
            run(`$py $tool $(joinpath(VOLDIR, fname)) $out $HW_DELAY`)
            return read_seq(out)
        catch err
            @warn "Day 1 delay tool failed with $py" exception = err
        end
    end
    @warn "Shifting the ADCs in Julia instead: the same thing, ADC $(HW_DELAY * 1e6) us early"
    s = deepcopy(seq)
    for i in eachindex(s.ADC)
        a = s.ADC[i]
        a.N > 0 && (s.ADC[i] = ADC(a.N, a.T, a.delay - HW_DELAY, a.Δf, a.ϕ))
    end
    return s
end

const PARAMS = Dict{String,Any}("gpu" => false, "Nthreads" => 1, "return_type" => "mat")

function run_job(job)
    mrd = joinpath(OUT, job.name * ".mrd")
    isfile(mrd) && (println("skip $(job.name): done"); return 0.0)
    fname = VOLUMES[job.vol]
    seq = read_seq(joinpath(VOLDIR, fname))
    seq_sim = job.hw ? hw_delayed(seq, fname) : seq
    obj = job.config == :full ? full_phantom((job.vol - 1) * Float64(seq.DEF["TR"])) : flow_phantom()
    println("simulating $(job.name) ($(obj.name), b = $(BVALS[job.vol]))"); flush(stdout)
    t = @elapsed sig = simulate(obj, trimmed(seq_sim), Scanner(); sim_params=copy(PARAMS))
    sig = reshape(sig, size(sig, 1), size(sig, 2))
    raw = signal_to_raw_data(sig, seq)           # always the IDEAL sequence's trajectory
    try
        export_koma_epi(joinpath(OUT, "koma", job.name), seq, raw; b_value=BVALS[job.vol], slice=0)
    catch err
        @warn "export for the Python recon failed for $(job.name)" exception = err
    end
    save(ISMRMRDFile(mrd * ".part"), raw)
    mv(mrd * ".part", mrd; force=true)
    @printf("done %s in %.1f s\n", job.name, t); flush(stdout)
    open(io -> println(io, job.name, '\t', round(t; digits=1)), joinpath(OUT, "timing.tsv"), "a")
    return t
end

# Jobs, in priority order
vi(v) = findfirst(==(v * ".seq"), VOLUMES)
job(config, v; hw=false) = (config=config, vol=vi(v), hw=hw, name=string(config, "_", v[5:end], hw ? "_hwdelay3us" : ""))
const XORDER = ["dwi_b0500_x", "dwi_b1000_x", "dwi_b0100_x", "dwi_b0200_x", "dwi_b0050_x", "dwi_b0300_x", "dwi_b0800_x",
                "dwi_b1500_x", "dwi_b2000_x", "dwi_b0150_x", "dwi_b0400_x", "dwi_b0600_x", "dwi_b0700_x", "dwi_b1200_x"]
# dwi_b0000_2 starts at 2 s, inside a kick: slow (or stuck), so it goes last
const ORDER = ["dwi_b0000_1"; XORDER; replace.(XORDER, "_x" => "_y"); "dwi_b0000_2"]
Set(ORDER .* ".seq") == Set(VOLUMES) || error("the priority list does not cover all volumes")
const JOBS = [job(:full, ORDER[1]); job(:flow, "dwi_b0000_1"); job(:full, ORDER[2]); job(:flow, "dwi_b0500_x");
              job(:flow, "dwi_b0000_1"; hw=true); job(:flow, "dwi_b1000_x"); [job(:full, v) for v in ORDER[3:end]]]

# Masks of the two tissues on the 128 x 64 image grid, for the attenuation check
function raster(xs, ys; nx=128, ny=64, fov=(0.24, 0.12))
    M = zeros(Int, nx, ny)
    for (x, y) in zip(xs, ys)
        i = round(Int, x / (fov[1] / nx)) + nx ÷ 2 + 1
        j = round(Int, y / (fov[2] / ny)) + ny ÷ 2 + 1
        (1 <= i <= nx && 1 <= j <= ny) && (M[i, j] += 1)
    end
    return M
end

function write_masks()
    isfile(joinpath(OUT, "mask_ivs.tsv")) && return
    p = flow_phantom()
    n = length(IVS)
    writedlm(joinpath(OUT, "mask_ivs.tsv"), raster(p.x[1:n], p.y[1:n]))
    writedlm(joinpath(OUT, "mask_outer.tsv"), raster(p.x[n+1:end], p.y[n+1:end]))
end

# Pipeline raw.mrd: full-motion volumes, imaging lines only, counters set as the contract says
function rebuild(x; kw...)
    T = typeof(x)
    vals = [haskey(kw, f) ? convert(fieldtype(T, f), kw[f]) : getfield(x, f) for f in fieldnames(T)]
    return T(vals...)
end

function assemble()
    file(i) = joinpath(OUT, "full_" * VOLUMES[i][5:end-4] * ".mrd")
    done = [i for i in eachindex(VOLUMES) if isfile(file(i))]
    isempty(done) && error("no full-motion volumes yet")
    profiles = []
    params = nothing
    for (r, i) in enumerate(done)
        seq = read_seq(joinpath(VOLDIR, VOLUMES[i]))
        raw = RawAcquisitionData(ISMRMRDFile(file(i)))
        params === nothing && (params = raw.params)
        ctx = adc_label_context(seq)
        imaging = Set(ctx.imaging_blocks)
        _, k = get_kspace(seq)
        ends = cumsum([seq.ADC[b].N for b in ctx.adc_blocks])
        ny, fovy = Int(seq.DEF["Ny"]), seq.DEF["FOV"][2]
        for (j, b) in enumerate(ctx.adc_blocks)
            (b in imaging && ctx.labels[b].SLC == 0) || continue
            n = seq.ADC[b].N
            ky = sort(k[(ends[j]-n+1):ends[j], 2])[cld(n, 2)]
            line = round(Int, ky * fovy) + ny ÷ 2
            p = raw.profiles[j]
            head = rebuild(p.head; idx=rebuild(p.head.idx; repetition=r - 1, kspace_encode_step_1=line))
            push!(profiles, rebuild(p; head=head))
        end
    end
    mkpath(PIPE)
    out = RawAcquisitionData(params, [profiles...])
    save(ISMRMRDFile(joinpath(PIPE, "raw.mrd")), out)
    bvecs = readdlm(joinpath(TEAM, "day1", "bvecs"))
    writedlm(joinpath(PIPE, "bvals"), permutedims(BVALS[done]), ' ')
    writedlm(joinpath(PIPE, "bvecs"), bvecs[:, done], ' ')
    println("wrote $(joinpath(PIPE, "raw.mrd")): $(length(done)) of $(length(VOLUMES)) volumes, $(length(profiles)) lines")
end

function main(args)
    mkpath(joinpath(OUT, "koma"))
    if "--assemble" in args
        return assemble()
    elseif "--smoke" in args
        write_masks()
        run_job(JOBS[1])                     # includes compilation
        t = run_job(JOBS[2])
        @printf("\n~%.1f min per volume. %d jobs: ~%.0f min with 1 worker, ~%.0f min with 4.\n",
                t / 60, length(JOBS), t * length(JOBS) / 60, t * length(JOBS) / 240)
        return
    end
    w, n = length(args) >= 2 ? parse.(Int, args[1:2]) : (1, 1)
    w == 1 && write_masks()
    foreach(run_job, JOBS[w:n:end])
end

main(ARGS)
