# MRI TogetherThon 2026 · Team 18 · simulation stage (day 2)
#
# Reads IN/sequence.seq, bvals, bvecs (the sequence stage's files) and writes OUT/raw.mrd
# (stages/simulation/README.md): ISMRMRD, one acquisition per k-space line, idx.repetition = volume
# and idx.kspace_encode_step_1 = line, both taken from the sequence's REP and LIN labels. The three
# input files are copied next to it: the reconstruction stage reads all four from one folder.
#
# Phantom: the 2D placenta of day2_dwi_epi_simulation.ipynb (ivs + outer from ~/material/data/phantoms).
#   PHANTOM=fullmotion (default): flow + breathing + fetal kicks, as in the notebook but not compiled
#     (compile_motion would hold the whole 18 s acquisition in memory). The acquisition starts at
#     t = 2.1 s, kick 2's peak: volume 1 (b = 0) sees the kick and 94 % of the breathing excursion,
#     volume 2 (b = 500), one TR = 8 s later, sees the breathing near rest. The volumes move apart,
#     as in a real scan; the flow path is periodic (1 s), so both volumes see the same flow phase.
#   PHANTOM=flow: flow only, from t = 0.
#
# Run in the TogetherThon container:  julia simulate_stage.jl [IN [OUT]]
# Defaults: IN = ../../day1/sequence/output, OUT = ./output; with one folder, IN = OUT.

import Pkg
Pkg.activate("/opt/julia/env"; io=devnull)

using Downloads, p7zip_jll, DelimitedFiles

const HERE    = @__DIR__
const IN      = abspath(length(ARGS) >= 1 ? ARGS[1] : joinpath(HERE, "..", "..", "day1", "sequence", "output"))
const OUT     = abspath(length(ARGS) >= 2 ? ARGS[2] : length(ARGS) == 1 ? IN : joinpath(HERE, "output"))
const DIR     = get(ENV, "PHANTOMS", joinpath(homedir(), "material", "data", "phantoms"))
const ROOT    = joinpath(HERE, "phantom-utils")
const PHANTOM = get(ENV, "PHANTOM", "fullmotion")
PHANTOM in ("fullmotion", "flow") || error("PHANTOM must be fullmotion or flow")

# phantom-utils (GaussianKick.jl) from the organisers' Zenodo record, as setup.jl fetches it
if !isdir(ROOT)
    mktempdir() do tmp
        zip_path, extract_dir = joinpath(tmp, "phantom-utils.zip"), joinpath(tmp, "extracted")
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
include(joinpath(ROOT, "GaussianKick.jl"))

# ------------------------------------------------------------------ sequence and its volumes
seq = read_seq(joinpath(IN, "sequence.seq"))
bvals = vec(readdlm(joinpath(IN, "bvals")))
ctx = adc_label_context(seq)
reps = [ctx.labels[b].REP for b in ctx.adc_blocks]
nvol = length(bvals)
sort(unique(reps)) == 0:nvol-1 && all(count(==(r), reps) == length(reps) ÷ nvol for r in 0:nvol-1) ||
    error("sequence.seq: expected $(nvol) equal volumes labelled REP = 0…$(nvol - 1)")

# ------------------------------------------------------------------ phantom (notebook §1)
ivs   = read_phantom(joinpath(DIR, "ivs.phantom"))
outer = read_phantom(joinpath(DIR, "outer.phantom"))
obj = ivs + outer                                        # the flow stays on the IVS spins
obj.y .-= (maximum(obj.y) + minimum(obj.y)) / 2
obj.name = "placenta_$(PHANTOM)"
ivs = nothing; outer = nothing; GC.gc()

T_START = 0.0
if PHANTOM == "fullmotion"
    breathing_rate, breathing_amp = 12, 0.5e-2           # breaths/min, m
    t_breathing = collect(0:0.01:(60 / breathing_rate))
    breathing = translate(0.0, -breathing_amp, 0.0,
        TimeCurve(t=t_breathing, t_unit=sinpi.((breathing_rate / 60) * t_breathing) .^ 2, periodic=true))
    y_center = sum(obj.y) / length(obj)
    kicks = [gaussian_kick((x, y_center), (0.0, -1.0), amplitude, 3e-2,      # 0.4 s kicks, σ = 3 cm
                           TimeCurve(; t=[t_peak - 0.2, t_peak, t_peak + 0.2], t_unit=[0.0, 1.0, 0.0]))
             for (x, amplitude, t_peak) in zip((-6e-2, 5e-2, 0.0), (8e-3, 7e-3, 9e-3), (0.8, 2.1, 4.3))]
    obj.motion = MotionList(obj.motion, breathing, kicks...)
    T_START = 2.1                                         # kick 2's peak
end

# ------------------------------------------------------------------ simulate and export
played = seq
if T_START > 0
    played = Delay(T_START) + seq
    played.DEF = copy(seq.DEF)
end
sim_params = KomaMRI.KomaMRICore.default_sim_params()
sim_params["Nthreads"] = 1          # setup.jl's workaround for KomaMRI#980 (SpinRange motion + threads)
sim_params["gpu"] = false
sim_params["return_type"] = "raw"
t = @elapsed raw = simulate(obj, played, Scanner(); sim_params, verbose=false)

mkpath(OUT)
path = joinpath(OUT, "raw.mrd")
rm(path; force=true)
KomaMRI.save(KomaMRI.ISMRMRDFile(path), raw)
IN == OUT || foreach(f -> cp(joinpath(IN, f), joinpath(OUT, f); force=true), ("sequence.seq", "bvals", "bvecs"))

back = KomaMRI.RawAcquisitionData(KomaMRI.ISMRMRDFile(path))
rep = [Int(p.head.idx.repetition) for p in back.profiles]
lin = [Int(p.head.idx.kspace_encode_step_1) for p in back.profiles]
for r in 0:nvol-1
    lines = lin[rep .== r]
    allunique(lines) && length(lines) == length(rep) ÷ nvol || error("raw.mrd: volume $r does not hold each line once")
end
@info "raw.mrd written" PHANTOM T_START volumes = nvol lines_per_volume = length(rep) ÷ nvol line_range = extrema(lin) seconds = round(t; digits=1) path
