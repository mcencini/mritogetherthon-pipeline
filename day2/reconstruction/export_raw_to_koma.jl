#!/usr/bin/env julia
# Convert combined Koma MRD files to the per-volume/per-slice TSV exports consumed
# by reconstruct_dwi.py. Run in Docker with --project=/opt/julia/env.
using KomaMRI
using DelimitedFiles, LinearAlgebra, SHA, TOML

const EXPORT_CASES = Dict(
    "flow_only" => ("raw_flow_only_single_file", "flow_only.mrd"),
    "flow_breathing" => ("raw_breathing", "flow_breathing.mrd"),
    "all_motion" => ("raw_all_motion", "all_motion.mrd"),
)

function export_options(args)
    options = Dict{String,Any}("team-dir"=>joinpath(homedir(), "team"),
                              "dataset"=>"all", "overwrite"=>false, "check-only"=>false)
    value_options = ("team-dir", "dataset", "sequence", "bvals", "bvecs",
                     "raw-dir", "raw-file", "output-dir")
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg in ("--help", "-h")
            println("""
Export saved combined raw data for the Python reconstruction pipeline.
Usage: julia --project=/opt/julia/env export_raw_to_koma.jl [options]
  --team-dir PATH     Team repository (default: ~/team)
  --dataset NAME      all, flow_only, flow_breathing, all_motion (default: all)
  --sequence PATH     Combined sequence (default: TEAM/day1/sequence.seq)
  --bvals PATH        b-values (default: TEAM/day1/bvals)
  --bvecs PATH        directions (default: TEAM/day1/bvecs)
  --raw-dir PATH      Root containing raw folders (default: TEAM/day2/simulation)
  --raw-file PATH     Explicit combined raw file; requires one --dataset
  --output-dir PATH   Export root (default: TEAM/day2/reconstruction/koma_exports)
  --check-only       Validate raw/sequence labels and metadata without exporting
  --overwrite        Replace existing TSV exports for selected datasets

Writes DATASET/volume_XX/slice_N/{adc.tsv,nav.tsv,gx.tsv,geometry.tsv}, plus
dataset-level bvals, bvecs and export.toml. Preserves REP/SLC order and
selects imaging echoes using the notebook's export_koma_epi helper.
No simulation, reconstruction, or ghost correction is performed.
""")
            return nothing
        elseif arg in ("--overwrite", "--check-only")
            options[arg[3:end]] = true
        elseif startswith(arg, "--") && arg[3:end] in value_options
            i < length(args) || error("Missing value for $arg")
            i += 1
            options[arg[3:end]] = args[i]
        else
            error("Unknown argument: $arg (use --help)")
        end
        i += 1
    end
    options["dataset"] in ("all", keys(EXPORT_CASES)...) || error("Unknown dataset")
    haskey(options, "raw-file") && options["dataset"] == "all" &&
        error("--raw-file requires a single --dataset")
    return options
end

function validate_export_input(raw, seq, ctx, nvol, nslices)
    length(raw.profiles) == length(ctx.adc_blocks) || error("Raw/sequence ADC counts differ")
    counts = zeros(Int, nslices, nvol)
    imaging = Set(ctx.imaging_blocks)
    for (p, block) in zip(raw.profiles, ctx.adc_blocks)
        labels = ctx.labels[block]
        rep, slc = Int(labels.REP), Int(labels.SLC)
        0 <= rep < nvol && 0 <= slc < nslices || error("Sequence label outside expected range")
        Int(p.head.idx.repetition) == rep || error("Raw REP does not match the sequence")
        Int(p.head.idx.slice) == slc || error("Raw SLC does not match the sequence")
        size(p.data) == (seq.ADC[block].N, 1) || error("Expected matched single-channel samples")
        all(isfinite, p.data) || error("Non-finite raw signal")
        iszero(p.head.discard_pre) && iszero(p.head.discard_post) || error("Unexpected discarded samples")
        block in imaging && (counts[slc+1, rep+1] += 1)
    end
    expected_lines = round(Int, Int(seq.DEF["Ny"]) * Float64(seq.DEF["PartialFourier"]))
    all(==(expected_lines), counts) || error("Imaging line counts differ from sequence geometry")
end

function export_main(args=ARGS)
    options = export_options(args)
    isnothing(options) && return
    team = abspath(expanduser(options["team-dir"]))
    recon = joinpath(team, "day2", "reconstruction")
    sequence_path = abspath(expanduser(get(options, "sequence", joinpath(team, "day1", "sequence.seq"))))
    bvals_path = abspath(expanduser(get(options, "bvals", joinpath(team, "day1", "bvals"))))
    bvecs_path = abspath(expanduser(get(options, "bvecs", joinpath(team, "day1", "bvecs"))))
    raw_root = abspath(expanduser(get(options, "raw-dir", joinpath(team, "day2", "simulation"))))
    output_root = abspath(expanduser(get(options, "output-dir", joinpath(recon, "koma_exports"))))
    seq = read_seq(sequence_path)
    bvals = vec(readdlm(bvals_path, Float64))
    bvecs = readdlm(bvecs_path, Float64)
    nvol, nslices = length(bvals), Int(seq.DEF["NSlices"])
    all(isfinite, bvals) && all(>=(0), bvals) || error("Invalid b-values")
    size(bvecs) == (3, nvol) && all(isfinite, bvecs) || error("Expected finite 3 x N bvecs")
    Int(seq.DEF["NVolumes"]) == nvol || error("Sequence/bvals volume count mismatch")
    isapprox(vec(seq.DEF["BValues"]), bvals; atol=1e-6) || error("Sequence/bvals mismatch")
    for i in eachindex(bvals)
        isapprox(norm(bvecs[:,i]), iszero(bvals[i]) ? 0.0 : 1.0; atol=1e-5) || error("Invalid b-vector $i")
    end
    Base.include(@__MODULE__, joinpath(recon, "preparation", "export_koma.jl"))
    ctx = KomaMRICore.adc_label_context(seq)
    datasets = options["dataset"] == "all" ? ["flow_only", "flow_breathing", "all_motion"] : [options["dataset"]]
    raw_paths = Dict{String,String}()
    for dataset in datasets
        folder, filename = EXPORT_CASES[dataset]
        path = abspath(expanduser(get(options, "raw-file", joinpath(raw_root, folder, filename))))
        isfile(path) || error("Missing raw file: $path")
        raw_paths[dataset] = path
        # Preflight all expected destinations before writing any exports.
        if !options["overwrite"] && !options["check-only"]
            for rep in 0:nvol-1, slc in 0:nslices-1, name in ("adc.tsv", "nav.tsv", "gx.tsv", "geometry.tsv")
                target = joinpath(output_root, dataset, "volume_$(lpad(rep,2,'0'))", "slice_$slc", name)
                isfile(target) && error("$target exists; use --overwrite or --output-dir")
            end
            for name in ("bvals", "bvecs", "export.toml")
                target = joinpath(output_root, dataset, name)
                isfile(target) && error("$target exists; use --overwrite or --output-dir")
            end
        end
    end
    for dataset in datasets
        path = raw_paths[dataset]
        println("Loading $dataset: $path")
        raw = RawAcquisitionData(ISMRMRDFile(path))
        validate_export_input(raw, seq, ctx, nvol, nslices)
        if options["check-only"]
            println("Validated $(length(raw.profiles)) profiles; $nvol volumes × $nslices slices")
            continue
        end
        for rep in 0:nvol-1, slc in 0:nslices-1
            folder = joinpath(output_root, dataset, "volume_$(lpad(rep,2,'0'))", "slice_$slc")
            Base.invokelatest(export_koma_epi, folder, seq, raw;
                b_value=bvals[rep+1], rep=rep, slice=slc)
            if Int(seq.DEF["NavigatorLines"]) > 0
                Base.invokelatest(export_koma_epi, folder, seq, raw;
                    b_value=bvals[rep+1], rep=rep, slice=slc, navigators=true)
            elseif isfile(joinpath(folder, "nav.tsv"))
                rm(joinpath(folder, "nav.tsv"))
            end
            slc == nslices-1 && println("  Exported volume $rep: b=$(bvals[rep+1]) s/mm²")
        end
        out = joinpath(output_root, dataset)
        cp(bvals_path, joinpath(out, "bvals"); force=options["overwrite"])
        cp(bvecs_path, joinpath(out, "bvecs"); force=options["overwrite"])
        metadata = Dict("dataset"=>dataset, "raw_file"=>path,
            "raw_sha256"=>bytes2hex(sha256(read(path))),
            "sequence"=>sequence_path, "sequence_sha256"=>bytes2hex(sha256(read(sequence_path))),
            "bvalues_s_mm2"=>bvals, "n_volumes"=>nvol, "n_slices"=>nslices,
            "volume_order"=>collect(0:nvol-1), "slice_order"=>collect(0:nslices-1),
            "format"=>"export_koma_epi: adc.tsv, gx.tsv, geometry.tsv",
            "navigators"=>"separate nav.tsv per volume/slice; acquisition order and ideal trajectory retained",
            "gradient_timestamp_note"=>"Python reconstruction sorts timestamps and removes exact duplicates")
        open(joinpath(out, "export.toml"), "w") do io
            TOML.print(io, metadata)
        end
        println("Saved exports: $out")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    export_main()
end
