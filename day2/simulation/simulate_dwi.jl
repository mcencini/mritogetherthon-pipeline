#!/usr/bin/env julia
# Full-sequence simulation using the Day 2 notebook's placenta and motion settings.
# Run inside Docker: julia --project=/opt/julia/env day2/simulation/simulate_dwi.jl
# Sequence gradients encode diffusion. bvals/bvecs are checked and copied as metadata;
# changing those text files does not change the simulated diffusion encoding.
using KomaMRI
using DelimitedFiles, LinearAlgebra, SHA, TOML

const SIM_CASES = Dict(
    "flow_only" => ("raw_flow_only_single_file", "flow_only.mrd"),
    "flow_breathing" => ("raw_breathing", "flow_breathing.mrd"),
    "all_motion" => ("raw_all_motion", "all_motion.mrd"),
)

function simulation_options(args)
    options = Dict{String,Any}("team-dir" => joinpath(homedir(), "team"),
        "dataset" => "all", "overwrite" => false,
        "check-only" => false, "progress" => false, "hw-delay" => true)
    value_options = ("team-dir", "dataset", "sequence", "bvals", "bvecs",
                     "phantom-dir", "output-dir")
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg in ("--help", "-h")
            println("""
Simulate the full combined sequence, keeping one continuous motion clock.
Usage: julia --project=/opt/julia/env simulate_dwi.jl [options]
  --team-dir PATH       Team repository (default: ~/team)
  --dataset NAME        all, flow_only, flow_breathing, all_motion (default: all)
  --sequence PATH       Combined Pulseq file (default: TEAM/day1/sequence.seq)
  --bvals PATH          b-values (default: TEAM/day1/bvals)
  --bvecs PATH          3 x N directions (default: TEAM/day1/bvecs)
  --phantom-dir PATH    Directory containing ivs.phantom and outer.phantom
  --output-dir PATH     Root for raw folders (default: TEAM/day2/simulation)
  --hw-delay           Enable 3 us hardware timing error (default); retain ideal trajectory
  --no-hw-delay        Disable hardware timing error for an ideal simulation
  --progress           Show KomaMRI progress during each simulation
  --check-only         Validate inputs and build phantoms without simulating
  --overwrite          Replace outputs for the selected datasets

Each dataset writes its combined .mrd, bvals, bvecs, and simulation.toml.
Defaults to the notebook's CPU, Float32, single-thread Bloch settings. No KomaUI needed.
Existing output files are preserved unless --overwrite is supplied.
""")
            return nothing
        elseif arg == "--no-hw-delay"
            options["hw-delay"] = false
        elseif arg in ("--overwrite", "--check-only", "--progress", "--hw-delay")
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
    options["dataset"] in ("all", keys(SIM_CASES)...) || error("Unknown dataset")
    return options
end

function simulation_inputs(options)
    team = abspath(expanduser(options["team-dir"]))
    sequence_path = abspath(expanduser(get(options, "sequence", joinpath(team, "day1", "sequence.seq"))))
    bvals_path = abspath(expanduser(get(options, "bvals", joinpath(team, "day1", "bvals"))))
    bvecs_path = abspath(expanduser(get(options, "bvecs", joinpath(team, "day1", "bvecs"))))
    seq = read_seq(sequence_path)
    bvals = vec(readdlm(bvals_path, Float64))
    bvecs = readdlm(bvecs_path, Float64)
    nvol = length(bvals)
    all(isfinite, bvals) && all(>=(0), bvals) || error("Invalid b-values")
    size(bvecs) == (3, nvol) && all(isfinite, bvecs) || error("Expected finite 3 x N bvecs")
    Int(seq.DEF["NVolumes"]) == nvol || error("Sequence/bvals volume count mismatch")
    isapprox(vec(seq.DEF["BValues"]), bvals; atol=1e-6) || error("Sequence/bvals mismatch")
    for i in eachindex(bvals)
        expected_norm = iszero(bvals[i]) ? 0.0 : 1.0
        isapprox(norm(bvecs[:, i]), expected_norm; atol=1e-5) || error("Invalid b-vector $i")
    end
    nslices = Int(seq.DEF["NSlices"])
    duration = Float64(dur(seq))
    isapprox(duration, Float64(seq.DEF["TotalDuration"]); atol=1e-6) || error("Duration metadata mismatch")
    ctx = KomaMRICore.adc_label_context(seq)
    reps = sort(unique(Int(ctx.labels[b].REP) for b in ctx.adc_blocks))
    slices = sort(unique(Int(ctx.labels[b].SLC) for b in ctx.adc_blocks))
    reps == collect(0:nvol-1) || error("Unexpected sequence REP labels")
    slices == collect(0:nslices-1) || error("Unexpected sequence SLC labels")
    return (; team, sequence_path, bvals_path, bvecs_path, seq, bvals, bvecs,
            nvol, nslices, duration, ctx)
end

function build_notebook_phantom(phantom_dir)
    ivs = read_phantom(joinpath(phantom_dir, "ivs.phantom"))
    outer = read_phantom(joinpath(phantom_dir, "outer.phantom"))
    placenta = ivs + outer
    placenta.y .-= (maximum(placenta.y) + minimum(placenta.y)) / 2
    placenta.name = "placenta"
    flow = placenta.motion
    flow isa Motion || error("Expected a single IVS flow motion")
    flow.spins == SpinRange(1:length(ivs)) || error("Flow must act on IVS spins only")

    breathing_rate, breathing_amp = 12.0, 0.005
    t = collect(0.0:0.01:(60 / breathing_rate))
    curve = TimeCurve(t=t, t_unit=sinpi.((breathing_rate / 60) .* t).^2, periodic=true)
    breathing = translate(0.0, -breathing_amp, 0.0, curve)
    peaks = (8.2234, 24.0684, 40.1234)
    amplitudes = (0.008, 0.007, 0.009)
    centers_x = (-0.06, 0.05, 0.0)
    center_y = sum(placenta.y) / length(placenta)
    kicks = [gaussian_kick((centers_x[i], center_y), (0.0, -1.0), amplitudes[i], 0.03,
        TimeCurve(t=[peaks[i]-0.20, peaks[i], peaks[i]+0.20], t_unit=[0.0, 1.0, 0.0]))
        for i in eachindex(peaks)]
    return (; placenta, flow, breathing, kicks, peaks, amplitudes, centers_x)
end

function select_notebook_motion(base, dataset)
    phantom = copy(base.placenta)
    phantom.motion = dataset == "flow_only" ? base.flow :
        dataset == "flow_breathing" ? MotionList(base.flow, base.breathing) :
        MotionList(base.flow, base.breathing, base.kicks...)
    phantom.name = "placenta_" * dataset
    return phantom
end

function validate_simulated_raw(raw, inputs)
    length(raw.profiles) == length(inputs.ctx.adc_blocks) || error("Raw/sequence ADC count mismatch")
    for (p, block) in zip(raw.profiles, inputs.ctx.adc_blocks)
        labels = inputs.ctx.labels[block]
        Int(p.head.idx.repetition) == Int(labels.REP) || error("Raw REP mismatch")
        Int(p.head.idx.slice) == Int(labels.SLC) || error("Raw SLC mismatch")
        size(p.data, 1) == inputs.seq.ADC[block].N || error("ADC sample count mismatch")
        all(isfinite, p.data) || error("Non-finite raw signal")
    end
end

# Use the workshop delay helper: ADCs are sampled 3 us early, equivalent to
# gradients arriving late relative to sampling. Reconstruction retains ideal timing.
function simulate_hardware_delay(phantom, inputs, scanner, params, progress)
    helper = joinpath(inputs.team, "day1", "pulseq", "tools", "simulation", "make_hw_delay_seq.py")
    isfile(helper) || error("Missing hardware-delay helper: $helper")
    return mktempdir() do tmp
        delayed_path = joinpath(tmp, "sequence_hwdelay.seq")
        run(`python $helper $(inputs.sequence_path) $delayed_path 3e-6`)
        delayed = read_seq(delayed_path)
        isapprox(dur(delayed), dur(inputs.seq); atol=1e-8, rtol=0) ||
            error("Hardware-delay copy changed sequence duration")
        nominal_times = get_adc_sampling_times(inputs.seq)
        delayed_times = get_adc_sampling_times(delayed)
        length(nominal_times) == length(delayed_times) || error("Hardware-delay ADC count mismatch")
        all(isapprox.(delayed_times, nominal_times .- 3e-6; atol=1e-8, rtol=0)) ||
            error("Hardware-delay copy did not shift every ADC sample by -3 us")
        delayed_ctx = KomaMRICore.adc_label_context(delayed)
        for (a, b) in zip(inputs.ctx.adc_blocks, delayed_ctx.adc_blocks)
            inputs.ctx.labels[a] == delayed_ctx.labels[b] || error("Hardware-delay labels changed")
        end
        delayed_params = copy(params)
        delayed_params["return_type"] = "mat"
        signal = Base.invokelatest(simulate, phantom, delayed, scanner;
            sim_params=delayed_params, verbose=progress)
        # Intentionally use the ideal sequence, NOT the delayed one, for raw metadata.
        raw = signal_to_raw_data(signal, inputs.seq)
        return raw, bytes2hex(sha256(read(delayed_path)))
    end
end

function simulate_main(args=ARGS)
    options = simulation_options(args)
    isnothing(options) && return
    inputs = simulation_inputs(options)
    helper_dir = joinpath(inputs.team, "day2", "simulation", "phantom-utils")
    # Do not include notebook setup.jl: it opens KomaUI and installs session overrides.
    Base.include(@__MODULE__, joinpath(helper_dir, "GaussianKick.jl"))
    candidates = [joinpath(dirname(inputs.team), "material", "data", "phantoms"),
                  joinpath(homedir(), "material", "data", "phantoms"),
                  "/material/data/phantoms"]
    phantom_dir = haskey(options, "phantom-dir") ? abspath(expanduser(options["phantom-dir"])) :
        something(findfirst(p -> isfile(joinpath(p, "ivs.phantom")), candidates), 0)
    if phantom_dir isa Integer
        phantom_dir > 0 || error("Cannot find phantoms; provide --phantom-dir")
        phantom_dir = candidates[phantom_dir]
    end
    root = abspath(expanduser(get(options, "output-dir", joinpath(inputs.team, "day2", "simulation"))))
    datasets = options["dataset"] == "all" ? ["flow_only", "flow_breathing", "all_motion"] : [options["dataset"]]
    for dataset in datasets
        folder, filename = SIM_CASES[dataset]
        for name in (filename, "bvals", "bvecs", "simulation.toml")
            path = joinpath(root, folder, name)
            isfile(path) && !options["overwrite"] && !options["check-only"] &&
                error("$path exists; use --overwrite or --output-dir")
        end
    end
    # Helpers were included above; invokelatest makes them callable on the first run.
    base = Base.invokelatest(build_notebook_phantom, phantom_dir)
    println("Loaded $(length(base.placenta)) spins; $(inputs.nvol) volumes; $(inputs.nslices) slices; $(inputs.duration) s")
    options["check-only"] && (println("Input and phantom checks passed; no simulation performed."); return)
    params = Dict{String,Any}("gpu"=>false, "Nthreads"=>1, "precision"=>"f32",
        "Δt"=>1e-3, "Δt_rf"=>5e-5, "preserve_samples"=>(:gradients, :rf_center),
        "max_block_length"=>512, "return_type"=>"raw")
    scanner = Scanner()
    for dataset in datasets
        phantom = select_notebook_motion(base, dataset)
        case_params = copy(params)
        println("Simulating $dataset continuously...")
        simulated_sequence_hash = bytes2hex(sha256(read(inputs.sequence_path)))
        if options["hw-delay"]
            println("Applying 3 us hardware timing error; exporting ideal trajectory")
            raw, simulated_sequence_hash = simulate_hardware_delay(
                phantom, inputs, scanner, case_params, options["progress"])
        else
            raw = Base.invokelatest(simulate, phantom, inputs.seq, scanner;
                sim_params=case_params, verbose=options["progress"])
        end
        validate_simulated_raw(raw, inputs)
        folder, filename = SIM_CASES[dataset]
        out = joinpath(root, folder)
        mkpath(out)
        path = joinpath(out, filename)
        # Write to a fresh temporary name, then replace only after a successful save.
        temp = path * ".part"
        isfile(temp) && rm(temp)
        save(ISMRMRDFile(temp), raw)
        mv(temp, path; force=options["overwrite"])
        cp(inputs.bvals_path, joinpath(out, "bvals"); force=options["overwrite"])
        cp(inputs.bvecs_path, joinpath(out, "bvecs"); force=options["overwrite"])
        metadata = Dict("dataset"=>dataset, "sequence"=>inputs.sequence_path,
            "sequence_sha256"=>bytes2hex(sha256(read(inputs.sequence_path))),
            "hardware_delay_us"=>(options["hw-delay"] ? 3.0 : 0.0),
            "raw_trajectory"=>"ideal sequence",
            "simulated_sequence_sha256"=>simulated_sequence_hash,
            "duration_s"=>inputs.duration, "bvalues_s_mm2"=>inputs.bvals,
            "bvecs_columns"=>[collect(inputs.bvecs[:,i]) for i in 1:inputs.nvol],
            "n_slices"=>inputs.nslices, "n_raw_profiles"=>length(raw.profiles),
            "continuous_motion_clock"=>true, "compiled_motion"=>false,
            "breathing_rate_per_min"=>12.0, "breathing_amplitude_m"=>0.005,
            "breathing_enabled"=>dataset != "flow_only", "kicks_enabled"=>dataset == "all_motion",
            "kick_peaks_s"=>collect(base.peaks), "kick_amplitudes_m"=>collect(base.amplitudes),
            "kick_centers_x_m"=>collect(base.centers_x), "kick_sigma_m"=>0.03, "kick_duration_s"=>0.4,
            "motion_direction"=>[0.0,-1.0], "scanner_B0_T"=>scanner.limits.B0,
            "gpu"=>false, "nthreads"=>1, "precision"=>case_params["precision"], "dt_s"=>1e-3, "dt_rf_s"=>5e-5)
        open(joinpath(out, "simulation.toml"), "w") do io
            TOML.print(io, metadata)
        end
        println("Saved $path")
        raw = nothing
        GC.gc()
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    simulate_main()
end
