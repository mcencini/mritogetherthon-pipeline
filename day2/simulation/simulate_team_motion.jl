# Run with the Julia kernel in the Day 2 simulation notebook.
using Downloads
using KomaMRI

function simulate_team_motion(; output_dir=joinpath(@__DIR__, "outputs"))
    team = normpath(joinpath(@__DIR__, "..", ".."))
    mkpath(output_dir)
    phantom_dir = joinpath(homedir(), "material", "data", "phantoms")
    cache = joinpath(output_dir, "phantoms")
    function phantom_path(name)
        material_path = joinpath(phantom_dir, name)
        isfile(material_path) && return material_path
        mkpath(cache)
        cached_path = joinpath(cache, name)
        if !isfile(cached_path)
            Downloads.download("https://zenodo.org/records/24591782/files/$name?download=1", cached_path * ".part")
            mv(cached_path * ".part", cached_path; force=true)
        end
        return cached_path
    end

    ivs = read_phantom(phantom_path("ivs.phantom"))
    outer = read_phantom(phantom_path("outer.phantom"))
    placenta = ivs + outer
    placenta.y .-= (maximum(placenta.y) + minimum(placenta.y)) / 2
    flow = placenta.motion
    @assert flow isa Motion

    # Match the workshop's five-second breathing cycle and 5 mm travel.
    times = collect(0.0:0.01:5.0)
    curve = TimeCurve(t=times, t_unit=sinpi.(times ./ 5).^2, periodic=true)
    breathing = translate(0.0, -0.005, 0.0, curve)

    # Place three short kicks on the scan clock. They are not repeated per volume.
    peaks = (11.40, 25.72, 43.20)
    amplitude = (0.008, 0.007, 0.009)
    center_x = (-0.06, 0.05, 0.0)
    center_y = sum(placenta.y) / length(placenta)
    kicks = [gaussian_kick((center_x[i], center_y), (0.0, -1.0), amplitude[i], 0.03,
        TimeCurve(t=[peaks[i] - 0.20, peaks[i], peaks[i] + 0.20], t_unit=[0.0, 1.0, 0.0]))
        for i in eachindex(peaks)]
    placenta.motion = MotionList(flow, breathing, kicks...)
    placenta.name = "placenta_continuous_sparse_motion"

    sequence_path = joinpath(team, "day1", "sequence.seq")
    sequence = read_seq(sequence_path)
    params = Dict{String,Any}("gpu"=>false, "Nthreads"=>1, "Δt"=>1e-3, "Δt_rf"=>5e-5,
        "preserve_samples"=>(:gradients, :rf_center), "precision"=>"f32", "max_block_length"=>512)
    source = joinpath(output_dir, "koma_raw.mrd")
    output = joinpath(output_dir, "raw.mrd")
    raw = simulate(placenta, sequence, Scanner(); sim_params=params)
    save(ISMRMRDFile(source), raw)
    normalizer = joinpath(@__DIR__, "prepare_mrd.py")
    run(`python3 $normalizer $source $sequence_path $output`)
    println("Saved Day 2 simulation: ", output)
    return output
end

include(joinpath(@__DIR__, "phantom-utils", "GaussianKick.jl"))
