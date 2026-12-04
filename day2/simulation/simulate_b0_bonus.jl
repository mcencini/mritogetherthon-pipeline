using KomaMRI

"""Save matched flow-only acquisitions with an outer-tissue off-resonance ramp."""
function simulate_b0_bonus(phantom_dir, output_dir)
    ivs = read_phantom(joinpath(phantom_dir, "ivs.phantom"))
    outer = read_phantom(joinpath(phantom_dir, "outer.phantom"))
    sequence = read_seq(joinpath(@__DIR__, "..", "..", "day1", "pulseq", "tools",
                                "export", "b_value_0-n_nav_0-n_slices1.seq"))
    mkpath(output_dir)
    static_offsets = 2π * 100 .* outer.x ./ maximum(abs, outer.x)
    for scale in (0, 1, 3)
        outer.Δw .= scale .* static_offsets
        phantom = ivs + outer
        phantom.y .-= (maximum(phantom.y) + minimum(phantom.y)) / 2
        raw = simulate(phantom, sequence, Scanner();
                       sim_params=Dict{String,Any}("gpu" => false, "Nthreads" => 1))
        path = joinpath(output_dir, "b0_scale_$(scale).mrd")
        save(ISMRMRDFile(path), raw)
        println(path)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    simulate_b0_bonus(ARGS[1], ARGS[2])
end
