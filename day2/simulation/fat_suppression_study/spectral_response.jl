# Idealized Mz immediately before the imaging RF, versus spin frequency.
# All spins are at z=0; frequency represents off-resonance relative to water.
using KomaMRI
using DelimitedFiles

OUT=get(ENV,"FAT_COMPARE_DIR","/tmp/fat_methods_study")
freq=collect(-400.0:2.0:200.0)
n=length(freq)
# Two T1 values illustrate that recovery is tissue-dependent. The frequency
# sweep is not a multi-peak lipid spectrum or a model of B0/B1 heterogeneity.
p=Phantom(x=zeros(2n), y=zeros(2n), z=zeros(2n), ρ=ones(2n),
          T1=vcat(fill(.35,n),fill(1.51,n)), T2=fill(.08,2n),
          Δw=2π .* vcat(freq,freq))
params=Dict{String,Any}("gpu"=>false,"Nthreads"=>1,"Δt_rf"=>1e-5,"return_type"=>"state")
columns=Any[freq]
for method in ("chess","spir","spair","stir")
    seq=read_seq(joinpath(OUT,"sequences","$(method)_000_b0.seq"))
    rf_blocks=[i for i in 1:length(seq) if any(!iszero,seq.RF[1,i].A)]
    # First nonzero RF is the preparation; second is imaging excitation.
    exc_block=rf_blocks[2]
    state=simulate(p,seq[1:exc_block-1],Scanner();sim_params=copy(params),verbose=false)
    push!(columns,Float64.(state.z[1:n])); push!(columns,Float64.(state.z[n+1:2n]))
    println(method," fat Mz at ~-220 Hz = ",state.z[argmin(abs.(freq .+ 220))],
            ", water Mz at 0 Hz = ",state.z[n+argmin(abs.(freq))]);flush(stdout)
end
writedlm(joinpath(OUT,"spectral_response.tsv"),hcat(columns...), '\t')
