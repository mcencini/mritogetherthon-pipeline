# MRI TogetherThon 2026 · Team 18 · Day 2 reconstruction, step 1 of 2
#
# Export our KomaMRI simulations (../simulation/raw_exports/*.mrd) with the organisers' exporter
# (preparation/export_koma.jl, "Bring your KomaMRI echoes" in day2_dwi_epi_reconstruction.ipynb).
# Every file is paired with the IDEAL sequence, the one the scanner was told to play: for the
# hardware-delay files the reconstruction does not know about the 3 µs delay.
#
# Run inside the TogetherThon container, from this folder:  julia export_team18.jl
# Then pack each b=0/b=500 pair with preparation/generate_acquisitions.py --koma-pair (recon_team18.py does it).

import Pkg
Pkg.activate("/opt/julia/env")

using KomaMRI
include(joinpath(@__DIR__, "preparation", "export_koma.jl"))

const SIM = normpath(joinpath(@__DIR__, "..", "simulation", "raw_exports"))
const SEQ = normpath(joinpath(@__DIR__, "..", "simulation", "sequences"))   # our Day 1 sequences
const OUT = joinpath(@__DIR__, "koma_exports")

seqs = Dict(0 => read_seq(joinpath(SEQ, "my_dwepi_M1.seq")), 500 => read_seq(joinpath(SEQ, "my_dwepi_M2.seq")))
PAIRS = ["flow"            => ("placenta_flow_b0", "placenta_flow_b500"),
         "fullmotion"      => ("placenta_fullmotion_b0", "placenta_fullmotion_b500"),
         "flow_hwdelay3us" => ("placenta_flow_b0_hwdelay3us", "placenta_flow_b500_hwdelay3us")]

for (pair, (f0, f500)) in PAIRS, (b, f) in ((0, f0), (500, f500))
    raw = KomaMRI.RawAcquisitionData(KomaMRI.ISMRMRDFile(joinpath(SIM, f * ".mrd")))
    folder = joinpath(OUT, "$(pair)_b$(b)")
    export_koma_epi(folder, seqs[b], raw; b_value=b, slice=0)
    @info "exported" pair b file = f * ".mrd" folder
end
