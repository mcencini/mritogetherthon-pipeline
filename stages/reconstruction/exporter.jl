import Pkg
Pkg.activate("/opt/julia/env")

using KomaMRI
using MRIReco
using KomaMRI.KomaMRIFiles
using DelimitedFiles

bvals = readdlm("/home/mri/team/stages/sequence/bvals")
seq = read_seq("/home/mri/team/stages/sequence/sequence.seq")
raw = RawAcquisitionData(ISMRMRDFile("/home/mri/team/stages/simulation/raw_exports/raw.mrd"))

include("/home/mri/team/day2/reconstruction/preparation/export_koma.jl")
export_dir = "/home/mri/team/stages/reconstruction/exports"

for (i, b) in enumerate(bvals)
    export_koma_epi(joinpath(export_dir, "b$(b)"),seq,raw;b_value=b,rep=i - 1,slice=0,)
end
