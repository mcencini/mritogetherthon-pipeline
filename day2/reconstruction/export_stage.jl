# MRI TogetherThon 2026 · Team 18 · reconstruction stage (day 2), Julia half
#
# Exports every volume of WORK/raw.mrd with the organisers' KomaMRI exporter
# (preparation/export_koma.jl, which selects a volume by its REP label), one folder per volume:
# OUT/vol0, OUT/vol1, … in the order of bvals. recon_stage.py calls it.
#
#     julia export_stage.jl WORK OUT

import Pkg
Pkg.activate("/opt/julia/env"; io=devnull)

using KomaMRI, DelimitedFiles
include(joinpath(@__DIR__, "preparation", "export_koma.jl"))

WORK, OUT = abspath(ARGS[1]), abspath(ARGS[2])
seq = read_seq(joinpath(WORK, "sequence.seq"))
raw = KomaMRI.RawAcquisitionData(KomaMRI.ISMRMRDFile(joinpath(WORK, "raw.mrd")))
for (i, b) in enumerate(vec(readdlm(joinpath(WORK, "bvals"))))
    export_koma_epi(joinpath(OUT, "vol$(i - 1)"), seq, raw; b_value=b, rep=i - 1, slice=0)
end
