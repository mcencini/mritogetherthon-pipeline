# Run after tests/generate_fat_validation.py in the workshop environment.
# These idealized results test the prototype, not scanner or clinical performance.
using KomaMRI, Statistics
const OUT=get(ENV, "FAT_VALIDATION_DIR", "/tmp/fat_method_validation")
const P=Dict{String,Any}("gpu"=>false,"Nthreads"=>1,"Δt_rf"=>1e-5,"return_type"=>"mat")
const N=32
zs=collect(range(-.0013,.0013,length=N))
function phantom(freq,T1,T2)
    Phantom(x=zeros(N),y=zeros(N),z=zs,ρ=ones(N),T1=fill(T1,N),T2=fill(T2,N),Δw=fill(2π*freq,N))
end
fat=phantom(-220.3308,.35,.08)
water=phantom(0.,1.51,.079)
function signal(p,method)
    seq=read_seq(joinpath(OUT, "$(method)_000_b0.seq"))
    s=simulate(p,seq,Scanner();sim_params=copy(P),verbose=false)
    abs(s[420+15*140+70])
end
f0=signal(fat,"none");w0=signal(water,"none")
println("method fat_ratio water_ratio")
for method in ("none","chess","spir","spair","stir")
  f=signal(fat,method)/f0;w=signal(water,method)/w0
  println(method," ",round(f,digits=5)," ",round(w,digits=5)); flush(stdout)
  if method != "none"
      f < 0.20 || error("Unexpectedly high fat residual for $method: $f")
  end
  if method == "stir"
      w < 0.80 || error("STIR water response differs from the expected idealized behavior")
  end
end
