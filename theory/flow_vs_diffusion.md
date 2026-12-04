# Flow versus diffusion in the placenta: when is the blood compartment identifiable?

**Problem.** In the IVIM model `S = (1-f) e^{-bD} + f e^{-bD*}`, D\* is called a pseudo-diffusion coefficient, but in the placenta it is not a
diffusion coefficient: in our phantom and in the in vivo slice the signal falls 15–50 % between b = 0 and b ≈ 1–10 s/mm², and D\* sits at its bound
in 48 % (phantom) and 63 % (Nottingham) of the voxels. Whether blood moves ballistically or diffusively depends on the velocity correlation time τ = ℓ/v
compared with the gradient waveform, not on b alone.

**Model.** Blood spins have a Gaussian Ornstein–Uhlenbeck velocity (variance σ_v² per component, correlation time τ). For an effective gradient g(t)
(180° inversion included) with running moment M(t) = ∫₀ᵗ g,

    ln S_blood = -Λ,   Λ = ½ γ² σ_v² ∬ M(t) M(s) e^{-|t-s|/τ} dt ds .

- τ → 0: Λ = D\* b with D\* = σ_v² τ  (diffusive limit, b = γ² ∫ M² dt).
- τ → ∞: Λ = ½ γ² σ_v² (∫ M dt)²  (ballistic limit, depends on the first moment; zero for a flow-compensated waveform).
The tissue is `e^{-bD}`; the signal is `S = (1-f) e^{-bD} + f e^{-Λ}`. Unknowns: (f, D, σ_v, τ).

**Result 1 (exact).** If the experiment only changes the gradient *amplitude* at a fixed waveform shape (every b-only protocol, including ours), then
M scales by a constant, so Λ = c(σ_v, τ) · b and the Fisher information of (σ_v, τ) has rank one: **σ_v and τ cannot be separated by any set of b-values**,
only the apparent D\*_app = c. With 10 measurements at SNR 30 the identifiable parameters are f (relative sd 8–13 % for σ_v = 2 mm/s), D, and D\*_app (≈ 25 %).
This is why D\* maps hit the bound or scatter: a number that is a function of two physical quantities.

**Result 2 (Cramér–Rao, 10 measurements, SNR 30, f = 0.4, D = 1.9×10⁻³ mm²/s, σ_v = 2 mm/s).** Relative sd of τ:

| Protocol (10 measurements) | τ = 10 ms | 30 ms | 100 ms | 300 ms |
|---|---|---|---|---|
| A: b only (now) | ∞ | ∞ | ∞ | ∞ |
| B: 5 b-values + 5 flow-compensated (same b) | 0.65 | 0.39 | 0.34 | 0.41 |
| C: b = 10, 50, 200 at Δ = 20, 40, 60 ms | 1.1 | 1.3 | 3.1 | 8.5 |
| D: Δ ∈ {20, 40, 60} at b = 10, 50 + flow-compensated | 0.65 | 0.35 | 0.36 | 0.62 |

Flow-compensated waveforms are the efficient way to separate flow from diffusion: they switch the ballistic term off at equal b, so the *difference* between
compensated and non-compensated signals measures the velocity-correlation structure. Varying Δ alone (C) is poor. σ_v is identifiable to 10–20 % with B or D.
For τ ≲ 3 ms (truly diffusive blood) nothing identifies τ: but then D\* = σ_v² τ is all there is to know.

**Limits.** A bound, not an estimator; Gaussian noise 1/30 on normalised magnitude; OU velocity; one speed per voxel (the real distribution is broad:
the phantom's best model was a Gamma mixture of speeds); T2 loss for longer Δ or compensated waveforms (not counted); the gradient limit is 40 mT/m
(our sequence); not yet validated on simulated phantom data.

**What was done with it.** The sequence stage now contains flow-compensated waveforms (bipolar pair on each side of the 180°, first moment zero) at b = 10, 25, 50, 100. In the simulated placenta they recover the signal that the usual waveform loses to coherent flow (README, section 5). The joint fit of the correlation model overestimates τ (90 against ≈ 20–25 ms in the phantom) and the speed: a single τ per voxel is too crude when τ = ℓ/v varies with speed.
`theory/crlb_flow.py` reproduces the table; `figures/6_flow_crlb.png` shows the bound against τ.
