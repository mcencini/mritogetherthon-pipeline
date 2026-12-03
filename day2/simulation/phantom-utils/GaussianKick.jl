#=
A fetal kick as a Koma simple action.

Include this after `using KomaMRI`:

    include("GaussianKick.jl")
    kick = gaussian_kick((-0.06, -0.0145), (0.0, -1.0), 1e-2, 3e-2,
        TimeCurve([0.8, 1.0, 1.2], [0.0, 1.0, 0.0]))

The curve carries the pulse. Its unit time is 0 at the ends and 1 at the
peak, and it multiplies the Gaussian. Flat extrapolation holds the last
value, so the displacement stays zero after the kick.

The action is composable. Koma then passes the coordinates left by every
composable motion with an earlier start, which for the flow is the position
at that instant. A non-composable action would receive only the rest
coordinates and the kick would stick to the birthplace of each spin.
=#

import KomaMRIBase: SimpleAction

if !@isdefined(GaussianKick)
"""
    GaussianKick(center, direction, amplitude, sigma)

In-plane or 3D Gaussian displacement. `center` and `direction` are tuples of
2 or 3 components, in metres, and are stored as `NTuple{3}`. A missing
component is zero. `direction` is normalised. `amplitude` is the peak
displacement in metres and `sigma` is the width in metres.

The displacement at a spin is `t * amplitude * exp(-r² / 2σ²)` along
`direction`, where `r` is the distance from `center` to the coordinates Koma
passes in and `t` is the unit time of the motion's `TimeCurve`.
"""
struct GaussianKick{T<:Real} <: SimpleAction{T}
    center::NTuple{3,T}
    direction::NTuple{3,T}
    amplitude::T
    sigma::T
    function GaussianKick(center::NTuple{3}, direction::NTuple{3}, amplitude, sigma)
        cx, cy, cz, ux, uy, uz, amplitude, sigma =
            promote(float.((center..., direction..., amplitude, sigma))...)
        norm = hypot(ux, uy, uz)
        norm > 0 || throw(ArgumentError("the kick direction must be non-zero"))
        sigma > 0 || throw(ArgumentError("the kick width must be positive"))
        T = typeof(cx)
        return new{T}((cx, cy, cz), (ux / norm, uy / norm, uz / norm), amplitude, sigma)
    end
end
end

GaussianKick(center::NTuple{2}, direction::NTuple{2}, amplitude, sigma) =
    GaussianKick((center..., 0.0), (direction..., 0.0), amplitude, sigma)

# Skip inactive samples even within a mixed block of times.
@inline function _kick_value(x, y, z, t, cx, cy, cz,
                             amplitude, direction, denominator)
    if iszero(t)
        return zero(amplitude)
    end
    r2 = (x - cx)^2 + (y - cy)^2 + (z - cz)^2
    return t * amplitude * exp(-r2 / denominator) * direction
end

function _kick_displacement!(out, action::GaussianKick,
                             x, y, z, t, component::Int)
    direction = action.direction[component]
    amplitude = action.amplitude

    # No spatial exponential is needed for zero-direction components.
    if iszero(direction) || iszero(amplitude)
        fill!(out, zero(eltype(out)))
        return nothing
    end

    inactive = t isa Number ? iszero(t) : all(iszero, t)
    if inactive
        fill!(out, zero(eltype(out)))
        return nothing
    end

    cx, cy, cz = action.center
    denominator = 2 * action.sigma^2
    # Fuse evaluation into the output, retaining the current motion coordinates.
    out .= _kick_value.(x, y, z, t, cx, cy, cz,
                       amplitude, direction, denominator)
    return nothing
end

function KomaMRIBase.displacement_x!(ux, action::GaussianKick, x, y, z, t)
    return _kick_displacement!(ux, action, x, y, z, t, 1)
end

function KomaMRIBase.displacement_y!(uy, action::GaussianKick, x, y, z, t)
    return _kick_displacement!(uy, action, x, y, z, t, 2)
end

function KomaMRIBase.displacement_z!(uz, action::GaussianKick, x, y, z, t)
    return _kick_displacement!(uz, action, x, y, z, t, 3)
end

"""
    gaussian_kick(center, direction, amplitude, sigma, time; spins=AllSpins())

Motion with a [`GaussianKick`](@ref) action. `time` is a `TimeCurve`.
"""
function gaussian_kick(center, direction, amplitude, sigma, time::TimeCurve; spins=AllSpins())
    return Motion(GaussianKick(center, direction, amplitude, sigma), time, spins)
end
