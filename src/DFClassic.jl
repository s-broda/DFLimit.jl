# The three classical limits of the t-ratio (no deterministic terms, an intercept, a linear trend; c = c0 = 0, zero start, constant variance), which have no parameter:
# fixed coefficients (DFClassic_coefs.jl, from an extended-precision evaluation of the inversion formula, dev/classical).  log F in the lower tail, F in the centre and
# log(1 - F) in the upper tail are polynomials of degree 15 on panels of one width; beyond the outermost panels (F or 1 - F below 1e-20) the logarithm goes on as the parabola
# with the value, slope and curvature there.  A shortcut: `DFLimit.shortcuts!(false)`, or shortcuts = false in a call, computes the laws by the method instead.
module DFClassic
include("DFClassic_coefs.jl")
struct Region; q0::Float64; w::Float64; a::Vector{NTuple{16,Float64}}; end
Region(t) = Region(t[1], t[2], [NTuple{16,Float64}(c) for c in eachcol(t[3])])
struct Law; lo::Region; mid::Region; up::Region; el::NTuple{4,Float64}; eu::NTuple{4,Float64}; Fe::Vector{Float64}; end      # (el, eu: q, value, slope, half curvature at the ends)
hi(R::Region) = R.q0 + R.w * length(R.a)
"a polynomial of degree 15 by Estrin's scheme"
@inline function poly(c::NTuple{16,Float64}, s::Float64)
    s2 = s * s; s4 = s2 * s2; s8 = s4 * s4
    p0 = muladd(muladd(c[4], s, c[3]), s2, muladd(c[2], s, c[1])); p1 = muladd(muladd(c[8], s, c[7]), s2, muladd(c[6], s, c[5]))
    p2 = muladd(muladd(c[12], s, c[11]), s2, muladd(c[10], s, c[9])); p3 = muladd(muladd(c[16], s, c[15]), s2, muladd(c[14], s, c[13]))
    muladd(muladd(p3, s4, p2), s8, muladd(p1, s4, p0))
end
@inline dcoef(c::NTuple{16,Float64}) = (c[2], 2c[3], 3c[4], 4c[5], 5c[6], 6c[7], 7c[8], 8c[9], 9c[10], 10c[11], 11c[12], 12c[13], 13c[14], 14c[15], 15c[16], 0.0)
@inline function locate(R::Region, q::Float64)
    z = (q - R.q0) / R.w; i = min(unsafe_trunc(Int, z), length(R.a) - 1); i + 1, 2 * (z - i) - 1
end
@inline val(R::Region, q::Float64) = ((i, s) = locate(R, q); @inbounds poly(R.a[i], s))
@inline der(R::Region, q::Float64) = ((i, s) = locate(R, q); @inbounds poly(dcoef(R.a[i]), s) * 2 / R.w)
function Law(t::Tuple)
    lo, mid, up = Region.(t); d2(R, i, s) = poly(dcoef(dcoef(R.a[i])), s) * 4 / R.w^2
    n = length(up.a); el = (lo.q0, poly(lo.a[1], -1.0), poly(dcoef(lo.a[1]), -1.0) * 2 / lo.w, d2(lo, 1, -1.0) / 2)
    eu = (hi(up), poly(up.a[n], 1.0), poly(dcoef(up.a[n]), 1.0) * 2 / up.w, d2(up, n, 1.0) / 2)
    L = Law(lo, mid, up, el, eu, Float64[]); append!(L.Fe, [cdf(L, q) for q in lo.q0:0.25:hi(up)]); L      # (F on a grid of step 1/4, the start of the quantiles)
end
@inline ext(e, q) = (d = q - e[1]; muladd(muladd(e[4], d, e[3]), d, e[2]))
@inline dext(e, q) = muladd(2 * e[4], q - e[1], e[3])
@inline function cdf(L::Law, q::Float64)
    mid = L.mid
    q >= mid.q0 && q < L.up.q0 && return val(mid, q)
    q < mid.q0 && return exp(q >= L.lo.q0 ? val(L.lo, q) : ext(L.el, q))
    q >= L.up.q0 ? 1 - exp(q < L.eu[1] ? val(L.up, q) : ext(L.eu, q)) : NaN
end
@inline function pdf(L::Law, q::Float64)
    mid = L.mid
    q >= mid.q0 && q < L.up.q0 && return der(mid, q)
    q < mid.q0 && return isinf(q) ? 0.0 : q >= L.lo.q0 ? exp(val(L.lo, q)) * der(L.lo, q) : exp(ext(L.el, q)) * dext(L.el, q)
    q >= L.up.q0 ? (isinf(q) ? 0.0 : q < L.eu[1] ? -exp(val(L.up, q)) * der(L.up, q) : -exp(ext(L.eu, q)) * dext(L.eu, q)) : NaN
end
"the p-quantile, 0 < p < 1: Newton's method on F in the centre, on the logarithm in the tails"
function quantile(L::Law, p::Float64)
    Fe = L.Fe; n = length(Fe); k = searchsortedlast(Fe, p); lo = L.lo; up = L.up
    a, b = k == 0 ? (-Inf, lo.q0) : k >= n ? (hi(up), Inf) : (lo.q0 + (k - 1) / 4, lo.q0 + k / 4)
    if p < Fe[1 + round(Int, 4 * (L.mid.q0 - lo.q0))]; tail = 1; y = log(p)
    elseif a >= up.q0; tail = 3; y = log(1 - p)
    else; tail = 2; y = p; end
    q = isfinite(a) && isfinite(b) ? (a + b) / 2 : isfinite(a) ? a : b
    for _ in 1:60
        if tail == 2; g = val(L.mid, min(q, prevfloat(up.q0))) - y; d = der(L.mid, min(q, prevfloat(up.q0)))
        elseif tail == 1; g = (q >= lo.q0 ? val(lo, q) : ext(L.el, q)) - y; d = q >= lo.q0 ? der(lo, q) : dext(L.el, q)
        else; g = (q < L.eu[1] ? val(up, q) : ext(L.eu, q)) - y; d = q < L.eu[1] ? der(up, q) : dext(L.eu, q); end
        dq = -g / d; q = clamp(q + dq, a, b); abs(dq) <= 1e-9 * max(1.0, abs(q)) && break      # (the step after this one would be of order dq^2)
    end
    q
end
const DK = Law(COEF_DK); const DU = Law(COEF_DU); const DT = Law(COEF_DT)
law(p::Int) = p == -1 ? DK : p == 0 ? DU : DT
for f in (:cdf, :pdf)
    @eval function $f(L::Law, q::Vector{Float64}, threads::Int = 1)
        out = similar(q); n = length(q)
        if n >= 20000 && threads > 1
            Threads.@threads for j in 1:cld(n, 4096); for i in 4096*(j-1)+1:min(4096j, n); @inbounds out[i] = $f(L, q[i]); end; end
        else; for i in 1:n; @inbounds out[i] = $f(L, q[i]); end; end
        out
    end
end
end
