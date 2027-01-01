# =====================================================================================================================
# Volatility and persistence regimes at a cost linear in the number of dates: the transform by two sweeps
# =====================================================================================================================
# The model of DFDet_vol.jl carries the value of the path at every regime date as a functional, because its reference
# process changes its mean reversion at every date and each change leaves a tilt of rank one there: the covariance matrix
# of the functionals has the order (number of dates) and one evaluation of the transform costs its cube (1.7 s at 661
# regimes, one regime per observation).  Here the transform has the design's own functionals only,
#
#     ell = (J(1), J at the dates where the trend functions jump, z = int g J, and J(0) with a normal start),
#
# and the law of the path enters through the linear system of the paper (the backward equation of the section on the
# joint moment generating function).  In the variables u = (psi_E, chi_E) = (psi, chi) exp(int c) it is
#
#     u' = [c  omega^2; -2t  -c] u,
#
# with constant coefficients on every regime, so that a step of length x is the matrix cosh(theta x) I + sinh(theta x)/theta
# [c omega^2; -2t -c], theta^2 = c^2 - 2 t omega^2 (the transfer matrix of a regime, as in the paper's section on the joint moment generating function).
# Let Psi be the first component of the solution from (1, b_1) at r = 1 (backward) and F that of the solution from
# (v_0, 1) at r = 0 (forward).  Their Wronskian W = Psi(0) - v_0 chi_E(0) is constant, and the covariance kernel of the
# reference law, the law of dJ = (c + omega^2 chi/psi) J dr + omega dW with J(0) ~ N(0, v_0 Psi(0)/W), is the Green's
# function
#
#     Cov{J(r), J(u)} = F(r) Psi(u) / W,      r <= u         (r = 0 included: the start),
#
# since F/W = Psi {v_0/(Psi(0) W) + int_0^r omega^2/Psi^2} is the solution with that value at zero.  With the running
# integrals H_j(a) = int_0^a g_j F and T_j(a) = int_a^1 g_j Psi,
#
#     Cov{J(a), J(b)} = F(a) Psi(b)/W  (a <= b),        Cov{J(a), z_j} = {Psi(a) H_j(a) + F(a) T_j(a)}/W,
#     Cov{z_i, z_j} = (1/W) int (g_i H_j + g_j H_i) Psi,
#
#     D(s,t) = e^{int c} W det{I - 2 (sA + tB - b_1/2 E_11) Sigma},        M(s,t) = e^{-s/2} D(s,t)^{-1/2}.
#
# b_1 = 0 is the statement of the paper: W = D_0(t), and Sigma is the covariance under the law tilted by exp(t int J^2).
# Any other terminal value gives the same D, by the same argument with the martingale exp{t int J^2 + b(1) J(1)^2/2},
# with a tilt of rank one at J(1); the code takes a complex b_1, for which W has no zero at a real t.  (The kernel in the
# form psi(r) psi(u) int_0^r omega^2/psi^2 divides by psi along the path: psi comes close to zero at scattered complex t
# and has zeros on the path for a real t between t_0 and t_*, and a first version in that form lost up to all digits.)
#
# One evaluation is a backward and a forward sweep over the regimes (cut at the breaks of the design, and into sub-steps
# with |theta| h <= STEP_HMAX far out on the contour), both solutions carried with a logarithmic scale; Gauss-Legendre
# with STEP_NQ nodes on a sub-step and, nested, for the integrals inside it.  The cost is proportional to the number of
# dates and grows by a tenth to a fifth with every basis function g_j (2.8 ms for 1000 dates with a linear trend).
# Everything downstream is the engine's code, as for `VolModel`: the outer contour (`cpath`), the inner integrals
# (`contour_eval`), the rules, the checked computation and the quantile search.
#
# `vol_args` takes this model from STEP_MIN[] regimes on and the model of DFDet_vol.jl below, where the latter's static
# code is the faster one; the two agree to 1e-13 in the distribution function (test/extensions/order_n.jl).

"""
    STEP_MIN

The number of regimes from which the regime calls (`dist_cdf`, `dist_pdf`, `dist_quantile`, `ltratio_*` with the keyword
`vol`) take the transform by two sweeps (`StepModel`) for the inversion on paths; below it they take `VolModel` (the formula along parabolas: the merged blocks in both cases, `DFPar.blockmodel`).  A `Ref`: `STEP_MIN[] = typemax(Int)`
turns the route off, `STEP_MIN[] = 2` takes it for every path.

The value is the smallest number of regimes at which a first value (the model, t_*, the outer contour, one distribution
function, from empty caches) was faster by two sweeps in each of six cases (dev/order_n_threshold.jl, November 2026, M4
laptop, four threads: intercept, linear trend, the same with a stationary start, break in level and slope, break in the
slope detrended first and GLS-detrended): 0.04 to 0.15 s against 0.06 to 0.29 s at 6 regimes, 1.4 to 2.0 times faster;
at 5 regimes `VolModel` was as fast or faster (its static code, up to 12 functionals), at 16 regimes it took 15 to 22
times as long and at 32 regimes 100 to 160 times (7 to 27 s against 0.05 to 0.17 s).  One case was slower by two sweeps
above the threshold (break in level and slope at 8 regimes, 0.21 s against 0.19 s).  A further value on the contour costs
the same by either route, and the values differ by 1e-14 or less at every number of regimes measured (2 to 32).
"""
const STEP_MIN = Ref(6)
"""the Gauss-Legendre nodes per sub-step and the largest |theta| h of a sub-step of the two sweeps (`step_parts!`)"""
const STEP_NQ = 8
const STEP_HMAX = 1.0

"""
    StepModel

The transform model of a design under volatility and persistence regimes with the design's own functionals (see the head
of this file): the design D as given, its prepared form P (least squares, or GLS by `prep_gls`), the engine's model Mi of
P with the start (for the inner integrals), the path vol and the c of its regimes cr; the steps (the regimes cut at the
breaks of the design: lengths l, omega^2, c, the piece of the design, the left end r0, and jidx, the number of the jump
date of the trend functions at the left end or zero); the matrices A, B of the N functionals and the eigenvectors Lx of A
(eigenvalues Dv); the start (:zero or :stationary, a normal start of variance v0, with J(0) the last functional) and the
integral C1 of c.
"""
struct StepModel <: TransformModel
    D::Determ
    P::Prep
    Mi::Model
    vol::VolPath
    cr::Vector{Float64}
    l::Vector{Float64}; om2::Vector{Float64}; c::Vector{Float64}; pc::Vector{Int}; r0::Vector{Float64}; jidx::Vector{Int}
    A::Matrix{Float64}; B::Matrix{Float64}
    Lx::Matrix{Float64}; Dv::Vector{Float64}
    r::Int; rp::Int; rm::Int
    start::Symbol
    g0::Float64
    N::Int
    v0::Float64
    C1::Float64
end
inner_model(M::StepModel) = M.Mi
dense_la(::StepModel) = true
start_phi(::StepModel) = VOL_PHI

function step_model_(D::Determ, V::VolPath, cr::Vector{Float64}, start::Symbol, gls, P0::Prep = prep_cached(D, gls))
    Mi = model(P0, start, 0.0)
    P = Mi.P                                 # (`vol_model_`)
    bd = copy(V.lam)
    for x in P.br; any(b -> abs(b - x) < 1e-12, bd) || push!(bd, x); end
    sort!(bd); n = length(bd) - 1
    l = diff(bd); om2 = zeros(n); c = zeros(n); pc = zeros(Int, n); jidx = zeros(Int, n)
    j = 1; rg = 1; nr = length(V.om)                 # (the pieces and the regimes in order: O(n) in all)
    for i in 1:n
        mid = (bd[i] + bd[i+1]) / 2
        while j < length(P.br) - 1 && mid > P.br[j+1]; j += 1; end
        while rg < nr && mid > V.lam[rg+1]; rg += 1; end
        om2[i] = V.om[rg]^2; c[i] = cr[rg]; pc[i] = j
        for (q, x) in enumerate(P.jl); abs(x - bd[i]) < 1e-12 && (jidx[i] = q); end
    end
    C1 = sum(c .* l)
    if Mi.start == :stationary
        v0 = om2[1] / (-2 * c[1])
        (isfinite(v0) && v0 > 0) || throw(ArgumentError("the stationary start of the first regime needs c < 0 there"))
        N = P.N + 1
        return StepModel(D, P, Mi, V, cr, l, om2, c, pc, bd[1:n], jidx, Mi.A, Mi.B, Mi.L, Mi.Dv, Mi.r, Mi.rp, Mi.rm, :stationary, 0.0, N, v0, C1)
    end
    Mi.start == :zero || throw(ArgumentError("step_model: the start must be :zero or :stationary"))
    StepModel(D, P, Mi, V, cr, l, om2, c, pc, bd[1:n], jidx, copy(P.A), copy(P.B), copy(P.L), copy(P.Dv), P.r, P.rp, P.rm, :zero, 0.0, P.N, 0.0, C1)
end
"the model M of a zero start with J(0) = g0 instead: Mi the engine's model with that start (its shift y in the functionals' order)"
step_fixed(M::StepModel, Mi::Model) = StepModel(M.D, M.P, Mi, M.vol, M.cr, M.l, M.om2, M.c, M.pc, M.r0, M.jidx, M.A, M.B, M.Lx, M.Dv,
                                                M.r, M.rp, M.rm, :fixed, Mi.g0, M.N, 0.0, M.C1)
"""
    step_model(D, V, cr; start = :zero, gls = nothing) -> StepModel

The model by two sweeps of the design D (with `detrend_first`: the statistic that detrends first), the regimes V and the
c of each regime, cached.  start: :zero or :stationary (a normal start with the stationary variance of the first regime,
om_1^2/(-2 c_1)); gls = cbar: GLS detrending.  The same statistic as `vol_model` with these arguments.

Measured in November 2026 (M4 laptop, four threads, the Treasury bill block paths of the lead paper's experiment): the
distribution function within 2.4e-14 and the 5% point within 4e-13 of `VolModel` at 18 and 55 regimes (linear trend,
break in level and slope, the statistic that detrends first, GLS detrending, a stationary start, c by regime, c = -20),
the determinant within 3e-12 for |Im t| <= 200; a first value at 661 regimes in 0.44 to 0.95 s where `VolModel` takes
six to nine minutes.  The regime calls take it from `STEP_MIN[]` regimes on.
"""
function step_model(D::Determ, V::VolPath, cr::Vector{Float64}; start::Symbol = :zero, gls = nothing)
    start in (:zero, :stationary) || throw(ArgumentError("step_model: the start must be :zero or :stationary"))
    key = hash((:stepmodel, dkey(D), dkey(V), dkey(cr, UInt(0)), start, gls === nothing ? NaN : Float64(gls)))
    hit = lock(CPLOCK) do; get(VOLCACHE, key, nothing); end
    hit === nothing || return hit::StepModel
    M = blas1f(() -> step_model_(D, V, cr, start, gls), !blas_small(D))
    lock(CPLOCK) do; cache_put!(VOLCACHE, VOLORDER, key, M); end
    M
end
step_model(D::Determ, V::VolPath, c::Real; kw...) = step_model(D, V, fill(Float64(c), nregimes(V)); kw...)
step_model(D::Determ, V::VolPath, c::AbstractVector{<:Real}; kw...) = step_model(D, V, regime_c("step_model", V, c); kw...)

"""the work space of the two sweeps at one t (`MWork` of a `StepModel`): the nodes, Sigma, the sub-steps, the backward
solution and its tails at the left ends of the sub-steps, and the point functionals met by the forward sweep"""
mutable struct StepWork
    z::Vector{Float64}; w::Vector{Float64}
    S::Matrix{ComplexF64}
    cs::Vector{Float64}; ws::Vector{Float64}; hs::Vector{Float64}; ths::Vector{ComplexF64}; pcs::Vector{Int}; rs::Vector{Float64}; js::Vector{Int}
    pb::Vector{ComplexF64}; xb::Vector{ComplexF64}; Lb::Vector{ComplexF64}; Tb::Matrix{ComplexF64}
    T::Vector{ComplexF64}; H::Vector{ComplexF64}; I1::Vector{ComplexF64}; g::Vector{Float64}
    pa::Vector{ComplexF64}; pf::Vector{ComplexF64}; pidx::Vector{Int}
end
function MWork(M::StepModel; nq::Int = STEP_NQ)
    z, w = glrule(nq); p = M.P.p
    StepWork(z, w, zeros(ComplexF64, M.N, M.N), Float64[], Float64[], Float64[], ComplexF64[], Int[], Float64[], Int[],
             ComplexF64[], ComplexF64[], ComplexF64[], zeros(ComplexF64, p, 0), zeros(ComplexF64, p), zeros(ComplexF64, p), zeros(ComplexF64, p), zeros(p),
             ComplexF64[], ComplexF64[], Int[])
end
"""the basis functions g_1..g_p of the prepared design at r on its piece j"""
@inline function step_g!(g::Vector{Float64}, P::Prep, j::Int, r::Float64)
    @inbounds for i in 1:P.p; g[i] = evalpoly(r - P.off[j], view(P.g[j], :, i)); end
    g
end
@inline step_shc(th::ComplexF64, x::Float64) = abs(th) < 1e-8 ? complex(x) : sinh(th * x) / th

"""a point functional J(a) at the left end of sub-step k (position idx in ell): its covariances with the earlier points,
with itself and with z, from the forward solution (log scale a, value pf, integrals W.H) and the stored backward one"""
function step_point!(W::StepWork, M::StepModel, k::Int, idx::Int, a::ComplexF64, pf::ComplexF64, L0::ComplexF64, Wr::ComplexF64)
    S = W.S; p = M.P.p; iz0 = 1 + M.P.nj
    push!(W.pa, a); push!(W.pf, pf); push!(W.pidx, idx)
    @inbounds for m in eachindex(W.pidx)
        S[W.pidx[m], idx] = exp(W.pa[m] + W.Lb[k] - L0) * W.pf[m] * W.pb[k] / Wr
    end
    e = exp(a + W.Lb[k] - L0) / Wr
    @inbounds for i in 1:p; S[idx, iz0+i] = e * (W.pb[k] * W.H[i] + pf * W.Tb[i, k]); end
    nothing
end

"""
    step_parts!(W, M, t; lit = false, hmax = STEP_HMAX) -> (Sigma, log W, b_1)

The two sweeps at the complex t: the covariance matrix of ell under the reference law (into W.S), the logarithm of the
Wronskian (psi_E normalized to one at r = 1, so that D carries the further factor e^{int c}) and the terminal value b_1
(zero with `lit`, the statement of the paper; a check, since D does not depend on it).
"""
function step_parts!(W::StepWork, M::StepModel, t::ComplexF64; lit::Bool = false, hmax::Float64 = STEP_HMAX)
    P = M.P; p = P.p; iz0 = 1 + P.nj; z = W.z; w = W.w; nq = length(z); S = W.S; fill!(S, 0)
    empty!(W.cs); empty!(W.ws); empty!(W.hs); empty!(W.ths); empty!(W.pcs); empty!(W.rs); empty!(W.js)
    # (c <= 0 in every regime here: the public functions refuse c > 0 under regimes, `vol_args`, and the merged blocks evaluate the models with c > 0
    # themselves; the terms in e^{2c} that cancel for large c > 0, split off in the blocks, are therefore not split off here)
    n = length(M.l)
    @inbounds for i in 1:n
        th = sqrt(complex(M.c[i]^2 - 2t * M.om2[i])); ns = max(1, ceil(Int, abs(th) * M.l[i] / hmax)); h = M.l[i] / ns
        for m in 1:ns
            push!(W.cs, M.c[i]); push!(W.ws, M.om2[i]); push!(W.hs, h); push!(W.ths, th); push!(W.pcs, M.pc[i]); push!(W.rs, M.r0[i] + (m - 1) * h)
            push!(W.js, m == 1 ? M.jidx[i] : 0)
        end
    end
    K = length(W.hs); resize!(W.pb, K); resize!(W.xb, K); resize!(W.Lb, K)
    size(W.Tb, 2) < K && (W.Tb = zeros(ComplexF64, p, K))
    # (the terminal value: complex, of the size of the reference process's at the average variance one; not the last
    # regime's own -(c + theta)/omega^2, which a last regime of negligible variance would send to infinity)
    b1 = lit ? zero(ComplexF64) : -(1 + 0.5im) * (M.c[n] + sqrt(complex(M.c[n]^2 - 2t)))
    T = W.T; H = W.H; I1 = W.I1; g = W.g; fill!(T, 0)
    # backward: Psi and the tails T_j at the left end of every sub-step
    pp = one(ComplexF64); x = b1; L = zero(ComplexF64)
    @inbounds for k in K:-1:1
        c = W.cs[k]; w2 = W.ws[k]; h = W.hs[k]; th = W.ths[k]; j = W.pcs[k]; rR = W.rs[k] + h
        fb = c * pp + w2 * x
        for q in 1:nq
            y = h * z[q]; v = h * w[q] * (cosh(th * y) * pp - step_shc(th, y) * fb)
            step_g!(g, P, j, rR - y)
            for i in 1:p; T[i] += g[i] * v; end
        end
        ch = cosh(th * h); sh = step_shc(th, h)
        pn = ch * pp - sh * fb; xn = ch * x - sh * (-2t * pp - c * x)
        sc = max(abs(pn), abs(xn)); pp = pn / sc; x = xn / sc; L += log(sc)
        for i in 1:p; T[i] /= sc; W.Tb[i, k] = T[i]; end
        W.pb[k] = pp; W.xb[k] = x; W.Lb[k] = L
    end
    L0 = W.Lb[1]; Wr = W.pb[1] - M.v0 * W.xb[1]                 # the Wronskian is e^{L0} Wr
    # forward: F, the integrals H_j, and the entries of Sigma
    pf = complex(M.v0); xf = one(ComplexF64); a = zero(ComplexF64); fill!(H, 0)
    empty!(W.pa); empty!(W.pf); empty!(W.pidx)
    M.start == :stationary && step_point!(W, M, 1, M.N, a, pf, L0, Wr)
    @inbounds for k in 1:K
        W.js[k] > 0 && step_point!(W, M, k, 1 + W.js[k], a, pf, L0, Wr)
        c = W.cs[k]; w2 = W.ws[k]; h = W.hs[k]; th = W.ths[k]; j = W.pcs[k]; rl = W.rs[k]
        fbk = c * W.pb[k] + w2 * W.xb[k]; ff = c * pf + w2 * xf
        fac = exp(a + W.Lb[k] - L0) / Wr
        for q in 1:nq+1
            xq = q <= nq ? h * z[q] : h
            fill!(I1, 0)
            for m in 1:nq                                       # int_0^xq g F (scaled by e^a)
                xm = xq * z[m]; v = xq * w[m] * (cosh(th * xm) * pf + step_shc(th, xm) * ff)
                step_g!(g, P, j, rl + xm)
                for i in 1:p; I1[i] += g[i] * v; end
            end
            if q <= nq
                wt = h * w[q] * fac * (cosh(th * xq) * W.pb[k] + step_shc(th, xq) * fbk)
                step_g!(g, P, j, rl + xq)
                for i2 in 1:p, i1 in 1:i2
                    S[iz0+i1, iz0+i2] += wt * (g[i1] * (H[i2] + I1[i2]) + g[i2] * (H[i1] + I1[i1]))
                end
            end
        end
        ch = cosh(th * h); sh = step_shc(th, h)
        pn = ch * pf + sh * ff; xn = ch * xf + sh * (-2t * pf - c * xf)
        sc = max(abs(pn), abs(xn)); pf = pn / sc; xf = xn / sc; a += log(sc)
        for i in 1:p; H[i] = (H[i] + I1[i]) / sc; end
    end
    e1 = exp(a - L0) / Wr                                       # the point r = 1: Psi(1) = 1, T(1) = 0
    @inbounds for m in eachindex(W.pidx); S[W.pidx[m], 1] = exp(W.pa[m] - L0) * W.pf[m] / Wr; end
    S[1, 1] = e1 * pf
    @inbounds for i in 1:p; S[1, iz0+i] = e1 * H[i]; end
    @inbounds for jj in 1:M.N, ii in 1:jj                       # (each pair was written on one side of the diagonal)
        v = S[ii, jj] != 0 ? S[ii, jj] : S[jj, ii]; S[ii, jj] = v; S[jj, ii] = v
    end
    S, L0 + log(Wr), b1
end

"""
    mgfparts(M::StepModel, c, t, W) -> (theta_last, log D_V, mu, nothing)

The transform by two sweeps at one point t (c is not used: the model carries the c of its regimes), in the form of the
engine's `mgfparts`: log D_V(t) = int c + log W + log det{I - 2 (t B - b_1/2 E_11) Sigma} (the imaginary part not
reduced) and the reciprocal roots mu_k of D(., t), the eigenvalues of 2 Dv L' Sigma M0^{-1} L.
"""
function mgfparts(M::StepModel, c::Float64, t::ComplexF64, W::StepWork)
    S, lw, b1 = step_parts!(W, M, t)
    Q0 = complex.(t .* M.B); Q0[1, 1] -= b1 / 2
    F = lu(I - 2 .* (Q0 * S))
    H = 2 .* (Diagonal(M.Dv) * (transpose(M.Lx) * (S * (F \ complex.(M.Lx)))))
    W.ths[end], lw + M.C1 + logdet(F), eigvals(H), nothing
end
"""
    step_dval(M, s, t; lit = false) -> D(s,t)

The determinant of the transform by two sweeps, M(s,t) = e^{-s/2} D^{-1/2} (`vol_dval` for a `StepModel`; `lit`: with
the terminal value b_1 = 0, which does not change the value).
"""
function step_dval(M::StepModel, s::Number, t::Number; lit::Bool = false)
    W = MWork(M); S, lw, b1 = step_parts!(W, M, ComplexF64(t); lit)
    Q = ComplexF64(s) .* M.A .+ ComplexF64(t) .* M.B; Q[1, 1] -= b1 / 2
    exp(lw + M.C1) * det(I - 2 .* (Q * S))
end

"""
    tstar(M::StepModel, c) -> (t_*, multiplicity)

The first positive zero of D_V(t) for the model by two sweeps.  D_V(t) = prod_k (1 - 2 t lambda_k) with lambda_k >= 0
(V is nonnegative) falls from one to zero on [0, t_*], so a scan from zero (steps of 0.05, then of 2% of t) stops at the
first value that is not positive (bisection) or that exceeds the one before: then two zeros, or a double one, lie
behind, and the minimum over the last two steps (golden section) is either negative (bisection for the first zero) or
zero (a double zero).  Some 150 to 250 evaluations of the transform, which cost what the outer contour's nodes cost.
"""
tstar(M::StepModel, c::Real) = blas1(() -> step_tstar(M))
function step_tstar(M::StepModel)
    W = MWork(M)
    f(t) = real(exp(mgfparts(M, 0.0, complex(Float64(t)), W)[2]))
    function bisect(a, b)
        for _ in 1:100
            mid = (a + b) / 2
            f(mid) > 0 ? (a = mid) : (b = mid)
            b - a < 1e-13 * b && break
        end
        (a + b) / 2
    end
    function golden(a, b)
        g = (sqrt(5) - 1) / 2
        x1 = b - g * (b - a); x2 = a + g * (b - a); f1 = f(x1); f2 = f(x2)
        for _ in 1:80
            if f1 < f2
                b = x2; x2 = x1; f2 = f1; x1 = b - g * (b - a); f1 = f(x1)
            else
                a = x1; x1 = x2; f1 = f2; x2 = a + g * (b - a); f2 = f(x2)
            end
        end
        (a + b) / 2
    end
    tpp = 0.0; tprev = 0.0; fprev = 1.0; t = 0.05
    while t < 1e7
        ft = f(t)
        ft <= 0 && return bisect(tprev, t), 1
        if ft > fprev
            tm = golden(tpp, t)
            return f(tm) < 0 ? (bisect(tpp, tm), 1) : (tm, 2)
        end
        tpp = tprev; tprev = t; fprev = ft; t += max(0.05, 0.02 * t)
    end
    error("tstar: no zero of D_V of the model by two sweeps below 1e7")
end

# =====================================================================================================================
# The variance profile estimated from a series: one regime per observation
# =====================================================================================================================
"""the residual of v on the columns of Z by least squares, with columns that depend on the others dropped (a pivoted QR)"""
function profile_resid(v::Vector{Float64}, Z::Matrix{Float64})
    size(Z, 2) == 0 && return copy(v)
    F = qr(Z, ColumnNorm()); d = abs.(diag(F.R))
    r = count(>(1e-10 * d[1]), d)
    Q = Matrix(F.Q)[:, 1:r]
    v .- Q * (transpose(Q) * v)
end

"""
    variance_profile(y, D; lags = 0, residuals = :null) -> VolPath

The variance profile of the series y = (y_1, ..., y_n) estimated with one regime per observation, for the design D: the
path `vol` at which `dist_cdf`, `dist_pdf`, `dist_quantile`, `ltratio_cdf`, ... compute the limit of the t-ratio when
the innovation variance changes over the sample in an unknown way (the estimator of the proposition "An estimated
variance path" of the paper "Exact Limiting Distributions of Unit Root t-Ratios"; with the null hypothesis imposed it is
the estimator of Cavaliere and Taylor, 2007, Remark 4.1, for trend functions that may break).  `lags` is the number of
lagged differences of the regression of the statistic.

residuals = :null (the default), the unit root imposed, in two steps:

 1. the differences Delta y_t, t = 2..n, are regressed on the differenced trend functions Delta d_t = d(t/n) -
    d((t-1)/n), columns that vanish dropped and the jumps of d left in (a break in the level is an impulse, which fits
    its observation); residuals u_t;
 2. u_t is regressed on its own `lags` lags, without other regressors, t = lags + 2..n; residuals e_t;
 3. the squared residual of an observation that follows a jump of d is replaced by that of the next observation, and
    those of the first lags + 1 observations, for which step 2 has none, by the mean of the first lags + 1 it has;
 4. the path has the standard deviation |e_t| on the t-th of n intervals of equal length (`volpath` scales it).

residuals = :level: the residuals of the one-step regression instead, Delta y_t on the trend functions d(t/n), an
impulse for each observation that follows a jump of d, the lagged level y_{t-1} and `lags` lagged differences, t =
lags + 2..n, with step 3 as above.  It estimates the same profile, but the test then rejects too often in samples of
the usual size (in the paper's simulation 7.2% at the nominal 5% where :null gives 5.5%); it is there so that the
comparison can be reproduced.

The limit at the estimated profile is computed like that at a known one; with several hundred observations a first
value takes a few milliseconds (`TreeModel`).  A residual that is zero (to rounding) is refused.

    V = variance_profile(y, perron(:C, 0.5); lags = 4)
    dist_cdf(perron(:C, 0.5), [tau], 0.0; vol = V)          # the p-value of the t-ratio tau
"""
function variance_profile(y::AbstractVector{<:Real}, D::Determ; lags::Integer = 0, residuals::Symbol = :null)
    residuals in (:null, :level) || throw(ArgumentError("variance_profile: residuals must be :null (the unit root imposed) or :level (the regression with the lagged level)"))
    k = Int(lags)
    k >= 0 || throw(ArgumentError("variance_profile: lags must not be negative"))
    ys = Float64.(collect(y)); n = length(ys)
    all(isfinite, ys) || throw(ArgumentError("variance_profile: the series must be finite"))
    X = regmat(D, n); K = size(X, 2)
    n >= 2k + K + 6 || throw(ArgumentError("variance_profile: the series has $n observations, too few for $k lags and the $K trend functions of the design"))
    # the observations that follow a jump of d: the first t with t/n beyond the jump date
    jo = Int[]
    for lam in prep_cached(D, nothing).jl
        t = floor(Int, lam * n + 1e-9) + 1
        2 <= t <= n && push!(jo, t)
    end
    e2 = zeros(n)
    if residuals === :null
        dX = X[2:n, :] .- X[1:n-1, :]
        sc = max(1.0, maximum(abs, X; init = 0.0))
        dX = dX[:, [maximum(abs, view(dX, :, j)) > 1e-12 * sc for j in 1:K]]
        u = profile_resid(diff(ys), dX)                                  # u[i] belongs to t = i + 1
        if k == 0
            e2[2:n] .= u .^ 2
        else
            Z = [u[i-j] for i in k+1:n-1, j in 1:k]
            e2[k+2:n] .= profile_resid(u[k+1:n-1], Z) .^ 2
        end
    else
        rows = k+2:n
        Z = hcat(X[rows, :], [Float64(t == j) for t in rows, j in jo], ys[rows .- 1], [ys[t-j] - ys[t-j-1] for t in rows, j in 1:k])
        e2[rows] .= profile_resid([ys[t] - ys[t-1] for t in rows], Z) .^ 2
    end
    for t in sort(jo; rev = true)                                        # (from the last, so that a jump right after another takes a valid value)
        t >= k + 2 || continue
        e2[t] = t < n ? e2[t+1] : e2[t-1]
    end
    e2[1:k+1] .= sum(view(e2, k+2:2k+2)) / (k + 1)
    tol = 1e-24 * sum(abs2, diff(ys)) / (n - 1)                         # (a residual below 1e-12 of the size of the differences is zero)
    all(>(tol), e2) || throw(ArgumentError("variance_profile: the residual of observation $(findfirst(<=(tol), e2)) is zero; the variance profile needs positive residuals"))
    volpath(collect(1:n-1) ./ n, sqrt.(e2))
end
