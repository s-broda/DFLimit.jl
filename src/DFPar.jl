# =====================================================================================================================
# The limiting distribution of the t-ratio by the formula along parabolas (the module DFLimit.DFDet.DFPar): the
# characteristic function of (U, V) on the parabolas t2 = om t1^2 - c0 t1 of the plane,
#
#   P(T <= q) = 1/2 - pi^{-3/2} Im{ e^{-i sg pi/4} 2 int_0^inf exp(i sg y^2) Psi(sg q^2/(4 y^2)) dy },   sg = -sign(q),
#   Psi(om)   = int_0^inf [ phi(u, om u^2 - c0 u) - 1{u < 1} ] du/u,
#
# the density the same with dPsi/dlog|om| in place of Psi, times -2/q; where the parabola turns (sg c0 > 0) Psi is split
# into S + exp(-i lam c0/om) A with S and A smooth: at the turn u_m = u*/2, the split closed by the steepest-descent ray of
# exp(-i lam u) from the turn (`psid_ray`; the windowed split of version 0.6.0, `psid_split`, with TURNOLD[] = true).
# The source of the prototype Parab2.jl (round three; the development branch `parabola`), which documents
# the rules (the grid in z, the lazy tables in L = log|om|, the rule in y, the turning side, the gap about q = 0) and
# their checks; here the module of the package, called by dist_cdf, dist_pdf, dist_quantile and the t-ratio functions
# of DFLimit (`par_dist`, `par_quantile` below the module).
# =====================================================================================================================
module DFPar

using LinearAlgebra
using SpecialFunctions: erf, erfc
using ..DFDet: mgfparts, MWork, startmodel, vol_args, fixE1, fixbuf, Model, model, inner_model, prep_cached, Determ, dist_cdf_old, dist_pdf_old,
                VolPath, step_model_, step_fixed, StepModel, STEP_TREE, TREE_W, TreeModel, TreeWork, tree_model, @fused, tree_eval!
const TOP = parentmodule(parentmodule(@__MODULE__))          # DFLimit (its classical engine DFExact and case_spec)

export parab2, pcdf, ppdf, pquantile

# ------------------------------------------------------------------ constants of the rules ------------------------
function gauss(n)                                    # Gauss-Legendre nodes and weights (Golub-Welsch)
    b = [k / sqrt(4k^2 - 1) for k in 1:n-1]; F = eigen(SymTridiagonal(zeros(n), b))
    F.values, 2 .* F.vectors[1, :] .^ 2
end
function legendre(n::Int, x::Float64)                # P_0..P_{n-1} at x
    p = zeros(n); p[1] = 1.0; n > 1 && (p[2] = x)
    for k in 2:n-1; p[k+1] = ((2k - 1) * x * p[k] - (k - 1) * p[k-1]) / k; end
    p
end
const NG = 16
const GX, GW = gauss(NG)
const PLR, PLI = let                                 # (2n+1) Re(i^n) P_n(x_g), (2n+1) Im(i^n) P_n(x_g): NG x NG, row n+1
    R = zeros(NG, NG); I = zeros(NG, NG)
    for g in 1:NG
        p = legendre(NG, GX[g])
        for n in 0:NG-1
            f = (2n + 1) * p[n+1]
            n % 4 == 0 && (R[n+1, g] = f); n % 4 == 1 && (I[n+1, g] = f)
            n % 4 == 2 && (R[n+1, g] = -f); n % 4 == 3 && (I[n+1, g] = -f)
        end
    end
    R, I
end
const AF = 10.0                                      # |a| below which a panel's phase is taken by the Gauss rule itself
const DEXT = 7                                       # the degree of the fit on the reference panel
"""weights: the integral over [0, e/2] of the degree-d Legendre fit (L2 on [e/2, e]) of the values at the nodes of the
gsub panels of ratio 2^(1/gsub) that make up [e/2, e], in the variable of [e/2, e] (so times e/4); z = 0 is xi = -3"""
function extweights(gsub::Int, d::Int)
    Q = zeros(d + 1); Q[1] = 2.0
    for n in 1:d
        pa = legendre(n + 2, -1.0); pb = legendre(n + 2, -3.0)
        Q[n+1] = ((pa[n+2] - pa[n]) - (pb[n+2] - pb[n])) / (2n + 1)
    end
    ed = [2.0^(k / gsub - 1) for k in 0:gsub]            # the sub-edges of [1/2, 1]
    w = Float64[]
    for k in 1:gsub
        a = 4 * ed[k] - 3; b = 4 * ed[k+1] - 3; hk = (b - a) / 2; mk = (a + b) / 2
        for g in 1:NG
            xi = mk + hk * GX[g]; Wj = hk * GW[g]
            push!(w, Wj * sum((2n + 1) / 2 * legendre(d + 1, xi)[n+1] * Q[n+1] for n in 0:d))
        end
    end
    w
end
const XW = extweights(1, DEXT)
const XW2 = extweights(2, DEXT)

"""j_n(a), n = 0..NG-1, for |a| >= AF (spherical Bessel functions; upward recurrence for |a| > NG, Miller's backward
recurrence with the normalisation sum (2n+1) j_n^2 = 1 below)"""
function sphj!(j::Vector{Float64}, a::Float64)
    x = abs(a)
    if x > NG + 0.5
        sx, cx = sincos(x)
        j[1] = sx / x; j[2] = sx / (x * x) - cx / x
        @inbounds for n in 1:NG-2; j[n+2] = (2n + 1) / x * j[n+1] - j[n]; end
    else
        Nm = NG + 26
        fp = 0.0; fc = 1e-150; S = 0.0
        @inbounds for n in Nm:-1:1
            S += (2n + 1) * fc * fc
            fm = (2n + 1) / x * fc - fp
            n - 1 <= NG - 1 && (j[n] = fm)
            fp = fc; fc = fm
        end
        S += fc * fc                                 # (n = 0: fc is f_0)
        sc = 1 / sqrt(S)
        sx, cx = sincos(x)
        j0 = sx / x; j1 = sx / (x * x) - cx / x       # the sign from the larger of j_0 and j_1
        if abs(j0) >= abs(j1)
            sign(j0) != sign(j[1]) && (sc = -sc)
        else
            sign(j1) != sign(j[2]) && (sc = -sc)
        end
        @inbounds for n in 1:NG; j[n] *= sc; end
    end
    if a < 0
        @inbounds for n in 2:2:NG; j[n] = -j[n]; end
    end
    j
end

"""K_g(a) = sum_n (2n+1) i^n j_n(a) P_n(x_g) (the Filon factor; e^{i a x_g} for small |a|)"""
function filonK!(K::Vector{ComplexF64}, j::Vector{Float64}, a::Float64)
    if abs(a) < AF
        @inbounds for g in 1:NG; K[g] = cis(a * GX[g]); end
        return K
    end
    sphj!(j, a)
    @inbounds for g in 1:NG
        sr = 0.0; si = 0.0
        for n in 1:NG
            sr = muladd(PLR[n, g], j[n], sr); si = muladd(PLI[n, g], j[n], si)
        end
        K[g] = complex(sr, si)
    end
    K
end

# ------------------------------------------------------------------ the grid in z and the data -------------------
mutable struct PQ2
    edges::Vector{Float64}                           # panel edges: [0, 2^-KG, ..., 1, ..., z_g, ..., zmax]
    kone::Int                                        # the panel index whose upper edge is 1
    z::Vector{Float64}
    E::Vector{ComplexF64}                            # exp(-log D_V/2 [+ g0^2 cf]) / z
    LE::Vector{ComplexF64}                           # log(E z) = -log D_V/2 [+ g0^2 cf], continuous along z
    C::Matrix{ComplexF64}                            # (r+1) x n: P(s) = sum_m C[m+1] s^m
    N::Matrix{ComplexF64}                            # r x n (fixed start): E1(s) = s sum_m N[m+1] s^m / P(s)
    r::Int; g02::Float64; lam::Float64; c0::Float64
    Rt::Float64                                      # 1/(2 E V) <= t*
    mumax::Float64                                   # max |mu_k| near t = 0 (times 1.25)
    taum::Float64; nint::Int; ndirect::Int           # the interpolated stretch and the count of engine transforms
    tabs::Vector{Any}                                # lazy tables (`LTab`) for sg = +1 (q < 0) and sg = -1 (q > 0)
    gap::Any                                         # the series on [-QG, QG] (c0 = 0), or nothing
    D::Any; c::Any; kw::Any
    times::Vector{Float64}                           # seconds: transforms, interpolation
    xw::Vector{Float64}                              # the extrapolation weights for the ratio of the geometric panels
    gsub::Int                                        # geometric panels per octave
    cpk::Float64                                     # c for the peak at u_c = (c0 - c)/om (0 when c <= 0: no refinement)
    zm::Float64                                      # sqrt(tau_m): the end of the interpolated stretch
    fslot::Vector{Int}                               # panel p (upper edge e): its rule on [0, e] in the columns NG (k-1) + 1:NG k, k = fslot[p] (0: none)
    fz::Vector{Float64}; fE::Vector{ComplexF64}; fC::Matrix{ComplexF64}; fN::Matrix{ComplexF64}
    neng::Int                                        # values not taken: handed to the engine, or NaN (`handval`)
    mu0::Vector{ComplexF64}                          # the reciprocal roots at t = 0 (for the branch on the turning side)
    cmin::Float64                                    # the smallest c (of the regimes with a variance path) times max(1, g0^2), for the rule in y
                                                     # (a fixed start moves the mass out like a c that many times larger)
    pkY::Vector{ComplexF64}; pkR::Matrix{ComplexF64} # the peak's root at the nodes: z^2 mu_1 and R = P/(1 - mu_1 s) (`peakroots`)
    pkok::Vector{Bool}                               # panel p: mu_1 found and dominant at its 16 nodes (empty: no peak, cpk = 0)
    chk::Float64; lphi::Float64                      # a fixed start: the nodes' checks (`expchk`): the exponent's error and
    fits::Vector{Any}                                # the fits of F and f in q (`QFit`, DFPar_fit.jl), or nothing
    nh::Int; mlo::Float64; mt::Float64; nc::Int      # the half periods of the rule in y, how far out the mass of T lies (at least, at most), the half periods to where its factor dies out (`nhstart`)
    gmax::Int; kfin::Int                             # the geometric panels of the finest octave, and the first edge above which they are more than gsub
    nul::Float64                                     # lam and the scale of the start's factor in u (`parab2`): the phase about u = 0
end                                                  # log of the transform's modulus, the largest (0 without a fixed start)

const PKW = [1.0, 6.0]                              # split a panel when the peak's width < its width/PKW[1] and its distance < PKW[2] widths
const PKD = Ref(16.0)
"""the threads that one law may use: all, or one within `serially` (the tasks of `over_laws`, one law each)"""
nthr() = haskey(task_local_storage(), :dflimit_serial) ? 1 : Threads.nthreads()
serially(f) = task_local_storage(f, :dflimit_serial, true)
# the peak above the unit root on the monotone side: P(s) is near zero there, |P| about 1e-4 of its terms at c = 10, so the
# coefficients interpolated in z (good to 5e-11 relative: one root behaves like c/t, a double pole at z = 0) leave P off by
# 1e-7 relative and dPsi/dL by 1e-7, jumping where z_c crosses a grid edge (DK, DU, DT at c = 10 to 12, c0 = c - 1:
# leaves unresolved).  PKROOT[] = true: `pansplit` factors out that root, P(s) = (1 - mu_1 s) R(s), and interpolates
# z^2 mu_1 (good to 1e-14) and the coefficients of R (not amplified) instead
const PKROOT = Ref(true)
# and on the monotone side the peak is refined also where it is up to 1/PKWM panels wide, in the panels where its root
# dominates (`peakroots`; PKW[1] = 1 there, as in 0.6.0, left a peak about one panel wide to the panel's 16 points: Psi
# off by 3.5e-10, dPsi/dL by 1e-8 at DK c = 10, c0 = 9, L = 14.5; 3e-9 in dPsi/dL at DT c = 5, c0 = 4); 1/4 brings every
# case checked to 4e-13 and 3e-11
const PKWM = Ref(0.25)
const FIXNU = Ref(true)                             # (`psid`: the extrapolation near z = 0 within the fixed start's scale; false: as in 0.6.0)
const PKDOM = 0.25                                  # (`peakroots`: the other roots below PKDOM |mu_1| by the bound; at c = 10 they are 2 % of it)
const RESMAX = Ref(0.5)                             # the largest quadratic residual phase (radians, half a panel) left to the interpolant
const ZSF = Ref(5e-3)                               # z_s = ZSF R_f (the extrapolation, where no first panel applies)
const FPF = Ref(0.25)                               # the first panel [0, e], e <= FPF R_f
const FIXC = Ref(true)                              # (`psid`: a fixed start above the unit root sums its panels to the grid's first edge)
const KG = 40                                        # the smallest geometric edge is 2^-KG
const NTAU = 20                                      # Chebyshev nodes in tau = z^2 on [0, tau_m]

const EXPCHK = Ref(true)                            # (`nodedata`: the check of the exponent at each node, `expchk`)
const NCIRC = Ref(true)                             # (`nodedata`; false: the start's numerator from the one circle, as before 19 December 2026)
"the data at t = i tau from the engine: (log D_V, C, N, cf)"
function nodedata(Mo, cc::Float64, tau::Float64, W, r::Int, fixed::Bool, Bf::Matrix{ComplexF64})
    p = mgfparts(Mo, cc, complex(0.0, tau), W)
    mu = p[3]
    C = zeros(ComplexF64, r + 1); C[1] = 1
    @inbounds for k in 1:r, m in k+1:-1:2; C[m] -= mu[k] * C[m-1]; end
    Nc = zeros(ComplexF64, r); cf = 0.0im; chk = (0.0, 0.0)
    if fixed && r > 0
        fx = p[4]; cf = fx.cf
        mm = maximum(abs, mu; init = 0.0); rs = 0.5 / max(mm, 1e-3)
        vals = Vector{ComplexF64}(undef, r)
        for jj in 0:r-1
            s = rs * cis(2pi * (jj + 0.5) / r)
            Ps = evalpoly(s, C)
            vals[jj+1] = Ps * fixE1(fx, s, Bf) / s
        end
        for m in 0:r-1
            acc = 0.0im
            for jj in 0:r-1; acc += vals[jj+1] * cis(-2pi * (jj + 0.5) * m / r); end
            Nc[m+1] = acc / (r * rs^m)
        end
        # The coefficients of N from more than one circle.  N = P E1/s is a polynomial of degree r - 1, and its values on
        # a circle of any radius R give all its coefficients, the m-th with the absolute error e(R)/R^m, e(R) the error
        # of the values there: on the one circle inside the poles (rs) a coefficient whose term is 1e-14 of the largest
        # there has no digit left, and at |s| = u in the hundreds, where the stretches near u* evaluate N, those are the
        # leading terms.  So also the circles between the moduli of consecutive poles 1/|mu_k| that are a factor 2.25
        # apart, and one outside them all.  Each circle is sampled at M = 2r + 2 points: the Fourier coefficients of the
        # indices r, ..., M - 1 of a polynomial of degree r - 1 vanish, so that what is found there measures e(R) (it is
        # far above the rounding of the values where E1 itself is a difference of large terms, at and near the unit
        # root, where N vanishes with c).  Each coefficient is taken from the circle on which e(R)/R^m is smallest.
        M = 2r + 2
        am = sort!([abs(mu[k]) for k in 1:r]; rev = true)
        best = fill(Inf, r)
        va = Vector{ComplexF64}(undef, M); fc = Vector{ComplexF64}(undef, M)
        for k in 0:(NCIRC[] ? r : -1)
            R = rs
            if k >= 1
                am[k] > 1e-12 || break
                if k < r
                    (am[k+1] > 1e-12 && am[k] / am[k+1] >= 2.25) || continue
                    R = 1 / sqrt(am[k] * am[k+1])
                else
                    R = 2 / am[k]
                end
            end
            for jj in 0:M-1
                s = R * cis(2pi * (jj + 0.5) / M)
                Ps = complex(1.0); for q in 1:r; Ps *= 1 - mu[q] * s; end
                va[jj+1] = Ps * fixE1(fx, s, Bf) / s
            end
            vm = maximum(abs, va)
            (vm > 0 && isfinite(vm)) || continue
            eta = 8.9e-16 * vm                           # (at least the rounding of the values)
            for m in 0:M-1
                acc = 0.0im
                for jj in 0:M-1; acc += va[jj+1] * cis(-2pi * (jj + 0.5) * m / M); end
                fc[m+1] = acc / M
                m >= r && (eta = max(eta, abs(fc[m+1])))
            end
            for m in 0:r-1
                pw = R^m; e = eta / pw
                if e < best[m+1]; best[m+1] = e; Nc[m+1] = fc[m+1] / pw; end
            end
        end
        EXPCHK[] && (chk = expchk(fx, C, Nc, mu, r, Bf, p[2], cf, Mo.g0^2))
    elseif fixed
        cf = p[4].cf
    end
    p[2], C, Nc, cf, chk[1], chk[2]
end

"""the checks of a node's coefficients with a fixed start, at s = +-i u (the sign alternating), u on a geometric grid from
below the smallest pole 1/|mu_1| to above the largest (ratio 4, 14 points at most) and far beyond it (where the leading
coefficients alone are left):
(1) the exponent s N(s)/P(s) from the stored coefficients (Horner, as the panels evaluate it) against E1(s) from the
    linear system (`fixE1`): the largest g0^2 |s N/P - E1| min(1, |phi(s)|), phi the transform there (the error that the
    difference leaves in the transform; near a pole of E1 on the far side the difference is large and phi is zero);
(2) the modulus of the transform from the stored coefficients, which is a characteristic function at these arguments:
    the largest log |phi(s)| (at most zero up to rounding).
A wrong coefficient of N or of P shows here whatever its cause; the table's own indicator (`LTab.unres`) measures the
smoothness of Psi and does not see an error that varies smoothly.  The cost is one r x r linear system a point, at the
set-up of the law and with a fixed start only; nothing is added to the panels' sums."""
@noinline function expchk(fx, C::Vector{ComplexF64}, Nc::Vector{ComplexF64}, mu, r::Int, Bf::Matrix{ComplexF64}, lD::ComplexF64,
                cf::ComplexF64, g02::Float64)
    g02 == 0 && return 0.0, 0.0
    amax = maximum(abs, mu); amax > 0 || return 0.0, 0.0
    amin = amax; for k in 1:r; a = abs(mu[k]); a > 1e-12 * amax && a < amin && (amin = a); end
    le = -real(lD) / 2 + g02 * real(cf)             # log |E z| of the node
    worst = 0.0; lphi = -Inf
    u = 0.25 / amax; top = 64 / amin; n = 0
    while true
        n += 1; last = u >= top || n >= 14
        last && (u = max(u, top) * 1e3)
        s = complex(0.0, isodd(n) ? u : -u)
        Pv = C[r+1]; for m in r:-1:1; Pv = muladd(Pv, s, C[m]); end
        Nv = Nc[r]; for m in r-1:-1:1; Nv = muladd(Nv, s, Nc[m]); end
        X = s * Nv / Pv; E1 = fixE1(fx, s, Bf)
        lp = le - log(abs(Pv)) / 2
        e = g02 * abs(X - E1) * exp(min(lp + g02 * real(E1), 0.0))
        (e > worst || isnan(e)) && (worst = e)
        la = lp + g02 * real(X)                       # log |phi(s)| from the coefficients
        (la > lphi || isnan(la)) && (lphi = la)
        last && break
        u *= 4
    end
    worst, lphi
end

# the engine's model without its check of c against gen_cmax (`startmodel` refuses above; NOCMAX[] = true: build it anyway).
# Above CP2MAX the values are handed on (see `above`), so the model there only has to be built, not to be accurate.
const NOCMAX = Ref(false)
"""c above CP2MAX (12): the transform itself is no longer accurate to 1e-10 in double precision (at c0 = c, against the
low-rank engine: 9e-11 at c = 12, 6e-10 at 13, 1e-9 at 14, 7e-9 to 4e-7 at 16, whatever the grid in z, the panels or the
tolerance), so every value goes to the package's default route (`handcdf`, counted)"""
const CP2MAX = Ref(12.0)
above(Q) = Q.c isa Real && Q.c > CP2MAX[]
function cmaxfree(D, c, start, gamma0, gls)
    isfinite(c) && isfinite(gamma0) || throw(ArgumentError("c and gamma0 must be finite"))
    start == :stationary && c >= 0 && throw(ArgumentError("the stationary start needs c < 0"))
    model(prep_cached(D, gls), start, gamma0)
end
"""the largest |c gamma0| (int delta_0^2)^{1/2} (with regimes over omega_1) of GLS detrending with a fixed start that is in
the denominator (`model_gls_fixed`), for c0 = 0 and for c0 != 0; for an intercept delta_0 = 1.  Up to it the values that pass
the guards are within 1e-5 (dev/paper-parity/check_start.jl); beyond, with c0 != 0, F was off by up to 6e-4 on the turning
side without a sign"""
const GLS_FIXED_CG = 200.0
const GLS_FIXED_CG0 = 50.0
"""the model of the transform on the imaginary axis for the grid: the merged blocks (`TreeModel`) for every law, one regime (cut into
pieces like any other) or many, with every start and detrending; FIXTREE[] = false: the closed form of one regime (`Model`, or `VolModel`), a check"""
function blockmodel(Mo, D::Determ, c, gls, tol::Float64)
    STEP_TREE[] || return Mo
    Mo isa StepModel && return tree_model(Mo, tol; reuse = true)
    FIXTREE[] || return Mo
    V, cr = Mo isa Model ? (VolPath([0.0, 1.0], [1.0]), [Float64(c)]) : (Mo.vol, Mo.cr)
    if Mo.start == :fixed
        Mi = model(prep_cached(D, gls), :fixed, Mo.g0)
        return tree_model(step_fixed(step_model_(D, V, cr, :zero, gls, Mi.P), Mi), tol; reuse = true)
    end
    tree_model(step_model_(D, V, cr, Mo.start, gls), tol; reuse = true)
end
const FIXTREE = Ref(true)
"""
    parab2(D, c = 0; c0 = 0, start = :zero, gamma0 = 0, gls = nothing, vol = nothing, tol = 1e-13, zg = 2.0) -> PQ2

The setup: the transforms on the grid in z (interpolated in z^2 near zero).  The arguments are those of `dist_cdf`.
Nothing of Psi is computed here: the tables are built on first use.
"""
function parab2(D, c = 0.0; c0::Real = 0.0, start::Symbol = :zero, gamma0::Real = 0.0, gls = nothing, vol = nothing,
                tol::Real = 1e-13, zg::Real = 2.0, ratio_up = nothing, phmax = nothing, ntau::Int = NTAU, interp = nothing, gsub::Int = 0)
    t0 = time_ns()
    VM = vol === nothing ? nothing : vol_args("parab", D, c, start, gamma0, gls, vol, :auto; fixed = true)
    # (one regime: vol_args leaves the model to the engine; a vector c is then its one value, as for dist_cdf)
    VM === nothing && !(c isa Real) && (c = Float64(only(unique(c))))
    Mo = VM === nothing ? (NOCMAX[] || (c isa Real && c > CP2MAX[]) ? cmaxfree(D, c, start, gamma0, gls) : startmodel(D, c, start, gamma0, gls)) : VM
    # (by the merged blocks, DFDet_tree.jl: many regimes, and since December 2026 few and one too)
    Mo = blockmodel(Mo, D, c, gls, Float64(tol))
    cc = Mo isa TreeModel || VM !== nothing ? 0.0 : Float64(c)
    fixed = Mo.start == :fixed                       # (a `Model`, or a `VolModel` with regimes)
    g02 = fixed ? Mo.g0^2 : 0.0; lam = 0.5 + (fixed ? inner_model(Mo).kappa * g02 : 0.0)
    # a fixed start: the noncentral term g0^2 cf adds to the phase of the integrand in z a part (the start's mean shift)
    # that the panels' phase budget does not see; finer panels from |c g0| = 25 (Gauss ratio 2^(1/4), panel ratio 1.2,
    # phase 2 per panel) and from |c g0| = 80 (2^(1/6), 1.1, 1)
    # (with regimes the start counts in units of the standard deviation of the first one, gamma0/omega_1, and the finer
    # panels without the interpolation in z^2 are taken always, the finest from 60 on: by the thresholds above one law in
    # a hundred with |c| gamma0/omega_1 <= 25 was left unresolved, with F off by up to 7e-2; dev/paper-parity)
    cg = fixed ? abs(minimum(c) * Mo.g0) / (VM === nothing ? 1.0 : VM.vol.om[1]) : 0.0
    shifted = fixed && inner_model(Mo).cq != 0       # (GLS detrending, the start in the denominator: `model_gls_fixed`)
    if shifted
        Mi = inner_model(Mo); cgd = cg * norm(Mi.P.B * Mi.yb .- Mi.bq ./ 2); cgm = c0 == 0 ? GLS_FIXED_CG : GLS_FIXED_CG0     # (the norm: s, |s|^2 = int delta_0^2)
        cgd <= cgm * (1 + 1e-12) ||              # (the margin: a value at the limit itself does not depend on the rounding of the norm)
            throw(ArgumentError("GLS detrending with a fixed start and trend functions that do not vanish at the origin: the largest |c| times |gamma0| " *
            "(int delta_0^2)^{1/2}, delta_0 the function of the span that is one at the origin (with regimes over omega_1), must be at most $(GLS_FIXED_CG), and $(GLS_FIXED_CG0) with c0 != 0; it is $(round(cgd; sigdigits = 4)) here"))
    end
    lvl = cg >= (VM === nothing ? 80 : 60) ? 2 : cg >= 25 || (fixed && VM !== nothing) ? 1 : 0
    given = gsub != 0; given || (gsub = !fixed ? 1 : (2, 4, 6)[lvl+1])   # (a fixed start: ratio sqrt 2 at least, see FINDINGS)
    rgiven = ratio_up !== nothing
    ratio_up === nothing && (ratio_up = (1.5, 1.2, 1.1)[lvl+1])
    phmax === nothing && (phmax = (4.0, 2.0, 1.0)[lvl+1])
    # and from |c g0| = 25 the transforms at every node (no interpolation in z^2 near zero): the interpolant's relative
    # error is multiplied by the noncentral exponent g0^2 cf, of the order (c g0)^2 / 2 (F off by 5e-10 and the density by
    # 3e-6 near q = 0 for a linear trend, c = -25, g0 = 2.5; tables unresolved for an intercept, c = -60 to -70)
    interp === nothing && (interp = lvl == 0)
    gv = fill(1, length(GVOCT))                      # (the panels that the octaves from 2^-6 up need for the start's phase)
    fine = false; dbl = true
    if shifted
        # the start adds Vm = g0^2 Im cf'(0) to the mean of V, and the transform the factor exp(i z^2 Vm) about: the geometric
        # panels end at z = 1 (above it `grid2` counts that phase), the last of them with at most 6 radians of it
        W = MWork(Mo); Vm = g02 * abs(imag(startcf(Mo, cc, 1e-4, W))) / 1e-4
        zg = min(zg, 1.0); gv = [clamp(ceil(Int, 2 * log(2) * Vm * 4.0^(j + 1) / 6), 1, 40) for j in GVOCT]
    elseif fixed && !given && STARTPHASE[]
        K, Kup, crest, big = startphase(Mo, cc, g02, Float64(tol), Float64(maximum(abs, c)), VM === nothing && c > 0); fine = max(maximum(K), Kup) > STARTK[] || crest < CRESTFINE[]
        dbl = crest >= CRESTMIN[]
        # (where the crest counts, twice the resolution: the two exponents are large and nearly cancel)
        res = crest < CRESTFINE[] ? STARTRES[] / 2 : STARTRES[]; fine && (gv = [clamp(ceil(Int, log(2) / 2 * sqrt(k / res)), 1, crest < CRESTFINE[] ? 10GVMAX[] : GVMAX[]) for k in K])
        # (above the unit root the peak at u_c lies in the octaves below as well, where the start's phase is small: 8 panels an octave everywhere)
        fine && VM === nothing && c > 0 && (gsub = max(gsub, crest < CRESTFINE[] ? 2GSUBUP[] : GSUBUP[]))
    end
    shifted && VM === nothing && c > 0 && !rgiven && (ratio_up = min(ratio_up, RATIOGLS[]))
    (maximum(gv) > gsub || fine) && !shifted && (interp = false)
    G = grid2(Mo, cc, fixed, g02, Float64(tol), Float64(zg), Float64(ratio_up), Float64(phmax), ntau, interp, gsub, shifted, gv, fine)
    t2 = time_ns()
    kw = (; c0, start, gamma0, gls, vol)
    pk = peakroots(G.C, G.z, G.r, VM === nothing && c > 0)
    nhc = shifted && c0 != 0 && LONGY[] ? nhgls(Mo, cc, abs(Mo.g0), Float64(c0), G.vm) : fixed && LONGY[] ? nhstart(Float64.(c), abs(Mo.g0) / (VM === nothing ? 1.0 : VM.vol.om[1]), Float64(c0), G.vm) : (NHALF, 0.0, 0.0, 0)
    fixed && LONGY[] && maximum(c) > 0 && (nhc = nhup(nhc, G, g02, Float64(c0), shifted))
    PQ2(G.edges, G.kone, G.z, G.E, G.LE, G.C, G.N, G.r, g02, lam, Float64(c0), G.Rt, G.mumax, G.taum, G.nint, G.ndirect,
        Any[nothing, nothing], nothing, D, c, vol === nothing ? Base.structdiff(kw, (; vol = 0)) : kw, [(t2 - t0) / 1e9, 0.0],
        gsub == 1 ? XW : gsub == 2 ? XW2 : extweights(gsub, DEXT), gsub, VM === nothing ? max(Float64(c), 0.0) : 0.0,
        fixed && G.taum == 0 && FIXRULE[] ? 1.0 : sqrt(G.taum), G.fslot, G.fz, G.fE, G.fC, G.fN, 0, G.mu0, Float64(minimum(c)) * max(1.0, g02), pk..., dbl ? G.chk : Inf, G.lphi, Any[nothing, nothing], nhc...,
        max(gsub, G.gmax), G.kfin, lam + (g02 == 0 || G.r == 0 ? 0.0 : g02 * abs(G.N[1, 1])))
end

"the start's part cf of the exponent at t = i tau (`FixT`, `tree_start!`)"
startcf(Mo, cc, tau::Float64, W) = mgfparts(Mo, cc, complex(0.0, tau), W)[4].cf
startcf(Mo::TreeModel, cc, tau::Float64, W) = (mgfparts(Mo, cc, complex(0.0, tau), W); W.cf[1])
"""the data at the nodes zs[js] from the engine, into lD, Cz, Nz, cfz (threaded); the nodes' checks (`expchk`) raise
ck[1] (the exponent) and ck[2] (log of the modulus), a NaN staying"""
function direct!(lD, Cz, Nz, cfz, zs, js, Mo, cc, r, fixed, Ws, Bfs, ck::Vector{Float64})
    nt = length(Ws)
    up(a, b) = (isnan(a) || isnan(b)) ? NaN : max(a, b)
    if nt == 1 || length(js) < 16nt                  # (the task overhead of @threads, 20 to 40 us, is not worth it)
        for j in js
            d = nodedata(Mo, cc, zs[j]^2, Ws[1], r, fixed, Bfs[1])
            lD[j] = d[1]; cfz[j] = d[4]
            for m in 1:r+1; Cz[m, j] = d[2][m]; end
            for m in 1:r; Nz[m, j] = d[3][m]; end
            fixed && (ck[1] = up(ck[1], d[5]); ck[2] = up(ck[2], d[6]))
        end
        return nothing
    end
    cks = zeros(2, nt)
    Threads.@threads for ch in 1:nt
        for q in ch:nt:length(js)
            j = js[q]; d = nodedata(Mo, cc, zs[j]^2, Ws[ch], r, fixed, Bfs[ch])
            lD[j] = d[1]; cfz[j] = d[4]
            for m in 1:r+1; Cz[m, j] = d[2][m]; end
            for m in 1:r; Nz[m, j] = d[3][m]; end
            fixed && (cks[1, ch] = up(cks[1, ch], d[5]); cks[2, ch] = up(cks[2, ch], d[6]))
        end
    end
    fixed && for ch in 1:nt; ck[1] = up(ck[1], cks[1, ch]); ck[2] = up(ck[2], cks[2, ch]); end
    nothing
end

"many regimes by the merged blocks (`TreeModel`): TREE_W nodes at a time"
function direct!(lD, Cz, Nz, cfz, zs, js, Mo::TreeModel, cc, r, fixed, Ws, Bfs, ck::Vector{Float64})
    W = Ws[1]::TreeWork; n = length(js)
    for q0 in 0:TREE_W:n-1
        m = min(TREE_W, n - q0)
        for l in 1:m; W.tau[l] = zs[js[q0+l]]^2; end
        tree_eval!(W, Mo, m)
        @inbounds for l in 1:m
            j = js[q0+l]; lD[j] = W.lD[l]; cfz[j] = fixed ? W.cf[l] : 0.0im
            for i in 1:r+1; Cz[i, j] = W.C[i, l]; end
            for i in 1:r; Nz[i, j] = fixed ? W.Nc[i, l] : 0.0im; end
        end
    end
    nothing
end

"unwrap the imaginary part of x[k] continuing from prev; returns the last"
function unwrap!(x::AbstractVector{ComplexF64}, prev::Float64)
    @inbounds for k in eachindex(x)
        im_ = imag(x[k]); im_ += 2pi * round((prev - im_) / (2pi)); prev = im_; x[k] = complex(real(x[k]), im_)
    end
    prev
end

"barycentric interpolation in tau at the nodes zs[js] (Chebyshev points of the first kind tn, weights bw)"
function tauinterp!(lD, Cz, Nz, cfz, zs, js, tn, bw, Lv, Cv, Nv, cfv, r)
    ntau = length(tn); fixed = any(!iszero, cfv) || any(!iszero, Nv); m = 2 * (fixed ? 2r + 3 : r + 2)
    Y = zeros(m, ntau); s = zeros(m)      # (the data as real columns: log D, C, and with a fixed start cf, N)
    @inbounds for k in 1:ntau
        Y[1, k] = real(Lv[k]); Y[2, k] = imag(Lv[k])
        for i in 1:r+1; Y[2i+1, k] = real(Cv[i, k]); Y[2i+2, k] = imag(Cv[i, k]); end
        fixed || continue
        o = 2r + 4; Y[o+1, k] = real(cfv[k]); Y[o+2, k] = imag(cfv[k])
        for i in 1:r; Y[o+2i+1, k] = real(Nv[i, k]); Y[o+2i+2, k] = imag(Nv[i, k]); end
    end
    nl = 16; S = zeros(nl, m); X = zeros(nl); den = zeros(nl); wl = zeros(nl)          # (sixteen nodes at a time)
    @inbounds for j0 in 1:nl:length(js)
        n = min(nl, length(js) - j0 + 1)
        for l in 1:nl; X[l] = zs[js[j0+min(l, n)-1]]^2; den[l] = 0; end
        fill!(S, 0.0)
        for k in 1:ntau
            t = tn[k]; b = bw[k]
            @simd ivdep for l in 1:nl; w = b / (X[l] - t); wl[l] = w; den[l] += w; end
            for i in 1:m; y = Y[i, k]; @simd ivdep for l in 1:nl; S[l, i] = muladd(wl[l], y, S[l, i]); end; end
        end
        for l in 1:n
            j = js[j0+l-1]; hit = findfirst(==(X[l]), tn)
            if hit === nothing; f = 1 / den[l]; for i in 1:m; s[i] = S[l, i] * f; end; else; for i in 1:m; s[i] = Y[i, hit]; end; end
            lD[j] = complex(s[1], s[2]); for i in 1:r+1; Cz[i, j] = complex(s[2i+1], s[2i+2]); end
            o = 2r + 4; cfz[j] = fixed ? complex(s[o+1], s[o+2]) : 0.0im
            for i in 1:r; Nz[i, j] = fixed ? complex(s[o+2i+1], s[o+2i+2]) : 0.0im; end
        end
    end
    nothing
end
const GVOCT = -6:2                                   # the octaves [2^j, 2^(j+1)] whose panels a fixed start may ask to be finer
"the panels of the octave [2^j, 2^(j+1)]"
gvat(gv::Vector{Int}, j::Int) = (i = min(j, GVOCT[end]) - GVOCT[end] + length(gv); i < 1 ? 1 : gv[i])      # (the last is that of GVOCT[end])
"""the edges of the geometric part, 0 and 2^-KG to zgp, gsub an octave or gv where that is more; and the first edge above which it is more"""
function geoedges(zgp::Float64, gsub::Int, gv::Vector{Int})
    top = round(Int, log2(zgp)); all(j -> gvat(gv, j) <= gsub, -KG:top-1) && return geoedges(zgp, gsub), typemax(Int)
    e = [0.0, 2.0^-KG]; kfin = typemax(Int)
    for j in -KG:top-1
        m = max(gsub, gvat(gv, j)); m > gsub && kfin == typemax(Int) && (kfin = length(e))
        for k in m-1:-1:0; push!(e, 2.0^(j + 1) * 2.0^(-k / m)); end
    end
    e, kfin
end
"the edges of the geometric part: 0 and 2^-KG to zgp, gsub an octave"
geoedges(zgp::Float64, gsub::Int) = [0.0; [zgp * 2.0^(-k / gsub) for k in gsub*(KG + round(Int, log2(zgp))):-1:0]]
"the Gauss nodes of the panels ps, or (head) of the intervals from 0 to their upper edges"
function panelnodes(edges::Vector{Float64}, ps, head::Bool)
    z = Vector{Float64}(undef, NG * length(ps)); k = 0
    @inbounds for p in ps
        lo = head ? 0.0 : edges[p]; hi = edges[p+1]
        for g in 1:NG; k += 1; z[k] = (lo + hi) / 2 + (hi - lo) / 2 * GX[g]; end
    end
    z
end
# (false: a switch of the checks and not an option of the package: the grid without the start's phase, as before)
const STARTPHASE = Ref(true)
const STARTK = Ref(16.0)
const GVMAX = Ref(40)                                 # (the largest number of panels an octave it may ask for)
# (below this crest the start's rule is on whatever K is, with twice the resolution: no terms, c = c0 = 8.5, gamma0 = 7, crest -461, K = 9, had F off by 8e-3)
const CRESTFINE = Ref(-200.0)
const CRESTMIN = Ref(-650.0)                         # (above the unit root: log |E| at least, where the integrand is not negligible.  E is zero below e^-700 and exp(g0^2 s N/P) is
                                                     # cut at e^700, so beyond this F was wrong without a sign, by up to 2e-3: no value there, and the warning)
const STARTLOW = Ref(true)                            # (false: no octaves below 2^-6, as before)
const GSUBUP = Ref(8)
const FIXRULE = Ref(true)                            # (false: a fixed start without the interpolation has no rules on [0, e], as before)
const FIXPH = Ref(3.0)                               # the start's phase on [0, e], at most
const STARTRES = Ref(1 / 16)                           # the quadratic phase of the start (radians) left on half a panel of the grid
"the largest over u, of either sign, of the log of |P(iu)^{-1/2} exp(g0^2 iu N(iu)/P(iu))| at the node k: a scan, and a golden section about its best"
function upcrest(C::Matrix{ComplexF64}, N::Matrix{ComplexF64}, k::Int, r::Int, g02::Float64)
    r == 0 && return 0.0
    f(x, sg) = @inbounds begin
        s = complex(0.0, sg * exp(x)); Pv = C[r+1, k]; for m in r:-1:1; Pv = muladd(Pv, s, C[m, k]); end
        Nv = N[r, k]; for m in r-1:-1:1; Nv = muladd(Nv, s, N[m, k]); end
        g02 * real(s * Nv / Pv) - log(abs(Pv)) / 2
    end
    b = 0.0
    for sg in (-1, 1)
        v, i = findmax(j -> f(j / 2, sg), -40:20); lo = (i - 42) / 2; hi = lo + 1.0; g = 0.6180339887498949       # (the index i of the range is the exponent (i - 41)/2)
        x1 = hi - g * (hi - lo); x2 = lo + g * (hi - lo); f1 = f(x1, sg); f2 = f(x2, sg)
        for _ in 1:20
            if f1 > f2; hi = x2; x2 = x1; f2 = f1; x1 = hi - g * (hi - lo); f1 = f(x1, sg); else; lo = x1; x1 = x2; f1 = f2; x2 = lo + g * (hi - lo); f2 = f(x2, sg); end
        end
        b = max(b, v, f1, f2)
    end
    b
end
"""the geometric panels an octave that a fixed start needs.  Its factor exp(g0^2 cf) turns by K radians a unit of log z^2, about z^2 g0^2 times
the integral of the start's square; the panels' rule follows a linear phase, and leaves K (log 2/gsub)^2/4 of a quadratic one.  K is the
largest where the integrand is not yet negligible.  (The levels by |c gamma0| above do not see it: the phase is large for a large
gamma0 at a small |c| too; no terms, c = -2.7, gamma0 = 29 had F off by 5e-5 and an intercept, c = c0 = -6.7, gamma0 = 12 by 8e-8, until
December 2026, without a warning.)  Second value: above these octaves, where the panels follow a linear phase in z, the part of K that is not linear,
z^2 |phase''|/2, up to z = |c|, beyond which the phase is linear (no terms, c = -100, gamma0 = 6, whose K is 10 up to z = 8: F off by 1e-6 without it)."""
function startphase(Mo, cc::Float64, g02::Float64, tol::Float64, cmax::Float64 = 0.0, up::Bool = false)
    Ws = [MWork(Mo)]; r = length(mgfparts(Mo, cc, complex(0.0, 1e-6), Ws[1])[3]); ku = 4 * max(GVOCT[end] + 1, ceil(Int, log2(max(cmax, 1.0)))); zs = [2.0^(k / 4) for k in 4*GVOCT[1]:ku]; n = length(zs)
    lD = Vector{ComplexF64}(undef, n); C = Matrix{ComplexF64}(undef, r + 1, n); N = Matrix{ComplexF64}(undef, r, n); cf = Vector{ComplexF64}(undef, n)
    direct!(lD, C, N, cf, zs, 1:n, Mo, cc, r, true, Ws, [fixbuf(max(r, 1))], [0.0, 0.0])
    K = zeros(length(GVOCT)); Kup = 0.0; du = log(2) / 4; k1 = 0.0; crest = 0.0; big = 0.0
    # (where the integrand is not yet negligible: the transform of V alone, and above the unit root the largest over u of the transform of U and V: far from zero
    # U is about c V, and where V alone has fallen to 1e-60 the factor exp(g0^2 s N/P) brings it back)
    live(k) = (v = -real(lD[k]) / 2 + g02 * real(cf[k]); a = v > log(tol); a || (up && STARTLOW[] && v + upcrest(C, N, k, r, g02) > log(tol) && (a = true; crest = min(crest, v)));
               up && a && (big = max(big, g02 * abs(cf[k]))); a)
    for k in 2:n
        o = (k - 2) ÷ 4 + 1
        if o > length(GVOCT)
            a, b, d = imag(cf[k-2]), imag(cf[k-1]), imag(cf[k])
            live(k - 1) && (Kup = max(Kup, g02 * abs((d - 2b + a) / du^2 - (d - a) / 2du) / 2))
            continue
        end
        q = g02 * abs(imag(cf[k]) - imag(cf[k-1])) * (2 / log(2)); k <= 5 && (k1 = max(k1, q))
        live(k - 1) && (K[o] = max(K[o], q))
    end
    # (above the unit root V is of the order gamma0^2 e^{2c}/2c, and the whole integrand can lie below these octaves: octaves in front while the lowest turns
    # by more than STARTK.  Until January 2027 the rule saw nothing there, and the whole law was left on the coarsest grid)
    j = GVOCT[1]
    while STARTLOW[] && k1 > STARTK[] && j > -KG + 1
        j -= 1; zl = [2.0^(j + k / 4) for k in 0:4]; direct!(view(lD, 1:5), view(C, :, 1:5), view(N, :, 1:5), view(cf, 1:5), zl, 1:5, Mo, cc, r, true, Ws, [fixbuf(max(r, 1))], [0.0, 0.0])
        q = [g02 * abs(imag(cf[k]) - imag(cf[k-1])) * (2 / log(2)) for k in 2:5]; k1 = maximum(q)
        pushfirst!(K, maximum(k -> live(k) ? q[k] : 0.0, 1:4))
    end
    K, Kup, crest, big
end
"exp(-log D_V/2 + g0^2 cf), over z if asked (a loop of its own: the grid's arrays are reassigned where they are made)"
gridlog(lD::Vector{ComplexF64}, cf::Vector{ComplexF64}, g02::Float64) = [-lD[k] / 2 + g02 * cf[k] for k in eachindex(lD)]
function gridexp(LE::Vector{ComplexF64}, z::Vector{Float64})
    E = Vector{ComplexF64}(undef, length(z))
    @inbounds @simd ivdep for k in eachindex(z)
        a = LE[k]; e = expv(real(a)) / z[k]; s, c = sincosv(imag(a)); E[k] = complex(e * c, e * s)
    end
    E
end
"exp in a loop that vectorizes: reduction by log 2 in two parts, a polynomial of degree 13 (zero below -700)"
@inline function expv(x::Float64)
    y = max(x, -700.0); fn = round(y * 1.4426950408889634); n = unsafe_trunc(Int64, fn)
    r = muladd(-fn, 6.93147180369123816490e-01, y); r = muladd(-fn, 1.90821492927058770002e-10, r)
    p = evalpoly(r, (1.0, 1.0, 1 / 2, 1 / 6, 1 / 24, 1 / 120, 1 / 720, 1 / 5040, 1 / 40320, 1 / 362880, 1 / 3628800, 1 / 39916800, 1 / 479001600, 1 / 6227020800))
    ifelse(x < -700.0, 0.0, p * reinterpret(Float64, (n + 1023) << 52))
end
gridmax(lD::Vector{ComplexF64}, cf::Vector{ComplexF64}, g02::Float64) = maximum(k -> exp(-real(lD[k]) / 2 + g02 * real(cf[k])), eachindex(lD))

"the grid in z and the data at its nodes (see `parab2`)"
function grid2(Mo, cc::Float64, fixed::Bool, g02::Float64, tol::Float64, zg::Float64, ratio_up::Float64, phmax::Float64,
               ntau::Int, interp::Bool, gsub::Int, shifted::Bool, gv::Vector{Int}, fine::Bool)
    nt = Mo isa TreeModel ? 1 : nthr(); Ws = [MWork(Mo) for _ in 1:nt]
    tp = 1e-6; p1 = mgfparts(Mo, cc, complex(0.0, tp), Ws[1]); r = length(p1[3])
    EV = -imag(p1[2]) / (2tp)                       # log D_V = -2 t E V + ... (the probe well inside |t| << 1/E V)
    if EV * tp > 1e-5
        tp = 1e-5 / EV; p1 = mgfparts(Mo, cc, complex(0.0, tp), Ws[1]); EV = -imag(p1[2]) / (2tp)
    end
    Bfs = [fixbuf(max(r, 1)) for _ in 1:nt]
    Rt = EV > 0 ? 1 / (2EV) : 1.0
    mumax = 1.25 * maximum(abs, p1[3]; init = 1e-3)
    # the interpolated stretch: tau in [0, tau_m], tau_m = t*/2 at most (t* >= 1/(2 E V)), and z <= 8
    taum = interp ? min(Rt / 2, 64.0) : 0.0
    # the edges: geometric from 2^-KG to z_g = max(zg, a power of 2 above sqrt(tau_m)), then the panels above
    zgp = zg; while zgp < sqrt(taum); zgp *= 2; end
    edges, kfin = geoedges(zgp, gsub, gv)
    kone = findfirst(==(1.0), edges) - 1
    # the nodes of the geometric part
    zs = panelnodes(edges, 1:length(edges)-1, false); nG = length(zs)
    lD = Vector{ComplexF64}(undef, nG); Cz = Matrix{ComplexF64}(undef, r + 1, nG); Nz = Matrix{ComplexF64}(undef, r, nG); cfz = Vector{ComplexF64}(undef, nG)
    ni = count(z -> z^2 <= taum, zs); ji = 1:ni; jd = ni+1:nG             # (z increases)
    nint = 0; ck = [0.0, 0.0]                       # the nodes' checks (`expchk`): the exponent, log of the modulus
    fp = Int[]; fz = Float64[]; fE = ComplexF64[]; fC = zeros(ComplexF64, r + 1, 0); fN = zeros(ComplexF64, r, 0)
    if taum > 0
        tn = [taum * (1 - cos(pi * (k - 0.5) / ntau)) / 2 for k in 1:ntau]       # increasing
        tz = sqrt.(tn); Lv = Vector{ComplexF64}(undef, ntau); Cv = Matrix{ComplexF64}(undef, r + 1, ntau)
        Nv = Matrix{ComplexF64}(undef, r, ntau); cfv = Vector{ComplexF64}(undef, ntau)
        direct!(Lv, Cv, Nv, cfv, tz, 1:ntau, Mo, cc, r, fixed, Ws, Bfs, ck)
        unwrap!(Lv, 0.0)                             # (from D_V(0) = 1)
        bw = [(-1)^k * sin(pi * (k - 0.5) / ntau) for k in 1:ntau]
        tauinterp!(lD, Cz, Nz, cfz, zs, ji, tn, bw, Lv, Cv, Nv, cfv, r)
        nint = ntau
        # the rules on [0, e] for the geometric edges e < 1 within the interpolated stretch (see `psid`)
        for p in 2:length(edges)-1
            e = edges[p+1]; (e < 1 && e * e <= taum) || continue
            push!(fp, p)
        end
        nf = length(fp); fz = panelnodes(edges, fp, true)
        flD = Vector{ComplexF64}(undef, NG * nf); fC = Matrix{ComplexF64}(undef, r + 1, NG * nf); fN = Matrix{ComplexF64}(undef, r, NG * nf)
        fcf = Vector{ComplexF64}(undef, NG * nf)
        tauinterp!(flD, fC, fN, fcf, fz, 1:NG*nf, tn, bw, Lv, Cv, Nv, cfv, r)
        fE = gridexp(gridlog(flD, fcf, g02), fz)
    end
    direct!(lD, Cz, Nz, cfz, zs, jd, Mo, cc, r, fixed, Ws, Bfs, ck)
    ndirect = length(jd)
    vm = EV                                          # the mean of V, the start's part included (from the node nearest to 1e-3 sqrt(R_t))
    if fixed
        kv = argmin(k -> abs(zs[k] - 1e-3 * sqrt(Rt)), 1:nG); vm += g02 * abs(imag(cfz[kv])) / zs[kv]^2
    end
    if fixed && taum == 0 && FIXRULE[]
        # a fixed start without the interpolation: the rules on [0, e] from transforms of their own, for the edges e < 1 up to which the start's phase
        # g0^2 Im cf stays below FIXPH, one edge in half an octave.  (Without them every value of Psi sums the panels down to its extrapolation, one argument at a time.)
        for p in 2:length(edges)-1
            e = edges[p+1]; e < 1 && g02 * abs(imag(cfz[NG*p])) <= FIXPH[] || break
            (isempty(fp) || e >= 1.4 * edges[fp[end]+1]) && push!(fp, p)
        end
        nf = length(fp); fz = panelnodes(edges, fp, true); ix = sortperm(fz); sz = fz[ix]
        flD = Vector{ComplexF64}(undef, NG * nf); fC = Matrix{ComplexF64}(undef, r + 1, NG * nf); fN = Matrix{ComplexF64}(undef, r, NG * nf); fcf = Vector{ComplexF64}(undef, NG * nf)
        direct!(flD, fC, fN, fcf, sz, 1:NG*nf, Mo, cc, r, fixed, Ws, Bfs, ck); unwrap!(flD, 0.0); ndirect += NG * nf
        jx = invperm(ix); flD = flD[jx]; fC = fC[:, jx]; fN = fN[:, jx]; fcf = fcf[jx]
        fE = gridexp(gridlog(flD, fcf, g02), fz)
    end
    fslot = zeros(Int, length(edges) + 400)
    for k in eachindex(fp); fslot[fp[k]] = k; end
    prev = unwrap!(lD, 0.0)
    # the panels above z_g, one at a time: ratio <= ratio_up, the phase of D_V^{-1/2} below phmax a panel
    zz = zs; LL = lD; CF = cfz; Cl = Matrix{ComplexF64}[Cz]; Nl = Matrix{ComplexF64}[Nz]
    zlo = edges[end]
    lb = Vector{ComplexF64}(undef, NG); cb = Matrix{ComplexF64}(undef, r + 1, NG); nb = Matrix{ComplexF64}(undef, r, NG); fb = Vector{ComplexF64}(undef, NG)
    zn = Vector{Float64}(undef, NG)
    while true
        n = length(zz)
        rate = abs(imag(LL[n]) - imag(LL[n-1])) / (2 * (zz[n] - zz[n-1])) + 0.05
        # (GLS detrending with a fixed start that is in the denominator, `model_gls_fixed`: far below the unit root V is
        # concentrated near J(0)^2 int delta_0^2, and the phase g0^2 Im cf of the start's mean shift is the larger one)
        shifted && (rate += g02 * abs(imag(CF[n]) - imag(CF[n-1])) / (zz[n] - zz[n-1]))
        h = min(zlo * (ratio_up - 1), phmax / rate)
        # (the start's quadratic phase, as in `startphase`)
        fine && (h = min(h, 2 * sqrt(STARTRES[] / (g02 * abs(imag(CF[n]) - imag(CF[n-1])) / (zz[n]^2 - zz[n-1]^2) + 1e-3))))
        zhi = zlo + h
        for g in 1:NG; zn[g] = (zlo + zhi) / 2 + h / 2 * GX[g]; end
        direct!(lb, cb, nb, fb, zn, 1:NG, Mo, cc, r, fixed, Ws, Bfs, ck)
        ndirect += NG
        prev = unwrap!(lb, prev)
        append!(zz, zn); append!(LL, lb); append!(CF, fb); push!(Cl, copy(cb)); push!(Nl, copy(nb))
        push!(edges, zhi); zlo = zhi
        mx = gridmax(lb, fb, g02)
        (mx < tol && zhi > 8) && break
        zhi > 1e4 && break
    end
    CC = reduce(hcat, Cl); NN = reduce(hcat, Nl)
    LEv = gridlog(LL, CF, g02); E = gridexp(LEv, zz)
    (; edges, kone, z = zz, E, LE = LEv, C = CC, N = NN, r, Rt, mumax, taum, nint, ndirect, fslot, fz, fE, fC, fN, mu0 = ComplexF64.(p1[3]), chk = ck[1], lphi = ck[2], vm, kfin, gmax = maximum(j -> gvat(gv, j), -KG:round(Int, log2(zgp))-1))
end

# ------------------------------------------------------------------ Psi and its derivative ------------------------
"u, g = z u'/u, d u/dL and d g/dL on the monotone parabola sg w = om u^2 + a u = z^2 (a >= 0)"
@inline function umap0(z::Float64, a::Float64, om::Float64)
    rt = sqrt(a * a + 4 * om * z * z); u = 2 * z * z / (a + rt)
    u, (a + rt) / rt, -om * u * u / rt, -2 * a * om * z * z / (rt * rt * rt)
end

"""u, g = z |u'|/u, du/dL, dg/dL on a stretch: kind 0 the monotone parabola sg w = om u^2 + a u = z^2 (a >= 0); on the side
where it turns (a = ct = sg c0 > 0): kind 1 (i) u in (0, u_m), sg w = -z^2; kind 2 (ii) u in (u_m, u_0), sg w = -z^2; kind 3
(iii) u > u_0 = ct/om, sg w = z^2 (no derivatives in L: zero)"""
@inline function umapk(kind::Int, z::Float64, a::Float64, om::Float64)
    kind == 0 && return umap0(z, a, om)
    if kind == 3
        R = sqrt(a * a + 4 * om * z * z); u = (a + R) / (2 * om)
        return u, 2 * z * z / (R * u), 0.0, 0.0          # (du/dz = 2z/R)
    end
    rt = sqrt(max(a * a - 4 * om * z * z, 0.0))
    if kind == 1
        u = 2 * z * z / (a + rt)
        return u, (a + rt) / rt, 0.0, 0.0
    end
    u = (a + rt) / (2 * om)
    u, 2 * z * z / (rt * u), 0.0, 0.0
end

mutable struct PWork
    F::Vector{ComplexF64}; Dd::Vector{ComplexF64}; K::Vector{ComplexF64}; j::Vector{Float64}
    U::Vector{Float64}; GW::Vector{Float64}; DG::Vector{Float64}; V::Vector{ComplexF64}
    zb::Vector{Float64}; Eb::Vector{ComplexF64}; Cb::Matrix{ComplexF64}; Nb::Matrix{ComplexF64}   # a sub-panel's data
    sube::Vector{Float64}
    D2::Vector{Float64}; CH::Vector{Float64}; OC::Vector{Float64}    # u - u*, chi and 1 - chi at the nodes (the turning side)
    ted::Vector{Float64}; tE::Vector{ComplexF64}; tC::Matrix{ComplexF64}; tN::Matrix{ComplexF64}   # the turn's mirrored panels and data (`thetasum2`)
end
PWork(r::Int = 6) = PWork(zeros(ComplexF64, NG), zeros(ComplexF64, NG), zeros(ComplexF64, NG), zeros(NG), zeros(NG), zeros(NG), zeros(NG),
                          zeros(ComplexF64, NG), zeros(NG), zeros(ComplexF64, NG), zeros(ComplexF64, r + 1, NG), zeros(ComplexF64, max(r, 1), NG), Float64[],
                          zeros(NG), zeros(NG), zeros(NG), Float64[], zeros(ComplexF64, 32NG), zeros(ComplexF64, r + 1, 32NG), zeros(ComplexF64, max(r, 1), 32NG))

"the radius about z = 0 within which the integrand is analytic, for om and a = -sg c0 >= 0"
function radius(Q::PQ2, om::Float64, a::Float64)
    R = 0.9 * sqrt(Q.Rt)
    R = min(R, sqrt(om / Q.mumax^2 + a / Q.mumax))
    a > 0 && (R = min(R, a / (2 * sqrt(om))))
    R
end

const BARYG = [1 / prod(GX[g] - GX[h] for h in 1:NG if h != g) for g in 1:NG]

"""angle(v2/v1), moved by whole turns to the nearest of x2 - x1, the change of the fixed start's noncentral phase
Im(g0^2 s N/P) (sign as v), which is known without wrapping: between the two middle nodes of a panel it can exceed pi (DU
c = -80, g0 = 1, c0 = 2 at L = -8.2: 13 radians a unit of z at z = 27, a panel 2.6 wide), and the phase rate taken from the
wrapped angle then put the panel's Filon rule off (Psi by 1.3e-6).  Where the angle is not wrapped
it is returned as it is."""
@inline unalias(v1::ComplexF64, v2::ComplexF64, x1::Float64, x2::Float64) = (a = angle(v2 / v1); a - 2pi * round((a - (x2 - x1)) / (2pi)))

"""one panel [lo, hi] of 16 nodes (data zs, Es, Cs, Ns from column j0 + 1): (Psi, dPsi/dL, extrapolation sums, prevR)"""
@inline function pansum(Q::PQ2, W::PWork, zs, Es, Cs, Ns, j0::Int, lo::Float64, hi::Float64, a::Float64, om::Float64, sg::Int,
                        prevR::ComplexF64, inref::Bool, xoff::Int, kind::Int = 0)
    r = Q.r; lam = Q.lam; g02 = Q.g02; fixed = g02 != 0; xw = Q.xw
    F = W.F; Dd = W.Dd; K = W.K; Uu = W.U; Gw = W.GW; DGv = W.DG; Vv = W.V
    hh = (hi - lo) / 2; mid = (lo + hi) / 2
    isq = 1 / sqrt(om); lin = a == 0 && kind == 0    # (c0 = 0: u = z/sqrt(om), g = 1)
    um, gm, _, _ = lin ? (mid * isq, 1.0, 0.0, 0.0) : umapk(kind, mid, a, om)
    upm = (kind == 2 ? -1 : 1) * um * gm / mid       # du/dz at the midpoint (u falls with z on stretch (ii))
    sub = kind == 0 ? hi <= 1.0 : kind <= 2
    isg = sg * im
    h8 = NG ÷ 2; x8 = 0.0; x9 = 0.0
    @inbounds for g in 1:NG
        j = j0 + g; zz = zs[j]
        u, gw, du, dg = lin ? (zz * isq, 1.0, -0.5 * zz * isq, 0.0) : umapk(kind, zz, a, om)
        s = isg * u
        Pv = Cs[r+1, j]; Pd = 0.0im                  # P(s), P'(s) by Horner
        for m in r:-1:1; Pd = muladd(Pd, s, Pv); Pv = muladd(Pv, s, Cs[m, j]); end
        iP = inv(Pv)
        Rq = sqrt(iP); real(Rq * conj(prevR)) < 0 && (Rq = -Rq); prevR = Rq     # P^{-1/2}, continued along the nodes
        v = Es[j] * Rq
        dl = -0.5 * Pd * iP                          # d log(P^{-1/2})/ds
        if fixed
            Nv = Ns[r, j]; Nd = 0.0im
            for m in r-1:-1:1; Nd = muladd(Nd, s, Nv); Nv = muladd(Nv, s, Ns[m, j]); end
            X = g02 * s * Nv * iP
            v *= exp(X)
            dl += g02 * ((Nv + s * Nd) * iP - s * Nv * Pd * iP * iP)
            g == h8 && (x8 = sg * imag(X)); g == h8 + 1 && (x9 = sg * imag(X))
        end
        dlu = isg * dl                               # d/du
        if sg < 0
            v = conj(v); dlu = conj(dlu)
        end
        Vv[g] = v; Uu[g] = u; Gw[g] = gw; DGv[g] = dg
        F[g] = v * gw
        Dd[g] = v * (gw * (-im * lam + dlu) * du + dg)
    end
    # the phase rate at the midpoint: -lam u' and, with a fixed start (whose mean shift moves the phase), that of the rest
    # (from the two middle nodes)
    dph = fixed ? unalias(Vv[h8], Vv[h8+1], x8, x9) / (zs[j0+h8+1] - zs[j0+h8]) : 0.0
    th = -lam * upm + (isfinite(dph) ? dph : 0.0)
    nores = lin && dph == 0                          # (no residual phase at the nodes)
    aa = th * hh
    comb = sub && (abs(aa) < AF || lo == 0.0 || inref)
    ps = 0.0im; pd = 0.0im; te = 0.0im; ted = 0.0im
    @inbounds if comb
        t = 0.0im; td = 0.0im
        for g in 1:NG
            ph = cis(-lam * Uu[g]); zz = zs[j0+g]
            f1 = ph * F[g] - Gw[g] / zz; d1 = ph * Dd[g] - DGv[g] / zz
            t = muladd(GW[g], f1, t); td = muladd(GW[g], d1, td)
            if inref
                wx = xw[xoff+g]; te = muladd(wx, f1, te); ted = muladd(wx, d1, ted)
            end
        end
        ps = hh * t; pd = hh * td
    else
        filonK!(K, W.j, aa)
        t = 0.0im; td = 0.0im
        if nores
            for g in 1:NG
                w = GW[g] * K[g]
                t = muladd(w, F[g], t); td = muladd(w, Dd[g], td)
            end
        else
            for g in 1:NG
                ph = cis(-lam * (Uu[g] - um) - th * (zs[j0+g] - mid))
                w = GW[g] * K[g] * ph
                t = muladd(w, F[g], t); td = muladd(w, Dd[g], td)
            end
        end
        ph = cis(-lam * um)
        ps = hh * ph * t; pd = hh * ph * td
        if sub
            ul, _, dul, _ = umapk(kind, lo, a, om); uh, _, duh, _ = umapk(kind, hi, a, om)
            if kind == 2                             # (u falls with z: the integral of du/u over the panel is log(ul/uh))
                ps -= log(ul / uh)
            else
                ps -= log(uh / ul); pd -= duh / uh - dul / ul
            end
        end
    end
    ps, pd, te, ted, prevR
end

"the curvature |u''| = 2 a^2/rho^3 of the map u(z) of stretch `kind` (rho = rt of `umapk`)"
@inline function ucurv(kind::Int, z::Float64, a::Float64, om::Float64)
    rho = kind == 0 || kind == 3 ? sqrt(a * a + 4 * om * z * z) : sqrt(max(a * a - 4 * om * z * z, 1e-300))
    2 * a * a / rho^3
end

"the Newton step P(s)/P'(s) for the polynomial of node j"
@inline function newtonstep(C::Matrix{ComplexF64}, j::Int, r::Int, s::ComplexF64)
    Pv = C[r+1, j]; Pd = 0.0im
    @inbounds for m in r:-1:1; Pd = muladd(Pd, s, Pv); Pv = muladd(Pv, s, C[m, j]); end
    Pv / Pd
end

"""the peak's root at every node of the grid (laws with the peak above the unit root, c > 0; otherwise empty): the root
s_1 = 1/mu_1 of P(s) of least modulus (Newton from -C_1/C_2), as z^2 mu_1, and the coefficients of R(s) = P(s)/(1 - mu_1 s)
(deflated from the top, where the division by the large mu_1 is stable); a panel is ok where Newton settles and mu_1
dominates the other roots at its 16 nodes (Fujiwara's bound on them from R's coefficients: else the root found may change
from node to node; no deterministic terms: r = 1, one root; a break at c = 2: four roots of one size).  See `pansplit`."""
function peakroots(C::Matrix{ComplexF64}, zs::Vector{Float64}, r::Int, on::Bool)
    n = length(zs); np = n ÷ NG
    (on && r >= 1) || return (ComplexF64[], zeros(ComplexF64, 0, 0), Bool[])
    Y = Vector{ComplexF64}(undef, n); R = zeros(ComplexF64, r, n); ok = fill(true, np)
    @inbounds for j in 1:n
        p = (j - 1) ÷ NG + 1
        s = -C[1, j] / C[2, j]; good = false
        for _ in 1:40
            ds = newtonstep(C, j, r, s); s -= ds
            isfinite(s) || break
            if abs(ds) <= 1e-12 * abs(s)
                s -= newtonstep(C, j, r, s); good = isfinite(s); break      # (one step more: to rounding)
            end
        end
        if !good
            ok[p] = false; Y[j] = 0; continue
        end
        mu = inv(s); Y[j] = zs[j]^2 * mu
        R[r, j] = -C[r+1, j] / mu
        for m in r:-1:2; R[m-1, j] = (R[m, j] - C[m, j]) / mu; end
        B = 0.0
        for m in 1:r-1; B = max(B, abs(R[m+1, j])^(1 / m)); end
        2B <= PKDOM * abs(mu) || (ok[p] = false)
    end
    Y, R, ok
end

"""the panel p split into sub-panels that close in geometrically (ratio 2) on zc from both sides down to dz/8; the data
interpolated from the panel's nodes (degree 15); about the peak on the monotone side (kind 0, zc > 0, PKROOT[]) P's
coefficients through its peak root, (1 - mu_1 s) R(s) with z^2 mu_1 and R interpolated (`peakroots`)"""
function pansplit(Q::PQ2, W::PWork, p::Int, zc::Float64, dz::Float64, a::Float64, om::Float64, sg::Int, prevR::ComplexF64, kind::Int = 0)
    edges = Q.edges; lo, hi = edges[p], edges[p+1]; j0 = NG * (p - 1); r = Q.r; fixed = Q.g02 != 0
    pkr = PKROOT[] && kind == 0 && zc > 0 && !isempty(Q.pkok) && Q.pkok[p]
    e = W.sube; empty!(e); push!(e, lo); push!(e, hi)
    if zc > 0
        d = max(dz / PKD[], 1e-9 * (hi - lo))      # (dz = 0 where the peak sits at the turn, c0 = 2c: the loop never ended)
        while d < pkfar(Q, zc, lo, hi)
            zc - d > lo && zc - d < hi && push!(e, zc - d); zc + d > lo && zc + d < hi && push!(e, zc + d)
            d *= 2
        end
        sort!(e)
    end
    # sub-panels whose residual phase lam u'' h^2/2 (u'' = 2 a^2/rt^3, the parabola's curvature in z) exceeds 2 are cut evenly
    if a > 0
        k = 1
        while k < length(e)
            a1, b1 = e[k], e[k+1]; hk = (b1 - a1) / 2; zk = (a1 + b1) / 2
            res = Q.lam * ucurv(kind, zk, a, om) * hk * hk / 2
            if res > RESMAX[]
                m = ceil(Int, sqrt(res / RESMAX[])); for i in m-1:-1:1; insert!(e, k + 1, a1 + (b1 - a1) * i / m); end
                k += m
            else
                k += 1
            end
        end
    end
    hh0 = (hi - lo) / 2; mid0 = (lo + hi) / 2
    ps = 0.0im; pd = 0.0im
    zb = W.zb; Eb = W.Eb; Cb = W.Cb; Nb = W.Nb
    for k in 1:length(e)-1
        a1, b1 = e[k], e[k+1]
        for g in 1:NG
            zz = (a1 + b1) / 2 + (b1 - a1) / 2 * GX[g]; zb[g] = zz
            x = (zz - mid0) / hh0
            den = 0.0; le = 0.0im; yv = 0.0im
            for m in 1:r+1; Cb[m, g] = 0; end
            fixed && (for m in 1:r; Nb[m, g] = 0; end)
            hit = 0
            for h in 1:NG
                dd = x - GX[h]
                dd == 0 && (hit = h; break)
                w = BARYG[h] / dd; den += w; le += w * Q.LE[j0+h]
                if pkr                               # (z^2 mu_1 and R's coefficients in place of C's)
                    yv += w * Q.pkY[j0+h]
                    for m in 1:r; Cb[m, g] += w * Q.pkR[m, j0+h]; end
                else
                    for m in 1:r+1; Cb[m, g] += w * Q.C[m, j0+h]; end
                end
                fixed && (for m in 1:r; Nb[m, g] += w * Q.N[m, j0+h]; end)
            end
            if hit > 0
                le = Q.LE[j0+hit]; for m in 1:r+1; Cb[m, g] = Q.C[m, j0+hit]; end
                fixed && (for m in 1:r; Nb[m, g] = Q.N[m, j0+hit]; end)
            else
                le /= den
                if pkr                               # (P = (1 - mu_1 s) R)
                    mu = yv / den / (zz * zz)
                    for m in 1:r; Cb[m, g] /= den; end
                    Cb[r+1, g] = -mu * Cb[r, g]
                    for m in r:-1:2; Cb[m, g] -= mu * Cb[m-1, g]; end
                else
                    for m in 1:r+1; Cb[m, g] /= den; end
                end
                fixed && (for m in 1:r; Nb[m, g] /= den; end)
            end
            Eb[g] = exp(le) / zz
        end
        t1, t2, _, _, prevR = pansum(Q, W, zb, Eb, Cb, Nb, 0, a1, b1, a, om, sg, prevR, false, 0, kind)
        ps += t1; pd += t2
    end
    ps, pd, prevR
end

"""the reach of the closing-in about the peak in a panel [lo, hi] (`pansplit`, `pansplitR`): its width, as before; a fixed
start, to the panel's far edge, so that no sub-panel is wider than its distance from z_c.  (The fixed start's factor
exp(g0^2 s N/P) has an essential singularity at the zero of P that makes the peak, which a panel at a distance of up to
its own width from z_c did not see: DT c = 3, g0 = 5, c0 = 0, the panel [1, 1.41] at 0.21 from z_c = 0.79, as one
sub-panel of width 0.41, was off by 4e-9 in Psi and 1.7e-7 in dPsi.)"""
pkfar(Q::PQ2, zc::Float64, lo::Float64, hi::Float64) = PKFIX[] && Q.g02 != 0 ? max(hi - zc, zc - lo) : hi - lo

"the data at z (degree-15 interpolation in its panel) into column g of Cb, Nb; returns E (0 beyond the grid)"
function interpz!(Q::PQ2, z::Float64, Cb::Matrix{ComplexF64}, Nb::Matrix{ComplexF64}, g::Int)
    edges = Q.edges; np = length(edges) - 1; r = Q.r; fixed = Q.g02 != 0
    if z >= edges[end]
        Cb[1, g] = 1; for m in 2:r+1; Cb[m, g] = 0; end
        fixed && (for m in 1:r; Nb[m, g] = 0; end)
        return 0.0im
    end
    p = clamp(searchsortedlast(edges, z), 1, np); j0 = NG * (p - 1)
    lo, hi = edges[p], edges[p+1]; x = (z - (lo + hi) / 2) / ((hi - lo) / 2)
    den = 0.0; le = 0.0im; hit = 0
    @inbounds for m in 1:r+1; Cb[m, g] = 0; end
    fixed && (@inbounds for m in 1:r; Nb[m, g] = 0; end)
    @inbounds for h in 1:NG
        dd = x - GX[h]
        dd == 0 && (hit = h; break)
        w = BARYG[h] / dd; den += w; le += w * Q.LE[j0+h]
        for m in 1:r+1; Cb[m, g] += w * Q.C[m, j0+h]; end
        fixed && (for m in 1:r; Nb[m, g] += w * Q.N[m, j0+h]; end)
    end
    @inbounds if hit > 0
        le = Q.LE[j0+hit]; for m in 1:r+1; Cb[m, g] = Q.C[m, j0+hit]; end
        fixed && (for m in 1:r; Nb[m, g] = Q.N[m, j0+hit]; end)
    else
        le /= den; for m in 1:r+1; Cb[m, g] /= den; end
        fixed && (for m in 1:r; Nb[m, g] /= den; end)
    end
    exp(le) / z
end

"""the turn, theta in [ta, tb]: u = u_m (1 - cos th), sqrt(-sg w) = z_m sin th, du/u = cot(th/2) dth; the integral of
(phi - 1) cot(th/2) with sigma = -sg, panels whose width keeps the quadratic residual of the phase below RESMAX and the
step in z below half the local panel of the grid"""
function thetasum(Q::PQ2, W::PWork, om::Float64, ct::Float64, sigma::Int, ta::Float64, tb::Float64, prevR::ComplexF64)
    tb <= ta && return 0.0im, prevR
    zm = ct / (2 * sqrt(om)); um = ct / (2 * om); lam = Q.lam; r = Q.r; g02 = Q.g02; fixed = g02 != 0
    edges = Q.edges; np = length(edges) - 1
    zb = W.zb; Cb = W.Cb; Nb = W.Nb; F = W.F; K = W.K; Uu = W.U; Vv = W.V
    isg = sigma * im; h8 = NG ÷ 2
    # the data are analytic in z^2 below the scale dsc (the zero of D_V, the root factors' transition in u): no finer panels
    dsc = 0.05 * min(sqrt(ct / Q.mumax), sqrt(Q.Rt))
    acc = 0.0im; t0 = ta
    while t0 < tb - 1e-15
        # the width: the residual lam um |cos th| (h/2)^2/2 <= RESMAX, the step in z <= half the grid's panel there, h <= 0.3
        cs = abs(cos(t0)); zz0 = zm * sin(t0)
        pz = clamp(searchsortedlast(edges, zz0), 1, np); wz = max(edges[pz+1] - edges[pz], dsc)
        h = min(0.3, 2 * sqrt(2 * RESMAX[] / (lam * um * max(cs, 1e-12))), 0.5 * wz / max(zm * cs, 1e-300))
        h = max(h, 1e-12); t1 = min(tb, t0 + h)
        hh = (t1 - t0) / 2; mid = (t0 + t1) / 2
        umid = um * (1 - cos(mid))
        for g in 1:NG
            th = mid + hh * GX[g]; u = um * (1 - cos(th)); z = zm * sin(th)
            E = interpz!(Q, z, Cb, Nb, 1)
            s = isg * u
            Pv = Cb[r+1, 1]; for m in r:-1:1; Pv = muladd(Pv, s, Cb[m, 1]); end
            iP = inv(Pv); Rq = sqrt(iP); real(Rq * conj(prevR)) < 0 && (Rq = -Rq); prevR = Rq
            v = E * Rq
            if fixed
                Nv = Nb[r, 1]; for m in r-1:-1:1; Nv = muladd(Nv, s, Nb[m, 1]); end
                v *= exp(g02 * s * Nv * iP)
            end
            sigma < 0 && (v = conj(v))
            Vv[g] = v; Uu[g] = u
            F[g] = v * z * cot(th / 2)
        end
        dph = fixed ? angle(Vv[h8+1] / Vv[h8]) / (hh * (GX[h8+1] - GX[h8])) : 0.0
        th_r = -lam * um * sin(mid) + (isfinite(dph) ? dph : 0.0)
        aa = th_r * hh
        if t0 == 0.0                                 # (the first panel: (phi - 1) cot(th/2) by the Gauss rule)
            t = 0.0im
            for g in 1:NG
                th = mid + hh * GX[g]
                t = muladd(GW[g], cis(-lam * Uu[g]) * F[g] - cot(th / 2), t)
            end
            acc += hh * t
        else
            filonK!(K, W.j, aa)
            t = 0.0im
            for g in 1:NG
                ph = cis(-lam * (Uu[g] - umid) - th_r * hh * GX[g])
                t = muladd(GW[g] * K[g] * ph, F[g], t)
            end
            acc += hh * cis(-lam * umid) * t - 2 * log(sin(t1 / 2) / sin(t0 / 2))
        end
        t0 = t1
    end
    acc, prevR
end

"one grid panel of a turning stretch, split where the map's curvature leaves a quadratic phase above RESMAX"
function turnpanel(Q::PQ2, W::PWork, p::Int, ct::Float64, om::Float64, sigma::Int, prevR::ComplexF64, kind::Int)
    lo, hi = Q.edges[p], Q.edges[p+1]; hh = (hi - lo) / 2
    if Q.lam * max(ucurv(kind, lo, ct, om), ucurv(kind, hi, ct, om)) * hh * hh / 2 > RESMAX[]
        t1, _, prevR = pansplit(Q, W, p, -1.0, 0.0, ct, om, sigma, prevR, kind)
        return t1, prevR
    end
    t1, _, _, _, prevR = pansum(Q, W, Q.z, Q.E, Q.C, Q.N, NG * (p - 1), lo, hi, ct, om, sigma, prevR, false, 0, kind)
    t1, prevR
end

"""
    psid_turn(Q, L, sg, W) -> (Psi, NaN) on the side where the parabola turns (ct = sg c0 > 0): Psi = log u_0 + (i) + (ii) +
the turn + (iii); stretches (i) and (ii) on the grid up to z_c <= 0.7 z_m, the turn in theta, (iii) on the grid
"""
function psid_turn(Q::PQ2, L::Float64, sg::Int, W::PWork)
    om = exp(L); ct = sg * Q.c0; edges = Q.edges; np = length(edges) - 1
    zm = ct / (2 * sqrt(om)); u0 = ct / om
    # z_c: the last edge below 0.7 z_m (and the grid's end)
    pc = 0
    while pc < np && edges[pc+2] <= 0.7 * zm; pc += 1; end
    psi = log(u0)
    # the branch of P^{-1/2} at (u_0, t = 0) on (ii) and (iii): the product of the principal roots
    r0(sig) = prod(1 / sqrt(1 - im * sig * u0 * m) for m in Q.mu0; init = one(ComplexF64))
    # (i): from z = 0 to z_c, sigma = -sg, then the turn, continuing the branch
    prevR = one(ComplexF64)
    for p in 1:pc
        t1, prevR = turnpanel(Q, W, p, ct, om, -sg, prevR, 1); psi += t1
    end
    zc = pc > 0 ? edges[pc+1] : 0.0
    thc = asin(min(1.0, zc / zm))
    if zm <= edges[end]
        t1, prevR = thetasum(Q, W, om, ct, -sg, thc, pi - thc, prevR); psi += t1
    else                                             # (beyond the grid phi = 0: the turn's middle is -int cot(th/2))
        thz = asin(edges[end] / zm)
        t1, prevR = thetasum(Q, W, om, ct, -sg, thc, thz, prevR); psi += t1
        psi -= 2 * log(sin((pi - thz) / 2) / sin(thz / 2))
        t1, prevR = thetasum(Q, W, om, ct, -sg, pi - thz, pi - thc, prevR); psi += t1
    end
    # (ii): from z = 0 (u = u_0) to z_c, sigma = -sg
    prevR = r0(-sg)
    for p in 1:pc
        t1, prevR = turnpanel(Q, W, p, ct, om, -sg, prevR, 2); psi += t1
    end
    # (iii): sigma = sg, the whole grid; above the unit root the peak at u_c = (c0 - c)/(sg om) (> u_0 when c > c0 on
    # this side), z_c^2 = om u_c^2 - ct u_c, split as on the monotone side
    zc = -1.0; dzc = 0.0
    if Q.cpk > 0
        uc = (Q.c0 - Q.cpk) / (sg * om)
        if uc > u0
            zc = sqrt(om * uc * uc - ct * uc); R = 2 * om * uc - ct
            dzc = 2 * Q.Rt / abs(Q.cpk - Q.c0) * R / (2 * zc)
        end
    end
    prevR = r0(sg)
    for p in 1:np
        lo, hi = edges[p], edges[p+1]; dist = zc < lo ? lo - zc : zc > hi ? zc - hi : 0.0
        if zc > 0 && dzc < (hi - lo) / PKW[1] && dist < PKW[2] * (hi - lo)
            t1, _, prevR = pansplit(Q, W, p, zc, dzc, ct, om, sg, prevR, 3); psi += t1
        else
            t1, prevR = turnpanel(Q, W, p, ct, om, sg, prevR, 3); psi += t1
        end
    end
    psi, complex(NaN)
end


# ------------------------------------------------------------------ the turning side split (second round) ------------
# On the side where the parabola turns (ct = sg c0 > 0), w(u) = sg (om u^2 - ct u) vanishes at u* = ct/om, where V's damping
# of phi is absent: Psi = S(om) + e^{-i lam u*} A(om) with S and A smooth in log om (proved for any rank r: |A| = O(om^{1+r/2})).
# The split: the weight chi(u/u*) on phi (1 on u/u* in [0.7, 1.4], 0 below 0.5 and above 1.6, a difference of two erf, so
# analytic), A = e^{i lam u*} int chi phi du/u (demodulated, phases taken relative to u*), S = the rest with the regularisation.
const CHIR1 = 0.6
const CHIR2 = 1.5
const CHIS = 0.03                                   # (0.018 before round 3: the artefacts then live to lam u* = 444, now 267)
"the window's edges, where chi is not 0 or 1 to 2e-17: rho within CHZ CHIS of CHIR1, CHIR2; there panels of CHW CHIS in rho"
const CHZ = Ref(10.0); const CHW = Ref(1.2)
"(chi, 1 - chi) at rho = u/u*, without cancellation"
@inline function chi2(rho::Float64)
    a = (rho - CHIR1) / CHIS; b = (rho - CHIR2) / CHIS
    (a < -6.0 || b > 6.0) && return 0.0, 1.0         # (erfc(6) = 2e-17)
    (a > 6.0 && b < -6.0) && return 1.0, 0.0
    if a < 0                                         # below the window
        c = 0.5 * (erfc(-a) - erfc(-b)); return c, 1 - c
    elseif b > 0                                     # above
        c = 0.5 * (erfc(b) - erfc(a)); return c, 1 - c
    end
    oc = 0.5 * erfc(a) + 0.5 * erfc(-b)
    1 - oc, oc
end
"u - u* on stretch `kind` (1, 2, 3 of `umapk`), without cancellation for kinds 2 and 3"
@inline function udiff(kind::Int, z::Float64, ct::Float64, om::Float64)
    if kind == 3
        R = sqrt(ct * ct + 4 * om * z * z); return 2 * z * z / (R + ct)
    end
    rt = sqrt(max(ct * ct - 4 * om * z * z, 0.0))
    kind == 2 && return -2 * z * z / (ct + rt)
    2 * z * z / (ct + rt) - ct / om
end

"""one grid panel of a turning stretch, split into (S part, A part): the A part demodulated (phase -lam (u - u*))"""
function pansumT(Q::PQ2, W::PWork, zs, Es, Cs, Ns, j0::Int, lo::Float64, hi::Float64, ct::Float64, om::Float64, sigma::Int,
                 prevR::ComplexF64, kind::Int)
    r = Q.r; lam = Q.lam; g02 = Q.g02; fixed = g02 != 0; us = ct / om
    F = W.F; K = W.K; Uu = W.U; Gw = W.GW; Vv = W.V; D2 = W.D2; CH = W.CH; OC = W.OC
    hh = (hi - lo) / 2; mid = (lo + hi) / 2
    um, gm, _, _ = umapk(kind, mid, ct, om); dm = udiff(kind, mid, ct, om)
    upm = (kind == 2 ? -1 : 1) * um * gm / mid
    sub = kind <= 2
    isg = sigma * im; h8 = NG ÷ 2
    @inbounds for g in 1:NG
        j = j0 + g; zz = zs[j]
        u, gw, _, _ = umapk(kind, zz, ct, om); d = udiff(kind, zz, ct, om)
        s = isg * u
        Pv = Cs[r+1, j]; for m in r:-1:1; Pv = muladd(Pv, s, Cs[m, j]); end
        iP = inv(Pv)
        Rq = sqrt(iP); real(Rq * conj(prevR)) < 0 && (Rq = -Rq); prevR = Rq
        v = Es[j] * Rq
        if fixed
            Nv = Ns[r, j]; for m in r-1:-1:1; Nv = muladd(Nv, s, Ns[m, j]); end
            v *= exp(g02 * s * Nv * iP)
        end
        sigma < 0 && (v = conj(v))
        c, oc = kind == 1 ? (0.0, 1.0) : chi2(1 + d / us)
        Vv[g] = v; Uu[g] = u; Gw[g] = gw; D2[g] = d; CH[g] = c; OC[g] = oc
        F[g] = v * gw
    end
    dph = fixed ? angle(Vv[h8+1] / Vv[h8]) / (zs[j0+h8+1] - zs[j0+h8]) : 0.0
    th = -lam * upm + (isfinite(dph) ? dph : 0.0)
    aa = th * hh
    comb = sub && (abs(aa) < AF || lo == 0.0)
    pS = 0.0im; pA = 0.0im
    @inbounds if comb
        tS = 0.0im; tA = 0.0im
        for g in 1:NG
            zz = zs[j0+g]
            tS = muladd(GW[g], cis(-lam * Uu[g]) * OC[g] * F[g] - Gw[g] / zz, tS)
            kind == 1 || (tA = muladd(GW[g], cis(-lam * D2[g]) * CH[g] * F[g], tA))
        end
        pS = hh * tS; pA = hh * tA
    else
        filonK!(K, W.j, aa)
        tS = 0.0im; tA = 0.0im
        for g in 1:NG
            res = kind == 1 ? Uu[g] - um : D2[g] - dm
            w = GW[g] * K[g] * cis(-lam * res - th * (zs[j0+g] - mid))
            tS = muladd(w * OC[g], F[g], tS); tA = muladd(w * CH[g], F[g], tA)
        end
        pS = hh * cis(-lam * um) * tS; pA = kind == 1 ? 0.0im : hh * cis(-lam * dm) * tA
        if sub
            ul, _, _, _ = umapk(kind, lo, ct, om); uh, _, _, _ = umapk(kind, hi, ct, om)
            pS -= kind == 2 ? log(ul / uh) : log(uh / ul)
        end
    end
    pS, pA, prevR
end

"""a grid panel of a turning stretch split into sub-panels (data interpolated, degree 15): about the peak zc (above the unit
root), where the map's curvature leaves a quadratic phase above RESMAX, and (stretch (iii)) where chi falls"""
function pansplitT(Q::PQ2, W::PWork, p::Int, zc::Float64, dz::Float64, ct::Float64, om::Float64, sigma::Int, prevR::ComplexF64, kind::Int)
    edges = Q.edges; lo, hi = edges[p], edges[p+1]; j0 = NG * (p - 1); r = Q.r; fixed = Q.g02 != 0; us = ct / om
    e = W.sube; empty!(e); push!(e, lo); push!(e, hi)
    if zc > 0
        d = max(dz / PKD[], 1e-9 * (hi - lo))      # (dz = 0 where the peak sits at the turn, c0 = 2c: the loop never ended)
        while d < pkfar(Q, zc, lo, hi)
            zc - d > lo && zc - d < hi && push!(e, zc - d); zc + d > lo && zc + d < hi && push!(e, zc + d)
            d *= 2
        end
        sort!(e)
    end
    k = 1
    while k < length(e)
        a1, b1 = e[k], e[k+1]; hk = (b1 - a1) / 2; zk = (a1 + b1) / 2
        res = Q.lam * ucurv(kind, zk, ct, om) * hk * hk / 2
        m = res > RESMAX[] ? ceil(Int, sqrt(res / RESMAX[])) : 1
        if kind == 3                                 # chi's fall, rho in CHIR2 +- 10 sigma (z^2 = rho (rho - 1) u* ct): width <= 1.2 sigma_z
            zt1 = sqrt((CHIR2 - CHZ[] * CHIS) * (CHIR2 - CHZ[] * CHIS - 1) * us * ct); zt2 = sqrt((CHIR2 + CHZ[] * CHIS) * (CHIR2 + CHZ[] * CHIS - 1) * us * ct)
            if b1 > zt1 && a1 < zt2
                zt = sqrt(CHIR2 * (CHIR2 - 1) * us * ct); sz = CHIS * us * ct * (2CHIR2 - 1) / (2 * zt)
                m = max(m, ceil(Int, (min(b1, zt2) - max(a1, zt1)) / (CHW[] * sz)) + 2)
            end
        end
        if m > 1
            for i in m-1:-1:1; insert!(e, k + 1, a1 + (b1 - a1) * i / m); end
        end
        k += m
    end
    hh0 = (hi - lo) / 2; mid0 = (lo + hi) / 2
    pS = 0.0im; pA = 0.0im
    zb = W.zb; Eb = W.Eb; Cb = W.Cb; Nb = W.Nb
    for k in 1:length(e)-1
        a1, b1 = e[k], e[k+1]
        for g in 1:NG
            zz = (a1 + b1) / 2 + (b1 - a1) / 2 * GX[g]; zb[g] = zz
            x = (zz - mid0) / hh0
            den = 0.0; le = 0.0im; hit = 0
            for m in 1:r+1; Cb[m, g] = 0; end
            fixed && (for m in 1:r; Nb[m, g] = 0; end)
            for h in 1:NG
                dd = x - GX[h]
                dd == 0 && (hit = h; break)
                w = BARYG[h] / dd; den += w; le += w * Q.LE[j0+h]
                for m in 1:r+1; Cb[m, g] += w * Q.C[m, j0+h]; end
                fixed && (for m in 1:r; Nb[m, g] += w * Q.N[m, j0+h]; end)
            end
            if hit > 0
                le = Q.LE[j0+hit]; for m in 1:r+1; Cb[m, g] = Q.C[m, j0+hit]; end
                fixed && (for m in 1:r; Nb[m, g] = Q.N[m, j0+hit]; end)
            else
                le /= den; for m in 1:r+1; Cb[m, g] /= den; end
                fixed && (for m in 1:r; Nb[m, g] /= den; end)
            end
            Eb[g] = exp(le) / zz
        end
        t1, t2, prevR = pansumT(Q, W, zb, Eb, Cb, Nb, 0, a1, b1, ct, om, sigma, prevR, kind)
        pS += t1; pA += t2
    end
    pS, pA, prevR
end

"one grid panel of a turning stretch, (S part, A part)"
function turnpanelT(Q::PQ2, W::PWork, p::Int, ct::Float64, om::Float64, sigma::Int, prevR::ComplexF64, kind::Int, zc::Float64, dzc::Float64)
    lo, hi = Q.edges[p], Q.edges[p+1]; hh = (hi - lo) / 2; us = ct / om
    split = Q.lam * max(ucurv(kind, lo, ct, om), ucurv(kind, hi, ct, om)) * hh * hh / 2 > RESMAX[]
    if kind == 3 && !split                           # chi's fall within the panel?
        rl = 1 + udiff(3, lo, ct, om) / us; rh = 1 + udiff(3, hi, ct, om) / us
        split = rh > CHIR2 - CHZ[] * CHIS && rl < CHIR2 + CHZ[] * CHIS
    end
    dist = zc < lo ? lo - zc : zc > hi ? zc - hi : 0.0
    peak = kind == 3 && zc > 0 && dzc < (hi - lo) / PKW[1] && dist < PKW[2] * (hi - lo)
    (split || peak) && return pansplitT(Q, W, p, peak ? zc : -1.0, dzc, ct, om, sigma, prevR, kind)
    pansumT(Q, W, Q.z, Q.E, Q.C, Q.N, NG * (p - 1), lo, hi, ct, om, sigma, prevR, kind)
end

"""the turn, theta in [ta, tb] (u = u_m (1 - cos th) = u* sin^2(th/2), u - u* = -u* cos^2(th/2), du/u = cot(th/2) dth),
split into (S part with the regularisation, A part demodulated); panels as `thetasum`, and of width <= 1.2 sigma_theta
where chi rises"""
function thetasumT(Q::PQ2, W::PWork, om::Float64, ct::Float64, sigma::Int, ta::Float64, tb::Float64, prevR::ComplexF64)
    tb <= ta && return 0.0im, 0.0im, prevR
    zm = ct / (2 * sqrt(om)); um = ct / (2 * om); us = ct / om; lam = Q.lam; r = Q.r; g02 = Q.g02; fixed = g02 != 0
    edges = Q.edges; np = length(edges) - 1
    Cb = W.Cb; Nb = W.Nb; F = W.F; K = W.K; Uu = W.U; Vv = W.V; D2 = W.D2; CH = W.CH; OC = W.OC
    isg = sigma * im; h8 = NG ÷ 2
    dsc = 0.05 * min(sqrt(ct / Q.mumax), sqrt(Q.Rt))
    thx = 2 * asin(sqrt(CHIR1)); sth = CHIS / (sin(thx) / 2)          # where chi rises, and its width in theta
    accS = 0.0im; accA = 0.0im; t0 = ta
    while t0 < tb - 1e-15
        cs = abs(cos(t0)); zz0 = zm * sin(t0)
        pz = clamp(searchsortedlast(edges, zz0), 1, np); wz = max(edges[pz+1] - edges[pz], dsc)
        h = min(0.3, 2 * sqrt(2 * RESMAX[] / (lam * um * max(cs, 1e-12))), 0.5 * wz / max(zm * cs, 1e-300))
        abs(t0 - thx) < CHZ[] * sth && (h = min(h, CHW[] * sth))
        (t0 < thx - CHZ[] * sth && t0 + h > thx - CHZ[] * sth) && (h = thx - CHZ[] * sth - t0)
        h = max(h, 1e-12); t1 = min(tb, t0 + h)
        hh = (t1 - t0) / 2; mid = (t0 + t1) / 2
        umid = um * (1 - cos(mid)); dmid = -us * sin((pi - mid) / 2)^2
        for g in 1:NG
            th = mid + hh * GX[g]; u = um * (1 - cos(th)); z = zm * sin(th)
            d = -us * sin((pi - th) / 2)^2
            E = interpz!(Q, z, Cb, Nb, 1)
            s = isg * u
            Pv = Cb[r+1, 1]; for m in r:-1:1; Pv = muladd(Pv, s, Cb[m, 1]); end
            iP = inv(Pv); Rq = sqrt(iP); real(Rq * conj(prevR)) < 0 && (Rq = -Rq); prevR = Rq
            v = E * Rq
            if fixed
                Nv = Nb[r, 1]; for m in r-1:-1:1; Nv = muladd(Nv, s, Nb[m, 1]); end
                v *= exp(g02 * s * Nv * iP)
            end
            sigma < 0 && (v = conj(v))
            c, oc = chi2(sin(th / 2)^2)
            Vv[g] = v; Uu[g] = u; D2[g] = d; CH[g] = c; OC[g] = oc
            F[g] = v * z * cot(th / 2)
        end
        dph = fixed ? angle(Vv[h8+1] / Vv[h8]) / (hh * (GX[h8+1] - GX[h8])) : 0.0
        th_r = -lam * um * sin(mid) + (isfinite(dph) ? dph : 0.0)
        aa = th_r * hh
        if t0 == 0.0                                 # (the first panel: (phi - 1) cot(th/2) by the Gauss rule; chi = 0 there)
            t = 0.0im
            for g in 1:NG
                th = mid + hh * GX[g]
                t = muladd(GW[g], cis(-lam * Uu[g]) * F[g] - cot(th / 2), t)
            end
            accS += hh * t
        else
            filonK!(K, W.j, aa)
            tS = 0.0im; tA = 0.0im
            for g in 1:NG
                w = GW[g] * K[g] * cis(-lam * (D2[g] - dmid) - th_r * hh * GX[g])
                tS = muladd(w * OC[g], F[g], tS); tA = muladd(w * CH[g], F[g], tA)
            end
            accS += hh * cis(-lam * umid) * tS - 2 * log(sin(t1 / 2) / sin(t0 / 2))
            accA += hh * cis(-lam * dmid) * tA
        end
        t0 = t1
    end
    accS, accA, prevR
end

"""
    psid_split(Q, L, sg, W) -> (S, A): Psi = S + e^{-i lam u*} A on the side where the parabola turns (ct = sg c0 > 0)
"""
function psid_split(Q::PQ2, L::Float64, sg::Int, W::PWork)
    om = exp(L); ct = sg * Q.c0; edges = Q.edges; np = length(edges) - 1
    zm = ct / (2 * sqrt(om)); u0 = ct / om
    pc = 0
    while pc < np && edges[pc+2] <= 0.7 * zm; pc += 1; end
    # the first panel [0, e] on each stretch, by the first-panel rule of `psid` (the geometric panels below e not summed):
    # e an edge below 1, below FPF times the radius of analyticity, below TFPZ z_m (chi constant there) and with
    # lam e^2 / ct <= TFPH (the phase of exp(-i lam u) about u = 0 and u = u* slow there)
    pf = 0
    if TFP[]
        Rft = min(0.9 * sqrt(Q.Rt), sqrt(om) / Q.mumax)
        for p in 2:np
            e = edges[p+1]
            (e < 1 && e <= FPF[] * Rft && e <= TFPZ[] * zm && Q.nul * e * e / ct <= TFPH[]) || break
            Q.fslot[p] > 0 && (pf = p)
        end
    end
    j0f = pf > 0 ? NG * (Q.fslot[pf] - 1) : 0; ef = pf > 0 ? edges[pf+1] : 0.0
    S = complex(log(u0)); A = 0.0im
    r0(sig) = prod(1 / sqrt(1 - im * sig * u0 * m) for m in Q.mu0; init = one(ComplexF64))
    prevR = one(ComplexF64)
    p1 = 1
    if 0 < pf <= pc
        t1, t2, prevR = pansumT(Q, W, Q.fz, Q.fE, Q.fC, Q.fN, j0f, 0.0, ef, ct, om, -sg, prevR, 1); S += t1; A += t2; p1 = pf + 1
    end
    for p in p1:pc                                   # (i)
        t1, t2, prevR = turnpanelT(Q, W, p, ct, om, -sg, prevR, 1, -1.0, 0.0); S += t1; A += t2
    end
    zc = pc > 0 ? edges[pc+1] : 0.0
    thc = asin(min(1.0, zc / zm))
    if zm <= edges[end]                              # the turn
        t1, t2, prevR = thetasumT(Q, W, om, ct, -sg, thc, pi - thc, prevR); S += t1; A += t2
    else
        thz = asin(edges[end] / zm)
        t1, t2, prevR = thetasumT(Q, W, om, ct, -sg, thc, thz, prevR); S += t1; A += t2
        S -= 2 * log(sin((pi - thz) / 2) / sin(thz / 2))
        t1, t2, prevR = thetasumT(Q, W, om, ct, -sg, pi - thz, pi - thc, prevR); S += t1; A += t2
    end
    prevR = r0(-sg)
    p1 = 1
    if 0 < pf <= pc
        t1, t2, prevR = pansumT(Q, W, Q.fz, Q.fE, Q.fC, Q.fN, j0f, 0.0, ef, ct, om, -sg, prevR, 2); S += t1; A += t2; p1 = pf + 1
    end
    for p in p1:pc                                   # (ii)
        t1, t2, prevR = turnpanelT(Q, W, p, ct, om, -sg, prevR, 2, -1.0, 0.0); S += t1; A += t2
    end
    zcp = -1.0; dzc = 0.0                            # (iii), with the peak above the unit root
    if Q.cpk > 0
        uc = (Q.c0 - Q.cpk) / (sg * om)
        if uc > u0
            zcp = sqrt(om * uc * uc - ct * uc); R = 2 * om * uc - ct
            dzc = 2 * Q.Rt / abs(Q.cpk - Q.c0) * R / (2 * zcp)
        end
    end
    prevR = r0(sg)
    p1 = 1
    if pf > 0 && !(zcp > 0 && zcp < 2ef)
        t1, t2, prevR = pansumT(Q, W, Q.fz, Q.fE, Q.fC, Q.fN, j0f, 0.0, ef, ct, om, sg, prevR, 3); S += t1; A += t2; p1 = pf + 1
    end
    for p in p1:np
        t1, t2, prevR = turnpanelT(Q, W, p, ct, om, sg, prevR, 3, zcp, dzc); S += t1; A += t2
    end
    S, A
end
const TFP = Ref(true); const TFPZ = Ref(0.5); const TFPH = Ref(1.0)

# ------------------------------------------------------------------ the turning side by the ray at the turn ---------
# The split of Psi at the turn u_m = u*/2, closed by the steepest-descent ray of exp(-i lam u) from the turn, u = u_m - i s
# (s >= 0), on which w = -sg (z_m^2 + om s^2) is real, so that the data of the grid in z apply at z = sqrt(z_m^2 + om s^2):
#
#   S = log u_m + int_0^{u_m} [phi - 1] du/u + E,      e^{-i lam u*} A = int_{u_m}^inf phi du/u - E,
#   E = int_{u_m}^{u_m - i inf} phi du/u = -i e^{-i lam u_m} int_0^inf e^{-lam s} psi(u_m - i s, z(s)) ds/(u_m - i s).
#
# S is the integral from 0 to the deep end of the ray and A that from the deep end to infinity, so that neither has an end
# point with a non-negligible integrand but u = 0 (S, not oscillating) and the neighbourhood of u* (A): neither carries a
# chirp, and no window is needed (that of `psid_split` leaves chirps in both, alive to lam u* = 267).  Where c0 > 0 a zero
# of D(iu, iw(u)) lies below the real axis and crosses the ray as om grows (near om = 1/2 for the case DK), where S and A
# jump; the split is therefore made only below a break L_b (`turnbreak`: below that crossing and below lam u* = THB), and
# above it S = Psi, A = 0.  S and A jump at L_b, and the rules in y split the one panel that contains its image (`yraw`,
# `yrawA_near`).  TURNOLD[] = true restores the windowed split (`psid_split`) with its rules YT and `srule`.
const TURNOLD = Ref(false)
const TZSTEP = Ref(2.0)                              # the turn's step in z, at most TZSTEP grid panels (0.5 in psid_split; the data are analytic: 2 leaves S, A to 1e-12)
const THMAX = Ref(0.5)                               # the turn's panels at most THMAX wide in theta (0.3 in psid_split)
const TEXT = Ref(true)                               # (false: no extrapolation below z_s on the turning stretches, a check)
const TFPR = Ref(true)                               # (false: the radius of `psid_split` for the first panel, a check)
const THB = 1.5                                      # no split where lam u* <= THB
const BRK_TAU = 0.3                                  # a zero of P is near the ray where |P(sc)| < BRK_TAU max(1, |sc|^r |P_r|)
const BRK_DELTA = 0.15                               # the break this far below the first L (steps of 0.1) at which one is near
const RAYTAU = 0.35                                  # the Laguerre rule on the ray only where that ratio stays above RAYTAU
const RAYFALL = 0.2                                  # (`rayE`: the integrand's largest fall a unit of lam s for the Laguerre rule)
const LAGMIN = 6.0                                   # the ray by Gauss-Laguerre where lam u_m >= LAGMIN, by Gauss-Legendre panels below
const RAYLAGM = 4.0                                  # (a fixed start: Laguerre only where lam |P/P'|/(1 + |g0^2 s N/P|) >= RAYLAGM at its nodes x <= 40)
const RAYLTOL = Ref(1e-7)                            # (a fixed start: the last two Laguerre coefficients, relative to the first value; the rule's error is about their square.  Inf: no check)
# (`rayE`: a panel whose values are all below this is not halved: the changes from node to node of numbers near the end of the range of double precision, 1e-310, are
# rounding, and the step shrank to millionths of 1/lam for a ray that is zero: 45 million panels, 34 s, no terms, c = c0 = 1.5, gamma0 = 30)
const RAYMIN = 1e-290
const RAYVAR = 10.0                                  # (a fixed start: the largest change of the log of the integrand over one of the ray's panels)
const RAYHF = 4.0                                    # (a fixed start: the ray's panels at most RAYHF/lam wide)
const RAYFIXP = Ref(true)                            # (false: the ray as before for a fixed start, a check)

"""one grid panel of a turning stretch, all to S (kind 1, with the -1 of the regularisation) or all to A (kinds 2, 3,
demodulated: the phase -lam (u - u*), no regularisation)"""
function pansumR(Q::PQ2, W::PWork, zs, Es, Cs, Ns, j0::Int, lo::Float64, hi::Float64, ct::Float64, om::Float64, sigma::Int,
                 prevR::ComplexF64, kind::Int, inref::Bool = false, xoff::Int = 0)
    r = Q.r; lam = Q.lam; g02 = Q.g02; fixed = g02 != 0
    F = W.F; K = W.K; Uu = W.U; Gw = W.GW; Vv = W.V; D2 = W.D2
    hh = (hi - lo) / 2; mid = (lo + hi) / 2
    um, gm, _, _ = umapk(kind, mid, ct, om); dm = udiff(kind, mid, ct, om)
    upm = (kind == 2 ? -1 : 1) * um * gm / mid
    isg = sigma * im; h8 = NG ÷ 2; x8 = 0.0; x9 = 0.0
    @inbounds for g in 1:NG
        j = j0 + g; zz = zs[j]
        u, gw, _, _ = umapk(kind, zz, ct, om); d = udiff(kind, zz, ct, om)
        s = isg * u
        Pv = Cs[r+1, j]; for m in r:-1:1; Pv = muladd(Pv, s, Cs[m, j]); end
        iP = inv(Pv)
        Rq = sqrt(iP); real(Rq * conj(prevR)) < 0 && (Rq = -Rq); prevR = Rq
        v = Es[j] * Rq
        if fixed
            Nv = Ns[r, j]; for m in r-1:-1:1; Nv = muladd(Nv, s, Ns[m, j]); end
            X = g02 * s * Nv * iP; v *= exp(X)
            g == h8 && (x8 = sigma * imag(X)); g == h8 + 1 && (x9 = sigma * imag(X))
        end
        sigma < 0 && (v = conj(v))
        Vv[g] = v; Uu[g] = u; Gw[g] = gw; D2[g] = d
        F[g] = v * gw
    end
    dph = fixed ? unalias(Vv[h8], Vv[h8+1], x8, x9) / (zs[j0+h8+1] - zs[j0+h8]) : 0.0
    th = -lam * upm + (isfinite(dph) ? dph : 0.0)
    aa = th * hh
    toS = kind == 1
    acc = 0.0im; te = 0.0im
    @inbounds if abs(aa) < AF || lo == 0.0 || inref
        t = 0.0im
        for g in 1:NG
            f1 = toS ? cis(-lam * Uu[g]) * F[g] - Gw[g] / zs[j0+g] : cis(-lam * D2[g]) * F[g]
            t = muladd(GW[g], f1, t)
            inref && (te = muladd(Q.xw[xoff+g], f1, te))
        end
        acc = hh * t
    else
        filonK!(K, W.j, aa)
        t = 0.0im
        for g in 1:NG
            res = toS ? Uu[g] - um : D2[g] - dm
            t = muladd(GW[g] * K[g] * cis(-lam * res - th * (zs[j0+g] - mid)), F[g], t)
        end
        acc = hh * cis(-lam * (toS ? um : dm)) * t
        if toS
            ul, _, _, _ = umapk(kind, lo, ct, om); uh, _, _, _ = umapk(kind, hi, ct, om)
            acc -= log(uh / ul)
        end
    end
    acc, prevR, te
end

"""a grid panel of a turning stretch split into sub-panels (data interpolated, degree 15): about the peak zc (above the
unit root), and where the map's curvature leaves a quadratic phase above RESMAX"""
function pansplitR(Q::PQ2, W::PWork, p::Int, zc::Float64, dz::Float64, ct::Float64, om::Float64, sigma::Int, prevR::ComplexF64, kind::Int)
    edges = Q.edges; lo, hi = edges[p], edges[p+1]; j0 = NG * (p - 1)
    e = W.sube; empty!(e); push!(e, lo); push!(e, hi)
    if zc > 0
        d = max(dz / PKD[], 1e-9 * (hi - lo))      # (dz = 0 where the peak sits at the turn, c0 = 2c: the loop never ended)
        while d < pkfar(Q, zc, lo, hi)
            zc - d > lo && zc - d < hi && push!(e, zc - d); zc + d > lo && zc + d < hi && push!(e, zc + d)
            d *= 2
        end
        sort!(e)
    end
    k = 1
    while k < length(e)
        a1, b1 = e[k], e[k+1]; hk = (b1 - a1) / 2; zk = (a1 + b1) / 2
        res = Q.lam * ucurv(kind, zk, ct, om) * hk * hk / 2
        m = res > RESMAX[] ? ceil(Int, sqrt(res / RESMAX[])) : 1
        m > 1 && (for i in m-1:-1:1; insert!(e, k + 1, a1 + (b1 - a1) * i / m); end)
        k += m
    end
    acc = 0.0im
    zb = W.zb; Eb = W.Eb; Cb = W.Cb; Nb = W.Nb
    for k in 1:length(e)-1
        a1, b1 = e[k], e[k+1]
        for g in 1:NG
            zz = (a1 + b1) / 2 + (b1 - a1) / 2 * GX[g]; zb[g] = zz
            Eb[g] = interpz!(Q, zz, Cb, Nb, g)
        end
        t1, prevR = pansumR(Q, W, zb, Eb, Cb, Nb, 0, a1, b1, ct, om, sigma, prevR, kind)
        acc += t1
    end
    acc, prevR, 0.0im
end

"one grid panel of a turning stretch (split where the map's curvature or the peak above the unit root asks for it)"
function turnpanelR(Q::PQ2, W::PWork, p::Int, ct::Float64, om::Float64, sigma::Int, prevR::ComplexF64, kind::Int, zc::Float64, dzc::Float64)
    lo, hi = Q.edges[p], Q.edges[p+1]; hh = (hi - lo) / 2
    split = Q.lam * max(ucurv(kind, lo, ct, om), ucurv(kind, hi, ct, om)) * hh * hh / 2 > RESMAX[]
    dist = zc < lo ? lo - zc : zc > hi ? zc - hi : 0.0
    peak = zc > 0 && (dzc < (hi - lo) / PKW[1] || (PKFIX[] && Q.g02 != 0)) && dist < PKW[2] * (hi - lo)
    (split || peak) && return pansplitR(Q, W, p, peak ? zc : -1.0, dzc, ct, om, sigma, prevR, kind)
    pansumR(Q, W, Q.z, Q.E, Q.C, Q.N, NG * (p - 1), lo, hi, ct, om, sigma, prevR, kind)
end

"""the turn, theta in [ta, tb] (u = u_m (1 - cos th), u - u* = -u* cos^2(th/2), du/u = cot(th/2) dth): to S (toA false,
with the -1 of the regularisation) or to A (demodulated); panels as `thetasum`"""
function thetasumR(Q::PQ2, W::PWork, om::Float64, ct::Float64, sigma::Int, ta::Float64, tb::Float64, prevR::ComplexF64, toA::Bool,
                   thp::Float64 = -1.0, dthp::Float64 = 0.0)
    tb <= ta && return 0.0im, prevR
    zm = ct / (2 * sqrt(om)); um = ct / (2 * om); us = ct / om; lam = Q.lam; r = Q.r; g02 = Q.g02; fixed = g02 != 0
    edges = Q.edges; np = length(edges) - 1
    Cb = W.Cb; Nb = W.Nb; F = W.F; K = W.K; Uu = W.U; Vv = W.V; D2 = W.D2
    isg = sigma * im; h8 = NG ÷ 2
    dsc = 0.05 * min(sqrt(ct / Q.mumax), sqrt(Q.Rt))
    acc = 0.0im; t0 = ta
    while t0 < tb - 1e-15
        # the width: the residual lam um max|cos th| (h/2)^2/2 <= RESMAX and the step in z, zm max|cos th| h, <= half the
        # grid's panel, with max |cos th| <= |cos t0| + h on the panel (a panel that starts at the turn, th = pi/2, would
        # otherwise be 0.3 wide); h <= 0.3
        cs = abs(cos(t0)); zz0 = zm * sin(t0)
        pz = clamp(searchsortedlast(edges, zz0), 1, np); wz = max(edges[pz+1] - edges[pz], dsc)
        b1 = 8 * RESMAX[] / (lam * um); b2 = TZSTEP[] * (Q.gmax >= 6 ? 0.125 : Q.gmax >= 4 ? 0.5 : 1.0) * wz / zm   # (a fixed
        # start carries a noncentral phase of order (c g0)^2/2 in the data: from |c g0| = 25 (gsub 4) one grid panel a step,
        # from 80 (gsub 6) a quarter; with two the turn left S off by 7e-6 at c g0 = 80, with a half by 6e-8)
        h = min(THMAX[], sqrt(b1 / (2 * max(cs, 1e-300))), cbrt(b1 / 2), b2 / (2 * max(cs, 1e-300)), sqrt(b2 / 2))
        if thp > 0                                   # (the peak above the unit root at thp, of width dthp: panels close in on it)
            h = min(h, max(dthp / PKD[], t0 < thp ? (thp - t0) / 2 : t0 - thp))
        end
        if fixed && TURNFIX[]                        # (a fixed start: the scale of exp(g0^2 s N/P), `turncap`)
            h = min(h, max(turncap(Q, W, um, zm, sigma, t0), TURNHMIN))
            h = min(h, max(turncap(Q, W, um, zm, sigma, min(t0 + h / 2, tb)), TURNHMIN))
        end
        h = max(h, 1e-12); t1 = min(tb, t0 + h)
        hh = (t1 - t0) / 2; mid = (t0 + t1) / 2
        umid = um * (1 - cos(mid)); dmid = -us * sin((pi - mid) / 2)^2; x8 = 0.0; x9 = 0.0
        @inbounds for g in 1:NG
            th = mid + hh * GX[g]; u = um * (1 - cos(th)); z = zm * sin(th)
            E = interpz!(Q, z, Cb, Nb, 1)
            s = isg * u
            Pv = Cb[r+1, 1]; for m in r:-1:1; Pv = muladd(Pv, s, Cb[m, 1]); end
            iP = inv(Pv); Rq = sqrt(iP); real(Rq * conj(prevR)) < 0 && (Rq = -Rq); prevR = Rq
            v = E * Rq
            if fixed
                Nv = Nb[r, 1]; for m in r-1:-1:1; Nv = muladd(Nv, s, Nb[m, 1]); end
                X = g02 * s * Nv * iP; v *= exp(X)
                g == h8 && (x8 = sigma * imag(X)); g == h8 + 1 && (x9 = sigma * imag(X))
            end
            sigma < 0 && (v = conj(v))
            Vv[g] = v; Uu[g] = u; D2[g] = -us * sin((pi - th) / 2)^2
            F[g] = v * z * cot(th / 2)
        end
        dph = fixed ? unalias(Vv[h8], Vv[h8+1], x8, x9) / (hh * (GX[h8+1] - GX[h8])) : 0.0
        th_r = -lam * um * sin(mid) + (isfinite(dph) ? dph : 0.0)
        aa = th_r * hh
        @inbounds if t0 == 0.0 && !toA                # (the first panel: (phi - 1) cot(th/2) by the Gauss rule)
            t = 0.0im
            for g in 1:NG
                t = muladd(GW[g], cis(-lam * Uu[g]) * F[g] - cot((mid + hh * GX[g]) / 2), t)
            end
            acc += hh * t
        else
            filonK!(K, W.j, aa)
            t = 0.0im
            for g in 1:NG
                res = toA ? D2[g] - dmid : Uu[g] - umid
                t = muladd(GW[g] * K[g] * cis(-lam * res - th_r * hh * GX[g]), F[g], t)
            end
            acc += toA ? hh * cis(-lam * dmid) * t : hh * cis(-lam * umid) * t - 2 * log(sin(t1 / 2) / sin(t0 / 2))
        end
        t0 = t1
    end
    acc, prevR
end

"""a fixed start's cap on the turn's step in theta at th: TURNF |P/P'|/|g0^2 s N/P| (the scale on which exp(g0^2 s N/P)
changes near a zero of P, as on the ray, `rayval`; not |P/P'| itself, which the turn's rule never needed for P^{-1/2}, and
which made the panels tiny wherever a zero of P runs close to the turn with a small start: a quadratic trend at c = 3.5,
gamma0 = 0.5, c0 = 7 took minutes a value) in u, over |du/dth| = u_m |sin th|.  (At c = 3, gamma0
= 5, c0 just below c that zero lies near the turn: the turn's panels of up to THMAX = 0.5 left S off by 2.6e-5 and the
turning table unresolved at 5e-7 (intercept, c0 = 2.75), F' - f off by 5e-4 at c0 = 2.9)"""
function turncap(Q::PQ2, W::PWork, um::Float64, zm::Float64, sigma::Int, th::Float64)
    r = Q.r; Cb = W.Cb; Nb = W.Nb
    u = um * (1 - cos(th)); z = zm * sin(th)
    E = interpz!(Q, z, Cb, Nb, 1); E == 0 && return Inf
    s = sigma * im * u
    Pv = Cb[r+1, 1]; for m in r:-1:1; Pv = muladd(Pv, s, Cb[m, 1]); end
    Pd = r * Cb[r+1, 1]; for m in r-1:-1:1; Pd = muladd(Pd, s, m * Cb[m+1, 1]); end
    Nv = Nb[r, 1]; for m in r-1:-1:1; Nv = muladd(Nv, s, Nb[m, 1]); end
    d = abs(Pv) / max(abs(Pd), 1e-300) / max(abs(Q.g02 * s * Nv / Pv), 1e-300)
    TURNF * d / max(um * abs(sin(th)), 1e-300)
end
const TURNF = 3.0
const TURNHMIN = 1e-5
const TURNFIX = Ref(true)                            # (false: the turn's panels as before for a fixed start)

"""the two halves of the turn on mirrored panels: theta = pi/2 - delta to S (from thc), pi/2 + delta to A (to pi - thc), delta in
[0, pi/2 - thc].  The nodes pi/2 -+ delta share z = z_m cos(delta), so the data are interpolated once for both halves.  The
panels are made outward from delta = 0 by the rule of `thetasumR` (whose bound |cos th| <= |cos t0| + h holds on both sides).
Returns (S half, A half, the branch of P^{-1/2} at pi/2 from the S side, the branch at pi - thc)"""
function thetasum2(Q::PQ2, W::PWork, om::Float64, ct::Float64, sigma::Int, thc::Float64, prevR::ComplexF64, thp::Float64, dthp::Float64)
    dc = pi / 2 - thc
    dc <= 0 && return 0.0im, 0.0im, prevR, prevR
    zm = ct / (2 * sqrt(om)); um = ct / (2 * om); us = ct / om; lam = Q.lam; r = Q.r; g02 = Q.g02; fixed = g02 != 0
    edges = Q.edges; np = length(edges) - 1
    F = W.F; K = W.K; Uu = W.U; Vv = W.V; D2 = W.D2
    isg = sigma * im; h8 = NG ÷ 2
    dsc = 0.05 * min(sqrt(ct / Q.mumax), sqrt(Q.Rt))
    fz = Q.gmax >= 6 ? 0.125 : Q.gmax >= 4 ? 0.5 : 1.0
    dp = thp > 0 ? abs(thp - pi / 2) : -1.0
    ed = W.ted; empty!(ed); push!(ed, 0.0); d0 = 0.0
    while d0 < dc - 1e-15
        cs = sin(d0); zz0 = zm * cos(d0)
        pz = clamp(searchsortedlast(edges, zz0), 1, np); wz = max(edges[pz+1] - edges[pz], dsc)
        b1 = 8 * RESMAX[] / (lam * um); b2 = TZSTEP[] * fz * wz / zm
        h = min(THMAX[], sqrt(b1 / (2 * max(cs, 1e-300))), cbrt(b1 / 2), b2 / (2 * max(cs, 1e-300)), sqrt(b2 / 2))
        dp > 0 && (h = min(h, max(dthp / PKD[], d0 < dp ? (dp - d0) / 2 : d0 - dp)))
        if fixed && TURNFIX[]                        # (a fixed start: the scale of exp(g0^2 s N/P) on both halves, `turncap`)
            for dd in (d0, min(d0 + h / 2, dc)), th in (pi / 2 - dd, pi / 2 + dd)
                h = min(h, max(turncap(Q, W, um, zm, sigma, th), TURNHMIN))
            end
        end
        h = max(h, 1e-12); d1 = min(dc, d0 + h); push!(ed, d1); d0 = d1
    end
    npn = length(ed) - 1
    if size(W.tC, 2) < NG * npn                     # (the buffers grow, by doubling)
        n = max(2 * size(W.tC, 2), NG * npn)
        W.tE = zeros(ComplexF64, n); W.tC = zeros(ComplexF64, r + 1, n); W.tN = zeros(ComplexF64, max(r, 1), n)
    end
    tE = W.tE; tC = W.tC; tN = W.tN
    for k in 1:npn                                   # the data at the nodes, interpolated once
        hh = (ed[k+1] - ed[k]) / 2; md = (ed[k] + ed[k+1]) / 2
        for g in 1:NG
            z = zm * cos(md + hh * GX[g]); i = NG * (k - 1) + g
            tE[i] = interpz!(Q, z, tC, tN, i) * z
        end
    end
    accS = 0.0im; accA = 0.0im; Rh = prevR
    for half in 1:2                                  # S: panels from thc up to pi/2; A: from pi/2 out to pi - thc
        toA = half == 2
        for kk in 1:npn
            k = toA ? kk : npn + 1 - kk
            hh = (ed[k+1] - ed[k]) / 2; md = (ed[k] + ed[k+1]) / 2
            mid = toA ? pi / 2 + md : pi / 2 - md; t0 = mid - hh; t1 = mid + hh
            umid = um * (1 - cos(mid)); dmid = -us * sin((pi - mid) / 2)^2; x8 = 0.0; x9 = 0.0
            @inbounds for g in 1:NG
                th = mid + hh * GX[g]; i = NG * (k - 1) + (toA ? g : NG + 1 - g)   # (the node of delta = |th - pi/2|)
                u = um * (1 - cos(th)); z = zm * sin(th)
                s = isg * u
                Pv = tC[r+1, i]; for m in r:-1:1; Pv = muladd(Pv, s, tC[m, i]); end
                iP = inv(Pv); Rq = sqrt(iP); real(Rq * conj(prevR)) < 0 && (Rq = -Rq); prevR = Rq
                v = tE[i] * Rq
                if fixed
                    Nv = tN[r, i]; for m in r-1:-1:1; Nv = muladd(Nv, s, tN[m, i]); end
                    X = g02 * s * Nv * iP; v *= exp(X)
                    g == h8 && (x8 = sigma * imag(X)); g == h8 + 1 && (x9 = sigma * imag(X))
                end
                sigma < 0 && (v = conj(v))
                Vv[g] = v; Uu[g] = u; D2[g] = -us * sin((pi - th) / 2)^2
                F[g] = v * cot(th / 2)                     # (tE holds E z)
            end
            dph = fixed ? unalias(Vv[h8], Vv[h8+1], x8, x9) / (hh * (GX[h8+1] - GX[h8])) : 0.0
            th_r = -lam * um * sin(mid) + (isfinite(dph) ? dph : 0.0)
            aa = th_r * hh
            @inbounds if !toA && t0 <= 1e-15             # (the first panel at th = 0: (phi - 1) cot(th/2) by the Gauss rule)
                t = 0.0im
                for g in 1:NG
                    t = muladd(GW[g], cis(-lam * Uu[g]) * F[g] - cot((mid + hh * GX[g]) / 2), t)
                end
                accS += hh * t
            else
                filonK!(K, W.j, aa)
                t = 0.0im
                for g in 1:NG
                    res = toA ? D2[g] - dmid : Uu[g] - umid
                    t = muladd(GW[g] * K[g] * cis(-lam * res - th_r * hh * GX[g]), F[g], t)
                end
                if toA
                    accA += hh * cis(-lam * dmid) * t
                else
                    accS += hh * cis(-lam * umid) * t - 2 * log(sin(t1 / 2) / sin(max(t0, 1e-300) / 2))
                end
            end
        end
        toA || (Rh = prevR)
    end
    accS, accA, Rh, prevR
end
const TURN2 = Ref(true)                              # the turn's halves on mirrored panels (false: one half at a time, `thetasumR`)

"""the integrand of the ray at depth s without the factor exp(-i lam u_m) exp(-lam s): psi(u_m - i s, z(s))/(u_m - i s),
the branch of P^{-1/2} continued from prevR, whether z(s) lies beyond the grid (psi = 0 there), the ratio
|P(sc)| / max(1, |sc|^r |P_r|) (small where a zero of P is near relative to |sc|) and |P/P'| (about the distance of the
nearest zero from sc)"""
function rayval(Q::PQ2, W::PWork, s::Float64, um::Float64, zm2::Float64, om::Float64, sigma::Int, prevR::ComplexF64)
    r = Q.r; g02 = Q.g02; Cb = W.Cb; Nb = W.Nb
    z = sqrt(zm2 + om * s * s)
    E = interpz!(Q, z, Cb, Nb, 1)
    E == 0 && return 0.0im, prevR, true, Inf, Inf
    sc = sigma > 0 ? complex(s, um) : complex(s, -um)       # i u, or its conjugate where the data are conjugated (sigma < 0)
    Pv = Cb[r+1, 1]; for m in r:-1:1; Pv = muladd(Pv, sc, Cb[m, 1]); end
    Pd = r * Cb[r+1, 1]; for m in r-1:-1:1; Pd = muladd(Pd, sc, m * Cb[m+1, 1]); end      # (P')
    iP = inv(Pv); Rq = sqrt(iP); real(Rq * conj(prevR)) < 0 && (Rq = -Rq)
    v = E * z * Rq
    rel = abs(Pv) / max(1.0, abs(sc)^r * abs(Cb[r+1, 1]))
    dz = abs(Pv) / max(abs(Pd), 1e-300)
    if g02 != 0
        Nv = Nb[r, 1]; for m in r-1:-1:1; Nv = muladd(Nv, sc, Nb[m, 1]); end
        X = g02 * sc * Nv * iP
        v *= exp(X)
        RAYFIXP[] && (dz /= 1 + abs(X))             # (exp(X) changes on the scale |P/P'|/(1 + |X|) near a zero of P: `rayE`)
    end
    sigma < 0 && (v = conj(v))
    v / complex(um, -s), Rq, false, rel, dz
end
const GLAG32 = let n = 32
    F = eigen(SymTridiagonal([2k - 1.0 for k in 1:n], [Float64(k) for k in 1:n-1])); (F.values, F.vectors[1, :] .^ 2)
end
"w_k L_m(x_k) for m = 30, 31, L_m the Laguerre polynomials: the last coefficients of an integrand from its values at the nodes"
const GLAGT = let (x, w) = GLAG32
    T = zeros(32, 2); for k in 1:32; a = 1.0; b = 1 - x[k]; for m in 1:30; a, b = b, ((2m + 1 - x[k]) * b - m * a) / (m + 1); end; T[k, 1] = w[k] * a; T[k, 2] = w[k] * b; end
    T
end
"""the ray: Et with E = e^{-i lam u_m} Et, Et = -i int_0^inf e^{-lam s} psi(u_m - i s) ds/(u_m - i s); sigma the sign of w on
the ray (-sg), prevR the branch of P^{-1/2} at the turn.  Gauss-Laguerre (32 points) where lam u_m >= LAGMIN and no zero of P
comes near (the ratio of `rayval` above RAYTAU); else panels of 16 Gauss-Legendre points from width min(u_m/4, 2/lam),
doubling but at most 3 |P/P'| (three times the distance of the nearest zero of P), to where the integrand is below 1e-17
of its largest"""
function rayE(Q::PQ2, W::PWork, om::Float64, ct::Float64, sigma::Int, prevR::ComplexF64)
    lam = Q.lam; um = ct / (2 * om); zm2 = ct * ct / (4 * om)
    acc = 0.0im; R0 = prevR; fixed = Q.g02 != 0; c1 = 0.0im; c2 = 0.0im
    if lam * um >= LAGMIN
        x, w = GLAG32; near = false; v1 = 0.0
        @inbounds for k in eachindex(x)
            s = x[k] / lam
            v, prevR, out, rel, dz = rayval(Q, W, s, um, zm2, om, sigma, prevR)
            out && break
            rel < RAYTAU && (near = true; break)
            # (a fixed start: nor where exp(g0^2 s N/P) changes on a scale below RAYLAGM/lam)
            RAYFIXP[] && Q.g02 != 0 && x[k] <= 40 && lam * dz < RAYLAGM && (near = true; break)
            k == 1 && (v1 = abs(v))
            # (the rule assumes the integrand smooth on the scale 1/lam: where it falls faster, by more than RAYFALL a unit of
            # lam s from the first node to the fourth, the panels instead; a fixed start far below the unit root)
            k == 4 && abs(v) < RAYFALL^(x[4] - x[1]) * v1 && (near = true; break)
            fixed && (c1 += GLAGT[k, 1] * v; c2 += GLAGT[k, 2] * v)
            acc += w[k] * v
        end
        # (a fixed start turns the integrand and makes it fall like e^{-b s^2}: the rule is taken where the integrand's last Laguerre coefficients say that
        # it converged.  Until December 2026 S and A jumped where the tests above changed the rule, by up to 0.1 for no terms, c = -0.1, gamma0 = 45,
        # c0 = 2; their sum was right, but no table of either)
        near || max(abs(c1), abs(c2)) > RAYLTOL[] * v1 || return -im * acc / lam
        acc = 0.0im; prevR = R0
    end
    a = 0.0; h = min(um / 4, 2 / lam); gmax = 0.0; smax = 40 / lam
    hmax = RAYFIXP[] && Q.g02 != 0 ? RAYHF / lam : Inf     # (a fixed start: the integrand may fall faster than e^{-lam s})
    while a < smax
        pan = 0.0im; pm = 0.0; out = false; dmin = Inf; Ra = prevR; vo = 0.0im; so = 0.0; rate = 0.0
        @inbounds for g in 1:NG
            s = a + h / 2 * (1 + GX[g])
            v, prevR, out, _, dz = rayval(Q, W, s, um, zm2, om, sigma, prevR)
            out && break
            t = exp(-lam * s) * v
            pan = muladd(GW[g], t, pan); pm = max(pm, abs(t)); dmin = min(dmin, dz)
            fixed && (g > 1 && t != 0 && vo != 0 && (rate = max(rate, abs(log(t / vo)) / (s - so))); vo = t; so = s)
        end
        if fixed && rate * h > RAYVAR && isfinite(rate) && RAYLTOL[] < Inf && pm > max(1e-17 * gmax, RAYMIN) && h > 1e-6 / lam
            h = max(min(h / 2, 0.8 * RAYVAR / rate), h / 16); hmax = h; prevR = Ra; continue        # (the panel again, narrower)
        end
        acc += h / 2 * pan; gmax = max(gmax, pm)
        (out || pm < 1e-17 * gmax) && break
        a += h; h = min(2h, max(3dmin, 0.05), hmax)
    end
    -im * acc
end

"""
    psid_ray(Q, L, sg, W, split) -> (S, A): Psi = S + e^{-i lam u*} A on the side where the parabola turns (ct = sg c0 > 0),
by the split at the turn closed by the ray (split true: below the break of the table; the leaf that ends at the break
asks for it there), else (Psi, 0)
"""
function psid_ray(Q::PQ2, L::Float64, sg::Int, W::PWork, split::Bool)
    om = exp(L); ct = sg * Q.c0; edges = Q.edges; np = length(edges) - 1; lam = Q.lam
    zm = ct / (2 * sqrt(om)); us = ct / om; um = us / 2
    pc = 0
    while pc < np && edges[pc+2] <= 0.7 * zm; pc += 1; end
    # the first panel [0, e] on each stretch, as in `psid_split` but with the radius of the turning stretches: near z = 0,
    # u = z^2/ct on (i) and |u - u*| = z^2/ct on (ii), (iii), so that a zero of P (|u| about 1/mumax) lies at |z| about
    # sqrt(ct/mumax) (`psid_split` took sqrt(om)/mumax, the radius of the parabola with c0 = 0, too small at small om)
    pf = 0
    Rft = min(0.9 * sqrt(Q.Rt), TFPR[] ? sqrt(ct / Q.mumax) : sqrt(om) / Q.mumax)
    if TFP[]
        for p in 2:np
            e = edges[p+1]
            (e < 1 && e <= FPF[] * Rft && e <= TFPZ[] * zm && Q.nul * e * e / ct <= TFPH[]) || break
            Q.fslot[p] > 0 && (pf = p)
        end
    end
    j0f = pf > 0 ? NG * (Q.fslot[pf] - 1) : 0; ef = pf > 0 ? edges[pf+1] : 0.0
    zc = pc > 0 ? edges[pc+1] : 0.0
    # without a first panel (no interpolated stretch: a fixed start with |c g0| >= 25) the panels below z_s = ZSF R are not
    # summed but their integral extrapolated from the octave above, as in `psid` (each stretch is smooth in z there); not
    # above the unit root (the peak may lie there)
    ext = false; pst = 1; gs = Q.gsub
    if TEXT[] && pf == 0 && Q.cpk == 0
        zs = ZSF[] * Rft
        while pst + 2gs <= min(pc, Q.kfin) && edges[pst+2gs] <= zs && edges[pst+2gs] < 1 && edges[pst+2gs] <= 0.02 * zm &&
              lam * edges[pst+2gs]^2 / ct <= TFPH[]
            pst += gs                                # (and far inside |z| = z_m, the branch point of u(z) on all three stretches:
        end                                          # the fit of degree 7 from [e/2, e] is off by 2e-8 at e = z_m/8)
        ext = pst >= 2
    end
    eref = edges[pst+gs]
    # above the unit root with c0 > c > 0 (sg = 1) the peak at u_c = (c0 - c)/om, of width 2 t*/|c - c0| in u, lies below
    # u*: on (i) (u_c < u_m), the turn or (ii); there z_c^2 = ct u_c - om u_c^2 and |dz/du| = |ct - 2 om u_c|/(2 z_c), in the
    # turn cos th_c = 1 - u_c/u_m and dth = du/(u_m sin th_c)
    z1 = -1.0; dz1 = 0.0; z2 = -1.0; dz2 = 0.0; thp = -1.0; dthp = 0.0
    if Q.cpk > 0
        upk = (Q.c0 - Q.cpk) / (sg * om)
        if 0 < upk < us                              # (to the grid's stretch and to the turn both: its tails reach across z_c)
            dup = 2 * Q.Rt / abs(Q.cpk - Q.c0); zpk = sqrt(max(ct * upk - om * upk * upk, 0.0))
            dzp = dup * abs(ct - 2 * om * upk) / (2 * max(zpk, 1e-300))
            upk < um ? (z1 = zpk; dz1 = dzp) : (z2 = zpk; dz2 = dzp)
            thp = acos(clamp(1 - upk / um, -1.0, 1.0)); dthp = dup / (um * max(sin(thp), 1e-300))
        end
    end
    S = complex(log(um)); A = 0.0im
    prevR = one(ComplexF64); p1 = ext ? pst : 1
    if 0 < pf <= pc && !(z1 > 0 && z1 < 2ef)
        t1, prevR = pansumR(Q, W, Q.fz, Q.fE, Q.fC, Q.fN, j0f, 0.0, ef, ct, om, -sg, prevR, 1); S += t1; p1 = pf + 1
    end
    te = 0.0im
    for p in p1:pc                                   # (i), to S
        if ext && p < pst + gs
            t1, prevR, e1 = pansumR(Q, W, Q.z, Q.E, Q.C, Q.N, NG * (p - 1), edges[p], edges[p+1], ct, om, -sg, prevR, 1, true, (p - pst) * NG); te += e1
        else
            t1, prevR = turnpanelR(Q, W, p, ct, om, -sg, prevR, 1, z1, dz1)
        end
        S += t1
    end
    ext && (S += eref / 4 * te)
    thc = asin(min(1.0, zc / zm))
    Et = 0.0im
    if zm <= edges[end] && TURN2[]                   # the turn: to pi/2 to S, the ray, beyond pi/2 to A (the halves together)
        t1, t2, Rh, prevR = thetasum2(Q, W, om, ct, -sg, thc, prevR, thp, dthp); S += t1; A += t2
        split && (Et = rayE(Q, W, om, ct, -sg, Rh))
    elseif zm <= edges[end]
        t1, prevR = thetasumR(Q, W, om, ct, -sg, thc, pi / 2, prevR, false, thp, dthp); S += t1
        split && (Et = rayE(Q, W, om, ct, -sg, prevR))
        t1, prevR = thetasumR(Q, W, om, ct, -sg, pi / 2, pi - thc, prevR, true, thp, dthp); A += t1
    else                                             # (beyond the grid phi = 0: the ray is zero)
        thz = asin(edges[end] / zm)
        t1, prevR = thetasumR(Q, W, om, ct, -sg, thc, thz, prevR, false, thp, dthp); S += t1
        S -= 2 * log(sin(pi / 4) / sin(thz / 2))
        t1, prevR = thetasumR(Q, W, om, ct, -sg, pi - thz, pi - thc, prevR, true, thp, dthp); A += t1
    end
    r0(sig) = prod(1 / sqrt(1 - im * sig * us * m) for m in Q.mu0; init = one(ComplexF64))
    prevR = r0(-sg); p1 = ext ? pst : 1
    if 0 < pf <= pc && !(z2 > 0 && z2 < 2ef)
        t1, prevR = pansumR(Q, W, Q.fz, Q.fE, Q.fC, Q.fN, j0f, 0.0, ef, ct, om, -sg, prevR, 2); A += t1; p1 = pf + 1
    end
    te = 0.0im
    for p in p1:pc                                   # (ii), to A
        if ext && p < pst + gs
            t1, prevR, e1 = pansumR(Q, W, Q.z, Q.E, Q.C, Q.N, NG * (p - 1), edges[p], edges[p+1], ct, om, -sg, prevR, 2, true, (p - pst) * NG); te += e1
        else
            t1, prevR = turnpanelR(Q, W, p, ct, om, -sg, prevR, 2, z2, dz2)
        end
        A += t1
    end
    ext && (A += eref / 4 * te)
    zcp = -1.0; dzc = 0.0                            # (iii), to A, with the peak above the unit root
    if Q.cpk > 0
        K = peakK(Q, om, sg, -ct)                    # (stretch (iii) has the monotone side's orientation: K as there)
        uc = (Q.c0 - K) / (sg * om)
        if uc > us
            zcp = sqrt(om * uc * uc - ct * uc); R = 2 * om * uc - ct
            dzc = 2 * Q.Rt / abs(K - Q.c0) * R / (2 * zcp) / pkscale(Q, W, zcp, uc, sg)
        end
    end
    prevR = r0(sg); p1 = ext ? pst : 1
    if pf > 0 && !(zcp > 0 && zcp < 2ef)
        t1, prevR = pansumR(Q, W, Q.fz, Q.fE, Q.fC, Q.fN, j0f, 0.0, ef, ct, om, sg, prevR, 3); A += t1; p1 = pf + 1
    end
    te = 0.0im
    for p in p1:np                                   # (iii), to A
        if ext && p < pst + gs
            t1, prevR, e1 = pansumR(Q, W, Q.z, Q.E, Q.C, Q.N, NG * (p - 1), edges[p], edges[p+1], ct, om, sg, prevR, 3, true, (p - pst) * NG); te += e1
        else
            t1, prevR = turnpanelR(Q, W, p, ct, om, sg, prevR, 3, zcp, dzc)
        end
        A += t1
    end
    ext && (A += eref / 4 * te)
    split || return S + cis(-lam * us) * A, 0.0im   # (at and above the break: Psi, 0)
    S + cis(-lam * um) * Et, A - cis(lam * um) * Et
end

"is a zero of P near the ray at L (|P(sc)| < BRK_TAU max(1, |sc|^r |P_r|) where the integrand is above 1e-17)?"
function raynear(Q::PQ2, L::Float64, sg::Int, W::PWork)
    om = exp(L); ct = sg * Q.c0; r = Q.r; um = ct / (2 * om); zm2 = ct * ct / (4 * om); lam = Q.lam
    sqrt(zm2) > Q.edges[end] && return false
    Cb = W.Cb; Nb = W.Nb
    if Q.g02 != 0 && r > 0 && RAYFIX[]
        # (a fixed start: exp(g0^2 s N/P) has an essential singularity at a zero of P, which revives the integrand far beyond
        # where |E z| e^{-lam s} is negligible (E carries the start's exp(g0^2 cf), at times e^-80) and as far as the
        # Laguerre rule reaches (x_32/lam = 110/lam): S and A of the split went to 1e151 and 1e233 there.  So the
        # whole reach is scanned for a zero of P near the ray and for the integrand growing above its value at the turn and above
        # one: only its size costs digits.  Against the turn alone, where it can be e^-65, the break lay so far down that what stays in
        # one piece above it kept lam u* = 262 in the table: no terms, c = -10, gamma0 = 3, c0 = 10, right values refused)
        lv0 = 0.0
        for k in 0:180
            s = 120 / lam * k / 180
            z = sqrt(zm2 + om * s * s); E = interpz!(Q, z, Cb, Nb, 1)
            E == 0 && return false
            sc = sg < 0 ? complex(s, um) : complex(s, -um)
            Pv = Cb[r+1, 1]; for m in r:-1:1; Pv = muladd(Pv, sc, Cb[m, 1]); end
            Nv = Nb[r, 1]; for m in r-1:-1:1; Nv = muladd(Nv, sc, Nb[m, 1]); end
            l0 = log(abs(E * z)) - log(abs(Pv)) / 2 - lam * s; fx = Q.g02 * sc * Nv / Pv; lv = l0 + real(fx)
            # (a zero counts where the integrand, with the start's factor at its largest in any direction, is above 1e-17)
            abs(Pv) < BRK_TAU * max(1.0, abs(sc)^r * abs(Cb[r+1, 1])) && l0 + abs(fx) > -39 && return true
            k == 0 && (lv0 = lv)
            lv > max(lv0, 0.0) + RAYGROW[] && return true
        end
        return false
    end
    for k in 0:60
        s = 40 / lam * k / 60
        z = sqrt(zm2 + om * s * s); E = interpz!(Q, z, Cb, Nb, 1)
        (E == 0 || abs(E * z) * exp(-lam * s) < 1e-17) && return false
        sc = sg < 0 ? complex(s, um) : complex(s, -um)
        Pv = Cb[r+1, 1]; for m in r:-1:1; Pv = muladd(Pv, sc, Cb[m, 1]); end
        abs(Pv) < BRK_TAU * max(1.0, abs(sc)^r * abs(Cb[r+1, 1])) && return true
    end
    false
end
const RAYGROW = Ref(3.0)
const RAYFIX = Ref(true)                             # (false: the break of a fixed start as before)
"""the break L_b of the turning side's table: the ray split below, none above.  At most log(lam ct/THB), and BRK_DELTA below
the first L, in steps of 0.1 upward from lam u* = 400, at which a zero of P comes near the ray; on the grid of the map"""
function turnbreak(Q::PQ2, sg::Int)
    ct = sg * Q.c0; lc = Q.lam * ct; W = PWork(Q.r)
    Lhi = log(lc / THB); L = log(lc / 400); Lb = Lhi
    while L < Lhi
        if raynear(Q, L, sg, W); Lb = L - BRK_DELTA; break; end
        L += 0.1
    end
    LG0 + floor((Lb - LG0) / WF) * WF
end

"""the constant K of the peak above the unit root on the monotone side, u_c = (K - a)/om on the root curve u = z^2/K: K = c
(Q.cpk) for least squares detrending, where the peak's root behaves like mu_1 = i c/z^2; with GLS detrending it is not c
(cbar = -13.5, c = 5: about 3.33, from 3.31 to 3.7 along z) and is read from the data, K = Re(i sg z^2 mu_1(z_c)) at the
peak itself (`peakroots`), by a few steps of the fixed point from K = c (the peak was refined at the wrong place: Psi off by
up to 3e-3 and the table unresolved)"""
function peakK(Q::PQ2, om::Float64, sg::Int, a::Float64)
    K = Q.cpk
    (PKGLS[] && !isempty(Q.pkok) && haskey(Q.kw, :gls) && Q.kw.gls !== nothing) || return K
    edges = Q.edges; np = length(edges) - 1
    for _ in 1:6
        uc = (Q.c0 - K) / (sg * om); z2 = om * uc * uc + a * uc
        (uc > 0 && z2 > 0) || return K
        z = sqrt(z2); z < edges[end] || return K
        p = clamp(searchsortedlast(edges, z), 1, np); Q.pkok[p] || return K
        j0 = NG * (p - 1); lo, hi = edges[p], edges[p+1]; x = (z - (lo + hi) / 2) / ((hi - lo) / 2)
        y = 0.0im; den = 0.0
        @inbounds for h in 1:NG
            dd = x - GX[h]; dd == 0 && (y = Q.pkY[j0+h]; den = 1.0; break)
            w = BARYG[h] / dd; den += w; y += w * Q.pkY[j0+h]
        end
        Kn = real(im * sg * y / den); Kn > 0 || return K
        abs(Kn - K) <= 1e-12 * K && return Kn
        K = Kn
    end
    K
end
const PKGLS = Ref(true)                              # (false: K = c with GLS too, as before)
"""the scale of the peak above the unit root with a fixed start: its noncentral factor exp(g0^2 s N/P) has an essential
singularity at the zero of P that makes the peak, 1 + |g0^2 s N/P| at its centre, times narrower than dzc (from Rt and c):
DK c = 3, gamma0 = 5 was off by 1e-5 in Psi with the peak split down to dzc/16 only, 1.5e-13 down to dzc/256.
1 without a fixed start; s = i sg u_c (the monotone side and stretch (iii))"""
function pkscale(Q::PQ2, W::PWork, z::Float64, uc::Float64, sg::Int)
    (Q.g02 == 0 || !PKFIX[]) && return 1.0
    r = Q.r; Cb = W.Cb; Nb = W.Nb
    E = interpz!(Q, z, Cb, Nb, 1); E == 0 && return 1.0
    s = sg * im * uc
    Pv = Cb[r+1, 1]; for m in r:-1:1; Pv = muladd(Pv, s, Cb[m, 1]); end
    Nv = Nb[r, 1]; for m in r-1:-1:1; Nv = muladd(Nv, s, Nb[m, 1]); end
    1 + abs(Q.g02 * s * Nv / Pv)
end
const PKFIX = Ref(true)                              # (false: a fixed start's peak as without one)

"""
    psid(Q, L, sg, W) -> (Psi, dPsi/dL) at om = sg e^L (the monotone parabola, sg c0 <= 0)

On each panel the phase of the whole integrand is linearised at the midpoint (exp(-i lam u) and the phase of the rest,
from its two middle nodes), the Filon factor taken for that linear phase and the remainder interpolated (degree 15).
Above the unit root the panels about the peak at u_c = (c0 - c)/om are split (see FINDINGS).
"""
function psid(Q::PQ2, L::Float64, sg::Int, W::PWork)
    om = exp(L); a = -sg * Q.c0
    a < 0 && return TURNOLD[] ? psid_split(Q, L, sg, W) : psid_ray(Q, L, sg, W, L < tabof(Q, sg).lb)
    edges = Q.edges
    np = length(edges) - 1
    Rf = radius(Q, om, a)
    gs = Q.gsub
    # the first panel [0, e]: e the largest edge below Rf/4, below 1 and z_m, with the phase of exp(-i lam u) below 8 there
    # (the integrand is analytic in the disk of radius Rf about 0); the panels below e are not summed
    pf = 0
    nofp = FIXC[] && Q.g02 != 0 && Q.cpk > 0          # (a fixed start above the unit root: neither, `FIXC`)
    for p in 2:np
        nofp && break
        e = edges[p+1]
        (e < 1 && e <= Q.zm && e <= FPF[] * Rf) || break
        Q.fslot[p] > 0 || continue
        um, gm, _, _ = umap0(e / 2, a, om)
        Q.nul * um * gm / (e / 2) * e / 2 <= 8 || break
        pf = p
    end
    ext = false; pstart = pf > 0 ? pf + 1 : 1
    if pf == 0                                       # (no such edge: the extrapolation from the octave below z_s, as before)
        zs = nofp ? 0.0 : ZSF[] * Rf
        # (a fixed start: also within the scale of its noncentral factor, exp(-i kappa g0^2 u) exp(g0^2 s N/P), about
        # exp(i nu u) near u = 0 with nu <= kappa g0^2 + g0^2 |N_1| (lam - 1/2 = kappa g0^2), which the radius (from the roots
        # mu_k) does not see: at |c g0| >= 80 nu is 60 to 250 times mumax, the fit of the octave was off by up to 2.5e-7 and
        # jumped where z_s passed an octave, every factor 4 in om, leaving the table at L < -21 unresolved (DT c = -40,
        # g0 = 3: 4e-8 with 4,788 evaluations))
        if FIXNU[] && Q.g02 != 0
            nu = (Q.lam - 0.5) + Q.g02 * abs(Q.N[1, 1])
            nu > Q.mumax && (zs = min(zs, ZSF[] * sqrt(om / nu^2 + a / nu)))
        end
        pstart = 1
        while pstart + 2gs <= min(np, Q.kfin) && edges[pstart+2gs] <= zs && edges[pstart+2gs] < 1; pstart += gs; end
        ext = pstart >= 2
    end
    eref = edges[pstart+gs]
    # the peak above the unit root: u_c = (c0 - c)/(sg om) > 0, of width 2 t*/|c - c0| in u (t* >= Rt)
    zc = -1.0; dzc = 0.0
    if Q.cpk > 0
        K = peakK(Q, om, sg, a)
        uc = (Q.c0 - K) / (sg * om)
        if uc > 0
            zc = sqrt(om * uc * uc + a * uc)
            dzc = 2 * Q.Rt / abs(K - Q.c0) * (2 * om * uc + a) / (2 * zc) / pkscale(Q, W, zc, uc, sg)
        end
    end
    fpk = PKFIX[] && Q.g02 != 0                      # (a fixed start: the peak split whatever its width)
    psi = 0.0im; dpsi = 0.0im; te = 0.0im; ted = 0.0im
    prevR = one(ComplexF64)
    if pf > 0
        k = Q.fslot[pf]
        t1, t2, _, _, prevR = pansum(Q, W, Q.fz, Q.fE, Q.fC, Q.fN, NG * (k - 1), 0.0, edges[pf+1], a, om, sg, prevR, false, 0)
        psi += t1; dpsi += t2
    end
    for p in pstart:np
        lo, hi = edges[p], edges[p+1]
        inref = ext && p < pstart + gs
        dist = zc < lo ? lo - zc : zc > hi ? zc - hi : 0.0
        hh = (hi - lo) / 2; rt = sqrt(a * a + om * (lo + hi)^2)
        bigres = a > 0 && Q.lam * 2 * a * a / rt^3 * hh * hh / 2 > RESMAX[]      # (the parabola s curvature, see `pansplit`)
        peak = zc > 0 && dist < PKW[2] * (hi - lo) && (dzc < (hi - lo) / PKW[1] || fpk ||
               (PKROOT[] && dzc < (hi - lo) / PKWM[] && !isempty(Q.pkok) && Q.pkok[p]))
        if !inref && (peak || bigres)
            t1, t2, prevR = pansplit(Q, W, p, peak ? zc : -1.0, dzc, a, om, sg, prevR)
            psi += t1; dpsi += t2
            continue
        end
        t1, t2, e1, e2, prevR = pansum(Q, W, Q.z, Q.E, Q.C, Q.N, NG * (p - 1), lo, hi, a, om, sg, prevR, inref, (p - pstart) * NG)
        psi += t1; dpsi += t2; te += e1; ted += e2
    end
    if ext                                           # the extrapolation to [0, e/2]
        psi += eref / 4 * te; dpsi += eref / 4 * ted
    end
    u1, _, du1, _ = umap0(1.0, a, om)
    psi + log(u1), dpsi + du1 / u1
end

include("DFPar_batch.jl")
include("DFPar_nodes.jl")

# ------------------------------------------------------------------ the lazy table in L ---------------------------
const LG0 = -45.0                                    # the table's range [LG0, LTOP]
const LTOP = 54.0                                    # beyond, Psi = -L/2 + const + A e^{-L/2}
const WB = 1.0                                       # the cells of the map have the width WB/2^DMAX (integer base edges: leaves align)
# the base intervals: wide where Psi is near its asymptotes (Psi(0) + O(om) below, -L/2 + C + O(om^-1/2) above)
const BASES = [-45.0, -21.0, -12.0, -8.0, -5.0, -2.0, 1.0, 4.0, 7.0, 12.0, 18.0, 27.0, 36.0, 45.0, 54.0]
const NB = length(BASES) - 1
const DMAX = 5
const MTF = 10                                       # points of a leaf's uniform table per Chebyshev point
const NCC = (17, 33)
"Chebyshev points of the second kind on [-1, 1] (increasing), and the matrix values -> coefficients"
function ccdata(n)
    x = [-cos(pi * k / (n - 1)) for k in 0:n-1]
    M = zeros(n, n)
    for j in 0:n-1, k in 0:n-1
        cj = (j == 0 || j == n - 1) ? 2.0 : 1.0; ck = (k == 0 || k == n - 1) ? 2.0 : 1.0
        M[j+1, k+1] = 2 / ((n - 1) * cj * ck) * cos(pi * j * (n - 1 - k) / (n - 1))
    end
    x, M
end
const CC9 = ccdata(9)
const CC17 = ccdata(17)
const CC33 = ccdata(33)
const CC65 = ccdata(65)
"the mt uniform points of [-1, 1] from the Chebyshev coefficients: mt x n"
umat(n, mt) = [cos(j * acos(clamp(2 * (i - 1) / (mt - 1) - 1, -1.0, 1.0))) for i in 1:mt, j in 0:n-1]
const UM9 = umat(9, MTF * 8 + 1)
const UM17 = umat(17, MTF * 16 + 1)
const UM33 = umat(33, MTF * 32 + 1)
const UM65 = umat(65, MTF * 64 + 1)

mutable struct LTab
    sg::Int
    built::Vector{Bool}
    map::Vector{Int32}                               # finest cell -> leaf
    lo::Vector{Float64}; w::Vector{Float64}; off::Vector{Int}; mt::Vector{Int}
    V::Vector{ComplexF64}; Dv::Vector{ComplexF64}    # the uniform tables, leaf after leaf
    nev::Int; unres::Float64
    ltop::Float64                                    # above, the asymptote fitted on [ltop - 3, ltop] (LTOP: the one-term form)
    asy::Vector{ComplexF64}                          # Psi + L/2 = sum_j asy[j+1] x^j, x = exp(-(L - ltop)/2) (empty: not fitted)
    turn::Bool                                       # the side on which the parabola turns: V, Dv hold S, S'; VA, DA, VB A, A', B
    VA::Vector{ComplexF64}; DA::Vector{ComplexF64}; VB::Vector{ComplexF64}   # (Psi = S + e^{-i lam u*} A, B = lam u* A)
    lb::Float64                                      # the break (`turnbreak`): A = 0 at and above, S and A jump there (Inf: none)
    yr::Dict{Tuple{Int,Int,Int},Any}                     # the rules in y of the turning side (`srule2`), by bucket of kappa and length
    bd::Any                                          # the grid's data for the batches (`BData`), or nothing
    ur::Vector{Float64}                              # what is left unresolved in each base interval (`unres`: the largest)
end
"the tail left in a leaf of the base interval b"
unres!(T, b::Int, u::Float64) = (T.ur[b] = max(T.ur[b], u); T.unres = max(T.unres, u); nothing)
LTab(sg, turn = false, lb = Inf) = LTab(sg, fill(false, NB), zeros(Int32, round(Int, (LTOP - LG0) / WB) * 2^DMAX), Float64[], Float64[], Int[], Int[], ComplexF64[], ComplexF64[], 0, 0.0,
                turn && TURNOLD[] ? LTOP : LTOP0[], ComplexF64[], turn, ComplexF64[], ComplexF64[], ComplexF64[], lb, Dict{Tuple{Int,Int,Int},Any}(), nothing, zeros(NB))
const LTOP0 = Ref(12.0)                                  # the first top of the table, above which Psi is fitted (see `fitasy!`)
const NASY = 10                                      # terms of the asymptotic fit (`fitasy!`)
const WF = WB / 2^DMAX

function tabof(Q::PQ2, sg::Int)
    i = sg > 0 ? 1 : 2
    if Q.tabs[i] === nothing
        turn = sg * Q.c0 > 0
        D = NODEVEC[] && !TURNOLD[] && (turn || !batchable(Q)) ? ndata(Q) : nothing      # (the data for `npsid_ray` and `npsid`)
        T = LTab(sg, turn, !turn || TURNOLD[] ? Inf : D === nothing ? turnbreak(Q, sg) : nturnbreak(Q, D, sg)); T.bd = D; Q.tabs[i] = turn && Q.g02 != 0 && !TURNOLD[] ? settle!(Q, T) : T
    end
    Q.tabs[i]::LTab
end

const BRKTOL = Ref(1e-9)                             # (`settle!`: what the leaf that ends at the break may leave unresolved; Inf: the break as `turnbreak` has it)
const BRKFIRST = Ref(1e-5)                           # (`settle!`: where the base interval of the break leaves more than this, each step must leave less than a tenth of the last)
const BRKLOW = 800.0                                 # (`settle!`: the break not below lam u* = BRKLOW)
"""the break of a fixed start's turning side settled: exp(g0^2 s N/P) grows over many orders within a few steps of L where a zero of P nears the ray,
so the scan of `turnbreak` can stop a little too high, and S and A (each, not their sum) are then no smooth functions of L just below the break.  The
base interval that holds the break is built at once; while the leaf that ends at the break leaves more than BRKTOL, the break goes down to that leaf's
lower end, and the table that leaves least in that interval is kept"""
function settle!(Q::PQ2, T::LTab)
    best = T; ub = last = Inf; Lmin = log(Q.lam * T.sg * Q.c0 / BRKLOW)
    for _ in 1:8
        LG0 < T.lb < LTOP || return best
        b = searchsortedfirst(BASES, T.lb) - 1; buildbase!(Q, T, b); T.ur[b] < ub && (best = T; ub = T.ur[b])
        T.ur[b] > BRKFIRST[] && T.ur[b] > last / 10 && return best       # (far from resolved and not gaining: the break is not what is wrong, and the law is refused)
        last = T.ur[b]
        l = T.map[round(Int, (T.lb - LG0) / WF)]; lo = T.lo[l]
        (ub <= BRKTOL[] || lo < Lmin || leafleft(Q, T, lo, T.w[l]) <= BRKTOL[]) && return best
        D = T.bd; T = LTab(T.sg, true, lo); T.bd = D
    end
    best
end
"what the leaf [lo, lo + w] of the turning side leaves unresolved at 33 points: the last three coefficients of S, A and B/10"
function leafleft(Q::PQ2, T::LTab, lo::Float64, w::Float64)
    W = T.bd isa NData ? NWork(T.bd) : PWork(Q.r); x = CC33[1]; v = Vector{ComplexF64}(undef, 33); d = similar(v); b = similar(v)
    for k in 1:33; v[k], d[k] = leafval(Q, T, lo, w, x[k], W); b[k] = Q.lam * T.sg * Q.c0 * exp(-(lo + w * (x[k] + 1) / 2)) * d[k]; end
    M = CC33[2]; max(tail3(rmul(M, v)), tail3(rmul(M, d)), tail3(rmul(M, b)) / 10)
end
"the coefficients of S, A and B on a leaf of the turning side at 65 points, from the values v and d at 33 of them"
function leaf65(Q::PQ2, T::LTab, lo::Float64, w::Float64, v::Vector{ComplexF64}, d::Vector{ComplexF64}, Ws)
    x, M = CC65; v65 = Vector{ComplexF64}(undef, 65); d65 = similar(v65); v65[1:2:65] = v; d65[1:2:65] = d; nt = length(Ws)
    if nt == 1
        for k in 2:2:64; v65[k], d65[k] = leafval(Q, T, lo, w, x[k], Ws[1]); end
    else
        Threads.@threads for ch in 1:nt
            for k in 2ch:2nt:64; v65[k], d65[k] = leafval(Q, T, lo, w, x[k], Ws[ch]); end
        end
    end
    rmul(M, v65), rmul(M, d65), rmul(M, [Q.lam * T.sg * Q.c0 * exp(-(lo + w * (x[k] + 1) / 2)) * d65[k] for k in 1:65])
end

const NOB = zeros(ComplexF64, 3)                     # (no B on the monotone side)
const TTOL = Ref(2e-12)                              # the last three Chebyshev coefficients of Psi
const TTOLD = Ref(3e-11)                             # and of dPsi/dL (whose values carry more rounding at small |om|)

"M v[sel] for a real matrix M"
function rmul(M::Matrix{Float64}, v::Vector{ComplexF64}, sel = eachindex(v))
    m, n = size(M); a = zeros(m); b = zeros(m); n4 = n - n % 4
    @inbounds for k in 1:4:n4                        # (four columns at a time)
        x1 = real(v[sel[k]]); x2 = real(v[sel[k+1]]); x3 = real(v[sel[k+2]]); x4 = real(v[sel[k+3]])
        y1 = imag(v[sel[k]]); y2 = imag(v[sel[k+1]]); y3 = imag(v[sel[k+2]]); y4 = imag(v[sel[k+3]])
        @simd ivdep for i in 1:m
            m1 = M[i, k]; m2 = M[i, k+1]; m3 = M[i, k+2]; m4 = M[i, k+3]
            a[i] = muladd(m4, x4, muladd(m3, x3, muladd(m2, x2, muladd(m1, x1, a[i]))))
            b[i] = muladd(m4, y4, muladd(m3, y3, muladd(m2, y2, muladd(m1, y1, b[i]))))
        end
    end
    @inbounds for k in n4+1:n
        x = real(v[sel[k]]); y = imag(v[sel[k]])
        @simd ivdep for i in 1:m; a[i] = muladd(M[i, k], x, a[i]); b[i] = muladd(M[i, k], y, b[i]); end
    end
    complex.(a, b)
end
"Psi and dPsi/dL at the points lo + w (x[k] + 1)/2, k in ks, into v, d"
function psipts!(v, d, Q::PQ2, T::LTab, lo, w, x, ks, Ws)
    nt = length(Ws)
    if nt == 1 || length(ks) < 4nt
        for k in ks; v[k], d[k] = psid(Q, lo + w * (x[k] + 1) / 2, T.sg, Ws[1]); end
    else
        Threads.@threads for ch in 1:nt
            for q in ch:nt:length(ks)
                k = ks[q]; v[k], d[k] = psid(Q, lo + w * (x[k] + 1) / 2, T.sg, Ws[ch])
            end
        end
    end
    T.nev += length(ks)
    nothing
end

"""build the base interval b of the table: Chebyshev at 9 points (second kind), 17, 33 (nested), then bisection"""
buildbase!(Q::PQ2, T::LTab, b::Int) = T.built[b] || buildbases!(Q, T, [b])
"""fill the bases bs of the table: the leaves of all of them level by level (a leaf's 9 points, then 8 and 16 more where
the Chebyshev tail is not small, then its halves), the values of Psi of a level spread over the threads; the leaves are
then stored base by base in the order of the serial fill, so that the table is the same on any number of threads"""
function buildbases!(Q::PQ2, T::LTab, bs::Vector{Int})
    isempty(bs) && return nothing
    batchable(Q) && !T.turn && return buildbatch!(Q, T, bs)
    nt = nthr(); Ws = T.bd isa NData ? [NWork(T.bd) for _ in 1:nt] : [PWork(Q.r) for _ in 1:nt]
    # (the turning side: v = S, d = A, and the tail of B = lam ct e^{-L} A as well)
    # (the new turning route: B, which only the density uses, to TTOLD like dPsi/dL; it is lam u* A, and where A is the
    # small remainder of cancelling oscillatory parts, 1e-13 at lam u* = 3000, its rounding is lifted above TTOL)
    ok(cv, cd, cb) = maximum(abs, cv[end-2:end]) <= TTOL[] && maximum(abs, cd[end-2:end]) <= (T.turn ? TTOL[] : TTOLD[]) &&
                     (!T.turn || maximum(abs, cb[end-2:end]) <= (TURNOLD[] ? TTOL[] : TTOLD[]))
    x33 = CC33[1]; ct = T.sg * Q.c0; sg = T.sg
    pend = Tuple{Int,Float64,Float64,Int}[]
    for (j, b) in enumerate(bs)
        lo, hi = BASES[b], BASES[b+1]
        if lo < T.lb < hi                            # (the break: S and A jump there, so no leaf straddles it)
            push!(pend, (j, lo, T.lb - lo, 1)); push!(pend, (j, T.lb, hi - T.lb, 1))
        else
            push!(pend, (j, lo, hi - lo, 0))
        end
    end
    acc = [Tuple{Float64,Float64,Int,Vector{ComplexF64},Vector{ComplexF64},Vector{ComplexF64}}[] for _ in bs]
    nev = 0
    while !isempty(pend)
        n = length(pend)
        vs = [Vector{ComplexF64}(undef, 33) for _ in 1:n]; ds = [Vector{ComplexF64}(undef, 33) for _ in 1:n]
        bbs = [zeros(ComplexF64, 33) for _ in 1:n]
        cvs = Vector{Vector{ComplexF64}}(undef, n); cds = similar(cvs); cbs = similar(cvs); ns = zeros(Int, n)
        todo = collect(1:n)
        for (ks, CC, sel, nn) in ((1:4:33, CC9, 1:4:33, 9), (3:4:31, CC17, 1:2:33, 17), (2:2:32, CC33, 1:33, 33))
            isempty(todo) && break
            tasks = [(i, k) for i in todo for k in ks]; N = length(tasks)
            if nt == 1 || N < 2nt
                for (i, k) in tasks; vs[i][k], ds[i][k] = leafval(Q, T, pend[i][2], pend[i][3], x33[k], Ws[1]); end
            else
                Threads.@threads for ch in 1:nt
                    for q in ch:nt:N
                        i, k = tasks[q]; vs[i][k], ds[i][k] = leafval(Q, T, pend[i][2], pend[i][3], x33[k], Ws[ch])
                    end
                end
            end
            nev += N
            for i in todo
                lo, w = pend[i][2], pend[i][3]
                T.turn && (for k in ks; bbs[i][k] = Q.lam * ct * exp(-(lo + w * (x33[k] + 1) / 2)) * ds[i][k]; end)
                cvs[i] = rmul(CC[2], vs[i], sel); cds[i] = rmul(CC[2], ds[i], sel); cbs[i] = T.turn ? rmul(CC[2], bbs[i], sel) : NOB; ns[i] = nn
            end
            todo = [i for i in todo if !ok(cvs[i], cds[i], cbs[i])]
        end
        next = similar(pend, 0)
        for i in 1:n
            j, lo, w, dep = pend[i]
            nw = round(Int, w / WF)                   # (the leaves' edges on the grid of the map: halves where w is a power of 2 in WF)
            if !ok(cvs[i], cds[i], cbs[i]) && dep < DMAX && nw >= 2
                h = (nw ÷ 2) * WF
                push!(next, (j, lo, h, dep + 1)); push!(next, (j, lo + h, w - h, dep + 1))
            else
                # (the turning side: above the break Psi turns with lam u*, up to about 470 below L = -4, so by up to 90 over a leaf of
                # the last depth, too much for 33 points; below it only a leaf that is nearly resolved gains by 65)
                T.turn && LEAF65[] && !ok(cvs[i], cds[i], cbs[i]) && (lo >= T.lb || max(tail3(cvs[i]), tail3(cds[i]), tail3(cbs[i]) / 10) < NEAR65[]) && ((cvs[i], cds[i], cbs[i]) = leaf65(Q, T, lo, w, vs[i], ds[i], Ws); ns[i] = 65; nev += 32)
                push!(acc[j], (lo, w, ns[i], cvs[i], cds[i], cbs[i]))
            end
        end
        pend = next
    end
    T.nev += nev
    for (j, b) in enumerate(bs)
        for (lo, w, n, cv, cd, cb) in acc[j]
            ok(cv, cd, cb) || unres!(T, b, max(maximum(abs, cv[end-2:end]), maximum(abs, cd[end-2:end]), T.turn ? maximum(abs, cb[end-2:end]) / 10 : 0.0))
            U = n == 9 ? UM9 : n == 17 ? UM17 : n == 33 ? UM33 : UM65
            push!(T.off, length(T.V)); push!(T.mt, size(U, 1))
            if T.turn
                append!(T.V, rmul(U, cv)); append!(T.Dv, rmul(U, chebder(cv) .* (2 / w)))
                append!(T.VA, rmul(U, cd)); append!(T.DA, rmul(U, chebder(cd) .* (2 / w))); append!(T.VB, rmul(U, cb))
            else
                append!(T.V, rmul(U, cv)); append!(T.Dv, rmul(U, cd))
            end
            push!(T.lo, lo); push!(T.w, w)
            lf = length(T.lo)
            c1 = round(Int, (lo - LG0) / WF) + 1; c2 = round(Int, (lo + w - LG0) / WF)
            for cidx in c1:c2; T.map[cidx] = lf; end
        end
        T.built[b] = true
    end
    nothing
end

"a leaf of the batched fill: its base (a position in bs), the interval, the depth, the points it has and its values at the 65 points"
mutable struct BLeaf
    j::Int; lo::Float64; w::Float64; dep::Int; n::Int
    v::Vector{ComplexF64}; d::Vector{ComplexF64}; cv::Vector{ComplexF64}; cd::Vector{ComplexF64}
end
BLeaf(j::Int, lo::Float64, w::Float64, dep::Int) = BLeaf(j, lo, w, dep, 0, Vector{ComplexF64}(undef, 65), Vector{ComplexF64}(undef, 65), ComplexF64[], ComplexF64[])
tail3(c::Vector{ComplexF64}) = (n = length(c); max(abs(c[n]), abs(c[n-1]), abs(c[n-2])))
const NEAR65 = Ref(1e-5)
const LEAF65 = Ref(true)                             # (false: at most 33 points a leaf, as in the fill one argument at a time)
"""the fill of `buildbases!` by batches (`psivals!`): a leaf takes 9, 17, 33 and 65 points in turn (nested), and is halved where the last
coefficients, squared by each doubling as those of an analytic function are, say that 65 will not do"""
function buildbatch!(Q::PQ2, T::LTab, bs::Vector{Int})
    T.bd === nothing && (T.bd = bdata(Q, T.sg, Val(Q.r + 1), Val(Q.r)))
    x = CC65[1]; tv = TTOL[]; td = TTOLD[]; mx = LEAF65[] ? 65 : 33
    pend = [BLeaf(j, BASES[bs[j]], BASES[bs[j]+1] - BASES[bs[j]], 0) for j in eachindex(bs)]; done = BLeaf[]
    Lt = Float64[]; gt = Int[]; vt = ComplexF64[]; dt = ComplexF64[]
    while !isempty(pend)
        empty!(Lt); empty!(gt)
        for f in pend
            for k in newpts(f.n); push!(Lt, f.lo + f.w * (x[k] + 1) / 2); push!(gt, tgroup(bs[f.j])); end
        end
        N = length(Lt); resize!(vt, N); resize!(dt, N); psivals!(vt, dt, Lt, gt, Q, T, T.bd); T.nev += N
        m = 0; next = BLeaf[]
        for f in pend
            for k in newpts(f.n); m += 1; f.v[k] = vt[m]; f.d[k] = dt[m]; end
            f.n = f.n == 0 ? 9 : 2 * f.n - 1; n = f.n; M = n == 9 ? CC9[2] : n == 17 ? CC17[2] : n == 33 ? CC33[2] : CC65[2]; sel = 1:64÷(n-1):65
            f.cv = rmul(M, f.v, sel); f.cd = rmul(M, f.d, sel); a = tail3(f.cv); b = tail3(f.cd)
            nw = round(Int, f.w / WF); split = f.dep < DMAX && nw >= 2
            if a <= tv && b <= td
                push!(done, f)
            elseif n < mx && !(split && hopeless(max(a, b * (tv / td)), n, mx, tv))
                push!(next, f)
            elseif split
                h = (nw ÷ 2) * WF; push!(next, BLeaf(f.j, f.lo, h, f.dep + 1)); push!(next, BLeaf(f.j, f.lo + h, f.w - h, f.dep + 1))
            else
                unres!(T, bs[f.j], max(a, b)); push!(done, f)
            end
        end
        pend = next
    end
    sort!(done; by = f -> (f.j, f.lo))
    for f in done
        n = f.n; U = n == 9 ? UM9 : n == 17 ? UM17 : n == 33 ? UM33 : UM65
        push!(T.off, length(T.V)); push!(T.mt, size(U, 1)); append!(T.V, rmul(U, f.cv)); append!(T.Dv, rmul(U, f.cd)); push!(T.lo, f.lo); push!(T.w, f.w)
        for c in round(Int, (f.lo - LG0) / WF)+1:round(Int, (f.lo + f.w - LG0) / WF); T.map[c] = length(T.lo); end
    end
    for b in bs; T.built[b] = true; end
    nothing
end
"the points (of 65) a leaf that has n takes next"
newpts(n::Int) = n == 0 ? (1:8:65) : n == 9 ? (5:8:61) : n == 17 ? (3:4:63) : (2:2:64)
"will the last coefficients, now a at n points, still be above tol at mx points?  (a = rho^-(n - 1): a power (mx - 1)/(n - 1); 10^2 of doubt)"
hopeless(a::Float64, n::Int, mx::Int, tol::Float64) = n >= 17 && a^((mx - 1) / (n - 1)) > 100 * tol

"""Psi and dPsi/dL (S and A on the turning side) at the point x of [-1, 1] of the leaf [lo, lo + w]; on the turning side the
ray split where the leaf lies below the break (also at its upper end, the break itself)"""
function leafval(Q::PQ2, T::LTab, lo::Float64, w::Float64, x::Float64, W::PWork)
    L = lo + w * (x + 1) / 2
    (T.turn && !TURNOLD[]) || return psid(Q, L, T.sg, W)
    psid_ray(Q, L, T.sg, W, lo + w <= T.lb * (1 + 1e-14) + 1e-12)
end
function leafval(Q::PQ2, T::LTab, lo::Float64, w::Float64, x::Float64, W::NWork)
    L = lo + w * (x + 1) / 2; D = T.bd::NData
    T.turn ? npsid_ray(W, Q, D, L, T.sg, lo + w <= T.lb * (1 + 1e-14) + 1e-12) : npsid(W, Q, D, L, T.sg)
end

"the Chebyshev coefficients of the derivative (on [-1, 1])"
function chebder(c::Vector{ComplexF64})
    n = length(c); d = zeros(ComplexF64, n)
    n >= 2 && (d[n-1] = 2 * (n - 1) * c[n])
    for k in n-2:-1:1; d[k] = (k + 2 <= n ? d[k+2] : 0.0im) + 2 * k * c[k+1]; end
    d[1] /= 2
    d
end

"""the bases that nearly every value needs, L from -5 to the first top of the table: with batches they are built together, at the first use of the
table, and the asymptote fitted; every other base is built by itself.  So the table, and every value, is the same to the last bit whatever was asked
for before and by how many threads"""
const CORE = findfirst(==(-5.0), BASES):findfirst(==(LTOP0[]), BASES)-1
tgroup(b::Int) = b in CORE ? 0 : b
"make sure that [La, Lb] is tabulated (or, above T.ltop, fitted)"
function ensure!(Q::PQ2, T::LTab, La::Float64, Lb::Float64)
    if batchable(Q) && !T.turn && !T.built[CORE[1]]
        buildbases!(Q, T, collect(CORE)); isempty(T.asy) && T.ltop < LTOP && fitasy!(Q, T)
    end
    b1 = clamp(searchsortedlast(BASES, La), 1, NB); b2 = clamp(searchsortedlast(BASES, min(Lb, T.ltop - 1e-9)), 1, NB)
    buildbases!(Q, T, [b for b in b1:b2 if !T.built[b]])
    Lb >= T.ltop && isempty(T.asy) && T.ltop < LTOP && fitasy!(Q, T)
end

"""above the table: Psi(om) = -L/2 + C + sum_j a_j om^{-j/2} (the expansion of phi in u/sqrt(om), convergent for large om),
fitted (NASY terms, least squares) on [ltop - 3, ltop]; where the fit misses Psi or dPsi/dL there by more than 1e-12 or
1e-11 the table is extended by a base interval and the fit repeated (up to LTOP, above which the one-term form is used)"""
const ASYTOL = Ref(1e-12)                            # (the fit's largest error in Psi; ten times it in dPsi/dL)
"the fit's points in L (from lo), the powers of x/xs there and their orthogonal factors, for a base interval of width w"
function asyfit(w::Float64)
    Ls = collect(range(0.0, w; length = 49)); x = [exp(-(L - w) / 2) for L in Ls]; xs = maximum(x)
    A = [(xi / xs)^j for xi in x, j in 0:NASY-1]; F = qr(A)
    (; Ls, x, xs, A, Qt = Matrix(Matrix(F.Q)'), R = UpperTriangular(F.R), DA = [(j / 2) * (xi / xs)^j for xi in x, j in 0:NASY-1])
end
const ASYFIT = Dict(w => asyfit(w) for w in unique(diff(BASES)))
function fitasy!(Q::PQ2, T::LTab)
    while true
        b = clamp(searchsortedlast(BASES, T.ltop - 1e-9), 1, NB)
        T.built[b] || buildbase!(Q, T, b)
        lo = BASES[b]; hi = BASES[b+1]; H = ASYFIT[hi-lo]; xs = H.xs
        y = [lookup(T, min(lo + l, hi - 1e-12), false) + (lo + l) / 2 for l in H.Ls]
        cf = Vector{ComplexF64}(undef, NASY); qy = rmul(H.Qt, y)
        cf .= complex.(H.R \ real.(qy), H.R \ imag.(qy))
        fy = rmul(H.A, cf); dy = rmul(H.DA, cf)
        res = maximum(i -> abs(fy[i] - y[i]), eachindex(y))
        dres = maximum(i -> abs(-0.5 - dy[i] - lookup(T, min(lo + H.Ls[i], hi - 1e-12), true)), eachindex(y))
        if (res <= ASYTOL[] && dres <= 10 * ASYTOL[]) || hi >= LTOP
            T.ltop = hi
            T.asy = [cf[j+1] / xs^j for j in 0:NASY-1]
            hi >= LTOP && !(res <= ASYTOL[] && dres <= 10 * ASYTOL[]) && (T.asy = ComplexF64[])   # (the one-term form at LTOP)
            return nothing
        end
        T.ltop = BASES[b+2]
    end
end

"(Psi or dPsi/dL) at L from the table (quintic interpolation); above LTOP the asymptote"
@inline function lookup(T::LTab, L::Float64, der::Bool)
    tb = der ? T.Dv : T.V
    if L >= T.ltop && !isempty(T.asy)
        x = exp(-(L - T.ltop) / 2); v = 0.0im; d = 0.0im; xp = 1.0
        @inbounds for j in 0:NASY-1
            v += T.asy[j+1] * xp; d += (j / 2) * T.asy[j+1] * xp; xp *= x
        end
        return der ? -0.5 - d : v - L / 2
    end
    if L >= LTOP
        nl = topleaf(T); e = T.off[nl] + T.mt[nl]
        vt = T.V[e]; dt = T.Dv[e]
        A = -2 * (dt + 0.5)                          # Psi = -L/2 + C + B e^{-L/2} near the top: A = B e^{-LTOP/2}
        ex = exp(-(L - LTOP) / 2)
        return der ? -0.5 + (dt + 0.5) * ex : vt - (L - LTOP) / 2 + A * (ex - 1)
    end
    if L < LG0                                       # (below the table: Psi(0) + O(om), from the bottom values)
        v0 = T.V[T.off[Int(T.map[1])]+1]; d0 = T.Dv[T.off[Int(T.map[1])]+1]; ex = exp(L - LG0)
        return der ? d0 * ex : v0 + d0 * (ex - 1)
    end
    interp6(T, tb, L)
end
"the quintic interpolation of the uniform table tb (one of T's arrays) at L"
@inline function interp6(T::LTab, tb::Vector{ComplexF64}, L::Float64)
    c = unsafe_trunc(Int, (L - LG0) / WF) + 1        # (LG0 <= L < LTOP: `lookup`)
    @inbounds lf = Int(T.map[c])
    @inbounds mt = T.mt[lf]
    @inbounds x = (L - T.lo[lf]) / T.w[lf] * (mt - 1) + 1
    k = clamp(unsafe_trunc(Int, x), 3, mt - 3); s = x - k
    @inbounds o = T.off[lf] + k
    @inbounds begin
        d0 = s + 2; d1 = s + 1; d2 = s; d3 = s - 1; d4 = s - 2; d5 = s - 3
        p01 = d0 * d1; p012 = p01 * d2; p0123 = p012 * d3; p01234 = p0123 * d4
        q45 = d4 * d5; q345 = d3 * q45; q2345 = d2 * q345; q12345 = d1 * q2345
        l0 = q12345 / -120; l1 = d0 * q2345 / 24; l2 = p01 * q345 / -12
        l3 = p012 * q45 / 12; l4 = p0123 * d5 / -24; l5 = p01234 / 120
        l0 * tb[o-2] + l1 * tb[o-1] + l2 * tb[o] + l3 * tb[o+1] + l4 * tb[o+2] + l5 * tb[o+3]
    end
end
topleaf(T::LTab) = Int(T.map[end])
"the turning side's chirp amplitude A (der: A' + i B, the amplitude of the chirp in dPsi/dL) at L; 0 below the table"
@inline function lookupA(T::LTab, L::Float64, der::Bool)
    (L < LG0 || L >= T.lb) && return 0.0im
    @inbounds isfinite(T.lb) && L < LTOP && T.map[floor(Int, (L - LG0) / WF) + 1] == 0 && return 0.0im   # (an unbuilt cell: see `yplan`)
    if L >= LTOP
        nl = topleaf(T); e = T.off[nl] + T.mt[nl]
        return der ? 0.0im : T.VA[e]
    end
    der ? interp6(T, T.DA, L) + im * interp6(T, T.VB, L) : interp6(T, T.VA, L)
end

# ------------------------------------------------------------------ the rule in y ----------------------------------
struct YN
    ylog::Vector{Float64}; yc::Vector{Float64}; ys::Vector{Float64}; yw::Vector{Float64}; yend::Vector{Int}; neul::Int
    eps::Float64; edges::Vector{Float64}
    # for `yfast`: the kernel times the weights, Euler's among them; the moments sum_{i <= m} k_i y_i^j (j = 0:NASY-1) and of log y_i
    kr::Vector{Float64}; ki::Vector{Float64}; mr::Matrix{Float64}; mi::Matrix{Float64}; lr::Vector{Float64}; li::Vector{Float64}
end
function YN(ylog, yc, ys, yw, yend, neul, eps, edges)
    np = length(yend); first = np - neul; b = [binomial(big(neul), j) / big(2)^neul for j in 0:neul]; n = length(ylog)
    kr = zeros(n); ki = zeros(n); mr = zeros(NASY, n + 1); mi = zeros(NASY, n + 1); lr = zeros(n + 1); li = zeros(n + 1); p = 1
    for m in 1:n
        while m > yend[p]; p += 1; end
        e = p <= first ? 1.0 : Float64(sum(b[p-first+1:end])); kr[m] = e * yw[m] * yc[m]; ki[m] = e * yw[m] * ys[m]; y = exp(ylog[m] / 2); yp = 1.0
        for j in 1:NASY; mr[j, m+1] = mr[j, m] + kr[m] * yp; mi[j, m+1] = mi[j, m] + ki[m] * yp; yp *= y; end
        lr[m+1] = lr[m] + kr[m] * ylog[m]; li[m+1] = li[m] + ki[m] * ylog[m]
    end
    YN(ylog, yc, ys, yw, yend, neul, eps, edges, kr, ki, mr, mi, lr, li)
end
function ynodes(nhalf::Int, ngy::Int, neul::Int; kmin::Int = -24, ngf::Int = 16, ngs::Int = 8, kfine::Int = -13, osub::Int = 1,
                nfh::Int = 0, ngyf::Int = ngy)
    # panels of ratio 2 below sqrt(pi): ngs points up to 2^kfine sqrt(pi) (Psi there near its asymptote), above ngf points on
    # osub panels an octave (where Psi carries the chirp of the mass beyond |q|, whose phase an octave grows like |T|); then
    # half periods of exp(i y^2) with ngy points (the first nfh with ngyf: there the chirp of the mass far beyond |q|, at |T| >>
    # |q| for c << 0, can outlast y = sqrt(pi))
    ye = Float64[]
    for k in kmin:-1
        if k >= kfine
            for i in 0:osub-1; push!(ye, sqrt(pi) * 2.0^(k + i / osub)); end
        else
            push!(ye, sqrt(pi) * 2.0^k)
        end
    end
    append!(ye, [sqrt(k * pi) for k in 1:nhalf])
    gfx, gfw = gauss(ngf); gsx, gsw = gauss(ngs); gyx, gyw = gauss(ngy); gyfx, gyfw = gauss(ngyf)
    ly = Float64[]; yc = Float64[]; ys = Float64[]; yw = Float64[]; yend = Int[]
    for p in 1:length(ye)-1
        gx, gw = ye[p+1] <= sqrt(pi) * 2.0^kfine * 1.0000001 ? (gsx, gsw) : ye[p+1] <= sqrt(pi) * 1.0000001 ? (gfx, gfw) :
                 ye[p+1] <= sqrt((nfh + 1) * pi) * 1.0000001 ? (gyfx, gyfw) : (gyx, gyw)
        hh = (ye[p+1] - ye[p]) / 2; mid = (ye[p+1] + ye[p]) / 2
        for g in eachindex(gx)
            y = mid + hh * gx[g]; push!(ly, 2 * log(y)); push!(yc, cos(y * y)); push!(ys, sin(y * y)); push!(yw, hh * gw[g])
        end
        push!(yend, length(ly))
    end
    YN(ly, yc, ys, yw, yend, neul, ye[1], ye)
end
const NHALF = 64
const YNS = [ynodes(NHALF, 10, 20; osub = 1), ynodes(NHALF, 10, 20; osub = 2, nfh = 2, ngyf = 16),
             ynodes(NHALF, 10, 20; osub = 3, nfh = 6, ngyf = 24), ynodes(NHALF, 10, 20; osub = 4, nfh = 10, ngyf = 40)]
const YN0 = YNS[1]
const YMAX = sqrt(NHALF * pi)
"the rule in y for the law: octaves split in osub = 1 (c >= -20), 2 (to -60), 3 (to -200), 4"
yrule(Q) = ybase(yrulek(Q), Q.nh)
"""the rule in y on the side where the parabola turns: the window's edges leave in S and A chirps of frequency
|1 - rho_e (1 - mu)| and |rho_e - 1| (1 - mu) in y^2, rho_e = CHIR1, CHIR2, of amplitude exp(-(CHIS lam u*)^2 / 2), so they
end at y = sqrt(8 / CHIS) / sqrt(1 - mu) (21 at x*): octaves in 8 with 32 points, half periods to y = sqrt(170 pi) = 23.1"""
const YT = ynodes(ceil(Int, 1.1 * 8 / CHIS / pi) + 20, 20, 20; osub = 8, ngf = 32, nfh = 20, ngyf = 40)
const MUS = 0.05
"""the rule in y for S where m = 4 lam ct / q^2 >= MCH (q nearer zero than x*): S's chirps, of frequency up to 1 + CHIR2 m
in y^2 and alive to y_d = sqrt(LUD / m) (CHIS lam u* = 8), take NGC points on each of their half periods; the edges of YT
merged in.  One rule a bucket [m_lo, 2 m_lo), m_lo = MCH 2^k, made at its first use"""
const MCH = 3.0
const NGC = 12
const LUD = 8 / CHIS
const YCH = Dict{Int,YN}()
const YCHLOCK = ReentrantLock()
function ychirp(k::Int)
    mlo = MCH * 2.0^k; w = 1 + CHIR2 * 2mlo; yd = sqrt(LUD / mlo)
    K = ceil(Int, w * yd^2 / pi)
    ce = [sqrt(j * pi / w) for j in 1:K]
    ye = sort!(vcat(YT.edges, ce))
    keep = trues(length(ye)); for i in 2:length(ye); ye[i] - ye[i-1] < 1e-12 * ye[i] && (keep[i] = false); end
    ye = ye[keep]
    nYT = diff(vcat(0, YT.yend))
    ly = Float64[]; yc = Float64[]; ys = Float64[]; yw = Float64[]; yend = Int[]
    G = Dict{Int,Tuple{Vector{Float64},Vector{Float64}}}()
    for p in 1:length(ye)-1
        a, b = ye[p], ye[p+1]
        n = (a >= ce[1] * (1 - 1e-12) && b <= ce[end] * (1 + 1e-12)) ? NGC : nYT[min(searchsortedlast(YT.edges, a * (1 + 1e-13)), length(nYT))]
        gx, gw = get!(() -> gauss(n), G, n)
        hh = (b - a) / 2; mid = (b + a) / 2
        for g in eachindex(gx)
            y = mid + hh * gx[g]; push!(ly, 2 * log(y)); push!(yc, cos(y * y)); push!(ys, sin(y * y)); push!(yw, hh * gw[g])
        end
        push!(yend, length(ly))
    end
    YN(ly, yc, ys, yw, yend, YT.neul, ye[1], ye)
end
"""S's tail in y by the DE rule (`ytail`)?  It takes S as smooth beyond the break's image; with c0 < 0 the start's factor is part of S and turns there until it dies out,
so with more than a few half periods of it the rule with Euler, of the length that `nhstart` sets (no terms, c = -1, gamma0 = 50, c0 = -8: F off by 3e-2)"""
sde(Q::PQ2) = Q.nc <= 8 || !YCHIRP[]
"""for m < 1 (|q| beyond |x*|) S's chirps, of frequency 1 - rho_e m < 1, outlast YT: half periods to y_d(m_lo) + 20 (m_lo =
1/2, 1/4, 1/8; the last for every m < 1/4, where their amplitude is already small at y = 60)"""
ylong(k::Int) = ynodes(ceil(Int, LUD / (2.0^-(k + 1) * pi)) + 20, 12, 20; osub = 8, ngf = 32, nfh = 20, ngyf = 40)
function srule(m::Float64)
    1 <= m < MCH && return YT
    if m < 1
        k = min(floor(Int, log2(1 / m)), 2)
        return lock(() -> get!(() -> ylong(k), YCH, -(k + 1)), YCHLOCK)
    end
    k = floor(Int, log2(m / MCH)); lock(() -> get!(() -> ychirp(k), YCH, k), YCHLOCK)
end

const YFAST = Ref(true)                              # (false: `yraw` node by node)
"""the sum over Y's nodes of exp(i s y^2) G(L): above T.ltop from the moments of the rule (G + L/2 is a polynomial in y there), below by the
quintic interpolation of `interp6`, the nodes of a leaf in one loop"""
function yfast(T::LTab, tb::Vector{ComplexF64}, lq::Float64, s::Int, der::Bool, Y::YN)
    ylog = Y.ylog; kr = Y.kr; ki = Y.ki; n = length(ylog)
    m = searchsortedlast(ylog, lq - T.ltop)          # (the nodes 1:m: L >= ltop)
    x = exp((T.ltop - lq) / 2); xp = 1.0; ar = 0.0; ai = 0.0
    @inbounds for j in 0:NASY-1
        a = (der ? -j / 2 : 1.0) * T.asy[j+1] * xp; u = Y.mr[j+1, m+1]; v = s * Y.mi[j+1, m+1]
        ar += real(a) * u - imag(a) * v; ai += real(a) * v + imag(a) * u; xp *= x
    end
    u = Y.mr[1, m+1]; v = s * Y.mi[1, m+1]
    if der; ar -= u / 2; ai -= v / 2
    else; ar -= (lq * u - Y.lr[m+1]) / 2; ai -= (lq * v - s * Y.li[m+1]) / 2; end
    m += 1
    GC.@preserve tb begin
        pt = Ptr{Float64}(pointer(tb))
        @inbounds while m <= n
            L = lq - ylog[m]; lf = Int(T.map[unsafe_trunc(Int, (L - LG0) / WF)+1]); lo = T.lo[lf]; mt = T.mt[lf]
            m2 = min(n, searchsortedlast(ylog, lq - lo, m, n, Base.Order.Forward)); m2 = max(m2, m)
            sr, si = yleaf(pt, ylog, kr, ki, lq - lo, (mt - 1) / T.w[lf], mt - 3, 2 * T.off[lf], Float64(s), m, m2); ar += sr; ai += si
            m = m2 + 1
        end
    end
    complex(ar, ai)
end
@inline ld2(p::Ptr{Float64}, o::Int) = (unsafe_load(p, o - 1), unsafe_load(p, o))
function yleaf(pt::Ptr{Float64}, ylog::Vector{Float64}, kr::Vector{Float64}, ki::Vector{Float64}, dl::Float64, sc::Float64, kmax::Int, off::Int, sg::Float64, m1::Int, m2::Int)
    ar = 0.0; ai = 0.0
    @inbounds @simd for m in m1:m2
        x = muladd(dl - ylog[m], sc, 1.0); k = min(max(unsafe_trunc(Int, x), 3), kmax); s = x - k; o = off + 2k
        d0 = s + 2; d1 = s + 1; d3 = s - 1; d4 = s - 2; d5 = s - 3
        p01 = d0 * d1; p012 = p01 * s; p0123 = p012 * d3
        q45 = d4 * d5; q345 = d3 * q45; q2345 = s * q345
        l0 = d1 * q2345 * (-1 / 120); l1 = d0 * q2345 * (1 / 24); l2 = p01 * q345 * (-1 / 12); l3 = p012 * q45 * (1 / 12); l4 = p0123 * d5 * (-1 / 24); l5 = p0123 * d4 * (1 / 120)
        a0, b0 = ld2(pt, o - 4); a1, b1 = ld2(pt, o - 2); a2, b2 = ld2(pt, o); a3, b3 = ld2(pt, o + 2); a4, b4 = ld2(pt, o + 4); a5, b5 = ld2(pt, o + 6)
        vr = muladd(l0, a0, muladd(l1, a1, muladd(l2, a2, muladd(l3, a3, muladd(l4, a4, l5 * a5)))))
        vi = muladd(l0, b0, muladd(l1, b1, muladd(l2, b2, muladd(l3, b3, muladd(l4, b4, l5 * b5)))))
        kk = sg * ki[m]
        ar = muladd(kr[m], vr, muladd(-kk, vi, ar)); ai = muladd(kr[m], vi, muladd(kk, vr, ai))
    end
    ar, ai
end
"""2 int_0^inf exp(i s y^2) G(L) dy, L = lq - 2 log y, with G = Psi (S on the turning side) or dPsi/dL (isA false) or the
chirp amplitude A or A' + i B (isA true); the first panel [0, eps] from G's behaviour at large L.  G may jump at y = yb (the
image of the turning table's break): the panel that contains yb is then taken in two"""
function yraw(T::LTab, lq::Float64, s::Int, der::Bool, isA::Bool, Y::YN, yb::Float64 = Inf)
    Le = lq - 2 * log(Y.eps)
    acc = if isA
        Le >= LA1 ? Y.eps * lookupA(T, Le, der) : apanel(T, lq, Le, der)
    else
        de = lookup(T, Le, true)                     # Psi = Psi(L_eps) + log(y/eps) (+ O(y)), dPsi/dL = -1/2 + (dPsi(L_eps) + 1/2) y/eps
        der ? Y.eps * (-0.5 + (de + 0.5) / 2) : Y.eps * (lookup(T, Le, false) - 1 + (de + 0.5))
    end
    if YFAST[] && !isA && !(Y.eps < yb < Y.edges[end]) && !isempty(T.asy) && lq - Y.ylog[end] > LG0
        return 2 * (acc + yfast(T, der ? T.Dv : T.V, lq, s, der, Y))
    end
    np = length(Y.yend); neul = Y.neul; first = np - neul
    ebuf = Vector{ComplexF64}(undef, neul + 1); k0 = 1
    ylog = Y.ylog; yc = Y.yc; ys = Y.ys; yw = Y.yw
    pb = Y.eps < yb < Y.edges[end] ? searchsortedlast(Y.edges, yb) : 0        # (the panel [edges[pb], edges[pb+1]] holds yb)
    pb > 0 && Y.edges[pb] == yb && (pb = 0)
    @inbounds for p in 1:np
        if isA && p < pb                             # (A = 0 below the break's image: nothing to add)
        elseif p == pb
            n = Y.yend[p] - k0 + 1
            acc += ypanel(T, lq, s, der, isA, Y.edges[p], yb, n) + ypanel(T, lq, s, der, isA, yb, Y.edges[p+1], n)
        elseif isA
            for m in k0:Y.yend[p]; acc += yw[m] * complex(yc[m], s * ys[m]) * lookupA(T, lq - ylog[m], der); end
        else
            for m in k0:Y.yend[p]; acc += yw[m] * complex(yc[m], s * ys[m]) * lookup(T, lq - ylog[m], der); end
        end
        k0 = Y.yend[p] + 1
        p >= first && (ebuf[p-first+1] = acc)
    end
    for m in neul:-1:1, k in 1:m; @inbounds ebuf[k] = (ebuf[k] + ebuf[k+1]) / 2; end
    2 * ebuf[1]
end

"the Gauss rule of n points on [a, b] for int exp(i s y^2) G dy, G = Psi or A as in `yraw` (a panel taken in two)"
function ypanel(T::LTab, lq::Float64, s::Real, der::Bool, isA::Bool, a::Float64, b::Float64, n::Int)
    gx, gw = gaussn(n); hh = (b - a) / 2; mid = (a + b) / 2; acc = 0.0im
    @inbounds for g in 1:n
        y = mid + hh * gx[g]; L = lq - 2 * log(y)
        acc += hh * gw[g] * cis(s * y * y) * (isA ? lookupA(T, L, der) : lookup(T, L, der))
    end
    acc
end
const GAUSSN = Dict(n => gauss(n) for n in (8, 10, 12, 16, 20, 24, 32, 40))
gaussn(n::Int) = haskey(GAUSSN, n) ? GAUSSN[n] : gauss(n)

"""int_0^eps A dy (L = lq - 2 log y) when L_eps = Le is below LA1, where A is not yet at its limit (|mu| small, so that
q_eff = |q| sqrt|mu| is tiny: near x*): exp(i y^2) = 1 there; A taken as constant above LA1, by Gauss in L below"""
const LA1 = 24.0
const GA8 = gauss(8)
function apanel(T::LTab, lq::Float64, Le::Float64, der::Bool)
    y1 = exp((lq - LA1) / 2)
    acc = y1 * lookupA(T, LA1, der)
    Lu = min(LA1, T.lb); Lu <= Le && return acc      # (A = 0 at and above the break)
    gx, gw = GA8; np = ceil(Int, Lu - Le); h = (Lu - Le) / np; s = zero(ComplexF64)
    @inbounds for p in 1:np, g in eachindex(gx)
        L = Le + h * (p - 0.5 + gx[g] / 2)
        s += gw[g] * exp(-L / 2) * lookupA(T, L, der)
    end
    acc + exp(lq / 2) / 2 * (h / 2) * s
end

"""J_A = 2 int_0^inf exp(i mu y^2) A(lq - 2 log y) dy for |mu| < MUS (near x*, where the rule in y' = sqrt|mu| y would
put A's chirps, which end at y = sqrt(8 / CHIS), at y' of order sqrt|mu|, below its fine octaves): the rule Y in y itself up
to its last edge Y1, beyond in y' (A smooth there), by Gauss in L up to the first edge of the rule above sqrt|mu| Y1 and then
by the rule (with its Euler acceleration)"""
function yrawA_near(T::LTab, lq::Float64, mu::Float64, der::Bool, Y::YN)
    Le = lq - 2 * log(Y.eps)
    acc = Le >= LA1 ? Y.eps * lookupA(T, Le, der) : apanel(T, lq, Le, der)
    ylog = Y.ylog; yw = Y.yw; yc = Y.yc; ys = Y.ys
    np = length(Y.yend); neul = Y.neul; first = np - neul
    # (A = 0 above the break T.lb, and jumps there: the panels that hold its images in y and in y' are taken in two)
    yb = exp((lq - T.lb) / 2); pb = Y.eps < yb < Y.edges[end] ? searchsortedlast(Y.edges, yb) : 0
    pb > 0 && Y.edges[pb] == yb && (pb = 0)
    k0 = 1
    @inbounds for p in 1:np
        if p < pb                                    # (A = 0 below the break's image)
        elseif p == pb
            n = Y.yend[p] - k0 + 1
            acc += ypanel(T, lq, mu, der, true, Y.edges[p], yb, n) + ypanel(T, lq, mu, der, true, yb, Y.edges[p+1], n)
        else
            for m in k0:Y.yend[p]; acc += yw[m] * cis(mu * exp(ylog[m])) * lookupA(T, lq - ylog[m], der); end
        end
        k0 = Y.yend[p] + 1
    end
    Y1 = Y.edges[end]; L1 = lq - 2 * log(Y1)
    amu = max(abs(mu), 1e-300); smu = mu >= 0 ? 1 : -1; lqe = lq + log(amu)
    j = min(searchsortedfirst(Y.edges, sqrt(amu) * Y1), first)        # edges[j] >= sqrt|mu| Y1
    Llo = max(lqe - 2 * log(Y.edges[j]), LG0); Lu = min(L1, T.lb)
    if Llo < Lu                                                         # y in [Y1, edges[j] / sqrt|mu|]: dy = -(y/2) dL
        gx, gw = GA8; npl = ceil(Int, Lu - Llo); h = (Lu - Llo) / npl; s = zero(ComplexF64)
        @inbounds for p in 1:npl, g in eachindex(gx)
            L = Llo + h * (p - 0.5 + gx[g] / 2)
            s += gw[g] * cis(mu * exp(lq - L)) * exp((lq - L) / 2) * lookupA(T, L, der)
        end
        acc += h / 4 * s
    end
    ebuf = Vector{ComplexF64}(undef, neul + 1); a2 = zero(ComplexF64)
    k0 = j == 1 ? 1 : Y.yend[j-1] + 1
    ybe = exp((lqe - T.lb) / 2); pbe = ybe < Y.edges[end] ? searchsortedlast(Y.edges, ybe) : 0
    (pbe > 0 && Y.edges[pbe] == ybe) && (pbe = 0)
    @inbounds for p in j:np
        if p == pbe
            n = Y.yend[p] - k0 + 1
            a2 += ypanel(T, lqe, smu, der, true, Y.edges[p], ybe, n) + ypanel(T, lqe, smu, der, true, ybe, Y.edges[p+1], n)
        else
            for m in k0:Y.yend[p]; a2 += yw[m] * complex(yc[m], smu * ys[m]) * lookupA(T, lqe - ylog[m], der); end
        end
        k0 = Y.yend[p] + 1
        p >= first && (ebuf[p-first+1] = a2)
    end
    for m in neul:-1:1, k in 1:m; @inbounds ebuf[k] = (ebuf[k] + ebuf[k+1]) / 2; end
    2 * acc + 2 * ebuf[1] / sqrt(amu)
end

"""does A turn along the DE tail of its rule in y (from x0 = Y_h^2, `yheadtail`) by more than ADEPH a unit of x?  The rule
of Ooura and Mori for int f e^{i s x} dx assumes f smooth on the scale of the period; with a fixed start far below the unit
root A keeps a phase of about one radian a unit of x there (DK c = -60, gamma0 = 2, c0 = 5: F off by up to 2.2e-5, the
density right), and the rule with Euler's transformation is taken instead.  (A below 1e-14 there: no matter.)"""
function aosc(T::LTab, lqe::Float64, Y::YN, ybe::Float64)
    ph = clamp(searchsortedfirst(Y.edges, max(ybe * (1 + 1e-12), sqrt(pi) * (1 - 1e-12))) - 1, 1, length(Y.yend))
    x0 = Y.edges[ph+1]^2
    a0 = lookupA(T, lqe - log(x0), false); a1 = lookupA(T, lqe - log(x0 + 0.5), false)
    abs(a0) > 1e-14 && abs(a1) > 0 && abs(angle(a1 / a0)) > 0.5 * ADEPH[]
end
const ADEPH = Ref(0.5)                            # (Inf: the DE tail for A always, as before)
const APAIR = Ref(true)                           # (false: A's part whatever S's rule, as before; see `yint`)
"""A's part by Gauss panels in y instead of the DE tail or the rule with Euler where A dies out within APANF times the end
of its rule (`apanok`).  Far below the unit root with a large fixed start (no deterministic terms, gamma0 = 5, c = -150
and -300, c0 = 7) A turns fast just past its break and then falls like e^{-b y^2} (from 0.4 at y = 4.5 to 6e-3 at the
rule's end, 14.2, and 1e-14 at y = 40): the Euler tail and the DE tail, which assume the chirp times a slowly varying
amplitude, were off by 1e-3 and 7e-2 in J_A (F off by up to 6e-4 and 3e-3, below 0 and not monotone), the table itself
right to 1e-12"""
const APAN = Ref(true)
const ANEG = 1e-14                                   # (until January 2027 the test below was run there too, on rounding: 1,000 arguments of an intercept, c = c0 = -10, gamma0 = 2, took 8 times as long)
const APANF = 4.0
"""A's part by panels (`apanels`)?  With a fixed start only (A of a zero or stationary start falls like a power of y,
y^{-(2+r)}, and never dies out: as before), where its break's image lies well inside the rule and, with the table built
down to APANF times the rule's end, |A| at 9 points on [3, 4] times the end is below 1e-12 of its largest at 16 points
geometric from the break's image to the end (A may die within the first of 17 even ones: DK, gamma0 = 5, c = -300 near
x*; the table's rounding, about 1e-14 there, sets the floor)"""
function apanok(Q::PQ2, T::LTab, lqe::Float64, Y::YN, ybe::Float64, hi::Float64)
    (APAN[] && Q.g02 != 0 && Y.eps < ybe < 0.9 * Y.edges[end]) || return false
    ye = Y.edges[end]
    ensure!(Q, T, lqe - 2 * log(ye) - 1e-9, hi)
    amax = 0.0
    for k in 1:16; amax = max(amax, abs(lookupA(T, lqe - 2 * log(ybe * (ye / ybe)^(k / 16)), false))); end
    amax > ANEG || return false                      # (A negligible from its break on: any rule will do, and the one with Euler reads the table least)
    ensure!(Q, T, lqe - 2 * log(APANF * ye) - 1e-9, hi)
    for k in 0:8; abs(lookupA(T, lqe - 2 * log(ye * (3 + k / 8)), false)) > 1e-12 * amax && return false; end
    true
end
"""near x* (mode 1, |mu| < MUS): A's part by panels in y (`apanels` with the chirp e^{i mu y^2}) where A dies out, the
returned end of the panels' reach (0: not, `yrawA_near2` as before).  As `apanok` in the variable y' = sqrt|mu| y of mode 2:
a fixed start only, the break's image inside the rule's reach mapped to y, y_E = Y_E/sqrt(max|mu|, 1e-4), the table built
down to 4 y_E and |A| at 9 points on [3, 4] y_E below 1e-12 of its largest at 16 points geometric from y_b to y_E.  (No deterministic
terms, gamma0 = 5, c = -300, c0 = 7: F above 1 by 4e-5 and not monotone by 8e-5 near x* = -19.1, where A dies out past its
break as it does away from x*)"""
function apanok1(Q::PQ2, T::LTab, lq::Float64, mu::Float64, Y::YN, yb::Float64, hi::Float64)
    APAN[] && Q.g02 != 0 || return 0.0
    ye = Y.edges[end] / sqrt(max(abs(mu), 1e-4))
    Y.eps < yb < 0.9 * ye || return 0.0
    ensure!(Q, T, lq - 2 * log(APANF * ye) - 1e-9, hi)
    amax = 0.0
    for k in 1:16; amax = max(amax, abs(lookupA(T, lq - 2 * log(yb * (ye / yb)^(k / 16)), false))); end
    amax > 0 || return 0.0
    for k in 0:8; abs(lookupA(T, lq - 2 * log(ye * (3 + k / 8)), false)) > 1e-12 * amax && return 0.0; end
    APANF * ye
end
"""2 int_{ya}^{yz} e^{i s y^2} A(lq - 2 log y) dy (A' + i B with der) by Gauss panels of 16 points, each at most a quarter
of the chirp's half period (pi/(4 |s| y)) and a quarter of the table's leaf at its start wide; stops once |A| has stayed below 1e-12 of
its largest for three panels (beyond, A falls like e^{-b y^2})"""
function apanels(T::LTab, lq::Float64, s::Real, der::Bool, ya::Float64, yz::Float64)
    gx, gw = GAUSSN[16]; acc = 0.0im; amax = 0.0; nq = 0; a = ya
    while a < yz
        L = lq - 2 * log(a); c = floor(Int, (L - LG0) / WF) + 1
        wl = (LG0 <= L < LTOP && T.map[c] != 0) ? T.w[Int(T.map[c])] : 1.0
        h = min(pi / (4 * abs(s) * max(a, 1.0)), a * wl / 4, yz - a); hh = h / 2; mid = a + hh
        t = 0.0im; pm = 0.0
        @inbounds for g in eachindex(gx)
            y = mid + hh * gx[g]; v = lookupA(T, lq - 2 * log(y), der)
            t += gw[g] * cis(s * y * y) * v; pm = max(pm, abs(v))
        end
        acc += hh * t; amax = max(amax, pm)
        nq = pm < 1e-12 * amax ? nq + 1 : 0
        nq >= 3 && break
        a += h
    end
    2 * acc
end

"""the integral over y of exp(i sg y^2) times Psi (or dPsi/dL) at L = 2 log(|q|/2) - 2 log y, as Im(e^{-i sg pi/4} ...)/pi^1.5.
On the side where the parabola turns, Psi = S + e^{-i lam u*} A with lam u* = (4 lam ct/q^2) y^2: the chirp term has the
kernel exp(i mu y^2), mu = sg - 4 lam ct/q^2, and is taken by the same rule in y' = sqrt|mu| y (q_eff = |q| sqrt|mu|), times
|mu|^{-1/2} (|mu| at least 1e-12: the chirp term is continuous in mu, of modulus of continuity |mu|^{(1+r)/2})"""
function yint(Q::PQ2, q::Float64, sg::Int, der::Bool, Yin::Union{YN,Nothing} = nothing)
    T, lq, mode, Y, YS, mu, lqe, lo, hi = yplan(Q, q, sg, Yin)
    ensure!(Q, T, lo, hi)
    yb = exp((lq - T.lb) / 2)                        # (the image of the break in y; 0 where there is none)
    J = if mode == 0
        yraw(T, lq, sg, der, false, Y)
    elseif mode == 1 && T.turn && !TURNOLD[] && YDE[]
        yz1 = apanok1(Q, T, lq, mu, Y, yb, hi)        # (near x*, A dies out: by panels in y as well, `apanok1`)
        (sde(Q) && yb < 0.9 * YS.edges[end] ? yheadtail(T, lq, sg, der, false, YS, yb) : yraw(T, lq, sg, der, false, YS, yb)) +
            (yz1 > 0 ? apanels(T, lq, mu, der, yb, yz1) : yrawA_near2(T, lq, mu, der, Y))
    elseif mode == 1
        yraw(T, lq, sg, der, false, YS, yb) + yrawA_near(T, lq, mu, der, Y)
    elseif T.turn && !TURNOLD[] && YDE[] && APAIR[] && yb >= YS.edges[end]
        # (S's rule ends before the break's image (`nhfor`): it integrates S = Psi as if there were no break, and A, which
        # is zero up to the break, is left out with it.  A's own rule, sized by its image sqrt|mu| y_b, may reach the
        # break where S's does not (|mu| < 1): then A's part was added without S's jump that cancels it, F off by up to
        # 1.4e-5 at DK c = 0, c0 = 15 near its 1e-4 point)
        yraw(T, lq, sg, der, false, YS, yb)
    elseif T.turn && !TURNOLD[] && YDE[]               # (where the break's image lies past the rule, the rule with Euler)
        ybe = exp((lqe - T.lb) / 2); se = mu >= 0 ? 1 : -1
        apn = apanok(Q, T, lqe, Y, ybe, hi)              # (A dies out: by panels)
        ade = !apn && ybe < 0.9 * Y.edges[end] && !aosc(T, lqe, Y, ybe)
        ade || apn || ensure!(Q, T, lqe - Y.ylog[end] - 1e-9, hi)  # (the rule with Euler reads A further down in L)
        (sde(Q) && yb < 0.9 * YS.edges[end] ? yheadtail(T, lq, sg, der, false, YS, yb) : yraw(T, lq, sg, der, false, YS, yb)) +
            (ade ? yheadtail(T, lqe, se, der, true, Y, ybe) : apn ? apanels(T, lqe, se, der, ybe, APANF * Y.edges[end]) :
             yraw(T, lqe, se, der, true, Y, ybe)) / sqrt(abs(mu))
    else
        yraw(T, lq, sg, der, false, YS, yb) + yraw(T, lqe, mu >= 0 ? 1 : -1, der, true, Y, exp((lqe - T.lb) / 2)) / sqrt(abs(mu))
    end
    imag(cis(-sg * pi / 4) * J) / pi^1.5
end
"""the table, the rules and the range of L that the value at q needs: mode 0 (the monotone side), 1 (the turning side
near x*, |mu| < MUS), 2 (the turning side elsewhere)"""
function yplan(Q::PQ2, q::Float64, sg::Int, Yin::Union{YN,Nothing})
    T = tabof(Q, sg)
    lq = 2 * log(abs(q) / 2)
    if T.turn && !TURNOLD[]                          # (the ray split: the rules of the monotone side, `trules`)
        ct = sg * Q.c0; kap = 4 * Q.lam * ct / q^2; mu = sg - kap; k = yrulek(Q)
        yb = exp((lq - T.lb) / 2)
        if abs(mu) < MUS
            # (near x*: `yrawA_near` reaches L = lq + log|mu| - 2 log Y_1; below, A ~ om^(1 + r/2) is negligible (unbuilt
            # cells of the table give A = 0), so the table is not built to LG0 as on the old route)
            Y = Yin === nothing ? ybase(k, max(Q.nh, nhfor(yb))) : Yin
            lo = max(LG0, min(lq - Y.ylog[end], lq + log(max(abs(mu), 1e-12)) - 2 * log(Y.edges[end]))) - 1e-9
            return (T, lq, 1, Y, Yin === nothing ? ychirp(Q, T, q, Y, -99) : Yin, mu, 0.0, lo, max(lq - 2 * log(Y.eps), LA1))
        end
        lqe = lq + log(abs(mu))
        Y = Yin === nothing ? ybase(k, max(Q.nh, nhfor(sqrt(abs(mu)) * yb))) : Yin
        YS = Yin === nothing ? ychirp(Q, T, q, srule2(Q, T, k, kap, mu, max(Q.nh, nhfor(yb))), floor(Int, log2(kap))) : Yin
        lo = min(lq - YS.ylog[end], lqe - Y.ylog[end]) - 1e-9
        if YDE[]                                     # (the head to Y_h, the DE tail's nodes to x = Y_h^2 + 124)
            ybe = sqrt(abs(mu)) * yb
            yhS = YS.edges[clamp(searchsortedfirst(YS.edges, max(yb, sqrt(pi))), 1, length(YS.edges))]
            yhA = Y.edges[clamp(searchsortedfirst(Y.edges, max(ybe, sqrt(pi))), 1, length(Y.edges))]
            loS = sde(Q) && yb < 0.9 * YS.edges[end] ? lq - log(yhS^2 + 130) : lq - YS.ylog[end]
            loA = ybe < 0.9 * Y.edges[end] ? lqe - log(yhA^2 + 130) : lqe - Y.ylog[end]
            lo = min(loS, loA) - 1e-9
        end
        return (T, lq, 2, Y, YS, mu, lqe, lo, max(max(lq, lqe) - 2 * log(Y.eps), LA1))
    end
    if T.turn
        Y = Yin === nothing ? YT : Yin
        ct = sg * Q.c0; mu = sg - 4 * Q.lam * ct / q^2
        abs(mu) < MUS && return (T, lq, 1, Y, Y, mu, 0.0, LG0, max(lq - 2 * log(Y.eps), LA1))
        lqe = lq + log(abs(mu))
        YS = Yin === nothing ? srule(4 * Q.lam * ct / q^2) : Yin
        return (T, lq, 2, Y, YS, mu, lqe, min(lq - YS.ylog[end], lqe - Y.ylog[end]) - 1e-9, max(max(lq, lqe) - 2 * log(Y.eps), LA1))
    end
    Y = Yin === nothing ? ychirp(Q, T, q, yrule(Q), -100) : Yin
    (T, lq, 0, Y, Y, 0.0, 0.0, lq - Y.ylog[end] - 1e-9, lq - 2 * log(Y.eps))
end

# ------------------------------------------------------------------ the tail of the rule in y by the DE rule -------
# The turning side's rules in y (the ray split) end where S and A are smooth (beyond the break's image), so their tails
# are taken in x = y^2 by the double-exponential rule for Fourier-type integrals of Ooura and Mori (1999):
#   int_0^inf f(t) e^{i s t} dt = M h sum_k [ f(M phi(t_k)) phi'(t_k) cos(M phi(t_k)) ]_{t_k = (k - 1/2) h}
#                                 + i s M h sum_k [ f(M phi(t_k)) phi'(t_k) sin(M phi(t_k)) ]_{t_k = k h},   M h = pi,
#   phi(t) = t / (1 - exp(-2t - alpha (1 - e^{-t}) - beta (e^t - 1))), beta = 1/4, alpha = beta/sqrt(1 + M log(1 + M)/(4 pi)),
# with f(t) = (x0 + t)^{-1/2} G(lq - log(x0 + t)): 167 nodes (h = 1/8) against 640 and more for the half periods of the
# rule with Euler's transformation (the two 1e-14 apart).
const YDE = Ref(true)                                # (false: the base rules to their end with Euler, as before)
const DEH = 0.125
"the DE nodes x and weights M h phi' cos (wc) and M h phi' sin (ws), where the weight exceeds 1e-17"
const DERULE = let h = DEH, M = pi / h, beta = 0.25, alpha = beta / sqrt(1 + M * log(1 + M) / (4pi)), a = 2 + alpha + beta, b = ((alpha - beta) + a^2) / 2
    function phid(t)                                 # (phi, phi', phi - t; near 0, D = a t - b t^2 + ...)
        abs(t) < 1e-8 && return 1 / (a - b * t), b / a^2, 1 / a - t
        E = exp(-2t - alpha * (1 - exp(-t)) - beta * (exp(t) - 1)); D = 1 - E
        t / D, (D - t * E * (2 + alpha * exp(-t) + beta * exp(t))) / D^2, t * E / D
    end
    xc = Float64[]; wc = Float64[]; xs = Float64[]; ws = Float64[]
    for k in -600:600                                # (the sine and cosine of M phi near k pi from M (phi - t): no cancellation)
        t = (k - 0.5) * h; ph, dph, dl = phid(t); x = M * ph; w = M * h * dph * (t > 1 ? (-1)^k * sin(M * dl) : cos(x))
        isfinite(w) && abs(w) > 1e-17 && x > 0 && (push!(xc, x); push!(wc, w))
        t = k * h; ph, dph, dl = phid(t); x = M * ph; w = M * h * dph * (t > 1 ? (-1)^k * sin(M * dl) : sin(x))
        isfinite(w) && abs(w) > 1e-17 && x > 0 && (push!(xs, x); push!(ws, w))
    end
    (xc, wc, xs, ws)
end
"""int_{x0}^inf x^{-1/2} e^{i s x} G(lq - log x) dx (G = S or S', or A or A' + i B with isA) by the DE rule"""
function ytail(T::LTab, lq::Float64, s::Int, der::Bool, isA::Bool, x0::Float64)
    xc, wc, xs, ws = DERULE
    c = 0.0im; sn = 0.0im
    @inbounds for k in eachindex(xc)
        x = x0 + xc[k]; L = lq - log(x)
        c = muladd(wc[k] / sqrt(x), isA ? lookupA(T, L, der) : lookup(T, L, der), c)
    end
    @inbounds for k in eachindex(xs)
        x = x0 + xs[k]; L = lq - log(x)
        sn = muladd(ws[k] / sqrt(x), isA ? lookupA(T, L, der) : lookup(T, L, der), sn)
    end
    cis(s * x0) * (c + im * s * sn)
end
"""2 int_0^inf exp(i s y^2) G dy as `yraw`, but by the rule Y only up to its first edge Y_h >= max(yb, sqrt(pi)) (G jumps at yb,
the break's image) and beyond by the DE rule in x = y^2 (G smooth there)"""
function yheadtail(T::LTab, lq::Float64, s::Int, der::Bool, isA::Bool, Y::YN, yb::Float64)
    ph = searchsortedfirst(Y.edges, max(yb * (1 + 1e-12), sqrt(pi) * (1 - 1e-12))) - 1    # (edges[ph + 1] = Y_h)
    ph = clamp(ph, 1, length(Y.yend))
    Le = lq - 2 * log(Y.eps)
    acc = if isA
        Le >= LA1 ? Y.eps * lookupA(T, Le, der) : apanel(T, lq, Le, der)
    else
        de = lookup(T, Le, true)
        der ? Y.eps * (-0.5 + (de + 0.5) / 2) : Y.eps * (lookup(T, Le, false) - 1 + (de + 0.5))
    end
    ylog = Y.ylog; yc = Y.yc; ys = Y.ys; yw = Y.yw
    pb = Y.eps < yb < Y.edges[end] ? searchsortedlast(Y.edges, yb) : 0
    pb > 0 && Y.edges[pb] == yb && (pb = 0)
    k0 = 1
    @inbounds for p in 1:ph
        if isA && p < pb                             # (A = 0 below the break's image)
        elseif p == pb
            n = Y.yend[p] - k0 + 1
            acc += ypanel(T, lq, s, der, isA, Y.edges[p], yb, n) + ypanel(T, lq, s, der, isA, yb, Y.edges[p+1], n)
        elseif isA
            for m in k0:Y.yend[p]; acc += yw[m] * complex(yc[m], s * ys[m]) * lookupA(T, lq - ylog[m], der); end
        else
            for m in k0:Y.yend[p]; acc += yw[m] * complex(yc[m], s * ys[m]) * lookup(T, lq - ylog[m], der); end
        end
        k0 = Y.yend[p] + 1
    end
    2 * acc + ytail(T, lq, s, der, isA, Y.edges[ph+1]^2)
end

"""int_{La}^{Lb} y e^{i mu y^2} A(L) dL, y = e^{(lq - L)/2}, by Gauss on the turning table's leaves, A's scale in L at the
law: the table resolves A, and a leaf's fit of n points is a polynomial of degree n - 1.  Each leaf within [La, Lb] is cut
into pieces no wider than 1 (the weight's scale, as before) with (n + 1)/2 + 3 points (8, 12, 20); the unbuilt cells
(A = 0) are skipped.  (Panels of width 1 with 8 points, as before, did not resolve A where it rises steeply in L: at c = -80,
c0 = 2 by e^11 a unit of L just below the break, F off by 5e-9 and f by 3e-7 near x*.)"""
function aleaves(T::LTab, lq::Float64, mu::Float64, der::Bool, La::Float64, Lb0::Float64)
    L0 = max(La, LG0); Lb = min(Lb0, LTOP); acc = zero(ComplexF64)
    if Lb0 > LTOP                                    # (above the table A is constant: panels of width <= 1, 8 points)
        Lt = max(La, LTOP); gx, gw = GA8; npl = ceil(Int, Lb0 - Lt); h = (Lb0 - Lt) / npl; s = zero(ComplexF64)
        @inbounds for p in 1:npl, g in eachindex(gx)
            L = Lt + h * (p - 0.5 + gx[g] / 2); y2 = exp(lq - L)
            s += gw[g] * cis(mu * y2) * sqrt(y2) * lookupA(T, L, der)
        end
        acc += h / 2 * s
    end
    while L0 < Lb
        c = floor(Int, (L0 - LG0) / WF) + 1
        lf = Int(T.map[c])
        if lf == 0                                   # (an unbuilt cell: A = 0, see `yplan`)
            L0 = LG0 + c * WF; continue
        end
        L1 = min(T.lo[lf] + T.w[lf], Lb)
        L1 <= L0 && (L0 = LG0 + c * WF; continue)
        n = (T.mt[lf] - 1) ÷ MTF + 1; gx, gw = gaussn((n + 1) ÷ 2 + 3)
        npl = max(1, ceil(Int, (L1 - L0) - 1e-12)); h = (L1 - L0) / npl; s = zero(ComplexF64)
        @inbounds for p in 1:npl, g in eachindex(gx)
            L = L0 + h * (p - 0.5 + gx[g] / 2); y2 = exp(lq - L)
            s += gw[g] * cis(mu * y2) * sqrt(y2) * lookupA(T, L, der)
        end
        acc += h / 2 * s
        L0 = L1
    end
    acc
end

"""J_A = 2 int_0^inf exp(i mu y^2) A(lq - 2 log y) dy near x* (|mu| < MUS) on the turning side of the ray split, where A has
no chirp and is zero below the break's image y_b: the rule Y from y_b to its first edge Y_h >= max(y_b, sqrt pi), then Gauss in
L on the table's leaves (`aleaves`) down to x = y^2 = X_1 = max(Y_h^2, pi/|mu|) (there mu x < pi: the kernel is slow), then the
DE tail in x' = |mu| x (dropped for |mu| < 1e-14, where it is below 1e-20)"""
function yrawA_near2(T::LTab, lq::Float64, mu::Float64, der::Bool, Y::YN)
    yb = exp((lq - T.lb) / 2)
    ph = clamp(searchsortedfirst(Y.edges, max(yb * (1 + 1e-12), sqrt(pi) * (1 - 1e-12))) - 1, 1, length(Y.yend))
    pb = Y.eps < yb < Y.edges[end] ? searchsortedlast(Y.edges, yb) : 0
    pb > 0 && Y.edges[pb] == yb && (pb = 0)
    ylog = Y.ylog; yw = Y.yw
    acc = 0.0im; k0 = 1
    @inbounds for p in 1:ph
        if p < pb
        elseif p == pb
            n = Y.yend[p] - k0 + 1
            acc += ypanel(T, lq, mu, der, true, Y.edges[p], yb, n) + ypanel(T, lq, mu, der, true, yb, Y.edges[p+1], n)
        else
            for m in k0:Y.yend[p]; acc += yw[m] * cis(mu * exp(ylog[m])) * lookupA(T, lq - ylog[m], der); end
        end
        k0 = Y.yend[p] + 1
    end
    J = 2 * acc
    Xh = Y.edges[ph+1]^2; amu = abs(mu); X1 = max(Xh, pi / max(amu, 1e-14))
    Lhi = lq - log(Xh); Llo = lq - log(X1)
    Llo < Lhi && (J += aleaves(T, lq, mu, der, Llo, min(Lhi, T.lb)))   # (2 int e^{i mu y^2} A dy = int y e^{i mu y^2} A dL)
    amu >= 1e-14 && (J += ytail(T, lq + log(amu), mu >= 0 ? 1 : -1, der, true, amu * X1) / sqrt(amu))
    J
end

"the index into YNS of the law's rule in y (`yrule`)"
yrulek(Q) = (cm = Q.cmin; cm >= -20 ? 1 : cm >= -60 ? 2 : cm >= -200 ? 3 : 4)
const YBPAR = ((1, 0, 10), (2, 2, 16), (3, 6, 24), (4, 10, 40))     # (osub, nfh, ngyf) of YNS
const YBASE = Dict{Tuple{Int,Int},YN}()
"the rule YNS[k] with nh half periods (made at the first use)"
ybase(k::Int, nh::Int) = nh == NHALF ? YNS[k] :
    lock(() -> get!(() -> ynodes(nh, 10, 20; osub = YBPAR[k][1], nfh = YBPAR[k][2], ngyf = YBPAR[k][3]), YBASE, (k, nh)), YCHLOCK)
"""the half periods a rule needs for yb to lie before its Euler part (NHALF at least, a multiple of 32, at most NHMAX: beyond,
the break's image lies past the rule, where the chirp that S carries below it has the phase theta_b (y/y_b)^2, nearly
constant over the Euler part, and the rule integrates S = Psi as if there were no break)"""
nhfor(yb::Float64) = (n = (yb / 0.95)^2 / pi + 21; n <= NHALF ? NHALF : n > NHMAX ? NHALF : 32 * ceil(Int, n / 32))
const NHMAX = 512
# (false: a switch of the checks and not an option of the package: every fixed start with NHALF half periods, as before)
const LONGY = Ref(true)
"""the half periods of the rule in y with a fixed start at g (units of the first regime's standard deviation), and how far out the mass of T lies.
Where T is concentrated, about m with a spread sd << |m|, Psi(q^2/(4 y^2)) has a factor exp(-i y^2 (m/q)^2), which at q near m cancels the turning of
the kernel, and the integrand dies out only like exp(-2 (sd (m/q)^2 y^2/m)^2): Euler's averages of a rule that ends before it see no alternating series.
To 1e-13 at (m/q)^2 y^2 = 3.9 |m|/sd.  For a large g, T = z1 + (c - c0) sqrt(V) with sqrt(V) = a^{1/2} g + z2, a = int e^{2cr} dr, z1 and z2 normal, so with
b = 2c and d = c - c0: m = d a^{1/2} g and sd^2 = 1 + 2 d (e^b/a - 1)/b + d^2 (1 + e^b - 2 e^b/a)/b^2; with g^2 + 1 for g^2 the mass of a zero start is
covered too, whose 64 half periods are enough down to c = -500.  With trend functions T is less concentrated, and the length of no terms is enough.  The mass
of T itself lies at |c - c0| vm^{1/2}, vm the mean of V, the start's part included (the phase is stationary at (c - c0)^2 V/(4 om))."""
function nhstart(c, g::Float64, c0::Float64, vm::Float64)
    n = 0.0
    for ci in c
        b = 2ci; d = ci - c0; a = abs(b) < 1e-4 ? 1.0 : expm1(b) / b
        c1 = abs(b) < 1e-4 ? 0.5 : (exp(b) / a - 1) / b; v2 = abs(b) < 1e-2 ? 1 / 3 : (1 + exp(b) - 2 * exp(b) / a) / b^2
        n = max(n, abs(d) * sqrt(a * (1 + g * g)) / sqrt(max(1 + 2d * c1 + d * d * v2, SDMIN)))
    end
    nc = ceil(Int, min(3.9 * n / pi, NHMAX - 21.0)); lo, hi = extrema(ci -> abs(ci - c0), c)
    clamp(32 * ceil(Int, (nc + 21) / 32), NHALF, NHMAX), lo * sqrt(vm), hi * sqrt(vm), nc
end
"""the same with the start in the denominator (GLS detrending, `model_gls_fixed`) and c0 != 0: the start stays in V, U is not near c V, and T = U/sqrt(V) - c0 sqrt(V) lies
about |c0| vm^{1/2}, up to U/sqrt(V), of the order |g|/2, with the spread |c0| sd(V)/(2 vm^{1/2}), sd(V) from the modulus of the transform near zero.  (By the formula above, no
start in V, an intercept with c = -20, gamma0 = 2, c0 = -5, cbar = -7 had 4 half periods for 60, and F off by 5e-4.)"""
function nhgls(Mo, cc::Float64, g::Float64, c0::Float64, vm::Float64)
    W = [MWork(Mo)]; r = length(mgfparts(Mo, cc, complex(0.0, 1e-6), W[1])[3]); lD = zeros(ComplexF64, 1); cf = zeros(ComplexF64, 1); t = 0.1 / vm
    direct!(lD, zeros(ComplexF64, r + 1, 1), zeros(ComplexF64, r, 1), cf, [sqrt(t)], 1:1, Mo, cc, r, true, W, [fixbuf(max(r, 1))], [0.0, 0.0])
    vv = max(real(lD[1]) - 2 * g * g * real(cf[1]), 0.0) / t^2; m = abs(c0) * sqrt(vm); sd = sqrt(c0^2 * vv / (4vm) + SDMIN)
    nc = ceil(Int, min(3.9 * m / sd / pi, NHMAX - 21.0))
    clamp(32 * ceil(Int, (nc + 21) / 32), NHALF, NHMAX), max(m - g / 2, 0.0), m + g / 2, nc
end
"""the same above the unit root: the factor dies out later than the two formulas say (F at q between zero and the mass was off by up to 3e-7 with 25 half periods, and the
half periods of the factor were not merged in at all with fewer), so from NCUP half periods on twice as many, and at least as many as are merged in.  With the start in the denominator
(GLS detrending) the mass lies at m = E U/(E V)^{1/2} - c0 (E V)^{1/2}, the means from the node nearest to 1e-3 sqrt(R_t): U is near c V there, |c0| (E V)^{1/2} is not
near m, and the merged half periods were the wrong ones (F off by up to 3e-4).  For large c the two terms nearly cancel: m to 1/500 of them."""
function nhup((nh, mlo, mt, nc), G, g02::Float64, c0::Float64, shifted::Bool)
    nc >= NCUP && (nc = max(2nc, NCCHIRP + 1))
    if shifted
        k = argmin(k -> abs(G.z[k] - 1e-3 * sqrt(G.Rt)), eachindex(G.z)); sv = sqrt(G.vm)
        m = abs(g02 * real(G.N[1, k] / G.C[1, k]) / sv - c0 * sv); er = abs(c0) * sv / 500; mlo = max(m - er, 0.0); mt = m + er
    end
    nh, mlo, mt, nc
end
const RATIOGLS = Ref(1.3)                            # (GLS detrending with the start in the denominator, c > 0: the largest ratio of the panels above z = 1; with 1.5 F was off by up to 1e-5 at gamma0 < 1)
const NCUP = 16                                      # (fewer: no error above 1e-11 seen without them)
const SDMIN = 0.01                                   # (sd^2 is zero to the first order at c0 = -c for c << 0)
const NCCHIRP = 25                                   # (fewer half periods of the factor: the base rule follows them)
const YCHIRP = Ref(true)                             # (false: the base rule at every q)
"""the rule Y in y for Psi (the turning side: S; jk tells its bucket) at a q much nearer zero than the mass of T: the start's factor exp(-i (m/q)^2 y^2) turns faster than the kernel, all of
it below y = sqrt(pi) in the end, where the base rule has a few panels an octave.  The half periods of the factor are merged in, NGC2 points each, up to where it
dies out (`nhstart`); one rule a bucket (m/q)^2 in [2^j, 2^{j+1}), kept in the table.  (Without it F at x = -2 was off by 5e-6 for no terms, c = -10, gamma0 = 25,
and by 4e-5 for an intercept, c = gamma0 = 30 in size, where F is one.)"""
function ychirp(Q::PQ2, T::LTab, q::Float64, Y::YN, jk::Int)
    r2 = (Q.mt / q)^2
    (Q.nc > NCCHIRP && r2 > 2 && YCHIRP[]) || return Y
    j = floor(Int, log2(r2))
    lock(YCHLOCK) do
        get!(T.yr, (j, length(Y.edges), jk)) do
            rm = 1 + 2.0^(j + 1); rl = max(2.0^j * (Q.mlo / Q.mt)^2, 1.0)
            ymerge(Y, [sqrt(i * pi / rm) for i in 1:min(ceil(Int, Q.nc * rm / rl), floor(Int, rm * (Y.edges[end]^2 / pi - 21.5)), 4096)], NGC2)       # (never into the half periods that Euler's averages need)
        end
    end::YN
end
const NGC2 = 12
"""the rule in y for S on the turning side (the ray split): the base rule, and where |mu| > 2 the half periods of
exp(i |mu|_max y^2) below y_top = sqrt(theta_b / kappa_lo) merged in with NGC2 points each (S carries the chirp e^{-i lam u*} A
below the break's image, lam u* <= theta_b = lam ct e^{-L_b}); one rule a bucket kappa in [2^j, 2^{j+1}), kept in the table"""
function srule2(Q::PQ2, T::LTab, k::Int, kap::Float64, mu::Float64, nh::Int)
    abs(mu) <= 2 && return ybase(k, nh)
    j = floor(Int, log2(kap))
    lock(YCHLOCK) do
        get!(T.yr, (j, -nh, 0)) do                   # (-nh: no key of `ychirp`)
            klo = 2.0^j; mmax = 1 + 2klo; Yb = ybase(k, nh)
            ytop = min(sqrt(T.sg * Q.c0 * Q.lam * exp(-T.lb) / klo), Yb.edges[end-Yb.neul-1])
            ce = [sqrt(i * pi / mmax) for i in 1:ceil(Int, mmax * ytop^2 / pi)]
            isempty(ce) ? Yb : ymerge(Yb, ce, NGC2)
        end
    end::YN
end
"the rule Y with the extra edges ce (the panels within [ce[1], ce[end]] get n points at least, the others those of Y)"
function ymerge(Y::YN, ce::Vector{Float64}, n::Int)
    ye = sort!(vcat(Y.edges, ce))
    keep = trues(length(ye)); for i in 2:length(ye); ye[i] - ye[i-1] < 1e-12 * ye[i] && (keep[i] = false); end
    ye = ye[keep]
    nY = diff(vcat(0, Y.yend))
    ly = Float64[]; yc = Float64[]; ys = Float64[]; yw = Float64[]; yend = Int[]
    for p in 1:length(ye)-1
        a, b = ye[p], ye[p+1]
        nb = nY[clamp(searchsortedlast(Y.edges, a * (1 + 1e-13)), 1, length(nY))]
        m = (a >= ce[1] * (1 - 1e-12) && b <= ce[end] * (1 + 1e-12)) ? max(n, nb) : nb
        gx, gw = gaussn(m)
        hh = (b - a) / 2; mid = (b + a) / 2
        for g in eachindex(gx)
            y = mid + hh * gx[g]; push!(ly, 2 * log(y)); push!(yc, cos(y * y)); push!(ys, sin(y * y)); push!(yw, hh * gw[g])
        end
        push!(yend, length(ly))
    end
    YN(ly, yc, ys, yw, yend, Y.neul, ye[1], ye)
end

side(q) = q > 0 ? -1 : 1
fcdf(Q::PQ2, q::Float64) = 0.5 - yint(Q, q, side(q), false)
fpdf(Q::PQ2, q::Float64) = -2 / q * yint(Q, q, side(q), true)

# ------------------------------------------------------------------ the front end --------------------------------
const QG = 0.2
const NGAP = 16
"""the Chebyshev series of F and f on [-QG, QG] through the formula's values at NGAP nodes, checked against the formula
at q = +-0.03, +-0.07 (where the formula is accurate) and refitted with 2 NGAP and 4 NGAP nodes when it is off by more
than 1e-12 in F or 1e-10 max(1, |f|) in f (a law whose density falls by orders of magnitude across the gap: an intercept
with GLS and three variance regimes, F = 1 - 2e-8 at q = -0.15 and 1 - 4e-16 at -0.05, was off by 7e-10 and 1.2e-7 with
NGAP nodes)"""
function gapfit!(Q::PQ2)
    xc = [-0.07, -0.03, 0.03, 0.07]; Fc = [fcdf(Q, v) for v in xc]; fc = [fpdf(Q, v) for v in xc]
    for n in (NGAP, 2NGAP, 4NGAP)
        x = [QG * cos(pi * (k + 0.5) / n) for k in 0:n-1]
        F = [fcdf(Q, xi) for xi in x]; f = [fpdf(Q, xi) for xi in x]
        Cm = [(j == 0 ? 1.0 : 2.0) / n * cos(pi * j * (k + 0.5) / n) for j in 0:n-1, k in 0:n-1]
        Q.gap = (Cm * F, Cm * f)
        eF = maximum(abs(clenshaw(Q.gap[1], xc[k] / QG) - Fc[k]) for k in eachindex(xc))
        ef = maximum(abs(clenshaw(Q.gap[2], xc[k] / QG) - fc[k]) / max(1.0, abs(fc[k])) for k in eachindex(xc))
        (eF <= 1e-12 && ef <= 1e-10) && break
    end
    nothing
end
function clenshaw(c::Vector{Float64}, x::Float64)
    b1 = 0.0; b2 = 0.0
    @inbounds for j in length(c):-1:2; b1, b2 = 2x * b1 - b2 + c[j], b1; end
    x * b1 - b2 + c[1]
end
ingap(Q::PQ2, q::Float64) = abs(q) < QG / 2                    # (both sides by the formula, for every c0)
"""the engine is called with c0 > 0 within 1e-3 of zero and for q < 0: there the parabola turns and the law
has the singular point -sqrt(2 c0) (the tangency of the support edges), whose chirp in Psi is not damped (see FINDINGS);
TURNENG[] = false lets the formula take that side as well (a check)"""
const TURNENG = Ref(false)
engside(Q::PQ2, q::Float64) = TURNENG[] && Q.c0 > 0 && q < 0

"""the guard: has the table of q's side left Psi unresolved beyond UNRESMAX (a fixed start with |c gamma0| above about
30), or, with a fixed start, has a node's exponent from the stored coefficients differed from the linear system's by
more than CHKMAX, or the transform's modulus from them exceeded one by more than PHIMAX (`expchk`)?  Then the engine is
called (counted).  The first measures the smoothness of the table and does not see an error of the transform that varies
smoothly (a fixed start with two breaks or more until 19 December 2026: errors of order one in F at an indicator of
zero); the other two look at the transform itself, at the set-up of the law."""
const UNRESMAX = Ref(2e-8)                       # (1e-7 before round 3: linear trend, c = -40, g0 = 3 had 3.6e-8 and F off by 1e-8; 5e-9 until
                                                 # December 2026, which refused right values on the turning side of large fixed starts, F good to 1e-12)
const CHKMAX = Ref(1e-9)                         # (624 laws with a fixed start, c from -30 to 4, up to eight breaks: 1.5e-11 at most;
                                                 # the ten laws that were wrong until 19 December 2026 by the old rule: 3.9e-8 to 3.4e-3)
const PHIMAX = Ref(1e-8)                         # (the weaker check: above one in three of those ten laws only)
nodesok(Q::PQ2) = Q.chk <= CHKMAX[] && Q.lphi <= PHIMAX[]                                             # (NaN trips it)
"has any base interval built so far been left unresolved?  (If not, no value need look further.)"
anyunres(Q::PQ2) = !nodesok(Q) || any(T -> T !== nothing && !(T.unres <= UNRESMAX[]), Q.tabs)
"""has the value at q (not in the gap) read a base interval left unresolved?  Only the intervals that q itself reads count (`yreach!`), so that the
answer does not depend on the arguments asked for before (until December 2026 the largest of all intervals built decided)"""
function unresolved(Q::PQ2, q::Float64)
    nodesok(Q) || return true
    T = Q.tabs[side(q) > 0 ? 1 : 2]; (T === nothing || T.unres <= UNRESMAX[]) && return false
    isnan(T.unres) && return true
    lo, hi = yreach!(Q, q)
    b1 = clamp(searchsortedlast(BASES, lo), 1, NB); b2 = clamp(searchsortedlast(BASES, min(hi, T.ltop - 1e-9)), 1, NB)
    any(b -> !(T.ur[b] <= UNRESMAX[]), b1:b2)
end
"""a fixed start: is a base interval of the table that the value at q reads left unresolved?  They are filled one after the other and the first such one
ends it, so that a law is refused in a fraction of the time the whole table takes (which, unresolved, is filled to the last depth everywhere)"""
function stuck(Q::PQ2, q::Float64)
    Q.g02 != 0 || return false
    T = tabof(Q, side(q)); T.unres <= UNRESMAX[] && all(b -> T.built[b], CORE) && return false
    _, _, _, _, _, _, _, lo, hi = yplan(Q, q, side(q), nothing)
    b1 = clamp(searchsortedlast(BASES, lo), 1, NB); b2 = clamp(searchsortedlast(BASES, min(hi, T.ltop - 1e-9)), 1, NB)
    any(b -> T.built[b] && !(T.ur[b] <= UNRESMAX[]), b1:b2) && return true
    batchable(Q) && !T.turn && ensure!(Q, T, BASES[CORE[1]], BASES[CORE[1]])
    for b in b2:-1:b1; buildbase!(Q, T, b); T.ur[b] <= UNRESMAX[] || return true; end
    false
end
"the same for the series on the gap: the nodes of `gapfit!`, on both sides"
gapunres(Q::PQ2) = anyunres(Q) && any(k -> (x = QG * cos(pi * (k + 0.5) / NGAP); unresolved(Q, x)), 0:NGAP-1)
"which of the guard's checks failed (for the warning)"
function guardwhy(Q::PQ2)
    w = String[]
    any(T -> T !== nothing && !(T.unres <= UNRESMAX[]), Q.tabs) && push!(w, "leaves its table unresolved")
    Q.chk == Inf && push!(w, "needs exponentials beyond the range of double precision")
    Q.chk <= CHKMAX[] || Q.chk == Inf || push!(w, "does not reproduce the fixed start's exponent at its nodes")
    Q.lphi <= PHIMAX[] || push!(w, "has a transform of modulus above one")
    isempty(w) ? "does not pass its checks" : join(w, " and ")
end

"""the case string of the package's classical cases ("DK", "DU", "DT"; "SK", "SU", "ST" for the stationary start; a fixed
start through g0) when the design is one of them, without GLS detrending or a variance path; else nothing"""
function classical_case(Q::PQ2)
    (!haskey(Q.kw, :vol) && Q.c isa Real) || return nothing
    TOP.classical_case(Q.D, Q.kw.start, Q.kw.gls)
end
"""a value Parab2 does not take (its guard: a table left unresolved beyond UNRESMAX), by a fixed rule: NaN with a fixed start or regimes; else the classical (low-rank)
engine for a classical design, the general engine's inversion on paths otherwise or where the classical one refuses; a
warning, once for each case, that names the case and the engine (`handwarn`)"""
function handval(Q::PQ2, q::Float64, kind::Int)
    # (a fixed start, or regimes, whose closed form the default route does not use: no value.  Where the guard trips the old engines are no reference: under regimes they do not compute the law, above the
    # unit root and far from zero they are off by up to 0.06 or fail without a sign)
    Q.neng += 1
    if Q.g02 != 0 || (haskey(Q.kw, :vol) && nregimes(Q.kw.vol) > 1)
        @warn("the t-ratio's distribution, $(Q.D.name), c = $(Q.c), c0 = $(Q.c0), gamma0 = $(Q.kw.gamma0)" * (haskey(Q.kw, :vol) ? " with regimes" : "") * (Q.kw.gls === nothing ? "" : ", gls = $(Q.kw.gls)") *
              ": the formula along parabolas $(guardwhy(Q)) here; NaN is returned", maxlog = 1, _id = hash((Q.D.name, Q.c, Q.c0, Q.kw, :nanfix)))
        return NaN
    end
    cas = classical_case(Q)
    if cas !== nothing
        try
            v = TOP.DFExact.ltratio_dist_old(kind == 1 ? 2 : 1, q, cas, Float64(Q.c); c0 = Q.c0, engine = :classical)
            handwarn(Q, "the classical engine", cas)
            return v
        catch err
            err isa ArgumentError || rethrow()
        end
    end
    eng = "the general engine's inversion on paths"
    # (the inversion on paths can fail where the formula's guard trips: a singular system in its tracking of the roots, or
    # NaN; then there is no value, and the warning says so instead of an exception from inside the engine)
    v = try
        (kind == 1 ? dist_cdf_old : dist_pdf_old)(Q.D, [q], Q.c; Q.kw...)[1]
    catch err
        err isa SingularException || rethrow()
        NaN
    end
    handwarn(Q, eng, cas)
    isnan(v) && @warn("the t-ratio's distribution, $(Q.D.name), c = $(Q.c), x = $q: $eng returns no value here either; NaN is returned",
                      maxlog = 1, _id = hash((Q.D.name, Q.c, Q.c0, Q.kw.start, Q.kw.gamma0, :nan)))
    v
end
handcdf(Q::PQ2, q::Float64) = handval(Q, q, 1)
handpdf(Q::PQ2, q::Float64) = handval(Q, q, 2)
function handwarn(Q::PQ2, eng::String, cas)
    @warn("the t-ratio's distribution, $(Q.D.name)" * (cas === nothing ? "" : " (case $cas)") * ", c = $(Q.c)" *
          (Q.c0 != 0 ? ", c0 = $(Q.c0)" : "") * (Q.kw.start == :zero ? "" : ", start = :$(Q.kw.start)") *
          (Q.kw.start == :fixed ? ", gamma0 = $(Q.kw.gamma0)" : "") * ": the formula along parabolas $(guardwhy(Q)) " *
          "here, and values are taken from $eng", maxlog = 1, _id = hash((Q.D.name, Q.c, Q.c0, Q.kw.start, Q.kw.gamma0, eng)))
    nothing
end

"""
    pcdf(Q, q) -> P(T <= q)

The formula; for |q| < QG/2 with c0 = 0 the Chebyshev series through its values on [-QG, QG]; where the
guard trips `handval` (counted in Q.neng).
"""
function pcdf(Q::PQ2, q::Real)
    q = Float64(q)
    isnan(q) && return NaN; q == -Inf && return 0.0; q == Inf && return 1.0
    (above(Q) || !nodesok(Q)) && return handcdf(Q, q)      # (at once where the nodes' checks fail: no table is filled)
    if ingap(Q, q)
        Q.gap === nothing && gapfit!(Q)
        gapunres(Q) && return handcdf(Q, q)
        return clenshaw(Q.gap[1], q / QG)
    end
    (engside(Q, q) || stuck(Q, q)) && return handcdf(Q, q)
    v = fcdf(Q, q)
    unresolved(Q, q) && return handcdf(Q, q)
    v
end
"the density of T at q (as `pcdf`)"
function ppdf(Q::PQ2, q::Real)
    q = Float64(q)
    isnan(q) && return NaN; isinf(q) && return 0.0
    (above(Q) || !nodesok(Q)) && return handpdf(Q, q)      # (at once where the nodes' checks fail: no table is filled)
    if ingap(Q, q)
        Q.gap === nothing && gapfit!(Q)
        gapunres(Q) && return handpdf(Q, q)
        return clenshaw(Q.gap[2], q / QG)
    end
    (engside(Q, q) || stuck(Q, q)) && return handpdf(Q, q)
    # (numerator of rank one, c0 > 0: the density is infinite at x* = -2 sqrt(lam c0), where the chirp's frequency vanishes)
    (Q.c0 > 0 && Q.r == 1 && abs(q + 2 * sqrt(Q.lam * Q.c0)) <= 1e-12 * abs(q)) && return Inf
    v = fpdf(Q, q)
    unresolved(Q, q) && return handpdf(Q, q)
    v
end
"""fill, serially, the lazy tables (and the gap series) that the values at qs need: the tables are not thread-safe, and
after this the threads only read them"""
function prefill!(Q::PQ2, qs)
    for q in qs
        q = Float64(q); isfinite(q) || continue
        if ingap(Q, q)
            Q.gap === nothing && gapfit!(Q)
        else
            yreach!(Q, q)
        end
    end
    nothing
end
"""fills the table where the value at q (not in the gap) reads it and returns that stretch of L, the further reach of the
turning side's rules (`yint`) included"""
function yreach!(Q::PQ2, q::Float64)
    T, lq, mode, Y, YS, mu, lqe, lo, hi = yplan(Q, q, side(q), nothing); ensure!(Q, T, lo, hi)
    (T.turn && !TURNOLD[] && YDE[]) || return lo, hi
    if mode == 1                                     # (the panels near x* read A further down in L)
        yz = apanok1(Q, T, lq, mu, Y, exp((lq - T.lb) / 2), hi)
        yz > 0 && (lo = min(lo, lq - 2 * log(yz)))
    elseif mode == 2 && !(APAIR[] && exp((lq - T.lb) / 2) >= YS.edges[end])
        ybe = exp((lqe - T.lb) / 2)                  # (the panels, and the rule with Euler, read A further down in L)
        if apanok(Q, T, lqe, Y, ybe, hi)
            lo = min(lo, lqe - 2 * log(APANF * Y.edges[end]))
        elseif !(ybe < 0.9 * Y.edges[end] && !aosc(T, lqe, Y, ybe))
            lo = min(lo, lqe - Y.ylog[end] - 1e-9); ensure!(Q, T, lo, hi)
        end
    end
    lo, hi
end
"the vector length from which `pcdf` and `ppdf` of a vector split it over the threads (the break-even measured on four threads: 8 values 1.0 times as fast, 16 values 1.5 times)"
const NTHR = Ref(16)
"""the shortcuts, on or off for every call that does not say (`DFLimit.shortcuts!`): the fit of F and f in q for calls with many arguments (DFPar_fit.jl) and the
fixed coefficients of the three classical laws (DFClassic.jl); false: every value by the method"""
const SHORTCUTS = Ref(true)
include("DFClassic.jl")
include("DFPar_fit.jl")
for (fv, fs, fd, wh) in ((:pcdf, :pcdf, :pcdf_direct, 1), (:ppdf, :ppdf, :ppdf_direct, 2))
    @eval function $fv(Q::PQ2, qs::AbstractVector{<:Real}, short::Bool = SHORTCUTS[])
        (short && length(qs) >= FITMIN[] && !above(Q) && nodesok(Q)) || return $fd(Q, qs)
        fitted(Q, qs, $wh, $fd)
    end
    @eval function $fd(Q::PQ2, qs::AbstractVector{<:Real})
        n = length(qs); out = Vector{Float64}(undef, n)
        if n >= NTHR[] && nthr() > 1 && !above(Q) && nodesok(Q)
            prefill!(Q, qs)
            # (a guard that has tripped hands values on to an engine and counts them: then serially)
            if !anyunres(Q)
                Threads.@threads for i in 1:n; @inbounds out[i] = $fs(Q, qs[firstindex(qs)+i-1]); end
                return out
            end
        end
        for i in 1:n; @inbounds out[i] = $fs(Q, qs[firstindex(qs)+i-1]); end
        out
    end
end

"""the p-quantile: a bracket by steps that double from x0, then Newton's method on `pcdf` with `ppdf`, safeguarded by
bisection"""
function pquantile(Q::PQ2, p::Real; x0::Real = -1.5, tol::Real = 1e-11)
    p = Float64(p)
    (p <= 0 || p >= 1) && return p <= 0 ? -Inf : Inf
    x = Float64(x0); F = pcdf(Q, x) - p; F == 0 && return x
    lo, hi = F < 0 ? (x, Inf) : (-Inf, x)
    step = 1.0
    while !(isfinite(lo) && isfinite(hi))
        xn = isfinite(lo) ? lo + step : hi - step; step *= 2
        abs(xn) > 1e7 && return NaN
        Fn = pcdf(Q, xn) - p
        Fn == 0 && return xn
        Fn < 0 ? (lo = xn) : (hi = xn)
    end
    x = (lo + hi) / 2
    for it in 1:200
        F = pcdf(Q, x) - p
        F == 0 && return x
        F < 0 ? (lo = x) : (hi = x)
        f = ppdf(Q, x)
        xn = 0 < f < Inf ? x - F / f : NaN                # (c0 > 0: f is infinite at the turning point, where a step would be 0)
        # (converged: also where rounding puts the step just outside the bracket, from which the bisection would move away)
        abs(xn - x) < tol * max(1.0, abs(x)) && return xn
        (isfinite(xn) && lo < xn < hi) || (xn = (lo + hi) / 2)
        (abs(xn - x) < tol * max(1.0, abs(x)) || hi - lo < tol * max(1.0, abs(x))) && return xn
        x = xn
    end
    x
end


# ------------------------------------------------------------------ a normal component: the shift of the argument ----
# T = rho tau_{c0} + rb Z (0 < rho < 1, rb = sqrt(1 - rho^2), Z standard normal and independent of (U, V)) is X_T/sqrt(V)
# with X_T = rho (U - c0 V) + rb Z sqrt(V), whose joint characteristic function with V is
#     phi_T(u, w) = M(i rho u, i (w - rho c0 u) - rb^2 u^2/2).
# With u' = rho u its parabolic transform is that of tau_{c0} at the shifted argument (om + i rb^2/2)/rho^2, less log rho
# (a real constant, which the imaginary part of the formula does not see; the shift of the argument):
#     P(T <= q) = the formula along parabolas at q/rho with Psi on the line Im om = eta = (1 - rho^2)/(2 rho^2),
#     f_T(q)    = its density at q/rho, divided by rho, with dPsi/dL along that line (L = log|Re om|).
# Psi is analytic in Im om > 0, continuous down to the real axis and grows like log|om|, so that on the line it is the
# Poisson average of the real-axis transform, which the law tabulates already (no new transform evaluation):
#     Psi(x + i eta) = (1/pi) int eta/((x - w)^2 + eta^2) Psi(w) dw.
# The shifted Psi is tabulated in L = log|x| on each side of the line as the real one (lazy tables `LTab`, monotone: no
# split, since on the line the chirp of the turning side is a smooth function), its values from the Poisson average
# (`spois`) below log(eta) + SLTAY and from the expansion in i eta/x (`staylor`) above; a value of F or f is then the
# formula's integral in y (`yraw`) on that table, about ten microseconds as for the t-ratio itself.  The Poisson average
# at x: on each side of the real axis a fixed rule in L (Gauss panels of 16 nodes on the leaves of the real table, refined
# near log(eta) and where the turning side's chirp e^{-i lam c0/w} turns fast; e^L Psi stored at its nodes); on the side
# of x with |x| >= SW_X eta the kernel's poles at L = log|x| +- i atan(eta/|x|) are taken by panels graded toward log|x|
# in a window of the fixed panels (the real table looked up at their nodes; the derivative there with dPsi/dL, by parts,
# so that nothing cancels); on the turning side the chirp part e^{-i lam c0/w} A(w) on |w| < w_c by the double-exponential
# rule for Fourier integrals in v = 1/|w| (`DERULE`; its nodes fixed, only the kernel taken per x).  Measured on 149 laws
# (dev/companion/s8_src_check.jl of the branch companion-route): F within 2e-12 of the inversion on two lines, f within
# 1e-10 (both within 4e-10 of the normal average on the cached law).
const SLTAY = 9.0                                    # the expansion in i eta/x above log(eta) + SLTAY (|eta/x| <= 1.2e-4)
const SLLOW = 18.0                                   # the real tables read from log(eta) - SLLOW (below: the value there)
const SW_R = 0.5                                     # the window's half-width in L about log|x|
const SW_X = 2.0                                     # the window from |x| = SW_X eta
const SPHMAX = 6.0                                   # the chirp's phase on a fixed panel at most
const SGW12 = gauss(12)

"""(Psi, dPsi/dL) at sg e^L from the real table T of side sg, one stencil for the arrays (on the turning side S + e^{-i lam
u*} A and S' + e^{-i lam u*} (A' + i B), u* = c0/om)"""
@inline function psi2(Q::PQ2, T::LTab, sg::Int, L::Float64)
    if !(LG0 <= L < min(T.ltop, LTOP)) || (T.turn && L >= T.lb)
        v = lookup(T, L, false); d = lookup(T, L, true)
        if T.turn
            ch = cis(-Q.lam * Q.c0 * sg * exp(-L)); v += ch * lookupA(T, L, false); d += ch * lookupA(T, L, true)
        end
        return v, d
    end
    @inbounds lf = Int(T.map[floor(Int, (L - LG0) / WF) + 1])
    @inbounds mt = T.mt[lf]
    @inbounds xx = (L - T.lo[lf]) / T.w[lf] * (mt - 1) + 1
    k = clamp(floor(Int, xx), 3, mt - 3); s = xx - k
    @inbounds o = T.off[lf] + k
    d0 = s + 2; d1 = s + 1; d2 = s; d3 = s - 1; d4 = s - 2; d5 = s - 3
    p01 = d0 * d1; p012 = p01 * d2; p0123 = p012 * d3; p01234 = p0123 * d4
    q45 = d4 * d5; q345 = d3 * q45; q2345 = d2 * q345; q12345 = d1 * q2345
    l = (q12345 / -120, d0 * q2345 / 24, p01 * q345 / -12, p012 * q45 / 12, p0123 * d5 / -24, p01234 / 120)
    v = 0.0im; dv = 0.0im
    @inbounds for i in 1:6; v = muladd(l[i], T.V[o-3+i], v); dv = muladd(l[i], T.Dv[o-3+i], dv); end
    if T.turn
        a = 0.0im; ad = 0.0im; b = 0.0im
        @inbounds for i in 1:6
            a = muladd(l[i], T.VA[o-3+i], a); ad = muladd(l[i], T.DA[o-3+i], ad); b = muladd(l[i], T.VB[o-3+i], b)
        end
        ch = cis(-Q.lam * Q.c0 * sg * exp(-L))
        v += ch * a; dv += ch * (ad + im * b)
    end
    v, dv
end

"""the Poisson rule of one side sg of the real axis (see the head of this section)"""
struct PRule
    sg::Int
    pe::Vector{Float64}                              # the panel edges in L; panel p holds the nodes 16(p - 1) + 1 : 16 p
    w::Vector{Float64}; a::Vector{ComplexF64}        # the nodes w = sg e^L and the weights times e^L Psi(w)/pi
    wk::Vector{Float64}; ck::Vector{ComplexF64}      # the turning side's chirp part on |w| < w_c: the nodes and the weights times A/v^2/pi
end
"""the panel edges refined so that a panel [a, b] is at most h(a) wide"""
function srefine(edges::Vector{Float64}, h)
    out = [edges[1]]
    for i in 1:length(edges)-1
        a, b = edges[i], edges[i+1]
        while b - a > h(a) * (1 + 1e-12)
            a += h(a); push!(out, a)
        end
        b > out[end] && push!(out, b)
    end
    out
end
"""the Poisson rule of side sg for the line Im om = eta: the leaves of the real table (a leaf of 33 points in two panels), at
most 0.5 wide on [log eta - 4, log eta + 2], 2 elsewhere, 4 below log eta - 6, from log eta - 36 to 60; on the turning
side the chirp's phase at most SPHMAX a panel on [log w_c, L_b), and below w_c = min(eta/2, lam ct/30, e^{L_b}/2) its part
by the DE rule in v = 1/|w| (from v_0 = 1/w_c, where its phase lam ct v_0 is 30 at least and the kernel's poles, at |v|
<= 1/eta, are v_0/2 away)"""
function prule(Q::PQ2, sg::Int, eta::Float64)
    T = tabof(Q, sg); turn = T.turn
    lc = Q.lam * sg * Q.c0
    le = log(eta); Lmin = le - 36.0; Lmax = 60.0
    E = Float64[]
    for i in eachindex(T.lo)
        push!(E, T.lo[i], T.lo[i] + T.w[i])
        T.mt[i] > 200 && push!(E, T.lo[i] + T.w[i] / 2)
    end
    wc = turn ? min(0.5 * eta, lc / 30, 0.5 * exp(T.lb)) : 0.0
    lwc = turn ? log(wc) : -Inf
    turn && isfinite(T.lb) && push!(E, T.lb)
    turn && push!(E, lwc)
    append!(E, (Lmin, Lmax, LG0, LTOP, le - 6, le - 4, le + 2))
    E = sort!(unique!(filter!(L -> Lmin <= L <= Lmax, E)))
    hmax(L) = (le - 4 <= L <= le + 2) ? 0.5 : L < le - 6 ? 4.0 : 2.0
    hch(L) = (turn && lwc <= L < T.lb) ? min(hmax(L), SPHMAX * exp(L) / lc) : hmax(L)
    pe = srefine(E, hch)
    np = length(pe) - 1
    w = Vector{Float64}(undef, NG * np); a = Vector{ComplexF64}(undef, NG * np)
    Llow = max(LG0, le - SLLOW)
    for p in 1:np
        lo, hi = pe[p], pe[p+1]; hh = (hi - lo) / 2; m = (lo + hi) / 2
        for g in 1:NG
            L = m + hh * GX[g]; Lv = max(L, Llow)     # (below Llow, Psi(0) + O(|w|^{3/4}): the value at Llow, `sreal!`)
            v = turn && L < lwc ? lookup(T, Lv, false) : psi2(Q, T, sg, Lv)[1]   # (below w_c the chirp part is the DE rule's)
            k = NG * (p - 1) + g
            w[k] = sg * exp(L); a[k] = hh * GW[g] * exp(L) * v / pi
        end
    end
    wk = Float64[]; ck = ComplexF64[]
    if turn
        xc, wcos, xs, wsin = DERULE
        v0 = 1 / wc; pre = cis(-lc * v0) / lc / pi
        for (xx, ww, f) in ((xc, wcos, 1.0 + 0.0im), (xs, wsin, -1.0im))
            for k in eachindex(xx)
                v = v0 + xx[k] / lc
                A = lookupA(T, -log(v), false)
                A == 0 && continue
                push!(wk, sg / v); push!(ck, pre * f * ww[k] * A / v^2)
            end
        end
    end
    PRule(sg, pe, w, a, wk, ck)
end

"""the law of rho tau_{c0} + rb Z on the shift of the argument: the real law, the Poisson rules, the shifted tables and
the rules in y: the law's, and for small |q|/rho (where the first panel [0, eps] of the law's rule would take Psi at its
large-L form below L = 24) one from y = sqrt(pi) 2^-48 with 16 points on half octaves throughout (with the law's 8 points
an octave below 2^-13 sqrt(pi) the density at x = +-1e-4 was off by up to 7e-7: there f = -2 J/q' divides the y-integral's
error by q')"""
mutable struct SQ
    Q::PQ2; rho::Float64; eta::Float64
    R::Vector{PRule}                                 # [w > 0, w < 0]
    tabs::Vector{LTab}                               # the shifted tables [x > 0 (q < 0), x < 0 (q > 0)]
    Y::YN; YD::YN
    ok::Bool                                         # the real tables resolved (`unresolved`)
end
"""the real tables that the shift reads, both sides from max(LG0, log eta - SLLOW) up (below, the value there: its error in
the Poisson average is of the order e^{1.75 (log eta - SLLOW)}/eta, 2e-14 eta^0.75)"""
function sreal!(Q::PQ2, eta::Float64)
    for sg in (1, -1)
        T = tabof(Q, sg); ensure!(Q, T, max(LG0, log(eta) - SLLOW), LTOP)
    end
    nothing
end
"""the law of T = rho tau_{c0} + rb Z (0 < rho < 1) from the law Q of tau_{c0} (`parab2`): its real tables are built here"""
function sq(Q::PQ2, rho::Float64)
    eta = (1 - rho^2) / (2 * rho^2)
    sreal!(Q, eta)
    ok = !anyunres(Q)
    k = yrulek(Q)
    YD = ynodes(Q.nh, 10, 20; kmin = -48, kfine = -48, osub = max(2, YBPAR[k][1]), nfh = YBPAR[k][2], ngyf = YBPAR[k][3])
    tabs = [LTab(1), LTab(-1)]
    for T in tabs; T.ltop = LTOP; end              # (built to LTOP, the one-term form above: no fit)
    SQ(Q, rho, eta, [prule(Q, 1, eta), prule(Q, -1, eta)], tabs, yrule(Q), YD, ok)
end

@inline skern(x::Float64, w::Float64, eta::Float64) = (a = x - w; d = a * a + eta * eta; (eta / d, -2 * eta * a / (d * d)))
"""(Psi, x dPsi/dx) at x + i eta by the Poisson average"""
function spois(S::SQ, x::Float64)
    eta = S.eta; v = 0.0im; d = 0.0im
    for R in S.R
        np = length(R.pe) - 1
        win = R.sg * x > 0 && abs(x) >= SW_X * eta
        p1 = 0; p2 = -1
        if win
            lx = log(abs(x))
            p1 = clamp(searchsortedlast(R.pe, lx - SW_R), 1, np)            # the window: the panels p1:p2
            p2 = clamp(searchsortedfirst(R.pe, lx + SW_R) - 1, p1, np)
        end
        @inbounds for k in eachindex(R.w)
            p = (k - 1) >> 4 + 1
            p1 <= p <= p2 && continue
            K, dK = skern(x, R.w[k], eta)
            v = muladd(K, R.a[k], v); d = muladd(dK, R.a[k], d)
        end
        @inbounds for k in eachindex(R.wk)
            K, dK = skern(x, R.wk[k], eta)
            v = muladd(K, R.ck[k], v); d = muladd(dK, R.ck[k], d)
        end
        if win
            vv, dd = swindow(S, R, x, R.pe[p1], R.pe[p2+1])
            v += vv; d += dd
        end
    end
    v, x * d
end
"""the window [Wa, Wb] about log|x| on its side: panels graded toward log|x| (edges 0, +-delta, +-3 delta, ...;
delta = atan(eta/|x|), the poles' distance from the axis; 12 Gauss nodes, a panel's error below 1e-15 by its distance from
them), cut at the fixed edges inside it, the real table looked up.  In tau = L - log|x| (exact edges), with x - w =
-x expm1(tau), so that the kernel's argument does not cancel; the derivative with dPsi/dL and the boundary terms -[K Psi]
(by parts), whose terms do not cancel (with dK/dx and Psi they cancel from |Psi|/eta to 1/|x|)"""
function swindow(S::SQ, R::PRule, x::Float64, Wa::Float64, Wb::Float64)
    Q = S.Q; eta = S.eta; sg = R.sg; T = tabof(Q, sg)
    lx = log(abs(x)); del = atan(eta / abs(x))
    ta = Wa - lx; tb = Wb - lx
    ed = Float64[0.0, ta, tb]
    r = del; while r < tb; push!(ed, r); r *= 3; end
    r = del; while -r > ta; push!(ed, -r); r *= 3; end
    for e in R.pe; Wa < e < Wb && push!(ed, e - lx); end
    ed = sort!(unique!(filter!(e -> ta <= e <= tb, ed)))
    gx, gw = SGW12
    v = 0.0im; d = 0.0im; e2 = eta * eta
    @inbounds for i in 1:length(ed)-1
        a, b = ed[i], ed[i+1]; hh = (b - a) / 2; m = (a + b) / 2
        for g in 1:12
            t = m + hh * gx[g]; L = lx + t
            dx = -x * expm1(t)                       # (x - w)
            f = hh * gw[g] * eta / (dx * dx + e2) / pi
            pv, pd = psi2(Q, T, sg, L)
            v = muladd(f * exp(L), pv, v); d = muladd(f * sg, pd, d)
        end
    end
    wa = sg * exp(Wa); wb = sg * exp(Wb)
    Ka = eta / ((x - wa)^2 + e2) / pi; Kb = eta / ((x - wb)^2 + e2) / pi
    d -= sg * (Kb * psi2(Q, T, sg, Wb)[1] - Ka * psi2(Q, T, sg, Wa)[1])   # (-[K Psi]; sg = -1: w runs the other way)
    v, d
end
"""(Psi, dPsi/dL) at sg e^L + i eta by the expansion in e = i eta/x: Psi + e D1 + e^2 (D2 - D1)/2 + e^3 (D3 - 3 D2 + 2 D1)/6,
dPsi/dL = D1 + e (D2 - D1) + e^2 (D3 - 3 D2 + 2 D1)/2 (D_j = d^j Psi/dL^j; D2, D3 by central differences of the real
table's dPsi/dL with steps 1e-3 and 1e-2, whose errors enter times e and e^2; |e| <= e^-SLTAY = 1.2e-4)"""
function staylor(S::SQ, sg::Int, L::Float64)
    Q = S.Q; T = tabof(Q, sg)
    v, d = psi2(Q, T, sg, L)
    dp = psi2(Q, T, sg, L + 1e-3)[2]; dm = psi2(Q, T, sg, L - 1e-3)[2]
    dp2 = psi2(Q, T, sg, L + 1e-2)[2]; dm2 = psi2(Q, T, sg, L - 1e-2)[2]
    d2 = (dp - dm) / 2e-3; d3 = (dp2 - 2d + dm2) / 1e-4
    e = im * S.eta / (sg * exp(L)); t3 = d3 - 3d2 + 2d
    v + e * d + e^2 / 2 * (d2 - d) + e^3 / 6 * t3, d + e * (d2 - d) + e^2 / 2 * t3
end
"the shifted (Psi, dPsi/dL) at sg e^L + i eta"
sval(S::SQ, sg::Int, L::Float64) = L >= log(S.eta) + SLTAY ? staylor(S, sg, L) : spois(S, sg * exp(L))

"""fill the bases bs of the shifted table T as `buildbases!` the real ones (Chebyshev at 9, 17, 33 points of a leaf, then
its halves; a level's values over the threads), the values from `sval`"""
function sbuild!(S::SQ, T::LTab, bs::Vector{Int})
    isempty(bs) && return nothing
    nt = nthr(); sg = T.sg
    ok(cv, cd) = maximum(abs, cv[end-2:end]) <= TTOL[] && maximum(abs, cd[end-2:end]) <= TTOLD[]
    x33 = CC33[1]
    pend = Tuple{Int,Float64,Float64,Int}[(j, BASES[b], BASES[b+1] - BASES[b], 0) for (j, b) in enumerate(bs)]
    acc = [Tuple{Float64,Float64,Int,Vector{ComplexF64},Vector{ComplexF64}}[] for _ in bs]
    nev = 0
    while !isempty(pend)
        n = length(pend)
        vs = [Vector{ComplexF64}(undef, 33) for _ in 1:n]; ds = [Vector{ComplexF64}(undef, 33) for _ in 1:n]
        cvs = Vector{Vector{ComplexF64}}(undef, n); cds = similar(cvs); ns = zeros(Int, n)
        todo = collect(1:n)
        for (ks, CC, sel, nn) in ((1:4:33, CC9, 1:4:33, 9), (3:4:31, CC17, 1:2:33, 17), (2:2:32, CC33, 1:33, 33))
            isempty(todo) && break
            tasks = [(i, k) for i in todo for k in ks]; N = length(tasks)
            if nt == 1 || N < 2nt
                for (i, k) in tasks; vs[i][k], ds[i][k] = sval(S, sg, pend[i][2] + pend[i][3] * (x33[k] + 1) / 2); end
            else
                Threads.@threads for ch in 1:nt
                    for q in ch:nt:N
                        i, k = tasks[q]; vs[i][k], ds[i][k] = sval(S, sg, pend[i][2] + pend[i][3] * (x33[k] + 1) / 2)
                    end
                end
            end
            nev += N
            for i in todo
                cvs[i] = CC[2] * vs[i][sel]; cds[i] = CC[2] * ds[i][sel]; ns[i] = nn
            end
            todo = [i for i in todo if !ok(cvs[i], cds[i])]
        end
        next = similar(pend, 0)
        for i in 1:n
            j, lo, w, dep = pend[i]
            nw = round(Int, w / WF)
            if !ok(cvs[i], cds[i]) && dep < DMAX && nw >= 2
                h = (nw ÷ 2) * WF
                push!(next, (j, lo, h, dep + 1)); push!(next, (j, lo + h, w - h, dep + 1))
            else
                push!(acc[j], (lo, w, ns[i], cvs[i], cds[i]))
            end
        end
        pend = next
    end
    T.nev += nev
    for (j, b) in enumerate(bs)
        for (lo, w, n, cv, cd) in acc[j]
            ok(cv, cd) || unres!(T, b, max(maximum(abs, cv[end-2:end]), maximum(abs, cd[end-2:end])))
            U = n == 9 ? UM9 : n == 17 ? UM17 : UM33
            push!(T.off, length(T.V)); push!(T.mt, size(U, 1))
            append!(T.V, rmul(U, cv)); append!(T.Dv, rmul(U, cd))
            push!(T.lo, lo); push!(T.w, w)
            lf = length(T.lo)
            c1 = round(Int, (lo - LG0) / WF) + 1; c2 = round(Int, (lo + w - LG0) / WF)
            for cidx in c1:c2; T.map[cidx] = lf; end
        end
        T.built[b] = true
    end
    nothing
end
"make sure that [La, Lb] of the shifted table T is tabulated"
function sensure!(S::SQ, T::LTab, La::Float64, Lb::Float64)
    b1 = clamp(searchsortedlast(BASES, La), 1, NB); b2 = clamp(searchsortedlast(BASES, min(Lb, LTOP - 1e-9)), 1, NB)
    sbuild!(S, T, [b for b in b1:b2 if !T.built[b]])
end
"the table, the rule in y and the range of L that the value at q' = q/rho needs"
function splan(S::SQ, qp::Float64)
    sg = qp > 0 ? -1 : 1
    T = S.tabs[sg > 0 ? 1 : 2]
    lq = 2 * log(abs(qp) / 2)
    Y = lq - 2 * log(S.Y.eps) < 24 ? S.YD : S.Y
    T, sg, lq, Y, lq - Y.ylog[end] - 1e-9, lq - 2 * log(Y.eps)
end
"the formula's integral in y at q' on the shifted table"
function syint(S::SQ, qp::Float64, der::Bool)
    T, sg, lq, Y, lo, hi = splan(S, qp)
    sensure!(S, T, lo, hi)
    imag(cis(-sg * pi / 4) * yraw(T, lq, sg, der, false, Y)) / pi^1.5
end
"""F or f (g = scdf, spdf) at q = 0, where the formula's argument vanishes but F and f are smooth (the normal component):
Richardson on the means of the values at q = +-d and +-2d, d = 1e-3 rho min(1, rb/rho) (a thousandth of the normal
component's scale in q/rho, at most 1e-3 there; the values at q/rho = 1e-9 were off by up to 7e-5 in f, those at
q/rho = 1e-4 by 8e-11 with rho = 0.1)"""
sdelta(S::SQ) = 1e-3 * S.rho * min(1.0, sqrt(1 - S.rho^2) / S.rho)
function s0(S::SQ, g)
    d = sdelta(S)
    m1 = (g(S, d) + g(S, -d)) / 2; m2 = (g(S, 2d) + g(S, -2d)) / 2
    (4m1 - m2) / 3
end
"""P(T <= q) for T = rho tau_{c0} + rb Z, 0 < rho < 1, by the shift of the argument"""
function scdf(S::SQ, q::Real)
    q = Float64(q)
    isnan(q) && return NaN; q == -Inf && return 0.0; q == Inf && return 1.0
    q == 0 && return s0(S, scdf)
    0.5 - syint(S, q / S.rho, false)
end
"the density of T at q (as `scdf`)"
function spdf(S::SQ, q::Real)
    q = Float64(q)
    isnan(q) && return NaN; isinf(q) && return 0.0
    q == 0 && return s0(S, spdf)
    -2 / (q / S.rho) * syint(S, q / S.rho, true) / S.rho
end
"fill, serially, the shifted tables that the values at qs need (after this the threads only read them)"
function sprefill!(S::SQ, qs)
    for q in qs
        q = Float64(q); isfinite(q) || continue
        for qq in (q == 0 ? (1, -1, 2, -2) .* sdelta(S) : (q,))
            T, _, _, _, lo, hi = splan(S, qq / S.rho); sensure!(S, T, lo, hi)
        end
    end
    nothing
end
for fs in (:scdf, :spdf)
    @eval function $fs(S::SQ, qs::AbstractVector{<:Real})
        n = length(qs); out = Vector{Float64}(undef, n)
        if n >= NTHR[] && nthr() > 1
            sprefill!(S, qs)
            Threads.@threads for i in 1:n; @inbounds out[i] = $fs(S, qs[firstindex(qs)+i-1]); end
            return out
        end
        for i in 1:n; @inbounds out[i] = $fs(S, qs[firstindex(qs)+i-1]); end
        out
    end
end

end # module

# =====================================================================================================================
# The public t-ratio functions on the formula (in DFDet: dist_cdf, dist_pdf, dist_quantile; the t-ratio functions of
# DFLimit call par_dist and par_quantile as well)
# =====================================================================================================================
"""the largest c of the t-ratio's distribution functions: beyond, the transform is not resolved in double precision (at
c0 = c against the classical engine the formula is off by 9e-11 at c = 12, 6e-10 at 13, 1e-9 at 14 and 7e-9 to 4e-7 at
16, whatever its grid, panels or tolerance; dev/parabola/cmax3_t4.txt)"""
const PAR_CMAX = 12.0
"""the largest c with a fixed start (gamma0 != 0).  Up to c = 3 until 3 December 2026; with a fixed start's peak scaled by
its essential singularity (`pkscale`, `pkfar`), the turn's step capped by its scale (`turncap`) and the panels summed to
the grid's first edge above the unit root (FIXC), the laws tried resolve and pass F' against f up to c = 4: ten
designs (no terms, intercept, trends to cubic, breaks A, B, C, two breaks, a function), gamma0 from 0.5 to 5, c0 in {0,
+-2, +-7, c - 1, c - 0.5}.  With two breaks or more the values could still be wrong without a warning until 19 December
2026, when the coefficients of the start's numerator came to be taken from several circles (`nodedata`).  At c = 4.5
and 5 a function design (sin) and breaks A and B with gamma0 = 0.5, c0 = 0 trip again, and beyond c = 5 the tables of an
intercept fail (fixedc5_t4.txt); the old engines are no reference there"""
const PAR_CMAX_FIXED = 4.0
const PAR_VKW = (:phi, :hfac, :rule)                 # (the old evaluation's rules: only with verified = true)
"""the checks of a call: the removed keywords engine and method, the keywords that have no meaning without verified =
true, c <= PAR_CMAX"""
function par_check(fn::String, c, kw, verified::Bool)
    for k in (:engine, :method)
        haskey(kw, k) && throw(ArgumentError("$fn: the keyword $k was removed: the t-ratio's distribution has one method, the formula along parabolas"))
    end
    for k in keys(kw)
        (verified && k in PAR_VKW) || throw(ArgumentError("$fn: unknown keyword $k" *
            (k in PAR_VKW ? " (a rule of the old engines' inversion on paths: it applies to the check of verified = true only)" : "")))
    end
    all(isfinite, c) || throw(ArgumentError("$fn: c must be a finite real scalar (or, with vol, a vector of them)"))
    all(<=(PAR_CMAX), c) || throw(ArgumentError("$fn: c = $c: the distribution is computed for c <= $(PAR_CMAX) (beyond, the transform is not resolved in double precision)"))
    all(>=(CMIN_PAR), c) || throw(ArgumentError("$fn: c must be at least $(CMIN_PAR) (the range in which the formula is checked)"))
    nothing
end
const CMIN_PAR = -550.0
"""the arguments of the law: c0 finite, a vector c only with a volatility path, vol a volatility path, a fixed start
(gamma0 != 0) with c <= PAR_CMAX_FIXED, a stationary start
with c <= -1e-4 (closer to zero its variance -1/(2c) is too large; the bound of the classical engine)"""
function par_args(fn::String, c, c0, start::Symbol, gamma0, vol)
    isfinite(c0) || throw(ArgumentError("$fn: c0 must be a finite real scalar"))
    isfinite(gamma0) || throw(ArgumentError("$fn: gamma0 must be a finite real scalar"))
    vol === nothing || vol isa VolPath || throw(ArgumentError("$fn: vol must be a volatility path, volpath(breaks, omega)"))
    (c isa Real || vol !== nothing) || throw(ArgumentError("$fn: " * EXT_CVEC_MSG))
    start in (:zero, :fixed, :stationary) || throw(ArgumentError("$fn: start must be :zero, :fixed or :stationary"))
    (start == :fixed && gamma0 != 0 && maximum(c) > PAR_CMAX_FIXED) && throw(ArgumentError("$fn: c = $c with a fixed start (gamma0 = $gamma0): with a fixed start the distribution is computed for c <= $(PAR_CMAX_FIXED) (beyond, the formula's table is not resolved and the old engines are not reliable)"))
    (start == :stationary && minimum(c) > -1e-4) && throw(ArgumentError("$fn: a stationary start needs c < 0, and requires c <= -1e-4: closer to zero the variance -1/(2c) of the start is too large for the quadrature"))
    nothing
end

# the laws built (a few, the last used first), behind one lock: a law's tables are filled on first use and are not safe to
# fill from two tasks at once, so an evaluation of a law in the cache holds the lock (the threads of one vector call only
# read the tables); a law not yet in it is built without the lock (`par_with`)
const LAWS = Dict{UInt,DFPar.PQ2}()
const LAWORDER = UInt[]
const LAWLOCK = ReentrantLock()
const NLAWS = 8
# the laws of a normal component on the shift of the argument (`DFPar.SQ`: a law of LAWS, its Poisson rules and shifted
# tables), a few, behind the same lock
const SLAWS = Dict{UInt,DFPar.SQ}()
const SLAWORDER = UInt[]
"""empty the cache of laws (`empty_caches!` calls it)"""
par_clear!() = (lock(LAWLOCK) do; empty!(LAWS); empty!(LAWORDER); empty!(SLAWS); empty!(SLAWORDER); end; nothing)
"the key of a law in the cache"
par_key(D::Determ, c, c0::Float64, start::Symbol, gamma0::Float64, gls, vol) =
    hash((dkey(D), D.detrend, c isa Real ? Float64(c) : Float64.(c), c0, start, start == :fixed ? gamma0 : 0.0,
          gls === nothing ? NaN : Float64(gls), vol === nothing ? UInt(0) : dkey(vol)))
"the law of this key, now the last used, or nothing; and a law put into the cache (both with LAWLOCK held)"
function par_hit(key::UInt)
    Q = get(LAWS, key, nothing); Q === nothing && return nothing
    i = findfirst(==(key), LAWORDER); deleteat!(LAWORDER, i); push!(LAWORDER, key)
    Q
end
function par_put!(key::UInt, Q)
    haskey(LAWS, key) && return nothing
    length(LAWORDER) >= NLAWS && delete!(LAWS, popfirst!(LAWORDER))
    LAWS[key] = Q; push!(LAWORDER, key)
    nothing
end
"""the law of (D, c, c0, start, gamma0, gls, vol) from the cache, or built (call with LAWLOCK held)"""
function par_law(D::Determ, c, c0::Float64, start::Symbol, gamma0::Float64, gls, vol)
    key = par_key(D, c, c0, start, gamma0, gls, vol); Q = par_hit(key)
    Q === nothing && (Q = DFPar.parab2(D, c; c0, start, gamma0, gls, vol); par_put!(key, Q))
    Q
end
"""f(Q) for the law Q of these arguments: a law of the cache under the lock; a new one is built, and first evaluated, by the task that
asks for it, without the lock (nobody else has it yet), and goes into the cache afterwards (if keep), so that tasks that ask
for different new laws run side by side"""
function par_with(f, keep::Bool, D::Determ, c, c0::Float64, start::Symbol, gamma0::Float64, gls, vol)
    key = par_key(D, c, c0, start, gamma0, gls, vol)
    v = lock(LAWLOCK) do; Q = par_hit(key); Q === nothing ? nothing : f(Q); end
    v === nothing || return v
    Q = DFPar.parab2(D, c; c0, start, gamma0, gls, vol); w = f(Q)
    keep && lock(() -> par_put!(key, Q), LAWLOCK)
    w
end
"""the law of rho tau_{c0} + rb Z (0 < rho < 1) on the shift of the argument from the cache, or built from the law of
tau_{c0} (`par_law`; call with LAWLOCK held)"""
function par_slaw(D::Determ, c::Float64, c0::Float64, start::Symbol, gamma0::Float64, rho::Float64)
    key = hash((dkey(D), D.detrend, c, c0, start, start == :fixed ? gamma0 : 0.0, rho))
    S = get(SLAWS, key, nothing)
    if S === nothing
        S = DFPar.sq(par_law(D, c, c0, start, gamma0, nothing, nothing), rho)
        length(SLAWORDER) >= NLAWS && delete!(SLAWS, popfirst!(SLAWORDER))
        SLAWS[key] = S; push!(SLAWORDER, key)
    else
        i = findfirst(==(key), SLAWORDER); deleteat!(SLAWORDER, i); push!(SLAWORDER, key)
    end
    S
end
"""the range of the shift of the argument: the formula's (c from CMIN_PAR to PAR_CMAX, to PAR_CMAX_FIXED with a fixed start,
c <= -1e-4 with a stationary start; `par_args`)"""
shift_covers(c::Float64, fixed::Bool, stat::Bool = false) = CMIN_PAR <= c <= (fixed ? PAR_CMAX_FIXED : PAR_CMAX) && !(stat && c > -1e-4)
"""
    shift_both(D, x, c, rho, c0, start, gamma0) -> (F, f)

P(T <= x) and the density of T = rho tau_{c0} + sqrt(1 - rho^2) Z, 0 < rho < 1, at the points x by the shift of the
argument: the formula along parabolas at x/rho with the parabolic transform of tau_{c0} on the line Im om = (1 - rho^2)/
(2 rho^2), which is the Poisson average of the law's real-axis table (`DFPar.SQ`; the law and its tables cached).  A first
value costs the law's real tables on both sides and the shifted tables (5 to 40 ms on one thread for the designs DK, DU,
DT), a further one about ten microseconds.  Where a real table is not resolved (`DFPar.unresolved`, a guard of the t-ratio's
own functions) the normal average on the old engines (`mixture_both`) instead, or NaN with a fixed start, with a warning.
"""
function shift_both(D::Determ, x::Vector{Float64}, c::Float64, rho::Float64, c0::Float64, start::Symbol, gamma0::Float64)
    shift_vals(D, x, c, rho, c0, start, gamma0, 1), shift_vals(D, x, c, rho, c0, start, gamma0, 2)
end
"""the values of `shift_both` of one kind only (which = 1: F, 2: f), for `cov_eval`: F and f are separate integrals on the
shift of the argument"""
function shift_vals(D::Determ, x::Vector{Float64}, c::Float64, rho::Float64, c0::Float64, start::Symbol, gamma0::Float64, which::Int)
    S = lock(() -> par_slaw(D, c, c0, start, gamma0, rho), LAWLOCK)::DFPar.SQ
    if !S.ok
        fx = start == :fixed && gamma0 != 0          # (no value from the old engines with a fixed start, as in `handval`)
        @warn("a normal component, $(D.name), c = $c" * (c0 != 0 ? ", c0 = $c0" : "") * (start == :zero ? "" : ", start = :$start") *
              (start == :fixed ? ", gamma0 = $gamma0" : "") * ", rho = $rho: the formula along parabolas leaves the table of the " *
              "t-ratio unresolved here, and " * (fx ? "NaN is returned" : "the values are taken from the normal average on the old engines"), maxlog = 1,
              _id = hash((D.name, c, c0, start, gamma0, rho)))
        fx && return fill(NaN, length(x))
        return mixture_both(D, x, c, rho, c0, start, gamma0)[which]
    end
    lock(LAWLOCK) do
        which == 1 ? DFPar.scdf(S, x) : DFPar.spdf(S, x)
    end::Vector{Float64}
end
"""dist_cdf (which = 1) and dist_pdf (2): the formula's values at xs, and with verified = true the check (`par_verify`);
rho != 1 through the old functions (`dist_cdf_old`, `dist_pdf_old`, with all their keywords), whose normal component is
computed by the shift of the argument by default (`cov_method`, `shift_both`)"""
function par_dist(fn::String, which::Int, D::Determ, xs::AbstractVector, c; c0::Real = 0.0, start::Symbol = :zero, gamma0::Real = 0.0,
                  gls = nothing, vol = nothing, rho::Real = 1.0, verified::Bool = false, vtol::Real = 1e-9, shortcuts::Bool = DFPar.SHORTCUTS[], kw...)
    # the distribution function is returned in [0, 1]: far in the tails the rounding, of the order of the accuracy, can
    # carry a value across 0 or 1 (1 + 1.1e-10 at c = -300 with a fixed start); NaN is kept
    rho != 1 && return unit01(which, (which == 1 ? dist_cdf_old : dist_pdf_old)(D, xs, c; c0, start, gamma0, gls, vol, rho, verified, vtol, kw...))
    par_check(fn, c, kw, verified)
    par_args(fn, c, c0, start, gamma0, vol)
    xv = Float64[x for x in xs]; short = shortcuts && !verified
    if short && (k = par_classic(D, c, c0, start, gls, vol)) !== nothing
        L = DFPar.DFClassic.law(k); return which == 1 ? DFPar.DFClassic.cdf(L, xv, DFPar.nthr()) : DFPar.DFClassic.pdf(L, xv, DFPar.nthr())
    end
    v = par_with(Q -> which == 1 ? DFPar.pcdf(Q, xv, short) : DFPar.ppdf(Q, xv, short), true, D, c, Float64(c0), start, Float64(gamma0), gls, vol)::Vector{Float64}
    verified && par_verify(fn, which, v, D, xv, c, Float64(c0), start, Float64(gamma0), gls, vol, Float64(vtol), kw)
    unit01(which, v)
end
"""-1, 0, 1 if the law is one of the three without a parameter (`DFClassic`: trend(-1), trend(0), trend(1) at c = c0 = 0, a zero start, a constant
variance, no GLS detrending), else nothing"""
function par_classic(D::Determ, c, c0::Real, start::Symbol, gls, vol)
    (all(iszero, c) && (c isa Real || length(c) == 1 && vol !== nothing) && c0 == 0 && start == :zero && gls === nothing && (vol === nothing || nregimes(vol) == 1)) || return nothing
    for (i, E) in enumerate(CLASSIC_D); D.C == E.C && D.loc == E.loc && D.br == E.br && D.detrend == E.detrend && return i - 2; end
    nothing
end
const CLASSIC_D = (trend(-1), trend(0), trend(1))
unit01(which::Int, v) = which == 1 ? clamp.(v, 0.0, 1.0) : v
# ---------- many laws in one call: the threads over the laws, each law on one of them ----------
"the i-th of a (one for every law, or a Ref: the same for all)"
each1(a, i::Int) = a isa AbstractVector ? a[i] : a isa Base.RefValue ? a[] : a
"""vals(i) -> the value of element i of N, whose law has the key keys[i]: the elements of one law go to one task, which runs serially
(`DFPar.serially`), four tasks at a time on four threads; g(is, keep) computes the elements is of one law"""
function over_laws(g, keys::Vector{UInt})
    pos = Dict{UInt,Int}(); groups = Vector{Int}[]
    for (i, k) in enumerate(keys); j = get!(pos, k, length(groups) + 1); j > length(groups) ? push!(groups, [i]) : push!(groups[j], i); end
    m = length(groups); keep = m <= NLAWS; nt = min(DFPar.nthr(), m)
    nt <= 1 && (for G in groups; g(G, keep); end; return nothing)
    nxt = Threads.Atomic{Int}(1)
    blas1() do
        @sync for _ in 1:nt
            Threads.@spawn DFPar.serially() do
                while (j = Threads.atomic_add!(nxt, 1)) <= m; g(groups[j], keep); end
            end
        end
    end
    nothing
end
function each_args(fn::String, a...)
    n = 0
    for v in a
        v isa AbstractVector || continue
        n == 0 && (n = length(v)); length(v) == n || throw(ArgumentError("$fn: the vectors must have one length, an element a law; there are lengths $n and $(length(v))"))
        firstindex(v) == 1 || throw(ArgumentError("$fn: the vectors must be indexed from 1"))
    end
    any(v -> v isa AbstractVector, a) || throw(ArgumentError("$fn: at least one argument must be a vector, an element a law"))
    n
end
"""
    dist_cdf_each(D, x, c = 0; c0, start, gamma0, gls, vol) -> F
    dist_quantile_each(D, p, c = 0; c0, start, gamma0, gls, vol) -> q

`dist_cdf` and `dist_quantile` for many laws in one call, the laws spread over the threads (one thread a law): D, x (or p), c, c0,
gamma0, gls and vol are each one value for all, or a vector of N, whose i-th elements make up the i-th law; the result is the
vector of the N values.  So

    dist_cdf_each(D, tau, 0.0; vol = paths)          # p-values of many series, each with its own variance path
    dist_cdf_each(D, cv, -30.0:0.0)                  # the power curve of the test with critical value cv
    dist_quantile_each(D, 0.05, 0.0; vol = paths)    # a critical value for each path

An element of x may itself be a vector of arguments (the same for every law: Ref([-3.0, -2.0])), and its result is then one.  A c for
each regime is an element that is a vector.  Equal laws are computed once.  Many new laws (more than $(NLAWS)) do not enter the
cache.
"""
function dist_cdf_each(D, x, c = 0.0; c0 = 0.0, start::Symbol = :zero, gamma0 = 0.0, gls = nothing, vol = nothing, shortcuts::Bool = DFPar.SHORTCUTS[])
    fn = "dist_cdf_each"; n = each_args(fn, D, x, c, c0, gamma0, gls, vol)
    a(i) = (each1(D, i)::Determ, each1(c, i), Float64(each1(c0, i)), start, Float64(each1(gamma0, i)), each1(gls, i), each1(vol, i))
    for i in 1:n; d = a(i); par_args(fn, d[2], d[3], start, d[5], d[7]); end
    one1 = !(x isa Union{AbstractVector{<:AbstractVector},Base.RefValue{<:AbstractVector}})
    out = one1 ? Vector{Float64}(undef, n) : Vector{Vector{Float64}}(undef, n)
    over_laws([par_key(a(i)...) for i in 1:n]) do is, keep
        xs = one1 ? Float64[each1(x, i) for i in is] : reduce(vcat, [Float64.(each1(x, i)) for i in is])
        d = a(is[1]); k = shortcuts ? par_classic(d[1], d[2], d[3], d[4], d[6], d[7]) : nothing
        v = k !== nothing ? DFPar.DFClassic.cdf(DFPar.DFClassic.law(k), xs, 1) : unit01(1, par_with(Q -> DFPar.pcdf(Q, xs, shortcuts), keep, d...)::Vector{Float64}); o = 0
        for (k, i) in enumerate(is)
            if out isa Vector{Float64}; out[i] = v[k]; else; m = length(each1(x, i)); out[i] = v[o+1:o+m]; o += m; end
        end
    end
    out
end
"""
    dist_quantile_each(D, p, c = 0; c0, start, gamma0, gls, vol) -> q

The quantiles of many laws in one call, the laws spread over the threads; the arguments as for `dist_cdf_each`.
"""
function dist_quantile_each(D, p, c = 0.0; c0 = 0.0, start::Symbol = :zero, gamma0 = 0.0, gls = nothing, vol = nothing, shortcuts::Bool = DFPar.SHORTCUTS[])
    fn = "dist_quantile_each"; n = each_args(fn, D, p, c, c0, gamma0, gls, vol)
    a(i) = (each1(D, i)::Determ, each1(c, i), Float64(each1(c0, i)), start, Float64(each1(gamma0, i)), each1(gls, i), each1(vol, i))
    for i in 1:n; d = a(i); par_args(fn, d[2], d[3], start, d[5], d[7]); 0 < each1(p, i) < 1 || throw(ArgumentError("$fn: p must lie in (0, 1)")); end
    out = Vector{Float64}(undef, n)
    over_laws([par_key(a(i)...) for i in 1:n]) do is, keep
        d = a(is[1]); k = shortcuts ? par_classic(d[1], d[2], d[3], d[4], d[6], d[7]) : nothing; ps = Float64[each1(p, i) for i in is]
        v = k !== nothing ? [DFPar.DFClassic.quantile(DFPar.DFClassic.law(k), x) for x in ps] :
            par_with(Q -> shortcuts ? DFPar.pquantiles(Q, ps) : [DFPar.pquantile(Q, x; x0 = -1.5, tol = 1e-11) for x in ps], keep, d...)::Vector{Float64}
        for (k, i) in enumerate(is); out[i] = v[k]; end
    end
    out
end
"""dist_quantile: the formula's quantiles of the p of a vector, and with verified = true F(x) - p by the old checked evaluation"""
par_quantile(fn::String, D::Determ, p::Real, c; kw...) = par_quantiles(fn, D, [Float64(p)], c; kw...)[1]
function par_quantiles(fn::String, D::Determ, p::AbstractVector, c; x0 = nothing, tol = nothing, c0::Real = 0.0, start::Symbol = :zero,
                       gamma0::Real = 0.0, gls = nothing, vol = nothing, rho::Real = 1.0, verified::Bool = false, vtol::Real = 1e-9, shortcuts::Bool = DFPar.SHORTCUTS[], kw...)
    if rho != 1                                          # (the old function with the keywords given, its own defaults otherwise)
        okw = (; (x0 === nothing ? () : (; x0))..., (tol === nothing ? () : (; tol))..., (verified ? (; verified, vtol) : ())...)
        return Float64[dist_quantile_old(D, pk, c; c0, start, gamma0, gls, vol, rho, okw..., kw...) for pk in p]
    end
    short = shortcuts && !verified && (x0 === nothing || x0 == -1.5) && (tol === nothing || tol == 1e-11)      # (other settings: the method)
    x0 = x0 === nothing ? -1.5 : x0; tol = tol === nothing ? 1e-11 : tol
    par_check(fn, c, kw, verified)
    par_args(fn, c, c0, start, gamma0, vol)
    all(x -> 0 < x < 1, p) || throw(ArgumentError("$fn: p must lie in (0, 1)"))
    search_args(fn, "x0", x0, tol); ps = Float64[x for x in p]; isempty(ps) && return ps
    if short && (k = par_classic(D, c, c0, start, gls, vol)) !== nothing; L = DFPar.DFClassic.law(k); return [DFPar.DFClassic.quantile(L, x) for x in ps]; end
    q = par_with(Q -> short ? DFPar.pquantiles(Q, ps; x0, tol) : [DFPar.pquantile(Q, x; x0, tol) for x in ps], true, D, c, Float64(c0), start, Float64(gamma0), gls, vol)::Vector{Float64}
    if verified; for i in eachindex(q); par_verify(fn, 1, [ps[i]], D, [q[i]], c, Float64(c0), start, Float64(gamma0), gls, vol, Float64(vtol), kw) || (q[i] = NaN); end; end
    q
end
"""
    DFLimit.shortcuts!(on::Bool) -> on

Turns the two shortcuts on (the default) or off for every later call; a call may also say so itself, by the keyword shortcuts = false of `dist_cdf`,
`dist_pdf`, `dist_quantile`, `dist_cdf_each`, `dist_quantile_each`, `ltratio_cdf`, `ltratio_pdf` and `ltratio_icdf`.  With shortcuts = false every
value comes from the method, for every law: the table of the parabolic transform and one integral a value.  The shortcuts are

 1. the three laws without a parameter (no deterministic terms, an intercept, a linear trend; c = c0 = 0, a zero start, a constant variance) from fixed coefficients,
    computed in extended precision (`DFClassic`): no table is built;
 2. for any other law, in a call with $(100) arguments or more on a stretch of two units of q, F and the density from polynomials fitted to the
    method's own values, which they reproduce to 1e-12 (`QFit`); and $(40) quantiles or more of one law by Newton's method on them, the last step with the method.

verified = true, and a quantile with x0 or tol other than the default, use the method.
"""
shortcuts!(on::Bool) = (DFPar.SHORTCUTS[] = on)
"""verified = true: the values v (which = 1 the distribution function, 2 the density) at xs a second time by the old
checked evaluation: the classical engine with verified = true for a classical case without vol, the general engine's
checked inversion (verified = true) otherwise.  Where the two differ by more than vtol (the density relative to
max(1, f)), or the second evaluation has no value (NaN), the value is not verified: v is set to NaN there, and a warning
names the largest difference with both values.  (Until 19 December 2026 the formula's value was returned with the
warning; in the laws with a fixed start and two breaks or more that were wrong then, it was the wrong one of the two.
Neither value is the checked one when they differ, so none is returned; a larger vtol accepts a looser agreement.)
Where the old engines refuse the case, or fail in it, an ArgumentError.  Returns whether every value was verified."""
function par_verify(fn::String, which::Int, v::Vector{Float64}, D::Determ, xs::Vector{Float64}, c, c0::Float64, start::Symbol,
                    gamma0::Float64, gls, vol, vtol::Float64, kw)
    cas = (vol === nothing && c isa Real) ? DFPar.TOP.classical_case(D, start, gls) : nothing
    eng = cas === nothing ? "the general engine's checked inversion on paths" : "the classical engine (case $cas, verified = true)"
    w = try
        if cas !== nothing
            Float64.(vec(DFPar.TOP.DFExact.ltratio_dist_old(which == 1 ? 2 : 1, xs, cas, Float64(c); c0, g0 = start == :fixed ? gamma0 : 0.0,
                                                       verified = true, engine = :classical)))
        else
            (which == 1 ? dist_cdf_old : dist_pdf_old)(D, xs, c; c0, start, gamma0, gls, vol, verified = true, vtol, kw...)
        end
    catch err
        err isa SingularException &&
            throw(ArgumentError("$fn: verified = true: the second evaluation of this case failed ($eng: a singular system)"))
        err isa ArgumentError || rethrow()
        throw(ArgumentError("$fn: verified = true: there is no second evaluation of this case (the old engines refuse it: $(sprint(showerror, err)))"))
    end
    d = [abs(v[k] - w[k]) / (which == 2 ? max(1.0, abs(w[k])) : 1.0) for k in eachindex(v)]
    # (the finite arguments, and not the density's infinite value at x*, as the C and MATLAB engines: those stay as they are)
    bad = [isfinite(xs[k]) && !(which == 2 && isinf(v[k])) && !(d[k] <= vtol) for k in eachindex(v)]
    any(bad) || return true
    nn = count(k -> bad[k] && isnan(w[k]) && !isnan(v[k]), eachindex(v))
    kb = [k for k in eachindex(v) if bad[k] && !isnan(d[k])]
    if !isempty(kb)
        k = kb[argmax(d[kb])]
        @warn("$fn, verified = true: the formula along parabolas and $eng differ by $(d[k]) at x = $(xs[k]) " *
              "($(v[k]) and $(w[k])), more than vtol = $vtol; NaN is returned at the $(length(kb)) argument" * (length(kb) == 1 ? "" : "s") *
              " where they differ by more")
    end
    nn > 0 && @warn("$fn, verified = true: $eng has no value at $nn argument" * (nn == 1 ? "" : "s") *
                    " (the first: x = $(xs[findfirst(k -> bad[k] && isnan(w[k]) && !isnan(v[k]), eachindex(v))])); NaN is returned there")
    for k in eachindex(v); bad[k] && (v[k] = NaN); end
    false
end
