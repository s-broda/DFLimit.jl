# =====================================================================================================================
# The parabolic transform for several arguments at once (part of the module DFPar)
# =====================================================================================================================
# `psid` with c0 = 0, a zero or a normal start and c <= 0: the map is u = z/sqrt(om), and on a node z_j of the grid the
# integrand is E_j P_j(u)^{-1/2} exp(-i lam u) with P_j(u) = sum_m C_mj (i sg u)^m.  The same nodes serve every om, so the
# panels are summed for a batch of arguments L together: the inner loops run over the batch and the compiler vectorizes them
# (`psid` takes one L and runs over the nodes, with a complex square root and sine and cosine each).  What is left out for
# speed changes nothing beyond rounding: the coefficients with i sg taken in once per table, exp(-i lam u) = exp(-i lam u_mid)
# K_g with K the factor at the reference node (the pairs +-x_g share a sine and cosine), 1{u < 1} by its integral over a
# panel, and Filon's factor by its parity.  The batch shares the first panel [0, e] of its smallest L.
"PSIBATCH[]: the table of Psi by batches where they apply (`batchable`); false: one argument at a time (`psid`), a check"
const PSIBATCH = Ref(true)
const BATCHTHR = 24                                  # batches (20 us each) from which the threads are worth waking
const NBAT = 16                                      # arguments a batch (at most)

"a panel's nodes after a cut (`splitdata!`)"
const SplitData{R1,R} = @NamedTuple{z::Vector{Float64}, E::Vector{ComplexF64}, C::Vector{NTuple{R1,ComplexF64}}, N::Vector{NTuple{R,ComplexF64}}}
"the grid's data for one side sg, for the batches: E and the coefficients of P in u, node after node"
struct BData{R1,R}
    E::Vector{ComplexF64}; C::Vector{NTuple{R1,ComplexF64}}           # the grid's nodes
    fE::Vector{ComplexF64}; fC::Vector{NTuple{R1,ComplexF64}}         # the nodes of the rules on [0, e]
    N::Vector{NTuple{R,ComplexF64}}; fN::Vector{NTuple{R,ComplexF64}}     # a fixed start: those of s N(s)/s times i sg, in u
    lp::Vector{Float64}; lf::Vector{Float64}         # the panels' integral of 1/z by the Gauss rule; of the rules on [0, e]
    sg::Int; sp::Dict{Tuple{Int,Int},SplitData{R1,R}}; lk::ReentrantLock
end
function bdata(Q::PQ2, sg::Int, ::Val{R1}, ::Val{R}) where {R1,R}
    f(E) = sg < 0 ? conj.(E) : copy(E)
    function g(C)
        ph = ntuple(m -> (1.0im)^(m - 1), Val(R1))   # ((i sg)^m C, conjugated for sg < 0: i^m conj(C))
        [ntuple(m -> ph[m] * (sg < 0 ? conj(C[m, j]) : C[m, j]), Val(R1)) for j in 1:size(C, 2)]
    end
    h(N, n) = Q.g02 == 0 ? [ntuple(m -> 0.0im, Val(R)) for j in 1:n] : [ntuple(m -> (1.0im)^m * (sg < 0 ? conj(N[m, j]) : N[m, j]), Val(R)) for j in 1:n]
    np = length(Q.edges) - 1
    lp = [(hh = (Q.edges[p+1] - Q.edges[p]) / 2; hh * sum(GW[k] / Q.z[NG*(p-1)+k] for k in 1:NG)) for p in 1:np]
    lf = [(k = NG * (s - 1); e = Q.fz[k+1] / (0.5 + 0.5 * GX[1]); e / 2 * sum(GW[i] / Q.fz[k+i] for i in 1:NG)) for s in 1:length(Q.fz)÷NG]
    BData{R1,R}(f(Q.E), g(Q.C), f(Q.fE), g(Q.fC), h(Q.N, length(Q.E)), h(Q.fN, length(Q.fE)), lp, lf, sg, Dict{Tuple{Int,Int},SplitData{R1,R}}(), ReentrantLock())
end
batchable(Q::PQ2) = PSIBATCH[] && !Q.far && Q.cpk == 0 && isempty(Q.pkok) && ((Q.c0 == 0 && Q.g02 == 0 && Q.gsub == 1) || BATCHGEN[])
"(false: only the laws with c0 = 0 and a zero or normal start go by batches)"
const BATCHGEN = Ref(true)

struct BWork
    si::Vector{Float64}; pr::Vector{Float64}; pi::Vector{Float64}     # 1/sqrt(om), the last P^{-1/2} (its branch)
    Kr::Matrix{Float64}; Ki::Matrix{Float64}         # the factor at x_g > 0 (g = 9:16), lanes first
    cr::Vector{Float64}; ci::Vector{Float64}         # exp(-i lam u_mid)
    tr::Vector{Float64}; ti::Vector{Float64}; dr::Vector{Float64}; di::Vector{Float64}
    a::Vector{Float64}; J::Matrix{Float64}; sr::Vector{Float64}; si2::Vector{Float64}
    M::Matrix{Float64}; bx::Vector{Float64}; bi::Vector{Float64}; m1::Vector{Float64}; m2::Vector{Float64}; m3::Vector{Float64}     # `bfactor!`
    ao::Vector{Float64}; T::Matrix{Float64}; p0::Vector{Float64}; q0::Vector{Float64}; act::Vector{Bool}; pf::Vector{Int}; ml::Vector{Int}; c0::Vector{Float64}     # each argument's own choices
end
BWork() = (v() = zeros(NBAT); m(k) = zeros(NBAT, k); BWork(v(), v(), v(), m(NG ÷ 2), m(NG ÷ 2), v(), v(), v(), v(), v(), v(), v(), m(NG + 1), v(), v(), m(NG), v(), v(), v(), v(), v(), v(), m(4), v(), v(), zeros(Bool, NBAT), zeros(Int, NBAT), zeros(Int, NBAT), v()))

# sine and cosine in a loop that vectorizes: reduction by pi/2 in three parts (|x| <= 1e6), the kernels of fdlibm
const SC1 = 1.5707963267341256; const SC2 = 6.077100506303966e-11; const SC3 = 2.0222662487959506e-21
@inline function sincosv(x::Float64)
    fn = round(x * 0.6366197723675814); n = unsafe_trunc(Int64, fn)
    r = muladd(-fn, SC1, x); r = muladd(-fn, SC2, r); r = muladd(-fn, SC3, r); z = r * r
    s = muladd(r * z, evalpoly(z, (-1.66666666666666324348e-01, 8.33333333332248946124e-03, -1.98412698298579493134e-04, 2.75573137070700676789e-06, -2.50507602534068634195e-08, 1.58969099521155010221e-10)), r)
    c = muladd(z * z, evalpoly(z, (4.16666666666666019037e-02, -1.38888888888741095749e-03, 2.48015872894767294178e-05, -2.75573143513906633035e-07, 2.08757232129817482790e-09, -1.13596475577881948265e-11)), muladd(-0.5, z, 1.0))
    odd = (n & 1) != 0; a = ifelse(odd, c, s); b = ifelse(odd, s, c)
    ifelse((n & 2) != 0, -a, a), ifelse(((n + 1) & 2) != 0, -b, b)
end
"(sin, cos) of x[1:n] into s, c"
function sincosn!(s, c, os::Int, x::Vector{Float64}, f::Float64, n::Int)
    big = false
    @inbounds for l in 1:n; big |= abs(x[l] * f) > 1e5; end
    @inbounds @simd ivdep for l in 1:n; a, b = sincosv(x[l] * f); s[os+l] = a; c[os+l] = b; end
    big && @inbounds for l in 1:n; abs(x[l] * f) > 1e5 && ((s[os+l], c[os+l]) = sincos(x[l] * f)); end
    nothing
end

"P(u) and P'(u) by Horner's rule for real u"
@inline hstep(u::Float64, ::Tuple{}, a, b, da, db) = (a, b, da, db)
@inline function hstep(u::Float64, c::Tuple{Any,Vararg{Any}}, a, b, da, db)
    x = c[end]
    hstep(u, Base.front(c), muladd(a, u, real(x)), muladd(b, u, imag(x)), muladd(da, u, a), muladd(db, u, b))
end

"""the factor K_g at the nodes x_g > 0 for the lanes 1:n, whose |a| increase or decrease along the batch: exp(i a x_g) below AF, Filon's
factor sum_k (2k + 1) i^k j_k(a) P_k(x_g) above (its real part even in x, its imaginary part odd)"""
function bfactor!(W::BWork, n::Int, big::Bool)
    H = NG ÷ 2
    if !big
        for g in 1:H; sincosn!(W.Ki, W.Kr, NBAT * (g - 1), W.a, GX[H+g], n); end
        return nothing
    end
    J = W.J; a = W.a
    sincosn!(W.sr, W.si2, 0, a, 1.0, n)              # (a < 0 always: |a| and the parity at the end)
    # upwards for |a| > NG + 1/2, downwards (Miller, from order NG + 26) below it: each for all lanes at once if any needs it
    x = W.bx; ix = W.bi; M = W.M; xmin = Inf; xmax = 0.0
    @inbounds for l in 1:n; x[l] = abs(a[l]); ix[l] = 1 / x[l]; xmin = min(xmin, x[l]); xmax = max(xmax, x[l]); end
    if xmax > NG + 0.5
        @inbounds @simd ivdep for l in 1:n
            j0 = -W.sr[l] * ix[l]; J[l, 1] = j0; J[l, 2] = (j0 - W.si2[l]) * ix[l]
        end
        @inbounds for k in 1:NG-2; f = 2k + 1.0; @simd ivdep for l in 1:n; J[l, k+2] = muladd(f * ix[l], J[l, k+1], -J[l, k]); end; end
    end
    if xmin <= NG + 0.5
        fp = W.m1; fc = W.m2; S = W.m3
        @inbounds for l in 1:n; fp[l] = 0; fc[l] = 1e-150; S[l] = 0; end
        @inbounds for k in NG+26:-1:1
            f = 2k + 1.0
            @simd ivdep for l in 1:n
                c = fc[l]; S[l] = muladd(f * c, c, S[l]); fm = muladd(f * ix[l], c, -fp[l]); fp[l] = c; fc[l] = fm
            end
            k <= NG && @simd ivdep for l in 1:n; M[l, k] = fc[l]; end
        end
        @inbounds for l in 1:n
            x[l] > NG + 0.5 && continue
            c = fc[l]; sc = 1 / sqrt(S[l] + c * c); j0 = -W.sr[l] * ix[l]; j1 = (j0 - W.si2[l]) * ix[l]
            (abs(j0) >= abs(j1) ? sign(j0) != sign(M[l, 1]) : sign(j1) != sign(M[l, 2])) && (sc = -sc)
            for k in 1:NG; J[l, k] = M[l, k] * sc; end
        end
    end
    @inbounds for g in 1:H                           # (j_k(-x) = (-1)^k j_k(x): the odd k, the imaginary part, change sign)
        for l in 1:n; W.Kr[l, g] = 0; W.Ki[l, g] = 0; end
        for k in 1:2:NG
            p = PLR[k, H+g]; q = PLI[k+1, H+g]
            @simd ivdep for l in 1:n; W.Kr[l, g] = muladd(p, J[l, k], W.Kr[l, g]); W.Ki[l, g] = muladd(-q, J[l, k+1], W.Ki[l, g]); end
        end
    end
    nothing
end

"`bfactor!` with each lane's own choice: Filon's factor from |a| = AF on (either sign), the plain one below"
@fused function bfactors!(W::BWork, n::Int)
    a = W.a; ao = W.ao; amx = 0.0; amn = Inf; ap = false
    @inbounds for l in 1:n; ao[l] = a[l]; x = abs(a[l]); amx = max(amx, x); amn = min(amn, x); ap |= a[l] > 0; end
    amx >= AF || return bfactor!(W, n, false)
    @inbounds for l in 1:n; a[l] = -max(abs(ao[l]), 0.3); end
    bfactor!(W, n, true); (amn >= AF && !ap) && return nothing
    Kr = W.Kr; Ki = W.Ki
    @inbounds for g in 1:NG÷2
        x = GX[NG÷2+g]
        @simd ivdep for l in 1:n
            sn, cs = sincosv(ifelse(abs(ao[l]) < AF, ao[l], 0.0) * x); k = Ki[l, g]
            Kr[l, g] = ifelse(abs(ao[l]) < AF, cs, Kr[l, g]); Ki[l, g] = ifelse(abs(ao[l]) < AF, sn, ifelse(ao[l] > 0, -k, k))
        end
    end
    nothing
end
# A value must not depend on the other arguments of its batch: a panel is computed for all the lanes, into W.T, once for each choice (the first
# panel, the pieces of a split) that occurs, and kept only for the lanes that make it (W.act)
@inline function lanes0!(W::BWork, n::Int)
    T = W.T; @inbounds for l in 1:n; W.p0[l] = W.pr[l]; W.q0[l] = W.pi[l]; T[l, 1] = 0; T[l, 2] = 0; T[l, 3] = 0; T[l, 4] = 0; end
end
@inline function lanes1!(S::Matrix{Float64}, W::BWork, n::Int)
    T = W.T
    @inbounds for l in 1:n
        if W.act[l]; S[l, 1] += T[l, 1]; S[l, 2] += T[l, 2]; S[l, 3] += T[l, 3]; S[l, 4] += T[l, 4]
        else; W.pr[l] = W.p0[l]; W.pi[l] = W.q0[l]; end
    end
end

rsqrt(x::Float64) = Base.sqrt_llvm(x)                # (without the test for x < 0, whose branch keeps a loop from being vectorized)
"one node of a panel for the lanes 1:n, with the weight w and the factor (Kr, sk Ki) at offset ok"
@inline function bnode!(W::BWork, n::Int, z::Float64, E::ComplexF64, C::NTuple{R1,ComplexF64}, lam::Float64, w::Float64, ok::Int, sk::Float64) where {R1}
    si = W.si; pr = W.pr; pi_ = W.pi; Kr = W.Kr; Ki = W.Ki; tr = W.tr; ti = W.ti; dr = W.dr; di = W.di
    er = w * real(E); ei = w * imag(E); ct = C[R1]; cf = Base.front(C)
    @inbounds @simd ivdep for l in 1:n
        u = z * si[l]
        a, b, da, db = hstep(u, cf, real(ct), imag(ct), 0.0, 0.0)
        m2 = 1 / muladd(a, a, b * b); m = rsqrt(m2)  # 1/|P|^2, 1/|P|
        xr = a * m2; xi = -b * m2                    # 1/P
        h = rsqrt(0.5 * (m + abs(xr))); k = 0.5 * xi / h           # the root of 1/P, then its branch
        rr = ifelse(xr >= 0, h, abs(k)); ri = ifelse(xr >= 0, k, copysign(h, xi))
        f = copysign(1.0, muladd(rr, pr[l], ri * pi_[l])); rr *= f; ri *= f; pr[l] = rr; pi_[l] = ri
        vr = muladd(er, rr, -(ei * ri)); vi = muladd(er, ri, ei * rr)               # E w P^{-1/2}
        kr = Kr[ok+l]; ki = sk * Ki[ok+l]
        fr = muladd(vr, kr, -(vi * ki)); fi = muladd(vr, ki, vi * kr)
        u4 = 0.25 * u                                # -(u/2)(-i lam - P'/(2P))
        gr = u4 * muladd(da, xr, -(db * xi)); gi = u4 * muladd(da, xi, muladd(db, xr, 2 * lam))
        tr[l] += fr; ti[l] += fi; dr[l] = muladd(fr, gr, muladd(-fi, gi, dr[l])); di[l] = muladd(fr, gi, muladd(fi, gr, di[l]))
    end
    nothing
end
"the panel of nodes o + 1:o + 16 with half-width hh and midpoint mid, added to the sums S (lanes x 4)"
@fused function bpanel!(S::Matrix{Float64}, W::BWork, n::Int, zs::Vector{Float64}, E::Vector{ComplexF64}, C::Vector{NTuple{R1,ComplexF64}}, o::Int, hh::Float64, mid::Float64, lam::Float64) where {R1}
    si = W.si; a = W.a
    @inbounds for l in 1:n; a[l] = -lam * hh * si[l]; end
    bfactors!(W, n)
    sincosn!(W.ci, W.cr, 0, si, -lam * mid, n)
    tr = W.tr; ti = W.ti; dr = W.dr; di = W.di; H = NG ÷ 2
    @inbounds for l in 1:n; tr[l] = 0; ti[l] = 0; dr[l] = 0; di[l] = 0; end
    @inbounds for g in 1:NG
        gg = g <= H ? H + 1 - g : g - H
        bnode!(W, n, zs[o+g], E[o+g], C[o+g], lam, GW[g], NBAT * (gg - 1), g <= H ? -1.0 : 1.0)
    end
    cr = W.cr; ci = W.ci
    @inbounds @simd ivdep for l in 1:n
        S[l, 1] += hh * (cr[l] * tr[l] - ci[l] * ti[l]); S[l, 2] += hh * (cr[l] * ti[l] + ci[l] * tr[l])
        S[l, 3] += hh * (cr[l] * dr[l] - ci[l] * di[l]); S[l, 4] += hh * (cr[l] * di[l] + ci[l] * dr[l])
    end
    nothing
end
const SPANL = 6.0                                    # the range of L in a batch at most

"""Psi and dPsi/dL at L[idx[i]], i = i1:i2 (at most NBAT, increasing in L), into v, d; false where the first panel of `psid`
does not apply (L far down: `psid` extrapolates there)"""
function psibatch!(v::Vector{ComplexF64}, d::Vector{ComplexF64}, L::Vector{Float64}, idx::Vector{Int}, i1::Int, i2::Int, Q::PQ2, sg::Int,
                   B::BData, W::BWork, S::Matrix{Float64})
    n = NBAT; edges = Q.edges; np = length(edges) - 1; lam = Q.lam; p1 = np       # (always full batches, the last argument in the lanes left: the same code for every lane)
    @inbounds for l in 1:n                           # (the choice of `psid` for each L)
        som = exp(L[idx[min(i1 + l - 1, i2)]] / 2); Rf = min(0.9 * sqrt(Q.Rt), som / Q.mumax); pf = 0
        for p in 2:np
            e = edges[p+1]
            (e < 1 && e <= Q.zm && e <= FPF[] * Rf) || break
            Q.fslot[p] > 0 || continue
            lam * e / (2 * som) <= 8 || break
            pf = p
        end
        pf == 0 && return false
        W.pf[l] = pf; p1 = min(p1, pf); W.si[l] = exp(-L[idx[min(i1 + l - 1, i2)]] / 2); W.pr[l] = 1; W.pi[l] = 0
    end
    fill!(S, 0.0)
    for p in p1:np
        lo, hi = edges[p], edges[p+1]; go = false; new = false
        @inbounds for l in 1:n; W.act[l] = W.pf[l] < p; go |= W.act[l]; new |= W.pf[l] == p; W.act[l] && hi <= 1.0 && (W.c0[l] += B.lp[p]); end
        if go; lanes0!(W, n); bpanel!(W.T, W, n, Q.z, B.E, B.C, NG * (p - 1), (hi - lo) / 2, (lo + hi) / 2, lam); lanes1!(S, W, n); end
        if new
            k = Q.fslot[p]; @inbounds for l in 1:n; W.act[l] = W.pf[l] == p; W.act[l] && (W.c0[l] = B.lf[k]); end
            lanes0!(W, n); bpanel!(W.T, W, n, Q.fz, B.fE, B.fC, NG * (k - 1), hi / 2, hi / 2, lam); lanes1!(S, W, n)
        end
    end
    @inbounds for l in 1:i2-i1+1
        i = idx[i1+l-1]; v[i] = complex(S[l, 1] - W.c0[l] - L[i] / 2, S[l, 2]); d[i] = complex(S[l, 3] - 0.5, S[l, 4])
    end
    true
end

# ---- the general panel: a fixed start (the factor exp{g0^2 s N/P}, whose phase is taken into Filon's) and a = -sg c0 > 0 (u no longer
# proportional to z): `pansum` on sixteen arguments
struct GWork
    Fr::Matrix{Float64}; Fi::Matrix{Float64}; Dr::Matrix{Float64}; Di::Matrix{Float64}; U::Matrix{Float64}     # lanes x nodes
    x8::Vector{Float64}; x9::Vector{Float64}; dph::Vector{Float64}; um::Vector{Float64}; th::Vector{Float64}; om::Vector{Float64}; y::Vector{Float64}
    c::Vector{Float64}; s::Vector{Float64}; lg::Vector{Float64}; dlg::Vector{Float64}
end
GWork() = (m() = zeros(NBAT, NG); v() = zeros(NBAT); GWork(m(), m(), m(), m(), m(), v(), v(), v(), v(), v(), v(), v(), v(), v(), v(), v()))
@inline cmul(a, b, c, d) = muladd(a, c, -(b * d)), muladd(a, d, b * c)
@inline function gnode!(W::BWork, G::GWork, n::Int, z::Float64, E::ComplexF64, C::NTuple{R1,ComplexF64}, N::NTuple{R,ComplexF64}, g02::Float64, a::Float64, lam::Float64, w::Float64, g::Int, ::Val{FX}) where {R1,R,FX}
    si = W.si; pr = W.pr; pi_ = W.pi; er = real(E); ei = imag(E); ct = C[R1]; cf = Base.front(C); nt = N[R]; nf = Base.front(N)
    Fr = G.Fr; Fi = G.Fi; Dr = G.Dr; Di = G.Di; U = G.U; om = G.om; y = G.y; lg = G.lg; dlg = G.dlg; iz = 1 / z; a2 = a * a; z2 = z * z
    @inbounds @simd ivdep for l in 1:n
        rt = rsqrt(muladd(4 * om[l], z2, a2)); ir = 1 / rt; u = 2 * z2 / (a + rt); gw = (a + rt) * ir; du = -om[l] * u * u * ir; dg = -2 * a * om[l] * z2 * ir * ir * ir
        pa, pb, da, db = hstep(u, cf, real(ct), imag(ct), 0.0, 0.0)
        m2 = 1 / muladd(pa, pa, pb * pb); m = rsqrt(m2); xr = pa * m2; xi = -pb * m2
        h = rsqrt(0.5 * (m + abs(xr))); k = 0.5 * xi / h
        rr = ifelse(xr >= 0, h, abs(k)); ri = ifelse(xr >= 0, k, copysign(h, xi))
        f = copysign(1.0, muladd(rr, pr[l], ri * pi_[l])); rr *= f; ri *= f; pr[l] = rr; pi_[l] = ri
        vr, vi = cmul(er, ei, rr, ri); qr, qi = cmul(da, db, xr, xi)               # v = E P^{-1/2}, P'/P
        gr = -0.5 * qr; gi = -0.5 * qi
        if FX                                        # X = g0^2 u n(u)/P, X' = g0^2 {(n + u n')/P - u n/P P'/P}
            na, nb, ea, eb = hstep(u, nf, real(nt), imag(nt), 0.0, 0.0)
            br, bi = cmul(na, nb, xr, xi); cr, ci = cmul(muladd(u, ea, na), muladd(u, eb, nb), xr, xi); hr, hi = cmul(u * br, u * bi, qr, qi)
            gr += g02 * (cr - hr); gi += g02 * (ci - hi); Xr = g02 * u * br; Xi = g02 * u * bi; y[l] = Xi
            e = expv(min(Xr, 700.0)); sn, cs = sincosv(Xi); vr, vi = cmul(vr, vi, e * cs, e * sn)
        end
        Fr[l, g] = w * vr * gw; Fi[l, g] = w * vi * gw; U[l, g] = u
        kr = muladd(gw * du, gr, dg); ki = gw * du * (gi - lam); dr, di = cmul(vr, vi, kr, ki)
        Dr[l, g] = w * dr; Di[l, g] = w * di
        lg[l] = muladd(w * iz, gw, lg[l]); dlg[l] = muladd(w * iz, dg, dlg[l])
    end
    nothing
end
"the panel of nodes o + 1:o + 16 with half-width hh and midpoint mid, added to the sums S (lanes x 4); sub: less int g/z"
function gpanel!(S::Matrix{Float64}, W::BWork, G::GWork, n::Int, zs::Vector{Float64}, E::Vector{ComplexF64}, C::Vector{NTuple{R1,ComplexF64}}, N::Vector{NTuple{R,ComplexF64}},
                 o::Int, hh::Float64, mid::Float64, lam::Float64, a::Float64, g02::Float64, sub::Bool, fx::Val{FX}) where {R1,R,FX}
    H = NG ÷ 2; om = G.om; um = G.um; th = G.th; dph = G.dph; lg = G.lg; dlg = G.dlg; ka = W.a; U = G.U
    @inbounds for l in 1:n
        rt = sqrt(a * a + 4 * om[l] * mid * mid); um[l] = 2 * mid * mid / (a + rt); th[l] = -lam * um[l] * (a + rt) / (rt * mid); dph[l] = 0; lg[l] = 0; dlg[l] = 0
    end
    @inbounds for g in 1:NG
        gnode!(W, G, n, zs[o+g], E[o+g], C[o+g], N[o+g], g02, a, lam, GW[g], g, fx)
        FX && (g == H ? copyto!(G.x8, G.y) : g == H + 1 && copyto!(G.x9, G.y))
    end
    if FX
        dz = zs[o+H+1] - zs[o+H]
        @inbounds for l in 1:n
            c, s = cmul(G.Fr[l, H+1], G.Fi[l, H+1], G.Fr[l, H], -G.Fi[l, H]); q = atan(s, c); q -= 2pi * round((q - (G.x9[l] - G.x8[l])) / 2pi)
            isfinite(q) && (dph[l] = q / dz)
        end
    end
    @inbounds for l in 1:n; ka[l] = (th[l] + dph[l]) * hh; end
    # (never Filon's factor on [0, e], where the integrand has the pole 1/z that only the difference from 1/z takes away)
    mid > hh * (1 + 1e-9) ? bfactors!(W, n) : bfactor!(W, n, false)
    tr = W.tr; ti = W.ti; dr = W.dr; di = W.di; Kr = W.Kr; Ki = W.Ki; c = G.c; s = G.s; y = G.y; Fr = G.Fr; Fi = G.Fi; Dr = G.Dr; Di = G.Di
    @inbounds for l in 1:n; tr[l] = 0; ti[l] = 0; dr[l] = 0; di[l] = 0; end
    lin = a == 0 && !FX
    @inbounds for g in 1:NG
        k = g <= H ? H + 1 - g : g - H; sk = g <= H ? -1.0 : 1.0; dz = zs[o+g] - mid
        @simd ivdep for l in 1:n; y[l] = -lam * (U[l, g] - um[l]) - (th[l] + dph[l]) * dz; end
        sincosn!(s, c, 0, y, 1.0, n)                 # the residual phase
        @simd ivdep for l in 1:n
            pa, pb = cmul(Kr[l, k], sk * Ki[l, k], c[l], s[l]); fr, fi = cmul(pa, pb, Fr[l, g], Fi[l, g]); gr, gi = cmul(pa, pb, Dr[l, g], Di[l, g])
            tr[l] += fr; ti[l] += fi; dr[l] += gr; di[l] += gi
        end
    end
    sincosn!(s, c, 0, um, -lam, n); q = sub ? 1.0 : 0.0
    @inbounds @simd ivdep for l in 1:n
        fr, fi = cmul(c[l], s[l], tr[l], ti[l]); gr, gi = cmul(c[l], s[l], dr[l], di[l])
        S[l, 1] += hh * (fr - q * lg[l]); S[l, 2] += hh * fi; S[l, 3] += hh * (gr - q * dlg[l]); S[l, 4] += hh * gi
    end
    nothing
end
"the nodes of grid panel p cut into m equal pieces, with the data there by the panel's interpolant (kept with the data B)"
function splitdata!(B::BData{R1,R}, Q::PQ2, p::Int, m::Int) where {R1,R}
    lock(B.lk) do
        get!(B.sp, (p, m)) do
            lo, hi = Q.edges[p], Q.edges[p+1]; j0 = NG * (p - 1); n = NG * m; z = zeros(n); E = zeros(ComplexF64, n)
            C = Vector{NTuple{R1,ComplexF64}}(undef, n); N = Vector{NTuple{R,ComplexF64}}(undef, n); w = zeros(NG); cj = B.sg < 0
            for k in 1:m, g in 1:NG
                x = (2k - 1 + GX[g]) / m - 1; i = NG * (k - 1) + g; z[i] = lo + (hi - lo) / 2 * (x + 1)
                h0 = findfirst(h -> x == GX[h], 1:NG)
                if h0 === nothing; for h in 1:NG; w[h] = BARYG[h] / (x - GX[h]); end; w ./= sum(w); else; fill!(w, 0.0); w[h0] = 1; end
                le = 0.0im; for h in 1:NG; le += w[h] * Q.LE[j0+h]; end
                e = exp(le) / z[i]; E[i] = cj ? conj(e) : e
                C[i] = ntuple(q -> (s = 0.0im; for h in 1:NG; s += w[h] * B.C[j0+h][q]; end; s), Val(R1))
                N[i] = ntuple(q -> (s = 0.0im; for h in 1:NG; s += w[h] * B.N[j0+h][q]; end; s), Val(R))
            end
            (; z, E, C, N)
        end
    end
end
"`psibatch!` by the general panel; a panel where the curvature of u(z) asks for a split (`pansplit`) is cut for each argument as its own curvature asks"
function psibatchg!(v::Vector{ComplexF64}, d::Vector{ComplexF64}, L::Vector{Float64}, idx::Vector{Int}, i1::Int, i2::Int, Q::PQ2, sg::Int,
                    B::BData, W::BWork, G::GWork, S::Matrix{Float64}, fx::Val)
    n = NBAT; a = -sg * Q.c0; edges = Q.edges; np = length(edges) - 1; lam = Q.lam; p1 = np
    a < 0 && return false                            # (the turning side, `psid_ray`)
    @inbounds for l in 1:n                           # (the choice of `psid` for each L)
        x = L[idx[min(i1 + l - 1, i2)]]; om = exp(x); Rf = radius(Q, om, a); pf = 0
        for p in 2:np
            e = edges[p+1]; (e < 1 && e <= Q.zm && e <= FPF[] * Rf) || break
            Q.fslot[p] > 0 || continue
            um, gm, _, _ = umap0(e / 2, a, om); lam * um * gm <= 8 || break
            pf = p
        end
        pf == 0 && return false
        W.pf[l] = pf; p1 = min(p1, pf); G.om[l] = om; W.si[l] = exp(-x / 2); W.pr[l] = 1; W.pi[l] = 0
    end
    fill!(S, 0.0); ml = W.ml; act = W.act
    for p in p1:np
        lo, hi = edges[p], edges[p+1]; hh = (hi - lo) / 2; go = false; new = false; mm = 0
        @inbounds for l in 1:n
            new |= W.pf[l] == p; ml[l] = 0; W.pf[l] < p || continue
            m = 1; go = true
            if a > 0                                 # (the curvature of u(z) decreases in z: the first piece's midpoint decides)
                rt = rsqrt(a * a + G.om[l] * (lo + hi)^2); q = lam * a * a / (rt * rt * rt) * hh * hh
                while q > RESMAX[] && m < 1024; m *= 2; rt = rsqrt(a * a + 4 * G.om[l] * (lo + hh / m)^2); q = lam * a * a / (rt * rt * rt) * (hh / m)^2; end
            end
            ml[l] = m; mm = max(mm, m)
        end
        m = 1
        while go && m <= mm
            some = false; @inbounds for l in 1:n; act[l] = ml[l] == m; some |= act[l]; end
            if some
                lanes0!(W, n)
                if m > 1
                    D = splitdata!(B, Q, p, m); h1 = hh / m
                    for k in 1:m; gpanel!(W.T, W, G, n, D.z, D.E, D.C, D.N, NG * (k - 1), h1, lo + (2k - 1) * h1, lam, a, Q.g02, hi <= 1.0, fx); end
                else
                    gpanel!(W.T, W, G, n, Q.z, B.E, B.C, B.N, NG * (p - 1), hh, (lo + hi) / 2, lam, a, Q.g02, hi <= 1.0, fx)
                end
                lanes1!(S, W, n)
            end
            m *= 2
        end
        if new
            k = Q.fslot[p]; @inbounds for l in 1:n; act[l] = W.pf[l] == p; end
            lanes0!(W, n); gpanel!(W.T, W, G, n, Q.fz, B.fE, B.fC, B.fN, NG * (k - 1), hi / 2, hi / 2, lam, a, Q.g02, true, fx); lanes1!(S, W, n)
        end
    end
    @inbounds for l in 1:i2-i1+1
        i = idx[i1+l-1]; u1, _, du1, _ = umap0(1.0, a, G.om[l]); v[i] = complex(S[l, 1] + log(u1), S[l, 2]); d[i] = complex(S[l, 3] + du1 / u1, S[l, 4])
    end
    true
end
"""Psi and dPsi/dL at all of L, by batches spread over the threads.  The arguments of a batch share their nodes, and each has its own
first panel, cuts and factors, so that a value is the same in any batch; a batch holds arguments of one group g only (`tgroup`) all the same, so that the
filling does not depend on what else a call asks for"""
function psivals!(v::Vector{ComplexF64}, d::Vector{ComplexF64}, L::Vector{Float64}, g::Vector{Int}, Q::PQ2, T, B::BData)
    N = length(L); idx = sort!(collect(1:N); by = i -> (g[i], L[i])); cuts = [1]
    for i in 2:N; (i - cuts[end] >= NBAT || g[idx[i]] != g[idx[i-1]] || L[idx[i]] - L[idx[cuts[end]]] > SPANL) && push!(cuts, i); end
    push!(cuts, N + 1); nb = length(cuts) - 1; nt = nb >= BATCHTHR ? min(nthr(), nb) : 1
    function work(ch)
        W = BWork(); S = zeros(NBAT, 4); PW = nothing; gen = Q.c0 != 0 || Q.g02 != 0 || Q.gsub != 1
        G = gen ? GWork() : nothing
        for b in ch:nt:nb
            (gen ? psibatchg!(v, d, L, idx, cuts[b], cuts[b+1] - 1, Q, T.sg, B, W, G, S, Val(Q.g02 != 0)) :
             psibatch!(v, d, L, idx, cuts[b], cuts[b+1] - 1, Q, T.sg, B, W, S)) && continue
            PW === nothing && (PW = PWork(Q.r))
            for i in cuts[b]:cuts[b+1]-1; v[idx[i]], d[idx[i]] = psid(Q, L[idx[i]], T.sg, PW); end
        end
        nothing
    end
    if nt == 1; work(1); else; Threads.@threads for ch in 1:nt; work(ch); end; end
    nothing
end
