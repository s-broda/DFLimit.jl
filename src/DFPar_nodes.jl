# =====================================================================================================================
# The parabolic transform a panel at a time (part of the module DFPar)
# =====================================================================================================================
# The laws that DFPar_batch.jl does not serve, one argument at a time: the turning side, whose panels in theta and on the ray differ from argument to
# argument, and the peak above the unit root, whose sub-panels do.  The steps are those of `psid_ray` and `psid`; here the sixteen nodes of a panel are taken
# together, in loops that the compiler vectorizes: the interpolation of the data, P and N by Horner's rule, the root, the exponential, sine and cosine.
# The data of the side sigma (the sign of s = i sigma u) are conjugated for sigma < 0, with the powers of i taken into the coefficients
# (`BData`), so that P is a polynomial in the real u; the values are those of `psid_ray` and `psid` to rounding.
"NODEVEC[]: the panels by whole panels (this file); false: node after node (`psid_ray`, `psid`), a check"
const NODEVEC = Ref(true)

"""the grid's data for one sign sigma, a row for each node: log(E z), the coefficients of P in u, those of i sigma s N(s)/s, and E, in columns of real and
imaginary parts; f: the same for the rules on [0, e]; pk: i z^2 mu_1 and the coefficients of R (`peakroots`)"""
struct NSide; g::Matrix{Float64}; f::Matrix{Float64}; pk::Matrix{Float64}; end
struct NData; p::NSide; m::NSide; r::Int; fx::Bool; nc::Int; end      # nc: the columns that are interpolated
side(D::NData, sigma::Int) = sigma > 0 ? D.p : D.m
function ndata(Q::PQ2)
    r = Q.r; fx = Q.g02 != 0; nc = 2 + 2 * (r + 1) + (fx ? 2r : 0)
    function put!(M, c, v, s); @inbounds for j in eachindex(v); M[j, c] = real(v[j]); M[j, c+1] = s * imag(v[j]); end; end
    function mk(LE, E, C, N, sigma)
        n = length(E); M = zeros(n, nc + 2); s = sigma < 0 ? -1.0 : 1.0; cj(x) = sigma < 0 ? conj(x) : x
        LE === nothing || put!(M, 1, LE, s)
        for m in 0:r; put!(M, 3 + 2m, [im^m * cj(C[m+1, j]) for j in 1:n], 1.0); end
        fx && for m in 1:r; put!(M, 3 + 2r + 2m, [im^m * cj(N[m, j]) for j in 1:n], 1.0); end
        put!(M, nc + 1, E, s); M
    end
    function pk(sigma)
        isempty(Q.pkok) && return zeros(0, 0)
        n = length(Q.pkY); M = zeros(n, 2 + 2r); cj(x) = sigma < 0 ? conj(x) : x
        put!(M, 1, [im * cj(y) for y in Q.pkY], 1.0)
        for m in 1:r; put!(M, 1 + 2m, [im^(m - 1) * cj(Q.pkR[m, j]) for j in 1:n], 1.0); end
        M
    end
    sd(s) = NSide(mk(Q.LE, Q.E, Q.C, Q.N, s), mk(nothing, Q.fE, Q.fC, Q.fN, s), pk(s))
    NData(sd(1), sd(-1), r, fx, nc)
end

"the work space: the nodes' z, u, u - u*, weights, amplitudes, values; B the interpolated data, a panel after another"
mutable struct NWork
    z::Vector{Float64}; u::Vector{Float64}; d::Vector{Float64}; gw::Vector{Float64}; du::Vector{Float64}; dg::Vector{Float64}
    ar::Vector{Float64}; ai::Vector{Float64}; vr::Vector{Float64}; vi::Vector{Float64}; xi::Vector{Float64}; lr::Vector{Float64}; li::Vector{Float64}
    a::Vector{Float64}; b::Vector{Float64}; da::Vector{Float64}; db::Vector{Float64}; h1::Vector{Float64}; h2::Vector{Float64}; h3::Vector{Float64}; h4::Vector{Float64}
    kr::Vector{Float64}; ki::Vector{Float64}; w::Vector{Float64}; j::Vector{Float64}; s::Vector{Float64}; c::Vector{Float64}
    B::Matrix{Float64}; Bp::Matrix{Float64}; pr::Float64; pi::Float64; pan::Int; ed::Vector{Float64}; PW::PWork
end
NWork(D::NData) = (v() = zeros(NG); NWork(v(), v(), v(), v(), v(), v(), v(), v(), v(), v(), v(), v(), v(), v(), v(), v(), v(), v(), v(), v(), v(), v(), v(), v(), zeros(NG), v(), v(),
                                          zeros(32NG, D.nc), zeros(NG, 2 + 2D.r), 1.0, 0.0, 1, Float64[], PWork(D.r)))
const PLRT = permutedims(PLR); const PLIT = permutedims(PLI)      # (nodes first)

"the panel of the grid that holds z, from the last one found"
@inline function panelof(T::NWork, edges::Vector{Float64}, z::Float64)
    p = T.pan; np = length(edges) - 1
    @inbounds while p < np && edges[p+1] <= z; p += 1; end
    @inbounds while p > 1 && edges[p] > z; p -= 1; end
    T.pan = p
end
"the data (columns 1:nc of S) at the sixteen z of T.z by the interpolants of their panels, into the rows o + 1:o + 16 of B (beyond the grid: E = 0, P = 1)"
function interp16!(B::Matrix{Float64}, o::Int, S::Matrix{Float64}, nc::Int, T::NWork, edges::Vector{Float64})
    w = T.w; z = T.z; zmax = edges[end]
    @inbounds for g in 1:NG
        zz = z[g]
        if zz >= zmax
            for m in 1:nc; B[o+g, m] = 0; end
            B[o+g, 1] = -1e4; B[o+g, 3] = 1; continue
        end
        p = panelof(T, edges, zz); j0 = NG * (p - 1); lo = edges[p]; hi = edges[p+1]; x = (zz - (lo + hi) / 2) / ((hi - lo) / 2)
        hit = 0; den = 0.0
        for h in 1:NG; x == GX[h] && (hit = h); end
        if hit > 0; for m in 1:nc; B[o+g, m] = S[j0+hit, m]; end; continue; end
        @simd for h in 1:NG; q = BARYG[h] / (x - GX[h]); w[h] = q; den += q; end
        iden = 1 / den
        for m in 1:nc
            t = 0.0; @simd for h in 1:NG; t = muladd(w[h], S[j0+h, m], t); end
            B[o+g, m] = t * iden
        end
    end
    nothing
end
"the amplitude E z of interpolated data times f: exp(log(E z)) f into T.ar, T.ai"
@inline function amp16!(T::NWork, B::Matrix{Float64}, o::Int, f::Vector{Float64})
    ar = T.ar; ai = T.ai
    @inbounds @simd ivdep for g in 1:NG
        e = f[g] * expv(B[o+g, 1]) * ifelse(B[o+g, 1] < -700.0, 0.0, 1.0); s, c = sincosv(B[o+g, 2]); ar[g] = e * c; ai[g] = e * s
    end
    nothing
end

"""v = (T.ar + i T.ai) P(u)^{-1/2} exp(X) at the nodes, X = g0^2 u n(u)/P(u), the data in the rows o + 1:o + 16 of M from column 3 on; the root's branch
continued from (T.pr, T.pi) along the nodes, or backwards (rev); T.xi = Im X; der: T.lr + i T.li = d/du log(P^{-1/2} e^X)"""
function core16!(T::NWork, M::Matrix{Float64}, o::Int, r::Int, fx::Bool, g02::Float64, rev::Bool, der::Bool)
    u = T.u; a = T.a; b = T.b; da = T.da; db = T.db; vr = T.vr; vi = T.vi; ar = T.ar; ai = T.ai; xi = T.xi; lr = T.lr; li = T.li; h1 = T.h1; h2 = T.h2; h3 = T.h3; h4 = T.h4
    c = 3 + 2r
    @inbounds begin
        @simd ivdep for g in 1:NG; a[g] = M[o+g, c]; b[g] = M[o+g, c+1]; da[g] = 0; db[g] = 0; end
        for m in r-1:-1:0
            c = 3 + 2m
            der && @simd ivdep for g in 1:NG; da[g] = muladd(da[g], u[g], a[g]); db[g] = muladd(db[g], u[g], b[g]); end
            @simd ivdep for g in 1:NG; a[g] = muladd(a[g], u[g], M[o+g, c]); b[g] = muladd(b[g], u[g], M[o+g, c+1]); end
        end
        @simd ivdep for g in 1:NG                    # 1/P into a, b; P^{-1/2} into vr, vi
            m2 = 1 / muladd(a[g], a[g], b[g] * b[g]); m = rsqrt(m2); xr = a[g] * m2; xj = -b[g] * m2
            h = rsqrt(0.5 * (m + abs(xr))); k = 0.5 * xj / h
            vr[g] = ifelse(xr >= 0, h, abs(k)); vi[g] = ifelse(xr >= 0, k, copysign(h, xj)); a[g] = xr; b[g] = xj
        end
        pr = T.pr; pj = T.pi
        for i in 1:NG
            g = rev ? NG + 1 - i : i
            muladd(vr[g], pr, vi[g] * pj) < 0 && (vr[g] = -vr[g]; vi[g] = -vi[g]); pr = vr[g]; pj = vi[g]
        end
        T.pr = pr; T.pi = pj
        der && @simd ivdep for g in 1:NG; qr, qi = cmul(da[g], db[g], a[g], b[g]); da[g] = qr; db[g] = qi; lr[g] = -0.5 * qr; li[g] = -0.5 * qi; end      # (P'/P)
        if fx
            c = 3 + 2r + 2r
            @simd ivdep for g in 1:NG; h1[g] = M[o+g, c]; h2[g] = M[o+g, c+1]; h3[g] = 0; h4[g] = 0; end
            for m in r-1:-1:1
                c = 3 + 2r + 2m
                der && @simd ivdep for g in 1:NG; h3[g] = muladd(h3[g], u[g], h1[g]); h4[g] = muladd(h4[g], u[g], h2[g]); end
                @simd ivdep for g in 1:NG; h1[g] = muladd(h1[g], u[g], M[o+g, c]); h2[g] = muladd(h2[g], u[g], M[o+g, c+1]); end
            end
            @simd ivdep for g in 1:NG
                br, bi = cmul(h1[g], h2[g], a[g], b[g]); xr = g02 * u[g] * br; xj = g02 * u[g] * bi; xi[g] = xj
                e = expv(min(xr, 700.0)); sn, cs = sincosv(xj); x, y = cmul(vr[g], vi[g], e * cs, e * sn); vr[g] = x; vi[g] = y; h1[g] = br * muladd(0.0, u[g], 1.0); h2[g] = bi
            end
            if der                                   # X' = g0^2 {(n + u n')/P - u n/P P'/P}, n/P in h1, h2
                @simd ivdep for g in 1:NG
                    cr, ci = cmul(u[g] * h3[g], u[g] * h4[g], a[g], b[g]); hr, hi = cmul(u[g] * h1[g], u[g] * h2[g], da[g], db[g])
                    lr[g] += g02 * (h1[g] + cr - hr); li[g] += g02 * (h2[g] + ci - hi)
                end
            end
        end
        @simd ivdep for g in 1:NG; x, y = cmul(vr[g], vi[g], ar[g], ai[g]); vr[g] = x; vi[g] = y; end
    end
    nothing
end

"the Filon factor K_g(a) into T.kr, T.ki (its real part even in x_g, its imaginary part odd)"
function filon16!(T::NWork, a::Float64)
    kr = T.kr; ki = T.ki; j = T.j; sphj!(j, a); H = NG ÷ 2
    @inbounds begin
        for g in 1:H; kr[H+g] = 0; ki[H+g] = 0; end
        for n in 1:2:NG
            x = j[n]; y = j[n+1]
            @simd ivdep for g in H+1:NG; kr[g] = muladd(PLRT[g, n], x, kr[g]); ki[g] = muladd(PLIT[g, n+1], y, ki[g]); end
        end
        for g in 1:H; kr[NG+1-H-g+0] = kr[H+g]; ki[NG+1-H-g] = -ki[H+g]; end
    end
    nothing
end
"sum over the nodes of GW K exp(i phi) (T.vr + i T.vi) f, phi in T.s before and its sine after"
@inline function sum16(T::NWork, f::Vector{Float64}, filon::Bool, rev::Bool)
    vr = T.vr; vi = T.vi; s = T.s; kr = T.kr; ki = T.ki; x = 0.0; y = 0.0; sk = rev ? -1.0 : 1.0
    if filon
        @inbounds @simd for g in 1:NG
            sn, cs = sincosv(s[g]); p, q = cmul(cs, sn, kr[g], sk * ki[g]); a, b = cmul(p, q, vr[g], vi[g]); w = GW[g] * f[g]; x = muladd(w, a, x); y = muladd(w, b, y)
        end
    else
        @inbounds @simd for g in 1:NG
            sn, cs = sincosv(s[g]); a, b = cmul(cs, sn, vr[g], vi[g]); w = GW[g] * f[g]; x = muladd(w, a, x); y = muladd(w, b, y)
        end
    end
    complex(x, y)
end

"the map u(z) of the stretch `kind` at the nodes (`umapk`, `udiff`): u, the weight g, u - u* (kinds 2 and 3), and for kind 0 du/dL, dg/dL"
@inline function map16!(T::NWork, kind::Int, a::Float64, om::Float64)
    z = T.z; u = T.u; d = T.d; gw = T.gw; du = T.du; dg = T.dg; a2 = a * a; io = 1 / (2 * om)
    @inbounds if kind == 0
        @simd ivdep for g in 1:NG
            z2 = z[g] * z[g]; rt = rsqrt(muladd(4 * om, z2, a2)); ir = 1 / rt; x = 2 * z2 / (a + rt)
            u[g] = x; gw[g] = (a + rt) * ir; du[g] = -om * x * x * ir; dg[g] = -2 * a * om * z2 * ir * ir * ir
        end
    elseif kind == 1
        @simd ivdep for g in 1:NG; z2 = z[g] * z[g]; rt = rsqrt(max(muladd(-4 * om, z2, a2), 0.0)); u[g] = 2 * z2 / (a + rt); gw[g] = (a + rt) / rt; end
    elseif kind == 2
        @simd ivdep for g in 1:NG; z2 = z[g] * z[g]; rt = rsqrt(max(muladd(-4 * om, z2, a2), 0.0)); x = (a + rt) * io; u[g] = x; gw[g] = 2 * z2 / (rt * x); d[g] = -2 * z2 / (a + rt); end
    else
        @simd ivdep for g in 1:NG; z2 = z[g] * z[g]; rt = rsqrt(muladd(4 * om, z2, a2)); x = (a + rt) * io; u[g] = x; gw[g] = 2 * z2 / (rt * x); d[g] = 2 * z2 / (a + rt); end
    end
    nothing
end

"""one panel [lo, hi] of the stretch `kind` (0 the monotone side; 1 to S; 2, 3 to A, demodulated), the nodes in T.z, the amplitudes E in T.ar, T.ai, the
data in the rows o + 1:o + 16 of M: its integral, that of the derivative in L (kind 0), and the sums of the extrapolation where inref"""
function npanel!(T::NWork, Q::PQ2, D::NData, M::Matrix{Float64}, o::Int, lo::Float64, hi::Float64, a::Float64, om::Float64, kind::Int, inref::Bool = false, xoff::Int = 0)
    lam = Q.lam; hh = (hi - lo) / 2; mid = (lo + hi) / 2; H = NG ÷ 2; der = kind == 0; z = T.z; s = T.s; u = T.u; d = T.d; gw = T.gw; one16 = ONE16
    map16!(T, kind, a, om); core16!(T, M, o, D.r, D.fx, Q.g02, false, der)
    um, gm, _, _ = umapk(kind, mid, a, om); th = -lam * (kind == 2 ? -1 : 1) * um * gm / mid; vr = T.vr; vi = T.vi
    if D.fx
        dph = unalias(complex(vr[H], vi[H]), complex(vr[H+1], vi[H+1]), T.xi[H], T.xi[H+1]) / (z[H+1] - z[H]); isfinite(dph) && (th += dph)
    end
    aa = th * hh; sub = kind == 1 || (kind == 0 && hi <= 1.0); plain = abs(aa) < AF; cut = lo == 0.0 || inref
    y = kind >= 2 ? d : u; ym = kind >= 2 ? udiff(kind, mid, a, om) : um; te = 0.0im; ted = 0.0im; q = 0.0im; qd = 0.0im
    @inbounds if cut || plain
        @simd ivdep for g in 1:NG; s[g] = -lam * y[g]; end
        q = sum16(T, gw, false, false)
        if inref; t = 0.0im; for g in 1:NG; t += Q.xw[xoff+g] * cis(s[g]) * complex(vr[g], vi[g]) * gw[g]; end; te = t; end
        if sub; x = 0.0; @simd for g in 1:NG; x = muladd(GW[g], gw[g] / z[g], x); end; q -= x; inref && (x = 0.0; for g in 1:NG; x += Q.xw[xoff+g] * gw[g] / z[g]; end; te -= x); end
    else
        filon16!(T, aa)
        @simd ivdep for g in 1:NG; s[g] = -lam * (y[g] - ym) - th * (z[g] - mid); end
        q = cis(-lam * ym) * sum16(T, gw, true, false)
    end
    if der                                           # v (g (-i lam + l') du/dL + dg/dL)
        lr = T.lr; li = T.li; du = T.du; dg = T.dg
        @inbounds @simd ivdep for g in 1:NG; x, w = cmul(vr[g], vi[g], muladd(gw[g] * du[g], lr[g], dg[g]), gw[g] * du[g] * (li[g] - lam)); vr[g] = x; vi[g] = w; end
        qd = sum16(T, one16, !(cut || plain), false); (cut || plain) || (qd *= cis(-lam * ym))
        if inref; t = 0.0im; for g in 1:NG; t += Q.xw[xoff+g] * cis(s[g]) * complex(vr[g], vi[g]); end; ted = t; end
        if sub && (cut || plain); x = 0.0; for g in 1:NG; x += GW[g] * dg[g] / z[g]; end; qd -= x; inref && (x = 0.0; for g in 1:NG; x += Q.xw[xoff+g] * dg[g] / z[g]; end; ted -= x); end
    end
    q *= hh; qd *= hh
    if sub && !(cut || plain)
        ul, _, dul, _ = umapk(kind, lo, a, om); uh, _, duh, _ = umapk(kind, hi, a, om); q -= log(uh / ul); der && (qd -= duh / uh - dul / ul)
    end
    q, qd, te, ted
end
const ONE16 = ones(NG)
"the grid's panel p, or a rule on [0, e] (f true, from node j0 + 1)"
@inline function gridnodes!(T::NWork, zs::Vector{Float64}, M::Matrix{Float64}, nc::Int, j0::Int)
    z = T.z; ar = T.ar; ai = T.ai
    @inbounds @simd ivdep for g in 1:NG; z[g] = zs[j0+g]; ar[g] = M[j0+g, nc+1]; ai[g] = M[j0+g, nc+2]; end
end
"""the panel p cut at the edges T.ed: about the peak zc (a panel's width dz, `pansplit`), and where the curvature of the map asks for it, the data interpolated;
pkr: P through its root at the peak"""
function nsplit!(T::NWork, Q::PQ2, D::NData, S::NSide, p::Int, zc::Float64, dz::Float64, a::Float64, om::Float64, kind::Int)
    edges = Q.edges; lo, hi = edges[p], edges[p+1]; e = T.ed; empty!(e); push!(e, lo); push!(e, hi); r = D.r
    pkr = PKROOT[] && kind == 0 && zc > 0 && !isempty(Q.pkok) && Q.pkok[p]
    if zc > 0
        d = max(dz / PKD[], 1e-9 * (hi - lo))
        while d < pkfar(Q, zc, lo, hi)
            zc - d > lo && zc - d < hi && push!(e, zc - d); zc + d > lo && zc + d < hi && push!(e, zc + d)
            d *= 2
        end
        sort!(e)
    end
    k = 1
    while a > 0 && k < length(e)
        a1, b1 = e[k], e[k+1]; hk = (b1 - a1) / 2; res = Q.lam * ucurv(kind, (a1 + b1) / 2, a, om) * hk * hk / 2
        m = res > RESMAX[] ? ceil(Int, sqrt(res / RESMAX[])) : 1
        for i in m-1:-1:1; insert!(e, k + 1, a1 + (b1 - a1) * i / m); end
        k += m
    end
    q = 0.0im; qd = 0.0im; B = T.B; z = T.z; f = T.h1; T.pan = p
    for k in 1:length(e)-1
        a1, b1 = e[k], e[k+1]; mid = (a1 + b1) / 2; hh = (b1 - a1) / 2
        @inbounds @simd ivdep for g in 1:NG; z[g] = mid + hh * GX[g]; end
        interp16!(B, 0, S.g, D.nc, T, edges)
        if pkr
            Bp = T.Bp; T.pan = p; interp16!(Bp, 0, S.pk, 2 + 2r, T, edges)
            @inbounds for g in 1:NG                  # P = (1 - mu u) R
                mu = complex(Bp[g, 1], Bp[g, 2]) / (z[g] * z[g]); prev = 0.0im
                for m in 0:r-1; x = complex(Bp[g, 3+2m], Bp[g, 4+2m]); y = x - mu * prev; B[g, 3+2m] = real(y); B[g, 4+2m] = imag(y); prev = x; end
                y = -mu * prev; B[g, 3+2r] = real(y); B[g, 4+2r] = imag(y)
            end
        end
        @inbounds @simd ivdep for g in 1:NG; f[g] = 1 / z[g]; end
        amp16!(T, B, 0, f)
        t, td, _, _ = npanel!(T, Q, D, B, 0, a1, b1, a, om, kind); q += t; qd += td
    end
    q, qd, 0.0im, 0.0im
end

"""`thetasum2`: the two halves of the turn on mirrored panels, by whole panels, from the distance dlo to pi/2 on (> 0 where z runs beyond the grid, phi = 0:
`psid_ray`); (S half, A half, the branch at pi/2)"""
function nturn!(T::NWork, Q::PQ2, D::NData, S::NSide, om::Float64, ct::Float64, sigma::Int, thc::Float64, thp::Float64, dthp::Float64, dlo::Float64 = 0.0)
    dc = pi / 2 - thc; dc <= dlo && return 0.0im, 0.0im, complex(T.pr, T.pi)
    zm = ct / (2 * sqrt(om)); um = ct / (2 * om); us = ct / om; lam = Q.lam; fixed = D.fx; edges = Q.edges; np = length(edges) - 1; H = NG ÷ 2; W = T.PW
    dsc = 0.05 * min(sqrt(ct / Q.mumax), sqrt(Q.Rt)); fz = Q.gmax >= 6 ? 0.125 : Q.gmax >= 4 ? 0.5 : 1.0
    dp = thp > 0 ? abs(thp - pi / 2) : -1.0
    ed = T.ed; empty!(ed); push!(ed, dlo); d0 = dlo
    while d0 < dc - 1e-15                            # (the panels of `thetasum2`)
        cs, cz = sincos(d0); pz = clamp(searchsortedlast(edges, zm * cz), 1, np); wz = max(edges[pz+1] - edges[pz], dsc)
        b1 = 8 * RESMAX[] / (lam * um); b2 = TZSTEP[] * fz * wz / zm
        h = min(THMAX[], sqrt(b1 / (2 * max(cs, 1e-300))), cbrt(b1 / 2), b2 / (2 * max(cs, 1e-300)), sqrt(b2 / 2))
        dp > 0 && (h = min(h, max(dthp / PKD[], d0 < dp ? (dp - d0) / 2 : d0 - dp)))
        if fixed && TURNFIX[]
            for dd in (d0, min(d0 + h / 2, dc)), th in (pi / 2 - dd, pi / 2 + dd); h = min(h, max(turncap(Q, W, um, zm, sigma, th), TURNHMIN)); end
        end
        h = max(h, 1e-12); d1 = min(dc, d0 + h); push!(ed, d1); d0 = d1
    end
    npn = length(ed) - 1; size(T.B, 1) < NG * npn && (T.B = zeros(max(2 * size(T.B, 1), NG * npn), D.nc)); B = T.B
    z = T.z; u = T.u; d = T.d; f = T.gw; s = T.s; h1 = T.h1; h2 = T.h2; vr = T.vr; vi = T.vi
    for k in 1:npn
        hh = (ed[k+1] - ed[k]) / 2; md = (ed[k] + ed[k+1]) / 2
        @inbounds @simd ivdep for g in 1:NG; _, c = sincosv(md + hh * GX[g]); z[g] = zm * c; end
        interp16!(B, NG * (k - 1), S.g, D.nc, T, edges)
    end
    qS = 0.0im; qA = 0.0im; Rh = 1.0 + 0.0im
    for half in 1:2, kk in 1:npn
        toA = half == 2; k = toA ? kk : npn + 1 - kk; hh = (ed[k+1] - ed[k]) / 2; md = (ed[k] + ed[k+1]) / 2; o = NG * (k - 1); sd = toA ? 1.0 : -1.0
        # theta/2 = pi/4 +- delta/2; u = 2 u_m sin^2, cot(theta/2), u - u* = -u* cos^2
        @inbounds @simd ivdep for g in 1:NG
            sn, cs = sincosv(0.25 * pi + 0.5 * sd * (md + hh * GX[g])); u[g] = 2 * um * sn * sn; f[g] = cs / sn; d[g] = -us * cs * cs
        end
        amp16!(T, B, o, ONE16); core16!(T, B, o, D.r, fixed, Q.g02, !toA, false)
        mid = toA ? pi / 2 + md : pi / 2 - md; t0 = mid - hh; t1 = mid + hh; umid = um * (1 - cos(mid)); dmid = -us * sin((pi - mid) / 2)^2; th = -lam * um * sin(mid)
        if fixed
            i1, i2 = toA ? (H, H + 1) : (H + 1, H)
            dph = unalias(complex(vr[i1], vi[i1]), complex(vr[i2], vi[i2]), T.xi[i1], T.xi[i2]) / (hh * (GX[H+1] - GX[H])); isfinite(dph) && (th += dph)
        end
        aa = th * hh; y = toA ? d : u; ym = toA ? dmid : umid
        if !toA && t0 <= 1e-15                       # (the first panel at theta = 0: (phi - 1) cot(theta/2) by the Gauss rule)
            @inbounds @simd ivdep for g in 1:NG; s[g] = -lam * u[g]; end
            x = 0.0; @inbounds for g in 1:NG; x += GW[g] * f[g]; end
            qS += hh * (sum16(T, f, false, true) - x)
        else
            fil = abs(aa) >= AF
            if fil; filon16!(T, aa); @inbounds @simd ivdep for g in 1:NG; s[g] = -lam * (y[g] - ym) - aa * sd * GX[g]; end
            else; @inbounds @simd ivdep for g in 1:NG; s[g] = -lam * (y[g] - ym); end; end
            t = hh * cis(-lam * ym) * sum16(T, f, fil, !toA)
            toA ? (qA += t) : (qS += t - 2 * log(sin(t1 / 2) / sin(max(t0, 1e-300) / 2)))
        end
        toA || kk < npn || (Rh = complex(T.pr, T.pi))
    end
    qS, qA, Rh
end

"""the integrand of the ray (`rayval`) at the depths T.gw, into T.vr, T.vi, without e^{-lam s}; T.d = |P|/max(1, |s|^r |P_r|), T.du = |P/P'| (with a fixed start over
1 + |X|), T.h3 = log|v| up to the factor 1/|w|, T.h4 = |X|, T.lr = Re X; T.li = 1 where z(s) lies beyond the grid"""
function ray16!(T::NWork, Q::PQ2, D::NData, S::NSide, um::Float64, zm2::Float64, om::Float64)
    r = D.r; fx = D.fx; g02 = Q.g02; ds = T.gw; z = T.z; B = T.B; zmax = Q.edges[end]; a = T.a; b = T.b; da = T.da; db = T.db; vr = T.vr; vi = T.vi; ar = T.ar; ai = T.ai
    rel = T.d; dz = T.du; lv = T.h3; ax = T.h4; rx = T.lr; out = T.li; h1 = T.h1; h2 = T.h2
    @inbounds @simd ivdep for g in 1:NG; z[g] = rsqrt(muladd(om, ds[g] * ds[g], zm2)); end
    interp16!(B, 0, S.g, D.nc, T, Q.edges); amp16!(T, B, 0, ONE16)
    @inbounds begin                                  # P and P' at w = u_m - i s, s = i w
        c = 3 + 2r
        @simd ivdep for g in 1:NG; a[g] = B[g, c]; b[g] = B[g, c+1]; da[g] = 0; db[g] = 0; out[g] = ifelse(z[g] >= zmax, 1.0, 0.0); end
        for m in r-1:-1:0
            c = 3 + 2m
            @simd ivdep for g in 1:NG
                p, q = cmul(da[g], db[g], um, -ds[g]); da[g] = p + a[g]; db[g] = q + b[g]
                p, q = cmul(a[g], b[g], um, -ds[g]); a[g] = p + B[g, c]; b[g] = q + B[g, c+1]
            end
        end
        c = 3 + 2r
        for g in 1:NG
            aw = 1.0; w2 = muladd(um, um, ds[g] * ds[g]); for m in 1:r÷2; aw *= w2; end; isodd(r) && (aw *= sqrt(w2))
            rel[g] = sqrt(a[g]^2 + b[g]^2) / max(1.0, aw * sqrt(B[g, c]^2 + B[g, c+1]^2))
        end
        @simd ivdep for g in 1:NG
            p2 = muladd(a[g], a[g], b[g] * b[g]); dz[g] = rsqrt(p2) / max(rsqrt(muladd(da[g], da[g], db[g] * db[g])), 1e-300); ax[g] = 0; rx[g] = 0
            m2 = 1 / p2; m = rsqrt(m2); xr = a[g] * m2; xj = -b[g] * m2; h = rsqrt(0.5 * (m + abs(xr))); k = 0.5 * xj / h
            vr[g] = ifelse(xr >= 0, h, abs(k)); vi[g] = ifelse(xr >= 0, k, copysign(h, xj)); da[g] = xr; db[g] = xj
        end
        if !fx; for g in 1:NG; lv[g] = 0; end
        else
            c = 3 + 2r + 2r; @simd ivdep for g in 1:NG; h1[g] = B[g, c]; h2[g] = B[g, c+1]; end
            for m in r-1:-1:1; c = 3 + 2r + 2m; @simd ivdep for g in 1:NG; p, q = cmul(h1[g], h2[g], um, -ds[g]); h1[g] = p + B[g, c]; h2[g] = q + B[g, c+1]; end; end
            @simd ivdep for g in 1:NG
                p, q = cmul(h1[g], h2[g], da[g], db[g]); xr, xj = cmul(g02 * p, g02 * q, um, -ds[g]); ax[g] = rsqrt(muladd(xr, xr, xj * xj)); rx[g] = xr
                e = expv(min(xr, 700.0)); sn, cs = sincosv(xj); p, q = cmul(vr[g], vi[g], e * cs, e * sn); h1[g] = p; h2[g] = q
            end
        end
    end
    nothing
end
"the branch of the root along the nodes from (T.pr, T.pi), and the values v = E z P^{-1/2} e^X/w into T.vr, T.vi (after `ray16!`)"
function rayval16!(T::NWork, um::Float64, fx::Bool)
    vr = T.vr; vi = T.vi; ds = T.gw; ar = T.ar; ai = T.ai; h1 = T.h1; h2 = T.h2; pr = T.pr; pj = T.pi; rb = T.xi
    @inbounds for g in 1:NG; f = muladd(vr[g], pr, vi[g] * pj) < 0 ? -1.0 : 1.0; rb[g] = f; pr = f * vr[g]; pj = f * vi[g]; end
    T.pr = pr; T.pi = pj
    @inbounds @simd ivdep for g in 1:NG
        p = ifelse(fx, h1[g], vr[g]) * rb[g]; q = ifelse(fx, h2[g], vi[g]) * rb[g]; p, q = cmul(p, q, ar[g], ai[g])
        i2 = 1 / muladd(um, um, ds[g] * ds[g]); p, q = cmul(p, q, um * i2, ds[g] * i2); vr[g] = p; vi[g] = q
    end
    nothing
end
"`rayE` by whole panels"
function nrayE!(T::NWork, Q::PQ2, D::NData, S::NSide, om::Float64, ct::Float64, R0::ComplexF64)
    lam = Q.lam; um = ct / (2 * om); zm2 = ct * ct / (4 * om); fx = D.fx; ds = T.gw; vr = T.vr; vi = T.vi; T.pr = real(R0); T.pi = imag(R0); T.pan = length(Q.edges) - 1
    if lam * um >= LAGMIN
        x, w = GLAG32; near = false; v1 = 0.0; acc = 0.0im; c1 = 0.0im; c2 = 0.0im; fin = false
        for h in 0:1
            @inbounds for g in 1:NG; ds[g] = x[NG*h+g] / lam; end
            ray16!(T, Q, D, S, um, zm2, om); rayval16!(T, um, fx)
            @inbounds for g in 1:NG
                k = NG * h + g; T.li[g] > 0 && (fin = true; break)
                T.d[g] < RAYTAU && (near = true; break)
                v = complex(vr[g], vi[g])
                fx && RAYFIXP[] && x[k] <= 40 && lam * T.du[g] / (1 + T.h4[g]) < RAYLAGM && (near = true; break)
                k == 1 && (v1 = abs(v)); k == 4 && abs(v) < RAYFALL^(x[4] - x[1]) * v1 && (near = true; break)
                if fx; c1 += GLAGT[k, 1] * v; c2 += GLAGT[k, 2] * v; end
                acc += w[k] * v
            end
            (near || fin) && break
        end
        near || max(abs(c1), abs(c2)) > RAYLTOL[] * v1 || return -im * acc / lam
        T.pr = real(R0); T.pi = imag(R0)
    end
    acc = 0.0im; a = 0.0; h = min(um / 4, 2 / lam); gmax = 0.0; smax = 40 / lam; hmax = RAYFIXP[] && fx ? RAYHF / lam : Inf
    while a < smax
        pr = T.pr; pj = T.pi
        @inbounds for g in 1:NG; ds[g] = a + h / 2 * (1 + GX[g]); end
        ray16!(T, Q, D, S, um, zm2, om); rayval16!(T, um, fx)
        pan = 0.0im; pm = 0.0; out = false; dmin = Inf; vo = 0.0im; so = 0.0; rate = 0.0
        @inbounds for g in 1:NG
            T.li[g] > 0 && (out = true; break)
            s = ds[g]; t = exp(-lam * s) * complex(vr[g], vi[g]); pan = muladd(GW[g], t, pan); pm = max(pm, abs(t)); dmin = min(dmin, RAYFIXP[] ? T.du[g] / (1 + T.h4[g]) : T.du[g])
            if fx; g > 1 && t != 0 && vo != 0 && (rate = max(rate, abs(log(t / vo)) / (s - so))); vo = t; so = s; end
        end
        if fx && rate * h > RAYVAR && isfinite(rate) && RAYLTOL[] < Inf && pm > max(1e-17 * gmax, RAYMIN) && h > 1e-6 / lam
            h = max(min(h / 2, 0.8 * RAYVAR / rate), h / 16); hmax = h; T.pr = pr; T.pi = pj; continue
        end
        acc += h / 2 * pan; gmax = max(gmax, pm)
        (out || pm < 1e-17 * gmax) && break
        a += h; h = min(2h, max(3dmin, 0.05), hmax)
    end
    -im * acc
end
"`raynear` by whole panels"
function nraynear(T::NWork, Q::PQ2, D::NData, L::Float64, sg::Int)
    om = exp(L); ct = sg * Q.c0; um = ct / (2 * om); zm2 = ct * ct / (4 * om); lam = Q.lam; S = side(D, -sg); T.pan = length(Q.edges) - 1
    sqrt(zm2) > Q.edges[end] && return false
    fx = D.fx && D.r > 0 && RAYFIX[]; n = fx ? 180 : 60; sm = fx ? 120 / lam : 40 / lam; lv0 = 0.0
    for k0 in 0:NG:n
        @inbounds for g in 1:NG; T.gw[g] = sm * min(k0 + g - 1, n) / n; end
        ray16!(T, Q, D, S, um, zm2, om)
        @inbounds for g in 1:NG
            k = k0 + g - 1; k > n && return false; s = T.gw[g]; T.li[g] > 0 && return false
            if fx
                l0 = T.B[g, 1] + log(hypot(T.vr[g], T.vi[g])) - lam * s; lv = l0 + T.lr[g]
                T.d[g] < BRK_TAU && l0 + T.h4[g] > -39 && return true
                k == 0 && (lv0 = lv); lv > max(lv0, 0.0) + RAYGROW[] && return true
            else
                T.B[g, 1] - lam * s < log(1e-17) && return false
                T.d[g] < BRK_TAU && return true
            end
        end
    end
    false
end
"`turnbreak` by whole panels"
function nturnbreak(Q::PQ2, D::NData, sg::Int)
    ct = sg * Q.c0; lc = Q.lam * ct; T = NWork(D); Lhi = log(lc / THB); L = log(lc / 400); Lb = Lhi
    while L < Lhi
        nraynear(T, Q, D, L, sg) && (Lb = L - BRK_DELTA; break)
        L += 0.1
    end
    LG0 + floor((Lb - LG0) / WF) * WF
end

"`psid_ray` by whole panels"
function npsid_ray(T::NWork, Q::PQ2, D::NData, L::Float64, sg::Int, split::Bool)
    om = exp(L); ct = sg * Q.c0; edges = Q.edges; np = length(edges) - 1; lam = Q.lam; nc = D.nc; W = T.PW
    zm = ct / (2 * sqrt(om)); us = ct / om; um = us / 2
    pc = 0; while pc < np && edges[pc+2] <= 0.7 * zm; pc += 1; end
    pf = 0; Rft = min(0.9 * sqrt(Q.Rt), TFPR[] ? sqrt(ct / Q.mumax) : sqrt(om) / Q.mumax)
    if TFP[]
        for p in 2:np
            e = edges[p+1]; (e < 1 && e <= FPF[] * Rft && e <= TFPZ[] * zm && Q.nul * e * e / ct <= TFPH[]) || break
            Q.fslot[p] > 0 && (pf = p)
        end
    end
    j0f = pf > 0 ? NG * (Q.fslot[pf] - 1) : 0; ef = pf > 0 ? edges[pf+1] : 0.0; zc = pc > 0 ? edges[pc+1] : 0.0
    ext = false; pst = 1; gs = Q.gsub
    if TEXT[] && pf == 0 && Q.cpk == 0
        zs = ZSF[] * Rft
        while pst + 2gs <= min(pc, Q.kfin) && edges[pst+2gs] <= zs && edges[pst+2gs] < 1 && edges[pst+2gs] <= 0.02 * zm && lam * edges[pst+2gs]^2 / ct <= TFPH[]; pst += gs; end
        ext = pst >= 2
    end
    eref = edges[pst+gs]
    z1 = -1.0; dz1 = 0.0; z2 = -1.0; dz2 = 0.0; thp = -1.0; dthp = 0.0      # (the peak above the unit root, as in `psid_ray`)
    if Q.cpk > 0
        upk = (Q.c0 - Q.cpk) / (sg * om)
        if 0 < upk < us
            dup = 2 * Q.Rt / abs(Q.cpk - Q.c0); zpk = sqrt(max(ct * upk - om * upk * upk, 0.0)); dzp = dup * abs(ct - 2 * om * upk) / (2 * max(zpk, 1e-300))
            upk < um ? (z1 = zpk; dz1 = dzp) : (z2 = zpk; dz2 = dzp)
            thp = acos(clamp(1 - upk / um, -1.0, 1.0)); dthp = dup / (um * max(sin(thp), 1e-300))
        end
    end
    Sm = side(D, -sg)
    function stretch(S::NSide, kind::Int, pmax::Int, zp::Float64, dzp::Float64, first::Bool)
        acc = 0.0im; te = 0.0im; p1 = ext ? pst : 1
        if first; gridnodes!(T, Q.fz, S.f, nc, j0f); acc += npanel!(T, Q, D, S.f, j0f, 0.0, ef, ct, om, kind)[1]; p1 = pf + 1; end
        for p in p1:pmax
            lo, hi = edges[p], edges[p+1]; j0 = NG * (p - 1); inref = ext && p < pst + gs
            if !inref
                hh = (hi - lo) / 2; dist = zp < lo ? lo - zp : zp > hi ? zp - hi : 0.0
                peak = zp > 0 && (dzp < (hi - lo) / PKW[1] || (PKFIX[] && Q.g02 != 0)) && dist < PKW[2] * (hi - lo)
                if peak || lam * max(ucurv(kind, lo, ct, om), ucurv(kind, hi, ct, om)) * hh * hh / 2 > RESMAX[]
                    acc += nsplit!(T, Q, D, S, p, peak ? zp : -1.0, dzp, ct, om, kind)[1]; continue
                end
            end
            gridnodes!(T, Q.z, S.g, nc, j0); t = npanel!(T, Q, D, S.g, j0, lo, hi, ct, om, kind, inref, inref ? (p - pst) * NG : 0); acc += t[1]; te += t[3]
        end
        ext ? acc + eref / 4 * te : acc
    end
    T.pr = 1; T.pi = 0; Et = 0.0im
    St = log(um) + stretch(Sm, 1, pc, z1, dz1, 0 < pf <= pc && !(z1 > 0 && z1 < 2ef))
    T.pan = np
    out = zm > edges[end]; thz = out ? asin(edges[end] / zm) : pi / 2       # (beyond the grid phi = 0: the ray is zero)
    t1, A, Rh = nturn!(T, Q, D, Sm, om, ct, -sg, asin(min(1.0, zc / zm)), thp, dthp, pi / 2 - thz); St += t1; out && (St -= 2 * log(sin(pi / 4) / sin(thz / 2)))
    split && !out && (Et = nrayE!(T, Q, D, Sm, om, ct, zc < zm ? Rh : complex(T.pr, T.pi)))
    r0(sig) = (x = prod(1 / sqrt(1 - im * sig * us * m) for m in Q.mu0; init = one(ComplexF64)); sig < 0 ? conj(x) : x)
    x = r0(-sg); T.pr = real(x); T.pi = imag(x)
    A += stretch(Sm, 2, pc, z2, dz2, 0 < pf <= pc && !(z2 > 0 && z2 < 2ef))
    zcp = -1.0; dzc = 0.0
    if Q.cpk > 0
        K = peakK(Q, om, sg, -ct); uc = (Q.c0 - K) / (sg * om)
        if uc > us; zcp = sqrt(om * uc * uc - ct * uc); dzc = 2 * Q.Rt / abs(K - Q.c0) * (2 * om * uc - ct) / (2 * zcp) / pkscale(Q, W, zcp, uc, sg); end
    end
    x = r0(sg); T.pr = real(x); T.pi = imag(x)
    A += stretch(side(D, sg), 3, np, zcp, dzc, pf > 0 && !(zcp > 0 && zcp < 2ef))
    split || return St + cis(-lam * us) * A, 0.0im
    St + cis(-lam * um) * Et, A - cis(lam * um) * Et
end

"`psid` by whole panels (the monotone side)"
function npsid(T::NWork, Q::PQ2, D::NData, L::Float64, sg::Int)
    om = exp(L); a = -sg * Q.c0; edges = Q.edges; np = length(edges) - 1; Rf = radius(Q, om, a); gs = Q.gsub; nc = D.nc; S = side(D, sg)
    pf = 0; nofp = FIXC[] && Q.g02 != 0 && Q.cpk > 0
    for p in 2:np
        nofp && break
        e = edges[p+1]; (e < 1 && e <= Q.zm && e <= FPF[] * Rf) || break
        Q.fslot[p] > 0 || continue
        um, gm, _, _ = umap0(e / 2, a, om); Q.nul * um * gm / (e / 2) * e / 2 <= 8 || break
        pf = p
    end
    ext = false; pstart = pf > 0 ? pf + 1 : 1
    if pf == 0
        zs = nofp ? 0.0 : ZSF[] * Rf
        if FIXNU[] && Q.g02 != 0; nu = (Q.lam - 0.5) + Q.g02 * abs(Q.N[1, 1]); nu > Q.mumax && (zs = min(zs, ZSF[] * sqrt(om / nu^2 + a / nu))); end
        pstart = 1; while pstart + 2gs <= min(np, Q.kfin) && edges[pstart+2gs] <= zs && edges[pstart+2gs] < 1; pstart += gs; end
        ext = pstart >= 2
    end
    eref = edges[pstart+gs]; zc = -1.0; dzc = 0.0
    if Q.cpk > 0
        K = peakK(Q, om, sg, a); uc = (Q.c0 - K) / (sg * om)
        if uc > 0; zc = sqrt(om * uc * uc + a * uc); dzc = 2 * Q.Rt / abs(K - Q.c0) * (2 * om * uc + a) / (2 * zc) / pkscale(Q, T.PW, zc, uc, sg); end
    end
    fpk = PKFIX[] && Q.g02 != 0; q = 0.0im; qd = 0.0im; te = 0.0im; ted = 0.0im; T.pr = 1; T.pi = 0
    if pf > 0; j0 = NG * (Q.fslot[pf] - 1); gridnodes!(T, Q.fz, S.f, nc, j0); t = npanel!(T, Q, D, S.f, j0, 0.0, edges[pf+1], a, om, 0); q += t[1]; qd += t[2]; end
    for p in pstart:np
        lo, hi = edges[p], edges[p+1]; inref = ext && p < pstart + gs; dist = zc < lo ? lo - zc : zc > hi ? zc - hi : 0.0
        hh = (hi - lo) / 2; rt = sqrt(a * a + om * (lo + hi)^2); bigres = a > 0 && Q.lam * 2 * a * a / rt^3 * hh * hh / 2 > RESMAX[]
        peak = zc > 0 && dist < PKW[2] * (hi - lo) && (dzc < (hi - lo) / PKW[1] || fpk || (PKROOT[] && dzc < (hi - lo) / PKWM[] && !isempty(Q.pkok) && Q.pkok[p]))
        if !inref && (peak || bigres)
            t = nsplit!(T, Q, D, S, p, peak ? zc : -1.0, dzc, a, om, 0); q += t[1]; qd += t[2]; continue
        end
        j0 = NG * (p - 1); gridnodes!(T, Q.z, S.g, nc, j0); t = npanel!(T, Q, D, S.g, j0, lo, hi, a, om, 0, inref, inref ? (p - pstart) * NG : 0)
        q += t[1]; qd += t[2]; te += t[3]; ted += t[4]
    end
    if ext; q += eref / 4 * te; qd += eref / 4 * ted; end
    u1, _, du1, _ = umap0(1.0, a, om)
    q + log(u1), qd + du1 / u1
end
