# The t-ratio's three classical limits at c = c0 = 0, zero start, constant variance (no terms DK, intercept DU, linear trend DT) in extended precision:
# the inversion formula along parabolas with the closed-form transform, every integral by Gauss rules, no part of the package used.
#   P(T <= q) = 1/2 - Im(2 sqrt(pi) e^{-i pi/4} int_0^inf e^{i y^2} Psi(q^2/(4 y^2)) dy)/pi^2, q < 0,   Psi(om) = int_0^1 (phi - 1) du/u + int_1^inf phi du/u,
# phi(u) = E exp(i u U + i om u^2 V); the upper tail P(T >= q), q > 0, is the same with -U.  Psi = f(x) + log x with x = om^{-1/2}; f by Chebyshev series in x near 0
# and in log x above.
using LinearAlgebra, Printf
struct Setting; bits::Int; ng::Int; phase::Float64; np::Int; tol::Float64; ny::Int; half::Int; eul::Int; end
# (bits; nodes of a panel in u, its phase; nodes of a piece of the table, the last coefficients at which it is taken; nodes of a half period in y, half periods, averages)
const COARSE = Setting(320, 36, 5.0, 72, 1e-29, 36, 130, 100)
const FINE = Setting(384, 48, 4.0, 90, 1e-33, 48, 170, 130)
"Gauss-Legendre rule on [-1, 1] in extended precision by Newton's method"
function gaussbig(n)
    x = zeros(BigFloat, n); w = zeros(BigFloat, n)
    for i in 1:n
        z = cos(big(pi) * (i - big(1) / 4) / (n + big(1) / 2)); d = big(1.0)
        for _ in 1:12
            p0 = big(1.0); p1 = z; for k in 2:n; p0, p1 = p1, ((2k - 1) * z * p1 - (k - 1) * p0) / k; end
            d = n * (z * p1 - p0) / (z^2 - 1); z -= p1 / d
        end
        x[n+1-i] = z; w[n+1-i] = 2 / ((1 - z^2) * d^2)
    end
    x, w
end
"-(theta + s)/2 and the determinant: E exp(s U + t V) = exp(first) / sqrt(second); r = 0, 1, 2 deterministic terms"
function mgfparts(r::Int, s, t)
    th = sqrt(-2t); e = exp(-th); i1 = (1 - e) / th; i2 = (1 - e^2) / (2th)
    ex = -(th + s) / 2; b11 = (th + s) / 2
    r == 0 && return ex, 1 - 2 * b11 * i2
    # J(1), int J, int r J under the law with mean reversion theta: stochastic integrals of E = e^{-th v}, (1 - E)/th, (g - v - g E)/th, g = 1 + 1/th
    c00 = i2; c01 = (i1 - i2) / th; c11 = (1 - 2i1 + i2) / th^2
    if r == 1                                        # U = (J1^2 - 1)/2 - J1 G, V = int J^2 - G^2
        a = 1 - 2 * (b11 * c00 - s / 2 * c01); b = -2 * (b11 * c01 - s / 2 * c11); c = -2 * (-s / 2 * c00 - t * c01); d = 1 - 2 * (-s / 2 * c01 - t * c11)
        return ex, a * d - b * c
    end
    g = 1 + 1 / th; j1 = (1 - e - th * e) / th^2; h = one(th) / 2
    c02 = (g * i1 - j1 - g * i2) / th; c12 = (g - h - g * i1 - g * i1 + j1 + g * i2) / th^2
    c22 = (g^2 - g + one(th) / 3 + g^2 * i2 - 2g^2 * i1 + 2g * j1) / th^2
    # M^{-1} = [4 -6; -6 12]; U = (J1^2 - 1)/2 - a'M^{-1}b with a = (G1, G2), b = (J1, J1 - G1): a'M^{-1}b = -2 G1 J1 + 6 G2 J1 + 6 G1^2 - 12 G1 G2
    B = [b11 s -3s; s -6s-4t 6s+6t; -3s 6s+6t -12t]; S = [c00 c01 c02; c01 c11 c12; c02 c12 c22]
    A = -2 * B * S; for i in 1:3; A[i, i] += 1; end
    ex, A[1, 1] * (A[2, 2] * A[3, 3] - A[2, 3] * A[3, 2]) - A[1, 2] * (A[2, 1] * A[3, 3] - A[2, 3] * A[3, 1]) + A[1, 3] * (A[2, 1] * A[3, 2] - A[2, 2] * A[3, 1])
end
struct Rules; S::Setting; gx::Vector{BigFloat}; gw::Vector{BigFloat}; yx::Vector{BigFloat}; yw::Vector{BigFloat}; cn::Vector{BigFloat}; cm::Matrix{BigFloat}
    ly::Vector{BigFloat}; y::Vector{BigFloat}; kr::Vector{BigFloat}; ki::Vector{BigFloat}; add::Vector{BigFloat}; end
function Rules(S::Setting)
    n = S.np; cn = [cos(big(pi) * (2j - 1) / (2n)) for j in 1:n]
    Rules(S, gaussbig(S.ng)..., gaussbig(S.ny)..., cn, [(k == 0 ? 1 : 2) * cos(big(pi) * k * (2j - 1) / (2n)) / n for k in 0:n-1, j in 1:n], yrule(gaussbig(S.ny)..., S)...)
end
"""
The nodes y of the integral over y, log y, and the weights of Im T and Re T at the node in P (a rule a half period of y^2, the averages of the last partial sums by
their binomial weights), and the parts of P that do not depend on the table: P = add[1] + add[2] log xq - sum(kr Im T + ki Re T), xq = 2/|q|
"""
function yrule(gx, gw, S::Setting)
    N = S.half; m = S.eul; y = BigFloat[]; w = Complex{BigFloat}[]; K = 2 * sqrt(big(pi)) * cis(-big(pi) / 4) / big(pi)^2; a = big(0.0)
    bin = [BigFloat(binomial(big(m), big(l))) / big(2)^m for l in 0:m]                                  # (of the partial sum N - m + l)
    for k in 1:N
        E = k <= N - m ? big(1.0) : sum(bin[k-(N-m)+1:end]); b = sqrt(k * big(pi)); ed = k == 1 ? [a; [b / big(2)^l for l in 20:-1:0]] : [a, b]      # (T(2y/|q|) varies on the scale |q|: panels towards 0)
        for i in 1:length(ed)-1, j in eachindex(gx); h = (ed[i+1] - ed[i]) / 2; v = ed[i] + h * (1 + gx[j]); push!(y, v); push!(w, K * E * gw[j] * h * cis(v^2)); end
        a = b
    end
    # Psi(om) = f(x) + log x, and int_0^inf e^{i y^2} log y dy in closed form: sqrt(pi) e^{i pi/4} (-gamma - 2 log 2 + i pi/2)/4
    lg = sqrt(big(pi)) * cis(big(pi) / 4) * (-big(Base.MathConstants.eulergamma) - 2 * log(big(2.0)) + im * big(pi) / 2) / 4
    log.(y), y, real.(w), imag.(w), [big(0.5) - imag(K * lg), -imag(K * sqrt(big(pi)) * cis(big(pi) / 4) / 2)]
end
"f(x) = Psi(x^-2) - log x at x > 0: in v = u/m, m = max(1, 1/x) the scale on which phi varies"
# (from x = FARX on the ray arg u = -sg al: phi oscillates like exp(-i sg u/2) out to u of the order of 60 x, and decays along the ray like exp(-|u| sin(al)/2); the
# arc at 0 adds -i sg al.  The determinant has no zero in between: `raycheck` in generate.jl compares the two)
const FARX = 8
function fval(R::Rules, r::Int, sg::Int, x::BigFloat, al::BigFloat = x >= FARX ? big(pi) / 6 : big(0.0))
    al != 0 && return fray(R, r, sg, x, al)
    m = max(big(1.0), 1 / x); iu = 1 / m; k = im / (x^2 * m^2); gx = R.gx; gw = R.gw; acc = big(0.0im); v0 = big(0.0); W = big(0.125); ph = big(0.0); dec = 1 / (x * m); tl = big(10.0)^(-R.S.bits * 0.301 * 0.42)
    while true
        v1 = v0 + W; v0 < 1 < v1 && (v1 = big(1.0)); s0 = big(0.0im); mx = 0.0
        for j in eachindex(gx)
            v = v0 + (v1 - v0) * (1 + gx[j]) / 2; ex, d = mgfparts(r, im * sg * v * iu, k * v^2)
            a = angle(d); a += 2 * big(pi) * round((ph - a) / (2 * big(pi))); abs(a - ph) < 1.5 || error("the argument of the determinant is lost"); ph = a
            p = exp(ex - (log(abs(d)) + im * a) / 2); mx = max(mx, Float64(abs(p))); s0 += gw[j] * (v1 <= 1 ? p - 1 : p) / v
        end
        acc += s0 * (v1 - v0) / 2; v0 = v1; mx < tl && v0 >= 1 && break
        W = min(v0 / 2, R.S.phase / (iu / 2 + dec))
    end
    acc - log(m) - log(x)                            # (int over u = v m: the unit of the split moves by log m)
end
function fray(R::Rules, r::Int, sg::Int, x::BigFloat, al::BigFloat)
    e = cis(-sg * al); s1 = im * sg * e; t1 = im * e^2 / x^2; gx = R.gx; gw = R.gw; acc = big(0.0im); v0 = big(0.0); W = big(0.125); ph = big(0.0); tl = big(10.0)^(-R.S.bits * 0.301 * 0.42)
    while true
        v1 = v0 + W; v0 < 1 < v1 && (v1 = big(1.0)); s0 = big(0.0im); mx = 0.0
        for j in eachindex(gx)
            v = v0 + (v1 - v0) * (1 + gx[j]) / 2; ex, d = mgfparts(r, s1 * v, t1 * v^2)
            a = angle(d); a += 2 * big(pi) * round((ph - a) / (2 * big(pi))); abs(a - ph) < 1.5 || error("the argument of the determinant is lost"); ph = a
            p = exp(ex - (log(abs(d)) + im * a) / 2); mx = max(mx, Float64(abs(p))); s0 += gw[j] * (v1 <= 1 ? p - 1 : p) / v
        end
        acc += s0 * (v1 - v0) / 2; v0 = v1; mx < tl && v0 >= 1 && break
        W = min(v0 / 2, R.S.phase / (big(0.5) + 1 / x))
    end
    acc - im * sg * al - log(x)
end
mutable struct Table; x0::BigFloat; head::Vector{Complex{BigFloat}}; lo::Vector{BigFloat}; hi::Vector{BigFloat}; c::Vector{Vector{Complex{BigFloat}}}; end
function piece(R::Rules, r, sg, lo, hi, g)
    n = R.S.np; v = Vector{Complex{BigFloat}}(undef, n); Threads.@threads :dynamic for j in 1:n; v[j] = fval(R, r, sg, g(lo + (hi - lo) * (1 + R.cn[j]) / 2)); end
    c = R.cm * v; c, Float64(maximum(abs, c[n-3:n]))
end
function Table(R::Rules, r::Int, sg::Int, xmax)
    x0 = big(0.5); local hd
    while true; hd, t = piece(R, r, sg, big(0.0), x0, identity); t < R.S.tol && break; x0 /= 2; end
    T = Table(x0, hd, [], [], []); lo = log(x0); W = big(1.0); top = log(big(xmax))
    while lo < top
        c, t = piece(R, r, sg, lo, lo + W, exp); if t > R.S.tol; W /= 2; W > 1e-3 || error("table: no convergence"); continue; end
        push!(T.lo, lo); push!(T.hi, lo + W); push!(T.c, c); lo += W; W = min(big(1.5), W * big(1.25))
    end
    T
end
function cheb(c, s); b1 = zero(c[1]); b2 = zero(c[1]); for k in length(c):-1:2; b1, b2 = 2s * b1 - b2 + c[k], b1; end; s * b1 - b2 + c[1]; end
function (T::Table)(x::BigFloat)
    x <= T.x0 && return cheb(T.head, 2x / T.x0 - 1)
    l = log(x); i = searchsortedlast(T.lo, l); cheb(T.c[i], 2 * (l - T.lo[i]) / (T.hi[i] - T.lo[i]) - 1)
end
xmax(R::Rules, q) = 2 * sqrt(big(pi) * R.S.half) / abs(q)
# (in place: a value is a sum of some thousand Clenshaw recursions of ninety terms)
fms!(r, a, b, c) = ccall((:mpfr_fms, :libmpfr), Int32, (Ref{BigFloat}, Ref{BigFloat}, Ref{BigFloat}, Ref{BigFloat}, Int32), r, a, b, c, 0)
fma!(r, a, b, c) = ccall((:mpfr_fma, :libmpfr), Int32, (Ref{BigFloat}, Ref{BigFloat}, Ref{BigFloat}, Ref{BigFloat}, Int32), r, a, b, c, 0)
add!(r, a, b) = ccall((:mpfr_add, :libmpfr), Int32, (Ref{BigFloat}, Ref{BigFloat}, Ref{BigFloat}, Int32), r, a, b, 0)
"P(T <= -|q|) (sg = 1) or P(T >= |q|) (sg = -1) from the table of that sign"
function tailprob(R::Rules, T::Table, q)
    xq = 2 / abs(big(q)); lq = log(xq); z() = big(0.0); s, s2, u1, u2, v1, v2, acc, x, l, one_ = z(), z(), z(), z(), z(), z(), z(), z(), z(), big(-1.0)
    sc = [2 / (T.hi[i] - T.lo[i]) for i in eachindex(T.lo)]; of = [-T.lo[i] * sc[i] - 1 for i in eachindex(T.lo)]; sh = 2 / T.x0
    parts(c) = (real.(c), imag.(c)); H = parts(T.head); C = parts.(T.c); i = 1; lx0 = log(T.x0)
    for j in eachindex(R.y)                                                                              # (y increasing: so does the piece)
        add!(l, lq, R.ly[j])
        if l <= lx0; fma!(x, xq, R.y[j], one_ * 0); fma!(s, x, sh, one_); cr, ci = H
        else; while i < length(T.lo) && T.lo[i+1] <= l; i += 1; end; fma!(s, l, sc[i], of[i]); cr, ci = C[i]; end
        add!(s2, s, s); ccall((:mpfr_set_zero, :libmpfr), Cvoid, (Ref{BigFloat}, Int32), u1, 1); foreach(v -> ccall((:mpfr_set_zero, :libmpfr), Cvoid, (Ref{BigFloat}, Int32), v, 1), (u2, v1, v2))
        for k in length(cr):-1:2
            fms!(u2, s2, u1, u2); add!(u2, u2, cr[k]); u1, u2 = u2, u1
            fms!(v2, s2, v1, v2); add!(v2, v2, ci[k]); v1, v2 = v2, v1
        end
        fms!(u2, s, u1, u2); add!(u2, u2, cr[1]); fms!(v2, s, v1, v2); add!(v2, v2, ci[1])
        fma!(acc, R.kr[j], v2, acc); fma!(acc, R.ki[j], u2, acc)
    end
    R.add[1] + R.add[2] * lq - acc
end
