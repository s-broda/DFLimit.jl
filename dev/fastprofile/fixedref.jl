# A reference for a fixed start without deterministic terms that shares nothing with the engines.  T = (J1^2 - g^2 - 1)/(2 sqrt V), J the
# Ornstein-Uhlenbeck process from J(0) = g with c0 = 0, J1 = J(1), V = int J^2.  For q < 0, P(T <= q) = int P(V <= (A/q)^2, J1 in dx) over A = (x^2 - g^2 - 1)/2 < 0,
# and by Girsanov E(e^{-pV}; J1 in dx) = e^{(c + th) A} n(x; g e^{-th}, (1 - e^{-2th})/(2th)) dx, th = sqrt(c^2 + 2p); the inversion in p along a vertical line,
# the integral over x by Gauss panels, 400 bits.
using DFLimit, Printf, Logging; const DD = DFLimit.DFDet; const P = DD.DFPar
setprecision(BigFloat, 400); include(joinpath(@__DIR__, "..", "classical", "reference.jl"))
const GX, GW = gaussbig(40)
"P(V <= v, J1 in dx) = e^{sg v}/pi times the real part of int_0^inf L(sg + iy) e^{iyv}/(sg + iy) dy, by the trapezoidal rule of step h: its error is e^{-2 pi sg/h} times a probability"
function bromwich(L, v, sg, al, tl)
    h = sg * 2 * big(pi) / al; s = real(L(Complex(sg)) / sg) / 2; k = 0; top = abs(s)
    while true
        k += 1; p = Complex(sg, k * h); w = L(p); s += real(w * cis(k * h * v) / p); top = max(top, abs(w) / abs(p)); abs(w) / abs(p) < tl * top && k > 20 && break; k > 200000 && error("no decay")
    end
    s * exp(sg * v) * h / big(pi)
end
function spread(c, g, x)
    A = (x^2 - g^2 - 1) / 2; e = big(1e-20); K(p) = (th = sqrt(c^2 + 2p); s2 = (1 - exp(-2th)) / (2th); (c + th) * A - (x - g * exp(-th))^2 / (2s2))
    1 / sqrt((K(e) - 2K(big(0.0)) + K(-e)) / e^2)
end
# (c00 < 0: T = U/s - c00 s, s^2 = V, U = A: T <= q is s <= the positive root of |c00| s^2 - q s + A)
function ref(c0, g0, q0; c00 = 0.0, al = 60, m = 10, tl = 1e-26)
    c = big(c0); g = big(g0); q = big(q0); mu = g * exp(c); sd = sqrt((1 - exp(2c)) / (-2c)); R = sqrt(g^2 + 1); lo = max(-R, mu - 14sd); hi = min(R, mu + 14sd); acc = zeros(BigFloat, m * length(GX))
    sg = spread(c, g, mu)      # (one over the spread of V)
    Threads.@threads :dynamic for i in eachindex(acc)
        k, j = divrem(i - 1, length(GX)); h = (hi - lo) / (2m); x = lo + h * (2k + 1 + GX[j+1]); A = (x^2 - g^2 - 1) / 2; v = c00 == 0 ? (A / q)^2 : ((q + sqrt(q^2 + 4 * big(c00) * A)) / (2 * big(-c00)))^2
        L(p) = (local th, s2; th = sqrt(c^2 + 2p); s2 = (1 - exp(-2th)) / (2th); exp((c + th) * A - (x - g * exp(-th))^2 / (2s2)) / sqrt(2 * big(pi) * s2))
        acc[i] = GW[j+1] * h * bromwich(L, v, sg, al, big(tl))
    end
    sum(acc)
end
"""the same with regimes (no terms): lengths l, standard deviations w (sum l w^2 = 1), c by regime.  In a regime E(e^{-pV}; J in dx | y) = exp{a (x^2 - y^2)/w^2 - a l}
n(x; rho y, w^2 s2), th = sqrt(c^2 + 2 p w^2), a = (c + th)/2, rho = e^{-th l}, s2 = (1 - rho^2)/(2 th); from regime to regime a Gaussian integral over y"""
function kernreg(c, l, w, g, p)                      # -> (al, be, ga): the density e^{-pV}; J(1) in dx is exp(al x^2 + be x + ga)
    al = be = ga = complex(big(0.0))
    for i in eachindex(l)
        th = sqrt(c[i]^2 + 2p * w[i]^2); a = (c[i] + th) / 2; rho = exp(-th * l[i]); s2 = w[i]^2 * (1 - rho^2) / (2th); a2 = a / w[i]^2; n0 = -a * l[i] - log(2 * big(pi) * s2) / 2
        if i == 1; al = a2 - 1 / (2s2); be = rho * g / s2; ga = n0 - a2 * g^2 - (rho * g)^2 / (2s2)
        else
            A = al - a2 - rho^2 / (2s2); k = rho / s2                       # int exp(A y^2 + (be + k x) y) dy
            ga = ga + n0 + log(big(pi) / -A) / 2 - be^2 / (4A); be2 = -be * k / (2A); al = a2 - 1 / (2s2) - k^2 / (4A); be = be2
        end
    end
    al, be, ga
end
"""T = U/s - c00 s, s^2 = V: the values v with signs so that P(T <= q, J1 in dx) = sum of sign P(V <= v, J1 in dx), and whether all of J1 in dx counts too; c00 <= 0"""
function events(A, q, c00)
    c00 == 0 && return A < 0 ? (q < 0 ? (((A / q)^2, 1),) : (((big(0.0)), 0),), false) : (((big(0.0), 0),), false)
    a = -big(c00); d = q^2 - 4a * A; d <= 0 && return ((big(0.0), 0),), false                                # a s^2 - q s + A <= 0
    r2 = (q + sqrt(d)) / (2a); r2 <= 0 && return ((big(0.0), 0),), false; r1 = (q - sqrt(d)) / (2a)
    r1 <= 0 ? (((r2^2, 1),), false) : (((r2^2, 1), (r1^2, -1)), false)
end
function refreg(c0, l0, w0, g0, q0; c00 = 0.0, al = 60, m = 12, tl = 1e-26)
    c = big.(c0); l = big.(l0); w = big.(w0); w ./= sqrt(sum(l .* w .^ 2)); g = big(g0); q = big(q0); mu = g; vr = big(0.0)
    for i in eachindex(l); e = exp(c[i] * l[i]); mu *= e; vr = vr * e^2 + w[i]^2 * (c[i] == 0 ? l[i] : expm1(2c[i] * l[i]) / (2c[i])); end
    sd = sqrt(vr); R = sqrt(g^2 + 1 + (c00 < 0 && q > 0 ? q^2 / (-2 * big(c00)) : 0)); lo = max(-R, mu - 14sd); hi = min(R, mu + 14sd); acc = zeros(BigFloat, m * length(GX)); e = big(1e-20); K(p) = (z = kernreg(c, l, w, g, complex(p)); real(z[1] * mu^2 + z[2] * mu + z[3]))
    sg = 1 / sqrt((K(e) - 2K(big(0.0)) + K(-e)) / e^2)
    Threads.@threads :dynamic for i in eachindex(acc)
        k, j = divrem(i - 1, length(GX)); h = (hi - lo) / (2m); x = lo + h * (2k + 1 + GX[j+1]); A = (x^2 - g^2 - 1) / 2
        L(p) = (z = kernreg(c, l, w, g, p); exp(z[1] * x^2 + z[2] * x + z[3]))
        for (v, sig) in events(A, q, c00)[1]; sig == 0 || (acc[i] += sig * GW[j+1] * h * bromwich(L, v, sg, al, big(tl))); end
    end
    sum(acc)
end
quiet(f) = (io = IOBuffer(); v = with_logger(f, SimpleLogger(io)); (v, length(take!(io)) > 0)); f1(x) = @sprintf("%.0e", x)
"the parabola formula with the guard off: the blocks or single arguments, the grid by the start's phase or not, the longer rule in y or not"
function par(c, g, q; blocks = true, phase = false, long = false, o...)
    P.FARCG[] = blocks ? Inf : 0.0; P.FIXTREE[] = blocks; P.PSIBATCH[] = blocks; P.STARTPHASE[] = phase; P.LONGY[] = long
    Q = P.parab2(trend(-1), c; start = :fixed, gamma0 = g, o...); v = [P.fcdf(Q, y) for y in q]; (v, any(y -> P.unresolved(Q, y), q), Q)
end
"the error against the reference by the product and gamma0; the columns: route before as on main (W: its guard trips), blocks, with the grid by phase, with the longer rule, with both; the inversion on paths"
function errmap(laws)
    println("product gamma0       c  F(x) at the middle x     | reference itself | main's route | blocks | + grid | + rule | + both (half periods, panels) | paths")
    for (c, g) in laws
        m = -sqrt(abs(c) * (1 - exp(2c)) * (g^2 + 1) / 2); sd = 0.6; q = round.([m - 1.5sd, m, m + 1.5sd]; digits = 2); all(<(0), q) || (q = [m - 1.5, m - 0.5, min(m + 0.5, -0.3)])
        r = [ref(c, g, y) for y in q]; r2 = [ref(c, g, y; al = 80, m = 14, tl = 1e-30) for y in q]; e(v) = f1(maximum(abs, Float64.(big.(v) - r2)))
        a = par(c, g, q; blocks = false); b = par(c, g, q); d = par(c, g, q; phase = true); l = par(c, g, q; long = true); z = par(c, g, q; phase = true, long = true)
        p = quiet(() -> (try; DD.dist_cdf_old(trend(-1), q, c; start = :fixed, gamma0 = g); catch; fill(NaN, 3); end))[1]
        @printf("%7.1f %6.2f %7.2f  F(%.2f) = %.16g | %s | %s%s | %s | %s | %s | %s (%d, %d) | %s\n", abs(c * g), g, c, q[2], r2[2], f1(maximum(abs, r - r2)), e(a[1]), a[2] ? " W" : "", e(b[1]), e(d[1]), e(l[1]), e(z[1]), z[3].nh, z[3].gsub, e(p)); flush(stdout)
    end
end
"laws with regimes: the formula as it is (its guard: W), the same with the cure (LONGY, STARTPHASE), the points at the quantiles 0.05, 0.5, 0.95 of the latter"
function regmap()
    println("regimes: one regime by the two references: ", f1(Float64(refreg([-7.2], [1.0], [1.0], 8.69, -16.0) - ref(-7.2, 8.69, -16.0))))
    for (br, w, c, g) in (([0.3, 0.7], [1.0, 2.0, 0.5], -10.0, 3.0), ([0.3, 0.7], [1.0, 2.0, 0.5], -10.0, 8.0), ([0.5], [1.0, 3.0], -20.0, 4.0), ([0.5], [3.0, 1.0], -20.0, 8.0), ([0.5], [3.0, 1.0], -40.0, 6.0), ([0.2, 0.6], [1.0, 1.5, 1.0], -60.0, 5.0), ([0.5], [2.0, 1.0], -3.0, 25.0), ([0.5], [1.0, 2.0], -100.0, 4.0))
        V = volpath(br, w); gg = g * V.om[1]; l = diff([0.0; br; 1.0]); kw = (; start = :fixed, gamma0 = gg, vol = V)
        function pr(blocks, cure, q); P.FARCG[] = blocks ? Inf : 0.0; P.FIXTREE[] = blocks; P.PSIBATCH[] = blocks; P.STARTPHASE[] = cure; P.LONGY[] = cure; Q = P.parab2(trend(-1), c; kw...)
            q === nothing && (q = quiet(() -> [P.pquantile(Q, p; tol = 1e-4) for p in (0.05, 0.5, 0.95)])[1]); (q, [P.fcdf(Q, y) for y in q], any(y -> P.unresolved(Q, y), q), Q); end
        z = pr(true, true, nothing); q = round.(z[1]; digits = 2); z = pr(true, true, q); all(<(0), q) || continue
        r = [refreg(fill(c, length(l)), l, w, gg, y) for y in q]; r2 = [refreg(fill(c, length(l)), l, w, gg, y; al = 80, m = 16, tl = 1e-30) for y in q]; e(v) = f1(maximum(abs, Float64.(big.(v) - r2)))
        a = pr(false, false, q); b = pr(true, false, q); s = pr(false, true, q)
        println("omega ", w, " breaks ", br, " c ", c, " gamma0/omega_1 ", g, " x ", q, " F(x_2) ", @sprintf("%.15f", r2[2]), " | reference itself ", f1(maximum(abs, r - r2)), " | main's route ", e(a[2]), a[3] ? " W" : "", " | blocks ", e(b[2]), " | cure: blocks ", e(z[2]), z[3] ? " W" : "", ", single ", e(s[2]), s[3] ? " W" : "", " (nh ", z[4].nh, ", gsub ", z[4].gsub, ")"); flush(stdout)
    end
end
"the laws of the C port's sweep (laws.bin: design, regimes, c, gamma0, c0, three arguments; inv.txt: the inversion on paths there): those without terms against this reference, with both corrections"
function claws(dir, ids)
    d = reinterpret(Float64, read(joinpath(dir, "laws.bin"))); inv = Dict(parse(Int, t[1]) => t for t in (split(l) for l in eachline(joinpath(dir, "inv.txt")) if occursin(r"^\d+ \d \d", l)))
    println("law product gamma0 c c0 regimes | the reference at 5, 50, 95 per cent | itself | main's formula | with the cure: blocks, single (half periods, panels) | the inversion on paths (C)")
    for n in ids
        id = reinterpret(Int32, [d[7n+1]]); id[1] == 0 || continue; c, g, c0 = d[7n+2:7n+4]; q = d[7n+5:7n+7]; r = id[2]; w = ((1.0, 1.0, 1.0), (1.0, 2.0, 1.3), (0.3, 1.0, 2.0), (2.0, 1.0, 0.5))[r+1]; l = [0.3, 0.25, 0.45]
        V = r == 0 ? nothing : volpath([0.3, 0.55], collect(w)); rr(; o...) = r == 0 ? [refreg([c], [1.0], [1.0], g, y; c00 = c0, o...) for y in q] : [refreg(fill(c, 3), l, collect(w), g, y; c00 = c0, o...) for y in q]
        R = rr(); R2 = rr(al = 80, m = 16, tl = 1e-30); e(v) = f1(maximum(abs, Float64.(big.(v) - R2)))
        pr(b, u) = (P.FARCG[] = b ? Inf : 0.0; P.FIXTREE[] = b; P.PSIBATCH[] = b; P.STARTPHASE[] = u; P.LONGY[] = u; Q = P.parab2(trend(-1), c; c0, start = :fixed, gamma0 = g, (r == 0 ? (;) : (; vol = V))...); ([P.fcdf(Q, y) for y in q], any(y -> P.unresolved(Q, y), q), Q))
        a = pr(false, false); z = pr(true, true); s = pr(false, true); W(t) = t[2] ? "W" : ""; iv = haskey(inv, n) && length(inv[n]) >= 6 && inv[n][2] == "0" ? e(parse.(Float64, inv[n][4:6])) * (inv[n][3] == "0" ? "" : "w") : "none"
        @printf("%3d %6.1f %6.2f %8.2f %8.3f %d | %.16f %.16f %.16f | %s | %s%s | %s%s, %s%s (%d, %d) | %s\n", n, abs(c * g) * (r == 0 ? 1 : 1 / V.om[1]), g, c, c0, r, R2..., f1(maximum(abs, R - R2)), e(a[1]), W(a), e(z[1]), W(z), e(s[1]), W(s), z[3].nh, z[3].gsub, iv); flush(stdout)
    end
end
(length(ARGS) >= 2 && ARGS[1] == "claws") ? claws(ARGS[2], length(ARGS) > 2 ? parse.(Int, split(ARGS[3], ',')) : 0:5:479) : (length(ARGS) >= 1 && ARGS[1] == "regimes") ? regmap() : errmap(length(ARGS) >= 1 ? [(-2.67, 29.15), (-0.69, 17.07), (-7.2, 8.69), (-0.5, 13.4), (-3.51, 6.69), (-1.0, 28.69), (-2.47, 21.14), (-18.3, 18.7), (-393.0, 1.02), (-60.0, 6.0), (-80.0, 6.0), (-100.0, 6.0)] :
       [(-pr / g, g) for pr in (25.0, 50.0, 100.0, 150.0, 200.0, 300.0) for g in (1.0, 3.0, 6.0, 10.0)])
