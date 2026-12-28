# Item E: the fixed start for the statistic that detrends first (E1) and under GLS detrending (E2).
#   julia --project=. dev/paper-parity/check_start.jl
using DFLimit, Printf, Logging
include(joinpath(@__DIR__, "simreg.jl"))
const DP = DL.DFPar
one1(name, v) = DL.Determ([0.0, 1.0], [reshape(Float64.(v), length(v), 1)], name)
const R1 = one1("r", [0, 1]); const PR1 = one1("1 + r", [1, 1])
const RB = DL.Determ([0.0, 0.5, 1.0], [[0.0 0.0; 1.0 0.0], [0.0 -0.5; 1.0 1.0]], "(r, (r - 1/2)+)")
const LEVB = DL.Determ([0.0, 0.4, 1.0], [reshape([1.0], 1, 1), reshape([0.0], 1, 1)], "1(r <= 0.4)")
const KBE = DL.Determ([0.0, 0.4, 1.0], [[1.0 0.0 0.0; 0.0 1.0 0.0], [1.0 0.0 -0.4; 0.0 1.0 1.0]], "(1, r, (r - 0.4)+)")
qexp(Mo, c, s, t) = (W = DL.MWork(Mo); fx = DL.mgfparts(Mo, c, complex(t), W)[4]; fx.cf + DL.fixE1(fx, complex(s), DL.fixbuf(Mo.r)) - DL.inner_model(Mo).kappa * s)
dfun(Mo, c, s, t) = (W = DL.MWork(Mo); p = DL.mgfparts(Mo, c, complex(t), W); exp(p[2]) * prod(1 .- s .* p[3]))
"g and d on piece j with the same number of coefficients"
function resize_rows(g, D, P, j)
    d = D.C[j]; m = max(size(g, 1), size(d, 1)); pad(M) = [M; zeros(m - size(M, 1), size(M, 2))]
    pad(g), pad(d)
end
"""half the sum over the pieces of Jt(lambda_i -)^2 - Jt(lambda_{i-1})^2 as a quadratic form in ell, a zero start"""
function udsum(P)
    n = P.N; np = length(P.br) - 1; A = zeros(n, n)
    pos(x) = x == 1.0 ? 1 : (i = findfirst(==(x), P.jl); i === nothing ? 0 : 1 + i)
    # d(r)' G^{-1} m = g(r)' R z, R the projection on the trend functions within the basis g, z = int g J
    Gf = DL.gram([hcat(resize_rows(P.g[j], P.D, P, j)...) for j in 1:np], P.br, P.D.loc)
    p = P.p; Cd = Gf[1:p, p+1:end]; R = Cd * (Gf[p+1:end, p+1:end] \ Cd')
    g(j, r) = R * [evalpoly(r - P.off[j], view(P.g[j], :, i)) for i in 1:P.p]
    for j in 1:np, (x, sg) in ((P.br[j+1], 0.5), (P.br[j], -0.5))
        v = zeros(n); v[2+P.nj:end] .= -g(j, x)
        k = x == 0 ? -1 : pos(x)
        k == 0 && continue                              # (no jump of d there: the terms of the two pieces cancel)
        k > 0 && (v[k] += 1)
        A .+= sg .* v * v'
    end
    A, g(1, 0.0)
end
"log E exp(s num/n + t den/n^2) of the regression at n with u_0 = g0 sqrt(n) (exact, Gaussian errors), less the limit's"
function exactmgf(D, n, stat, cbar, c, s, t, g0)
    X = DL.regmat(D, n); phi = 1 + c / n
    L = [i >= j ? phi^(i - j) : 0.0 for i in 1:n, j in 1:n]; mu = [sqrt(n) * phi^i for i in 1:n]
    if stat == :gls
        ab = 1 + cbar / n; qd(Z) = [Z[1:1, :]; Z[2:end, :] .- ab .* Z[1:end-1, :]]
        Xa = qd(X); H = cholesky(Symmetric(Xa' * Xa)); rs(Z) = Z .- X * (H \ (Xa' * qd(Z)))
        Y = rs(L); m = vec(rs(reshape(mu, n, 1)))
    else                                                # detrends the levels and then regresses, with the lag of the first one
        H = cholesky(Symmetric(X' * X)); rs2(Z) = Z .- X * (H \ (X' * Z)); Y = rs2(L); m = vec(rs2(reshape(mu, n, 1)))
    end
    lag(Z) = [zeros(1, size(Z, 2)); Z[1:end-1, :]]; dif(Z) = [zeros(1, size(Z, 2)); Z[2:end, :] .- Z[1:end-1, :]]
    a = lag(Y); b = dif(Y); ma = vec(lag(reshape(m, n, 1))); mb = vec(dif(reshape(m, n, 1)))
    s1 = s / n; t1 = t / n^2; K = s1 .* (a' * b .+ b' * a) ./ 2 .+ t1 .* (a' * a)
    v = s1 .* (a' * mb .+ b' * ma) ./ 2 .+ t1 .* (a' * ma); q = s1 * dot(ma, mb) + t1 * dot(ma, ma)
    C = cholesky(Symmetric(I - 2 .* K))
    -logdet(C) / 2 + g0^2 * (q + 2dot(v, C \ v))
end
function main()
    println("E1.  kappa of the statistic that detrends first and of the one-step regression; the largest difference between A and the matrix of the sum over the pieces, and between b and g(0)")
    for D in (trend(-1), trend(0), trend(1), trend(2), R1, PR1, LEVB, RB, KBE, perron(:B, 0.4), perron(:C, 0.6), perron(:A, 0.4))
        P = DL.prep_cached(detrend_first(D), nothing); M1 = DL.model(P, :fixed, 1.0); M2 = DL.model(DL.prep_cached(D, nothing), :fixed, 1.0)
        A, g0 = udsum(P)
        @printf("  %-28s kappa %.1f (one-step %.1f)   A %.1e  b %.1e\n", D.name, M1.kappa, M2.kappa, maximum(abs, A - P.A), maximum(abs, [P.b[2+P.nj:end] - g0; 0.0]))
    end
    println("E2.  the exponent Q_g: the engine's against (D - D_N)/(2 v0 D), largest relative difference over real and complex points")
    for D in (trend(0), trend(1), PR1, R1, RB, KBE, perron(:C, 0.6)), cb in (-7.0, -13.5)
        w = 0.0; wv = 0.0; V = volpath([0.35], [2.0, 1.0]); P = DL.prep_cached(D, cb)
        for c in (-1.0, -5.0, -20.0), (s, t) in ((0.3, -1.0), (-0.6, -3.0), (0.2, 0.4), (0.5im, 3.0im), (-20.0im, 1.0 + 8.0im), (3.0 - 40.0im, -60.0im))
            v0 = -1 / (2c); a = DL.model(P, :fixed, 1.0); z = DL.model(P); st = DL.model(P, :stationary)
            q = (dfun(z, c, s, t) - dfun(st, c, s, t)) / (2v0 * dfun(z, c, s, t)); w = max(w, abs(qexp(a, c, s, t) - q) / max(1, abs(q)))
            cs = [c, 2c]; a = DL.vol_model(D, V, cs; gls = cb, start = :fixed, g0 = 1.0); z = DL.vol_model(D, V, cs; gls = cb); st = DL.vol_model(D, V, cs; gls = cb, start = :stationary)
            q = (dfun(z, c, s, t) - dfun(st, c, s, t)) / (2st.v0 * dfun(z, c, s, t)); wv = max(wv, abs(qexp(a, c, s, t) - q) / max(1, abs(q)))
        end
        @printf("  %-28s cbar %5.1f: %.1e, with two regimes %.1e\n", D.name, cb, w, wv)
    end
    println("E1, E2.  log of the exact generating function at n = 500, 1000, 2000 less the limit's, and extrapolated; cbar = -7; u_0 = 1.5 sqrt(n)")
    for (D, st) in ((trend(0), :gls), (trend(1), :gls), (PR1, :gls), (R1, :gls), (RB, :gls), (trend(1), :first), (PR1, :first), (R1, :first), (KBE, :first)), c in (-1.0, -5.0), (s, t) in ((0.3, -1.0), (-0.6, -3.0))
        Mo = DL.model(st == :gls ? DL.prep_cached(D, -7.0) : DL.prep_cached(detrend_first(D), nothing), :fixed, 1.5)
        lim = -s / 2 - real(log(dfun(Mo, c, s, t))) / 2 + 1.5^2 * real(qexp(Mo, c, s, t))
        e = [exactmgf(D, n, st, -7.0, c, s, t, 1.5) - lim for n in (500, 1000, 2000)]
        @printf("  %-6s %-22s c %4.1f (%.1f, %.1f): %+.4f %+.4f %+.4f   %+.5f\n", st, D.name, c, s, t, e..., (8e[3] - 6e[2] + e[1]) / 3)
    end
    println("E1, E2.  the default grid against a finer one, with and without regimes; |c| gamma0 |delta_0|/omega_1 at most 200, with c0 != 0 at most 50 (|c| gamma0/omega_1 at most 500 where the start is in the numerator alone)")
    xg = [-12.0, -6.0, -4.0, -3.0, -2.0, -1.0, -0.3, 0.7, 2.0, 4.0, 7.0]
    DV = ((trend(0), (; gls = -7.0)), (trend(1), (; gls = -13.5)), (PR1, (; gls = -13.5)), (R1, (; gls = -13.5)), (RB, (; gls = -13.5)), (perron(:C, 0.6), (; gls = -17.0)),
          (detrend_first(PR1), (;)), (detrend_first(R1), (;)), (detrend_first(KBE), (;)))
    for (D, kw) in DV, (V, nm) in ((nothing, "none"), (volpath([0.35], [3.0, 1.0]), "3, 1"), (volpath([0.35], [1.0, 3.0]), "1, 3"), (volpath([0.2, 0.7], [1.0, 2.0, 0.5]), "1, 2, 0.5"))
        n = 0; bad = 0; w = 0.0; mo = 0.0; wh = ""; sc = Int[]
        for c in (0.0, -1.0, -5.0, -20.0, -60.0), g in (0.5, 1.5, 3.0, 6.0), c0 in (0.0, 2.0, -3.0), sh in (V === nothing ? (0,) : (0, 1))
            cs = V === nothing ? c : (cc = fill(c, length(V.om)); sh == 1 && (cc[2] = c / 2 - 10); cc)
            cg = maximum(abs, cs) * g / (V === nothing ? 1.0 : V.om[1]); f = (; start = :fixed, gamma0 = g, c0, vol = V, kw...)
            M1 = DL.model(DL.prep_cached(D, get(kw, :gls, nothing)), :fixed, 1.0)
            (M1.cq == 0 ? cg <= 500 : cg * norm(M1.P.B * M1.yb - M1.bq / 2) <= (c0 == 0 ? 200 : 50)) || continue
            Q = DP.parab2(D, cs; f...); R = DP.parab2(D, cs; f..., gsub = 8, ratio_up = 1.06, phmax = 0.6, interp = false)
            a = [DP.fcdf(Q, x) for x in xg]; b = [DP.fcdf(R, x) for x in xg]; n += 1
            if !(DP.nodesok(Q) && all(T -> T === nothing || T.unres <= DP.UNRESMAX[], Q.tabs)); bad += 1; c0 == 0 && push!(sc, round(Int, cg)); continue; end
            d = maximum(abs, a - b); m = max(maximum(-diff(a)), -minimum(a), maximum(a) - 1); mo = max(mo, m)
            max(d, m) > 1e-6 && @printf("      off by more than 1e-6: %s regimes %s c = %s gamma0 = %.1f c0 = %.0f, |c| gamma0/omega_1 = %.0f: %.1e %.1e\n", D.name, nm, cs, g, c0, cg, d, m)
            max(d, m) >= max(w, mo) && (wh = "c = $cs, gamma0 = $g, c0 = $c0"); w = max(w, d)
        end
        @printf("  %-6s %-24s regimes %-10s %3d laws, %2d stopped, others: finer grid %.1e, not monotone or outside [0, 1] %.1e  (%s); |c| gamma0/omega_1 of those stopped with c0 = 0 %s\n", isempty(kw) ? "first" : "gls", replace(D.name, " (detrended first)" => ""), nm, n, bad, w, mo, wh, sort(sc))
        flush(stdout)
    end
    println("E1, E2.  the formula against the checked inversion on paths, and the normal average (100 nodes) against the stationary start")
    Logging.disable_logging(Logging.Warn)
    xs = [-6.0, -4.0, -3.0, -2.0, -1.0, -0.3, 0.7, 2.0]
    E = eigen(SymTridiagonal(zeros(100), [sqrt(k / 2) for k in 1:99])); z = E.values; wt = E.vectors[1, :] .^ 2
    for (D, kw) in ((trend(0), (; gls = -7.0)), (trend(1), (; gls = -13.5)), (PR1, (; gls = -13.5)), (R1, (; gls = -13.5)), (RB, (; gls = -13.5)), (perron(:C, 0.6), (; gls = -17.0)),
                    (detrend_first(trend(1)), (;)), (detrend_first(PR1), (;)), (detrend_first(R1), (;)), (detrend_first(KBE), (;)), (detrend_first(LEVB), (;)))
        w = zeros(3); nl = 0; nf = 0; np = 0
        for (i, c) in enumerate((-1.0, -5.0, -20.0)), g in (0.5, 1.5, 3.0), c0 in (0.0, 2.0, -3.0)
            F = try dist_cdf(D, xs, c; start = :fixed, gamma0 = g, c0, kw...) catch e; e isa ArgumentError || rethrow(); continue; end    # (beyond the range)
            G = try DL.dist_cdf_old(D, xs, c; start = :fixed, gamma0 = g, c0, kw..., verified = true) catch; fill(NaN, length(xs)) end
            nl += 1; any(isnan, F) && (nf += 1; continue); any(isnan, G) && (np += 1; continue)
            w[i] = max(w[i], maximum(abs, F - G))
        end
        a = Float64[]
        for c in (-1.0, -5.0, -20.0)
            F = sum(2wt[k] .* dist_cdf(D, xs, c; start = :fixed, gamma0 = z[k] / sqrt(-c), kw...) for k in 51:100 if wt[k] > 1e-13)
            push!(a, maximum(abs, F - dist_cdf(D, xs, c; start = :stationary, kw...)))
        end
        @printf("  %-6s %-24s paths, c = -1, -5, -20: %.1e %.1e %.1e (%d laws, %d stopped, %d more not verified by the paths)   normal average: %.1e %.1e %.1e\n", isempty(kw) ? "first" : "gls", D.name, w..., nl, nf, np, a...)
        flush(stdout)
    end
    @printf("  at the unit root with an intercept, GLS: fixed start less zero start %.1e\n",
            maximum(maximum(abs, dist_cdf(D, xs, 0.0; gls = -13.5, start = :fixed, gamma0 = g) - dist_cdf(D, xs, 0.0; gls = -13.5)) for D in (trend(0), trend(1), perron(:C, 0.6)), g in (0.5, 3.0)))
    println("E1, E2.  simulated less exact, 400,000 replications (s.e. at most 0.0008), at F = 0.1 and 0.5; n = 1000, 4000, u_0 = gamma0 sqrt(n)")
    for (D, st, kw) in ((trend(0), :gls, (; gls = -7.0)), (trend(1), :gls, (; gls = -13.5)), (PR1, :gls, (; gls = -13.5)), (R1, :gls, (; gls = -13.5)), (RB, :gls, (; gls = -13.5)),
                        (trend(1), :first, (;)), (R1, :first, (;)), (PR1, :first, (;)), (KBE, :first, (;)), (LEVB, :first, (;))), (c, g) in ((-1.0, 3.0), (-5.0, 0.5), (-5.0, 1.5), (-20.0, 1.5))
        DD = st == :first ? detrend_first(D) : D; f = (; start = :fixed, gamma0 = g, kw...)
        x = [dist_quantile(DD, p, c; f...) for p in (0.1, 0.5)]
        e = [(s = simreg(D, n, 400_000; stat = st, cbar = get(kw, :gls, NaN), c, start = :fixed, gamma0 = g, seed = 5); [ecdf(s, x[1]) - 0.1, ecdf(s, x[2]) - 0.5]) for n in (1000, 4000)]
        @printf("  %-6s %-22s c %5.1f g0 %.1f:  %+.4f %+.4f   %+.4f %+.4f   (zero start there %.4f %.4f)\n", st, D.name, c, g, e[1][1], e[2][1], e[1][2], e[2][2], dist_cdf(DD, x, c; kw...)...)
        flush(stdout)
    end
end
main()
