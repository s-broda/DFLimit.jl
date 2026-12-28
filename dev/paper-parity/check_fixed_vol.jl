# Item C: a fixed start under a variance path with more than one regime, one-step statistic, by the formula along parabolas.
# (1) one regime cut in two against the engine's fixed start without regimes; (2) the average over gamma0 ~ N(0, v0), v0
# the stationary variance of the first regime (Gauss-Hermite with 40 nodes), against the stationary start; (3) the law on a
# finer grid against the default one, over designs, regime paths, c, gamma0 and c0; the law's own checks (chk, lphi, the
# tables' unres), which decide whether a value is returned; (4) simulated regressions.
#   julia --project=. dev/paper-parity/check_fixed_vol.jl
using DFLimit, Printf, Logging
include(joinpath(@__DIR__, "simreg.jl"))
const DP = DL.DFPar
det1(name, cs) = DL.Determ([0.0, 1.0], [cs], name)
const DS = (trend(-1), trend(0), trend(1), perron(:B, 0.4), perron(:C, 0.6), det1("1 + r", reshape([1.0, 1.0], 2, 1)))
const PATHS = ((volpath([0.35], [3.0, 1.0]), "0.35: 3, 1"), (volpath([0.35], [1.0, 3.0]), "0.35: 1, 3"), (volpath([0.2, 0.7], [1.0, 2.0, 0.5]), "0.2, 0.7: 1, 2, 0.5"),
               (volpath([0.2, 0.7], [2.0, 1.0, 0.5]), "0.2, 0.7: 2, 1, 0.5"), (volpath([0.5], [1.0, 1.0]), "0.5: 1, 1"), (volpath([0.1, 0.9], [5.0, 1.0, 5.0]), "0.1, 0.9: 5, 1, 5"))
"the formula's own values, the guards aside, and the guards"
function vals(Q, xs)
    v = [DP.fcdf(Q, x) for x in xs]
    v, Q.chk, Q.lphi, maximum(T -> T === nothing ? 0.0 : T.unres, Q.tabs)
end
function ghermite(n)
    E = eigen(SymTridiagonal(zeros(n), [sqrt(k / 2) for k in 1:n-1]))
    E.values, sqrt(pi) .* E.vectors[1, :] .^ 2
end
function main()
    xs = [-6.0, -4.0, -3.0, -2.0, -1.0, -0.3, 0.7, 2.0, 4.0]
    V1 = volpath([0.35], [1.0, 1.0]); w = 0.0; wg = 0
    for D in DS, c in (0.0, -1.0, -10.0, -60.0), g in (0.5, 2.0, 5.0), c0 in (0.0, 2.0, -3.0)
        a = DP.parab2(D, c; start = :fixed, gamma0 = g, c0); b = DP.parab2(D, [c, c]; start = :fixed, gamma0 = g, c0, vol = V1)
        d = maximum(abs, vals(a, xs)[1] - vals(b, xs)[1]); w = max(w, d)
    end
    @printf("(1) one regime cut in two, 216 laws: largest difference %.1e\n", w); flush(stdout)
    w2 = 0.0
    for D in DS, (V, nm) in PATHS, c in (-2.0, -20.0)
        cs = fill(c, length(V.om)); length(cs) == 2 && (cs[2] = c / 2 - 3)
        v0 = V.om[1]^2 / (-2c); Fs = dist_cdf(D, xs, cs; vol = V, start = :stationary); e = Float64[]
        for m in (40, 120)                              # (F is even in gamma0: half of the nodes)
            z, wt = ghermite(m); F = zeros(length(xs))
            for k in m÷2+1:m; wt[k] > 1e-14 && (F .+= 2wt[k] / sqrt(pi) .* vals(DP.parab2(D, cs; start = :fixed, gamma0 = sqrt(2v0) * z[k], vol = V), xs)[1]); end
            push!(e, maximum(abs, F - Fs))
        end
        w2 = max(w2, e[2]); e[2] > 1e-9 && @printf("    %-28s %-20s c = %s: %.1e with 40 nodes, %.1e with 120\n", D.name, nm, cs, e...)
    end
    @printf("(2) the normal average, 72 laws: %.1e at most with 120 nodes (listed: above 1e-9)\n", w2); flush(stdout)
    xg = [-12.0, -6.0, -4.0, -3.0, -2.0, -1.0, -0.3, 0.7, 2.0, 4.0]
    n = 0; nt = 0; wok = 0.0; wbad = 0.0; hist = zeros(Int, 6); cnt = zeros(Int, 5); cng = zeros(Int, 5); wm = zeros(5)
    for D in DS, (V, nm) in PATHS, cs0 in ((0.0, 0.0, 0.0), (-5.0, -5.0, -5.0), (0.0, -20.0, -5.0), (-20.0, -20.0, -20.0), (-20.0, 0.0, -60.0), (-100.0, -100.0, -100.0)),
        g in (0.5, 1.5, 3.0, 6.0), c0 in (0.0, 2.0, -3.0)
        cs = collect(cs0[1:length(V.om)]); kw = (; start = :fixed, gamma0 = g, c0, vol = V)
        maximum(abs, cs) * g / V.om[1] <= 500 || continue                # (refused, `VOL_FIXED_CG`)
        Q = DP.parab2(D, cs; kw...); R = DP.parab2(D, cs; kw..., gsub = 8, ratio_up = 1.06, phmax = 0.6, interp = false, tol = 1e-14)
        a = vals(Q, xg); b = vals(R, xg); d = maximum(abs, a[1] - b[1]); n += 1
        mono = maximum(max.(0.0, -diff(b[1]))); rng = max(-minimum(b[1]), maximum(b[1]) - 1, 0.0)
        ok = a[2] <= DP.CHKMAX[] && a[3] <= DP.PHIMAX[] && a[4] <= DP.UNRESMAX[]
        ok ? (wok = max(wok, d)) : (nt += 1; wbad = max(wbad, d))
        hist[clamp(floor(Int, log10(max(d, 1e-14))) + 11, 1, 6)] += 1
        ge = maximum(abs, cs) * g / V.om[1]; b_ = clamp(1 + (ge > 25) + (ge > 80) + (ge > 200) + (ge > 500), 1, 5); cnt[b_] += 1; ok || (cng[b_] += 1)
        ok && (wm[b_] = max(wm[b_], d, mono, rng))
        (d > 1e-7 || !ok || mono > 1e-7 || rng > 1e-7 || isnan(d)) && @printf("    %-28s %-20s c = %-22s g0 %.1f c0 %4.1f  diff %.1e not monotone %.1e outside %.1e | chk %.1e lphi %.1e unres %.1e %s\n", D.name, nm, cs, g, c0, d, mono, rng, a[2], a[3], a[4], ok ? "" : "GUARD")
        flush(stdout)
    end
    @printf("(3) %d laws, %d stopped by the guards; default against finer grid: %.1e where they pass, %.1e where not; counts of the difference <= 1e-10, 1e-9, ..., > 1e-6: %s\n", n, nt, wok, wbad, hist)
    println("    by |c| gamma0/omega_1 up to 25, 80, 200, 500: laws ", cnt, ", stopped ", cng, ", largest error of the others ", wm)
    # many regimes: the dense model (`VolModel`) at any number of them
    for (D, n) in ((trend(0), 8), (trend(1), 8), (trend(1), 30), (perron(:C, 0.6), 30), (trend(1), 100)), g in (1.0, 3.0), c in (-5.0, -20.0)
        V = volpath(collect(1:n-1) ./ n, [exp(1.3 * sin(1.7k) + 0.6 * cos(0.37 * k * k)) for k in 1:n]); kw = (; start = :fixed, gamma0 = g, vol = V)
        Q = DP.parab2(D, c; kw...); a = vals(Q, xg); b = n > 30 ? a : vals(DP.parab2(D, c; kw..., gsub = 8, ratio_up = 1.06, phmax = 0.6, interp = false, tol = 1e-14), xg)
        z, wt = ghermite(60); v0 = V.om[1]^2 / (-2c)
        F = (n > 30 || g > 1) ? fill(NaN, length(xg)) : 2 .* sum(wt[k] / sqrt(pi) .* vals(DP.parab2(D, c; start = :fixed, gamma0 = sqrt(2v0) * z[k], vol = V), xg)[1] for k in 31:60 if wt[k] > 1e-13)
        @printf("(5) %-28s %3d regimes c %5.1f g0 %.1f: finer grid %.1e, unres %.1e, normal average %.1e\n", D.name, n, c, g, maximum(abs, a[1] - b[1]), a[4], maximum(abs, F - dist_cdf(D, xg, c; vol = V, start = :stationary)))
        flush(stdout)
    end
    for (D, V, cs, g) in ((trend(0), PATHS[1][1], [0.0, -10.0], 1.5), (trend(1), PATHS[4][1], [-5.0, 0.0, -10.0], 3.0), (perron(:C, 0.6), PATHS[2][1], [-10.0, -10.0], 1.5))
        kw = (; start = :fixed, gamma0 = g, vol = V); Q = DP.parab2(D, cs; kw...); x = [DP.pquantile(Q, p; x0 = -2.0, tol = 1e-10) for p in (0.1, 0.5)]
        e = [[ecdf(s, xk) - p for (xk, p) in zip(x, (0.1, 0.5))] for s in (simreg(D, m, 400_000; c = cs, start = :fixed, gamma0 = g, vol = V, seed = 3) for m in (1000, 4000))]
        @printf("(4) %-28s c = %-20s g0 = %.1f simulated less exact at F = 0.1: %+.4f %+.4f, 0.5: %+.4f %+.4f (n = 1000, 4000)\n", D.name, cs, g, e[1][1], e[2][1], e[1][2], e[2][2])
    end
end
main()
