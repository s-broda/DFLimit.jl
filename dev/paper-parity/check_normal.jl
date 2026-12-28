# Items B1 and B2: the stationary start under GLS detrending with regimes, and for the statistic that detrends first with
# and without.  (1) one regime cut in two against the engine without regimes; (2) the two transform models (`VolModel`,
# `StepModel`) against each other, and the formula along parabolas against the checked inversion on paths; (3) simulated
# regressions at n = 1000 and 4000.   julia --project=. dev/paper-parity/check_normal.jl
using DFLimit, Printf, Logging
include(joinpath(@__DIR__, "simreg.jl"))
det1(name, cs) = DL.Determ([0.0, 1.0], [cs], name)
const R1 = det1("r", reshape([0.0, 1.0], 2, 1)); const ONER = det1("1 + r", reshape([1.0, 1.0], 2, 1))
const DS = (trend(0), trend(1), perron(:B, 0.4), perron(:C, 0.6), R1, ONER)
const V1 = volpath([0.35], [1.0, 1.0]); const V2 = volpath([0.35], [3.0, 1.0]); const V3 = volpath([0.2, 0.7], [1.0, 2.0, 0.5])
q(f) = with_logger(f, NullLogger())
function main()
    xs = [-5.0, -3.5, -2.5, -1.5, -0.5, 0.0, 1.0]
    for (stat, kw) in ((:first, (;)), (:gls, (; gls = -13.5)), (:gls, (; gls = -7.0)))
        w = zeros(5)
        for D0 in DS, c0 in (0.0, 2.0)
            D = stat == :first ? detrend_first(D0) : D0
            for c in (-1.0, -10.0, -60.0)
                w[1] = max(w[1], maximum(abs, dist_cdf(D, xs, c; vol = V1, start = :stationary, c0, kw...) - dist_cdf(D, xs, c; start = :stationary, c0, kw...)))
            end
            for (V, c) in ((V2, [-5.0, -5.0]), (V2, [-2.0, -20.0]), (V3, [-10.0, 0.0, -30.0]))
                F = dist_cdf(D, xs, c; vol = V, start = :stationary, c0, kw...)
                DL.STEP_MIN[] = 2; empty_caches!()
                G = dist_cdf(D, xs, c; vol = V, start = :stationary, c0, kw...); DL.STEP_MIN[] = 6; empty_caches!()
                w[2] = max(w[2], maximum(abs, F - G))
                P = q(() -> DL.dist_cdf_old(D, xs, c; vol = V, start = :stationary, c0, kw...)); w[3] = max(w[3], maximum(abs, F - P))
                a = DL.vol_model(D, V, c; start = :stationary, gls = get(kw, :gls, nothing)); b = DL.step_model(D, V, c; start = :stationary, gls = get(kw, :gls, nothing))
                w[4] = max(w[4], abs(DL.tstar(a, 0.0)[1] / DL.tstar(b, 0.0)[1] - 1))
            end
            if stat == :first
                for c in (-1.0, -10.0, -60.0); w[5] = max(w[5], maximum(abs, dist_cdf(D, xs, c; start = :stationary, c0) - q(() -> DL.dist_cdf_old(D, xs, c; start = :stationary, c0)))); end
            end
        end
        @printf("%-6s %s  one regime cut %.1e, two models %.1e, formula and paths %.1e, t_* %.1e, without regimes: formula and paths %.1e\n", stat, kw, w...)
        flush(stdout)
    end
    println("simulated less exact (400,000 replications, s.e. at most 0.0008), n = 1000, 4000")
    for (stat, D0, kw, c, V) in ((:first, perron(:B, 0.4), (;), -10.0, nothing), (:first, R1, (;), -10.0, nothing), (:first, ONER, (;), -10.0, nothing),
                                 (:first, perron(:B, 0.4), (;), [-2.0, -20.0], V2), (:first, perron(:C, 0.6), (;), [-5.0, -5.0], V2),
                                 (:gls, trend(0), (; gls = -7.0), [-5.0, -5.0], V2), (:gls, trend(1), (; gls = -13.5), [-2.0, -20.0], V2),
                                 (:gls, perron(:C, 0.6), (; gls = -13.5), [-10.0, 0.0, -30.0], V3), (:gls, R1, (; gls = -13.5), [-5.0, -5.0], V2), (:gls, ONER, (; gls = -13.5), [-2.0, -20.0], V2))
        D = stat == :first ? detrend_first(D0) : D0; vk = V === nothing ? (;) : (; vol = V)
        x = [dist_quantile(D, p, c; start = :stationary, kw..., vk...) for p in (0.1, 0.5)]
        d = [[ecdf(s, xk) - p for (xk, p) in zip(x, (0.1, 0.5))] for s in (simreg(D0, n, 400_000; stat, c, start = :stationary, cbar = get(kw, :gls, -13.5), vk..., seed = 9) for n in (1000, 4000))]
        z = [dist_cdf(D, [xk], c; kw..., vk...)[1] for xk in x]
        @printf("%-6s %-32s c = %-20s F = 0.1: %+.4f %+.4f   0.5: %+.4f %+.4f   (zero start at these x: %.4f %.4f)\n", stat, D0.name, string(c), d[1][1], d[2][1], d[1][2], d[2][2], z...)
        flush(stdout)
    end
end
main()
