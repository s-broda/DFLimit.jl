# Item F: GLS detrending with the first observation weighted (`weight_first`; Elliott 1999).  (1) the matrices and the laws
# against the prototype dev/gls-start/glsstart.jl (or the file that ENV["GLSSTART"] names); (2) one regime cut in two,
# and the formula along parabolas against the inversion on paths under regimes; (3) simulated regressions, with regimes and a
# zero or a stationary start.   julia -t 4 --project=. dev/paper-parity/check_weighted.jl
include(get(ENV, "GLSSTART", joinpath(@__DIR__, "..", "gls-start", "glsstart.jl")))
include(joinpath(@__DIR__, "simreg.jl"))
const R1 = Determ([0.0, 1.0], [reshape([0.0, 1.0], 2, 1)], "r"); const ONER = Determ([0.0, 1.0], [reshape([1.0, 1.0], 2, 1)], "1 + r")
const EARLY = Determ([0.0, 0.5, 1.0], [[1.0 0.0; 0.0 1.0], [0.0 0.0; 0.0 1.0]], "level before 0.5, trend")
function main()
    xs = [-5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0]
    V1 = volpath([0.35], [1.0, 1.0]); V2 = volpath([0.35], [3.0, 1.0]); V3 = volpath([0.2, 0.7], [1.0, 2.0, 0.5])
    println("largest difference: A and B, from the prototype's (zero, stationary); F from the prototype's inversion; one regime cut; formula and paths with regimes")
    for D in (trend(0), trend(1), trend(2), perron(:A, 0.5), perron(:B, 0.4), perron(:C, 0.6), EARLY, R1, ONER)
        E = weight_first(D); w = zeros(5)
        for cb in (-10.0, -15.0)
            G = gls_start(D, cb; first = :elliott); P = DL.prep_cached(E, cb)
            w[1] = max(w[1], maximum(abs, P.A - G.zero.A), maximum(abs, P.B - G.zero.B))
            M = DL.model(P, :stationary); w[2] = max(w[2], maximum(abs, M.A - G.stat.A), maximum(abs, M.B - G.stat.B))
            for c in (-1.0, -10.0, -20.0), (Mo, st) in ((G.zero, :zero), (G.stat, :stationary)), c0 in (0.0, 2.0)
                F = dist_cdf(E, xs, c; gls = cb, start = st, c0)
                w[3] = max(w[3], maximum(abs, F - gs_cdf(gs_path(Mo, c; c0), xs; c0)))
                w[4] = max(w[4], maximum(abs, F - dist_cdf(E, xs, c; gls = cb, start = st, c0, vol = V1)))
            end
            for (V, c) in ((V2, [-2.0, -20.0]), (V3, [-10.0, 0.0, -30.0])), st in (:zero, :stationary), c0 in (0.0, 2.0)
                w[5] = max(w[5], maximum(abs, dist_cdf(E, xs, c; gls = cb, start = st, c0, vol = V) - DL.dist_cdf_old(E, xs, c; gls = cb, start = st, c0, vol = V)))
            end
        end
        @printf("  %-32s A, B %.1e %.1e   F %.1e   cut %.1e   paths %.1e\n", D.name, w...); flush(stdout)
    end
    println("simulated less exact (400,000 replications, s.e. at most 0.0008) at F = 0.1 and 0.5, n = 1000, 4000; last: the law with weight one there")
    for (D, c, V, st) in ((trend(0), [-5.0, -5.0], V2, :zero), (trend(0), [-5.0, -5.0], V2, :stationary), (trend(1), [-2.0, -20.0], V2, :stationary), (perron(:B, 0.4), [-5.0, -10.0], V2, :zero),
                          (perron(:C, 0.6), [-10.0, 0.0, -30.0], V3, :stationary), (EARLY, [-5.0, -5.0], V2, :stationary), (EARLY, -10.0, nothing, :zero))
        E = weight_first(D); k = (; gls = -10.0, start = st); vk = V === nothing ? (;) : (; vol = V)
        x = [dist_quantile(E, p, c; k..., vk...) for p in (0.1, 0.5)]
        d = [[ecdf(s, xk) - p for (xk, p) in zip(x, (0.1, 0.5))] for s in (simreg(D, n, 400_000; stat = :weighted, c, start = st, cbar = -10.0, vk..., seed = 5) for n in (1000, 4000))]
        z = [try dist_cdf(D, [xk], c; k..., vk...)[1] catch; NaN end for xk in x]
        @printf("  %-26s c = %-20s %-10s  %+.4f %+.4f   %+.4f %+.4f   (%.4f %.4f)\n", D.name, string(c), st, d[1][1], d[2][1], d[1][2], d[2][2], z...); flush(stdout)
    end
end
main()
