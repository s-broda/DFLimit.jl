# A fixed start: laws that were refused although the formula computes them (the break of the turning side, the turning side's leaves above it), and far starts
# above the unit root, where the grid follows the joint transform of U and V; beyond the range of double precision no value, and a warning.
module TestStartGrid
using Test, DFLimit, Logging
const DD = DFLimit.DFDet; const P = DD.DFPar
kws(c0, g; k...) = (; start = :fixed, gamma0 = g, c0, k...)
@testset "laws refused between the correction of far starts and January 2027" begin
    # (stored: the joint transform of U and V in 32 digits, by a program that shares no code with the package)
    x = [-5.0, -3.2, -1.7, -0.4]; V = volpath([0.35], [3.0, 1.0]); r = [0.0, 0.0006665929647102941, 0.9316660743744677, 0.9999999999927394]
    for (c, k, F) in ((-29.66244628527665, kws(2.0372266703629545, 1.682918620034506; gls = -13.5), [0.0, 0.0009976228502907648, 0.9999999998074308, 1.0]),
                      ([-5.0, -10.0], kws(2.0, 1.5; gls = -13.5, vol = V), r), ([-5.0, -10.0], kws(2.0, 1.5; gls = -2.0, vol = V), r))
        @test maximum(abs, (@test_logs min_level = Logging.Warn dist_cdf(trend(0), x, c; k...)) - F) < 1e-10
    end
    # the other kind: above the break Psi turns by up to 90 radians a leaf, which 33 points do not resolve
    for (D, c, c0, g, cb) in ((trend(1), -1.9864179038634233, 10.676129088336547, 0.5346988504079713, -7.0), (trend(2), -3.754145249048634, 9.657487625349523, 0.9595717337224415, -13.5))
        Q = P.parab2(D, c; kws(c0, g; gls = cb)...); T = P.tabof(Q, 1); P.buildbases!(Q, T, [b for b in 1:P.NB if !T.built[b]])
        @test T.unres < 1e-10 && any(==(size(P.UM65, 1)), T.mt)
    end
end
@testset "far starts above the unit root" begin
    # (stored: the formula on a grid of about five times as many panels; the 32-digit computation does not reach there)
    for (D, c, c0, g, x, F) in ((trend(0), 2.26, 2.26, 34.9, [-1.5, -0.2, 0.7], [0.06780045053246891, 0.42375642636591926, 0.7604543855060539]),
                                (perron(:A, 0.3), 2.74, 2.74, 37.47, [-1.5, -0.2, 0.7], [0.06899016160321408, 0.42725760161677195, 0.7632004116507969]),
                                (trend(-1), 1.0, 0.0, 50.0, [85.0, 89.3, 91.0], [0.007873660127572568, 0.4866168910661106, 0.8183816516594504]))
        @test maximum(abs, (@test_logs min_level = Logging.Warn dist_cdf(D, x, c; kws(c0, g)...)) - F) < 1e-10
    end
    # (c0 = c with gamma0 from 15 on: before, F fell by up to 6e-2 along x, without a warning)
    x = [-1.5, 0.5, 1.0, 2.0, 5.0]
    for (D, c, g, F) in ((trend(-1), 2.0, 20.0, [0.06820851459740718, 0.6951244691682904, 0.8438376490979056, 0.9777957485834814, 0.9999997275901402]),
                         (trend(0), 2.5, 20.0, [0.06816799844428151, 0.6952239032403471, 0.8439408172425616, 0.9778340211160175, 0.9999997298467866]),
                         (trend(1), 3.0, 25.0, [0.0686079244751357, 0.6962735902142086, 0.8446372481871867, 0.977978283060237, 0.9999997329029453]))
        @test maximum(abs, (@test_logs min_level = Logging.Warn dist_cdf(D, x, c; kws(c, g)...)) - F) < 1e-10
        @test minimum(diff(dist_cdf(D, range(-8, 8; length = 161), c; kws(c, g)...))) > -1e-9
    end
    @test isfinite(only(dist_cdf(perron(:A, 0.3), [-0.2], 2.5; kws(2.5, 12.5)...)))        # (the break of the turning side far too high: it goes down by steps)
    Q = P.parab2(trend(2), 7.76; kws(7.76, 2.92)...)       # (the public functions take a fixed start up to c = 4)
    @test maximum(abs, [P.pcdf(Q, x) for x in (-1.5, -0.2, 0.7)] - [0.06698736112324222, 0.42129682360343335, 0.7584879854861439]) < 1e-10
    # the rule in y between zero and a mass far out: F is zero to rounding there (it was off by up to 1e-4 with GLS detrending, 3e-7 without it, and below zero; no finer grid in z showed it)
    for (D, c, c0, g, cb) in ((trend(0), 2.0, 2.0, 20.0, -10.0), (trend(0), 3.98, 3.98, 7.74, -10.0), (perron(:B, 0.6), 3.22, 0.0, 13.28, -10.0), (trend(0), 1.64, -2.0, 13.65, -10.0), (trend(0), 2.0, 0.0, 10.0, nothing))
        @test maximum(abs, @test_logs min_level = Logging.Warn dist_cdf(D, [0.25, 0.7, 1.0, 1.5, 2.0, 2.4, 3.0, 4.0, 6.0], c; kws(c0, g; gls = cb)...)) < 1e-11
    end
    # GLS detrending with a start of ordinary size: off by up to 1e-5 with panels of ratio 1.5, and by up to 4e-7 still
    for (D, c, c0, g, q) in ((perron(:C, 0.5), 3.87, 7.6, 0.36, -3.11), (perron(:C, 0.5), 3.93, 3.93, 0.45, -0.5), (trend(1), 3.56, 3.56, 0.47, 1.0))
        Q = P.parab2(D, c; kws(c0, g; gls = -10.0)...); R = P.parab2(D, c; kws(c0, g; gls = -10.0)..., ratio_up = 1.1, phmax = 1.0)
        @test maximum(x -> abs(P.pcdf(Q, x) - P.pcdf(R, x)), (q, -2.0, 0.3, 2.0)) < 1e-6
    end
    # the crest far down and a slow phase: no terms at c = c0 = 8.51, gamma0 = 7.33 was off by 8e-3 at x = 2.1
    Q = P.parab2(trend(-1), 8.51; kws(8.51, 7.33)...)
    @test maximum(abs, [P.pcdf(Q, x) for x in (1.0, 2.1, -0.5)] - [0.8413705947753328, 0.98214027691429, 0.3085751604036058]) < 1e-10
    # beyond the range of double precision (such laws had values off by up to 0.16 without a warning: 0.869 at x = 2 and 0.835 at x = 5, where F is 1.000, at c = c0 = 3.9, gamma0 = 15): refused at once, whatever the argument, in vectors too
    for (D, c, c0, g) in ((trend(-1), 2.26, 2.26, 34.9), (trend(-1), 3.9, 3.9, 15.0), (trend(0), 3.5, 0.0, 20.0), (perron(:A, 0.3), 3.55, 3.1, 25.37))
        DD.empty_caches!(); F = @test_logs (:warn, r"range of double precision.*NaN is returned") match_mode = :any dist_cdf(D, [-1.0, 0.0, 2.0], c; kws(c0, g)...)
        @test all(isnan, F); Q = P.parab2(D, c; kws(c0, g)...); F = with_logger(() -> P.pcdf(Q, collect(range(-3, 3; length = 100))), NullLogger()); @test all(isnan, F) && all(isnothing, Q.tabs)
    end
end
@testset "a ray of values near the end of the range is not halved" begin
    # (no terms, c = c0 = 1.5, gamma0 = 30 took 34 s: 45 million panels of a ray that is zero; now a tenth of a second)
    DD.empty_caches!(); x = [-8.0, -1.5, -0.2, 0.7]; F = dist_cdf(trend(-1), x, 1.5; kws(1.5, 30.0)...)
    DD.empty_caches!(); t = @elapsed F = dist_cdf(trend(-1), x, 1.5; kws(1.5, 30.0)...)
    @test t < 5 && abs(F[1]) < 1e-10 && issorted(F) && maximum(abs, F[2:4] - [0.0668, 0.4207, 0.7580]) < 5e-3        # (near the normal limit)
end
@testset "the keys of the rules in y" begin
    Q = P.parab2(trend(0), -5.0; kws(2.0, 1.0)...); for q in -6.0:0.25:3.0; P.pcdf(Q, q); end
    ks = [k for T in Q.tabs if T !== nothing for k in keys(T.yr)]; @test any(k -> k[2] < 0, ks) && all(k -> k[2] > 0 || k[3] == 0, ks)
end
end
