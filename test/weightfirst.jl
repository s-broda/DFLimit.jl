# GLS detrending with the first observation weighted by (1 - abar^2)^{1/2} (`weight_first`; Elliott 1999).  The reference values
# are those of the prototype of df-deterministics (experiments/gls-start/glsstart.jl, first = :elliott), whose limits agree
# with simulated regressions; dev/paper-parity/check_weighted.jl compares the two and simulates.
using DFLimit, Test
const WF = DFLimit.DFDet
errwf(f) = try; f(); ""; catch e; e isa ArgumentError ? e.msg : "other: " * sprint(showerror, e); end
const WR = WF.Determ([0.0, 1.0], [reshape([0.0, 1.0], 2, 1)], "r")
const WEARLY = WF.Determ([0.0, 0.5, 1.0], [[1.0 0.0; 0.0 1.0], [0.0 0.0; 0.0 1.0]], "a level before the break, a trend")

@testset "GLS detrending with the first observation weighted" begin
    xs = [-5.0, -3.5, -2.5, -1.5, -0.5, 0.0, 1.0]
    # 5% points at the unit root from a zero start and rejection there under the stationary start at c
    for (D, cbar, cv, cs, pw) in ((trend(0), -10.0, -2.7367, (-5.0, -10.0, -15.0, -20.0), (0.1467, 0.3842, 0.6935, 0.9068)),
                                  (trend(1), -10.0, -3.1725, (-5.0, -10.0, -15.0, -20.0), (0.0972, 0.2378, 0.4759, 0.7334)),
                                  (trend(0), -15.0, -2.7796, (), ()), (trend(1), -15.0, -3.2395, (), ()),
                                  (perron(:B, 0.4), -10.0, -3.5654, (-10.0,), (0.1610,)), (perron(:A, 0.5), -10.0, -3.1725, (-10.0,), (0.2378,)),
                                  (perron(:C, 0.6), -10.0, -3.5894, (-10.0,), (0.1598,)),
                                  (WEARLY, -10.0, -2.8405, (-10.0,), (0.3369,)), (WR, -10.0, -2.8405, (-10.0,), (0.3369,)))
        q = dist_quantile(weight_first(D), 0.05, 0.0; gls = cbar)
        @test round(q; digits = 4) == cv
        for (c, p) in zip(cs, pw)
            @test abs(dist_cdf(weight_first(D), [q], c; gls = cbar, start = :stationary)[1] - p) < 6e-5
        end
    end
    @testset "$(D.name)" for D in (trend(0), trend(1), perron(:B, 0.4), perron(:C, 0.6), WEARLY)
        E = weight_first(D); V1 = volpath([0.35], [1.0, 1.0]); V2 = volpath([0.35], [3.0, 1.0]); V3 = volpath([0.2, 0.7], [1.0, 2.0, 0.5])
        for st in ((; gls = -10.0), (; gls = -10.0, start = :stationary)), c0 in (0.0, 2.0)
            F = dist_cdf(E, xs, -10.0; c0, st...)
            @test maximum(abs, dist_cdf(E, xs, -10.0; vol = V1, c0, st...) - F) < 1e-12
            @test maximum(abs, WF.dist_cdf_old(E, xs, -10.0; c0, st...) - F) < 1e-8
            for (V, c) in ((V2, [-2.0, -20.0]), (V3, [-10.0, 0.0, -30.0]))
                @test maximum(abs, WF.dist_cdf_old(E, xs, c; vol = V, c0, st...) - dist_cdf(E, xs, c; vol = V, c0, st...)) < 1e-8
            end
        end
    end
    # with an intercept the start drops out of the matrices with the path J - J(0): the row and column of J(0) follow from the others
    for D in (trend(0), trend(1), perron(:B, 0.4))
        M = WF.model(WF.prep_cached(weight_first(D), -10.0), :stationary); P = M.P; n = P.N; np = length(P.br) - 1
        o = [ones(1 + P.nj); [sum(WF.glrule(24)[2][q] * (P.br[j+1] - P.br[j]) *
             evalpoly(P.br[j] + (P.br[j+1] - P.br[j]) * WF.glrule(24)[1][q] - P.off[j], view(P.g[j], :, i)) for j in 1:np for q in 1:24) for i in 1:P.p]; 1.0]
        @test maximum(abs, M.A * o) < 1e-10                    # (the functionals of J = 1: no numerator, and V = 0)
        @test abs(1 + o' * M.B * o) < 1e-10
    end
    # trend functions that vanish at the origin, a zero start: the statistic with weight one; no trend functions: the t-ratio
    @test maximum(abs, dist_cdf(weight_first(WR), xs, -5.0; gls = -7.0) - dist_cdf(WR, xs, -5.0; gls = -7.0)) < 1e-13
    @test maximum(abs, dist_cdf(weight_first(trend(-1)), xs, -5.0; gls = -7.0, start = :stationary) - dist_cdf(trend(-1), xs, -5.0; start = :stationary)) < 1e-13
    @test maximum(abs, dist_cdf(weight_first(trend(1)), xs, -5.0; gls = -7.0) - dist_cdf(trend(1), xs, -5.0; gls = -7.0)) > 1e-2
    # the other functions: the density, the coefficient statistic, the mean, the classical names
    for (D, st) in ((trend(1), :zero), (trend(0), :stationary), (perron(:B, 0.4), :stationary))
        E = weight_first(D); k = (; gls = -10.0, start = st); h = 1e-4
        @test abs(diff(dist_cdf(E, [-2 - h, -2 + h], -5.0; k...))[1] / 2h - dist_pdf(E, [-2.0], -5.0; k...)[1]) < 1e-6
        @test maximum(abs, WF.coef_cdf(E, [-12.0, -4.0], -5.0; k...) - [dist_cdf(E, [0.0], -5.0; c0 = y, k...)[1] for y in (-12.0, -4.0)]) < 1e-8
        z, w = WF.glrule(16); np = 60; h = 24 / np; X = [-14 + h * (j + a) for a in z for j in 0:np-1]; W = repeat(w; inner = np)
        @test abs(dist_moments(E, -5.0; k...)[1][1] - (10 - h * sum(W .* dist_cdf(E, X, -5.0; k...)))) < 1e-7
        @test ltratio_cdf(-3.0, E, -5; k...) == dist_cdf(E, [-3.0], -5.0; k...)[1]
        @test ltratio_icdf(0.05, E, -5; k...) ≈ dist_quantile(E, 0.05, -5.0; k...) atol = 1e-9
    end
    # what is refused
    E = weight_first(trend(1)); V = volpath([0.5], [2.0, 1.0])
    @test occursin("give gls = cbar", errwf(() -> dist_cdf(E, xs, -5.0))) && occursin("give gls = cbar", errwf(() -> dist_cdf(E, xs, -5.0; vol = V)))
    @test occursin("fixed start", errwf(() -> dist_cdf(E, xs, -5.0; gls = -10.0, start = :fixed, gamma0 = 1.0)))
    @test occursin("fixed start", errwf(() -> dist_cdf(E, xs, -5.0; gls = -10.0, start = :fixed, gamma0 = 1.0, vol = V)))
    @test occursin("fixed start", errwf(() -> ltratio_cdf(-2.0, E, -5.0; gls = -10.0, g0 = 1.0)))
    @test occursin("detrends first already", errwf(() -> weight_first(detrend_first(trend(1)))))
    @test occursin("has no such regression", errwf(() -> detrend_first(weight_first(trend(1)))))
    @test weight_first(E) === E
    s = simulate_gls(E, 400, 20_000; cbar = -10.0, c = -5.0)
    @test abs(count(<=(-2.0), s) / 20_000 - dist_cdf(E, [-2.0], -5.0; gls = -10.0)[1]) < 0.03
end

@testset "the point-optimal statistic and the envelope under a stationary start" begin
    # the values of the prototype (df-deterministics, experiments/gls-start/check6.jl), which agree with simulated regressions
    for (D, cbar, q) in ((trend(0), -10.0, 4.6452), (trend(1), -10.0, 2.8476), (trend(0), -15.0, 9.8667), (trend(1), -15.0, 6.1543),
                         (perron(:B, 0.4), -5.0, 0.5787), (perron(:B, 0.4), -10.0, 2.1500), (perron(:B, 0.4), -15.0, 4.6515), (perron(:B, 0.4), -20.0, 8.0674))
        @test abs(pt_quantile(weight_first(D), 0.05, cbar) - q) < 1e-4
    end
    cs = [-5.0, -10.0, -15.0, -20.0]
    for (D, e) in ((trend(0), [0.1963, 0.5147, 0.8296, 0.9699]), (trend(1), [0.1007, 0.2498, 0.4969, 0.7547]), (perron(:B, 0.4), [0.0779, 0.1626, 0.3214, 0.5397]))
        @test maximum(abs, pt_envelope(weight_first(D), cs; start = :stationary) - e) < 1e-4
        @test power_envelope(-5.0, weight_first(D); start = :stationary) == pt_envelope(weight_first(D), [-5.0]; start = :stationary)[1]
    end
    for (c, p) in ((-5.0, 0.1949), (-15.0, 0.8263), (-20.0, 0.9648))
        @test abs(pt_power(weight_first(trend(0)), -10.0, c; start = :stationary)[2] - p) < 1e-4
    end
    # designs with a jump in the level: the direction that jumps drops out, model A is the linear trend; the law does not change
    # when the date of a break is reflected, so that model C at 0.6 is model B at 0.4
    for (D, c, q, e) in ((perron(:A, 0.5), -10.0, 2.8476, 0.2498), (perron(:A, 0.5), -20.0, 10.6588, 0.7547), (perron(:C, 0.6), -10.0, 2.1500, 0.1626), (perron(:C, 0.6), -20.0, 8.0674, 0.5397))
        b, p = pt_power(weight_first(D), c, c; start = :stationary)
        @test abs(b - q) < 1e-4 && abs(p - e) < 1e-4
    end
    for (D1, D2) in ((perron(:B, 0.3), perron(:B, 0.7)), (perron(:C, 0.2), perron(:C, 0.8)))
        a = pt_power(weight_first(D1), -10.0, -15.0; start = :stationary); b = pt_power(weight_first(D2), -10.0, -15.0; start = :stationary)
        @test abs(a[1] - b[1]) < 1e-9 && abs(a[2] - b[2]) < 1e-9
    end
    for D in (trend(0), trend(1), perron(:C, 0.6)), c in (-5.0, -20.0)
        E = weight_first(D); q = pt_quantile(E, 0.05, -10.0)
        for st in (:zero, :stationary)
            F = pt_cdf(E, [q, 2q], -10.0, c; start = st)
            @test maximum(abs, pt_cdf(E, [q, 2q], -10.0, c; start = st, method = :grid) - F) < 1e-7                # the fixed grid
            h = 1e-3 * q
            @test abs(diff(pt_cdf(E, [q - h, q + h], -10.0, c; start = st))[1] / 2h - pt_pdf(E, [q], -10.0, c; start = st)[1]) < 1e-4
        end
        # Q depends on the path through J - J(0) alone: the matrix with the denominator's annihilates the constant path
        P, Q = WF.pt_weighted(E, -10.0); z, w = WF.glrule(24); np = length(P.br) - 1
        o = [ones(1 + P.nj); [sum(w[k] * (P.br[j+1] - P.br[j]) * evalpoly(P.br[j] + (P.br[j+1] - P.br[j]) * z[k] - P.off[j], view(P.g[j], :, i)) for j in 1:np for k in 1:24) for i in 1:P.p]; 1.0]
        @test abs(100 + o' * Q * o) < 1e-8
    end
    # an intercept: at the unit root the statistic of Elliott, Rothenberg and Stock is another one; the refusals
    @test abs(pt_quantile(weight_first(trend(0)), 0.05, -10.0) - pt_quantile(trend(0), 0.05, -10.0)) > 0.1
    @test pt_quantile(weight_first(trend(1)), 0.05, -10.0; start = :stationary) == pt_quantile(weight_first(trend(1)), 0.05, -10.0)
    E = weight_first(trend(0))
    for D in (WR, trend(-1), WEARLY); @test occursin("needs a constant in the span", errwf(() -> pt_quantile(weight_first(D), 0.05, -10.0))); end
    @test occursin("not a fixed start", errwf(() -> pt_power(E, -10.0, -5.0; start = :fixed, gamma0 = 1.0)))
    @test occursin("give start = :stationary", errwf(() -> pt_envelope(E, [-5.0])))
    @test occursin("needs c < 0", errwf(() -> pt_cdf(E, [4.0], -10.0, 0.0; start = :stationary)))
    @test occursin("weight_first(D)", errwf(() -> pt_cdf(trend(0), [4.0], -10.0, -5.0; start = :stationary)))
end
