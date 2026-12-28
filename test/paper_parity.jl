# The combinations of statistic, start and regimes that the lead paper states and the engine gained after 0.6.0:
# the stationary start for the statistic that detrends first and, with regimes, for GLS
# detrending.  The checks against simulated regressions are in dev/paper-parity.
using DFLimit, Test, Logging
const PP = DFLimit.DFDet
errpp(f) = try; f(); ""; catch e; e isa ArgumentError ? e.msg : "other: " * sprint(showerror, e); end
onef(name, v) = PP.Determ([0.0, 1.0], [reshape(v, 2, 1)], name)
const PR = onef("r", [0.0, 1.0]); const PONER = onef("1 + r", [1.0, 1.0])

@testset "the stationary start of the other two statistics" begin
    xs = [-5.0, -3.5, -2.5, -1.5, -0.5, 0.0, 1.0]
    V1 = volpath([0.35], [1.0, 1.0]); V2 = volpath([0.35], [3.0, 1.0]); V3 = volpath([0.2, 0.7], [1.0, 2.0, 0.5])
    cases = ((detrend_first(perron(:B, 0.4)), (;)), (detrend_first(perron(:C, 0.6)), (;)), (detrend_first(PR), (;)), (detrend_first(PONER), (;)),
             (trend(1), (; gls = -13.5)), (perron(:C, 0.6), (; gls = -13.5)), (PR, (; gls = -13.5)), (PONER, (; gls = -13.5)))
    @testset "$(D.name)$(isempty(kw) ? "" : ", GLS")" for (D, kw) in cases
        st = (; start = :stationary, kw...)
        for c0 in (0.0, 2.0)
            # one regime cut in two is the engine without regimes; the transform with a functional per date and that by two
            # sweeps; the inversion on paths
            F = dist_cdf(D, xs, -10.0; c0, st...)
            @test maximum(abs, dist_cdf(D, xs, -10.0; vol = V1, c0, st...) - F) < 1e-12
            @test maximum(abs, PP.dist_cdf_old(D, xs, -10.0; c0, st...) - F) < 1e-8
            for (V, c) in ((V2, [-2.0, -20.0]), (V3, [-10.0, 0.0, -30.0]))
                F = dist_cdf(D, xs, c; vol = V, c0, st...)
                @test maximum(abs, PP.dist_cdf_old(D, xs, c; vol = V, c0, st...) - F) < 1e-8
                a = PP.vol_model(D, V, c; st...); b = PP.step_model(D, V, c; st...)
                @test abs(PP.tstar(a, 0.0)[1] / PP.tstar(b, 0.0)[1] - 1) < 1e-10
                for t in (0.3 + 0.0im, -5.0 + 2.0im, 40.0im)
                    p = PP.mgfparts(a, 0.0, t, PP.MWork(a)); q = PP.mgfparts(b, 0.0, t, PP.MWork(b))
                    @test abs(exp(p[2] - q[2]) - 1) < 1e-10
                end
            end
        end
        q = dist_quantile(D, 0.05, [-2.0, -20.0]; vol = V2, st...)
        @test abs(dist_cdf(D, [q], [-2.0, -20.0]; vol = V2, st...)[1] - 0.05) < 1e-10
        h = 1e-4
        @test abs(diff(dist_cdf(D, [q - h, q + h], [-2.0, -20.0]; vol = V2, st...))[1] / 2h - dist_pdf(D, [q], [-2.0, -20.0]; vol = V2, st...)[1]) < 1e-6
    end
    # a span closed under differentiation: the statistic that detrends first is the one-step t-ratio, with the start too
    @test maximum(abs, dist_cdf(detrend_first(perron(:C, 0.6)), xs, -10.0; start = :stationary) - dist_cdf(perron(:C, 0.6), xs, -10.0; start = :stationary)) < 1e-11
    @test maximum(abs, dist_cdf(detrend_first(perron(:B, 0.4)), xs, -10.0; start = :stationary) - dist_cdf(perron(:B, 0.4), xs, -10.0; start = :stationary)) > 1e-3
    @test occursin("not implemented (not validated)", errpp(() -> dist_moments(detrend_first(trend(1)), -5.0; start = :stationary)))
    @test occursin("covered with a zero start only", errpp(() -> PP.dist_cdf_old(detrend_first(trend(1)), xs, -5.0; start = :stationary, method = :line)))
end

const RBR = PP.Determ([0.0, 0.5, 1.0], [[0.0 0.0; 1.0 0.0], [0.0 -0.5; 1.0 1.0]], "(r, (r - 1/2)+)")
const LEVEL = PP.Determ([0.0, 0.4, 1.0], [fill(1.0, 1, 1), fill(0.0, 1, 1)], "1(r <= 0.4)")
fixexp(Mo, c, s, t) = (fx = PP.mgfparts(Mo, c, complex(t), PP.MWork(Mo))[4]; fx.cf + PP.fixE1(fx, complex(s), PP.fixbuf(Mo.r)) - PP.inner_model(Mo).kappa * s)
detfun(Mo, c, s, t) = (p = PP.mgfparts(Mo, c, complex(t), PP.MWork(Mo)); exp(p[2]) * prod(1 .- s .* p[3]))
"the average of F over gamma0 ~ N(0, v0) by np panels of 16 Gauss points on (0, 9 v0^{1/2}) (F even in gamma0)"
function normalaverage(F, v0, np)
    z, w = PP.glrule(16); h = 9 / np
    sum(h * w[q] * 2exp(-(h * (k + z[q]))^2 / 2) / sqrt(2pi) .* F(sqrt(v0) * h * (k + z[q])) for k in 0:np-1, q in 1:16 if h * (k + z[q]) < 8)
end

@testset "the fixed start of the other two statistics and under regimes" begin
    xs = [-6.0, -4.0, -3.0, -2.0, -1.0, -0.3, 0.7, 2.0]
    V1 = volpath([0.35], [1.0, 1.0]); V2 = volpath([0.35], [3.0, 1.0]); V3 = volpath([0.2, 0.7], [1.0, 2.0, 0.5])
    @testset "kappa of the statistic that detrends first" begin
        # zero when the span contains a continuous function that does not vanish at the origin; the one-step regression asks for
        # its derivative in the span as well
        for (D, kd, k1) in ((trend(-1), 0.5, 0.5), (trend(0), 0.0, 0.0), (trend(1), 0.0, 0.0), (PR, 0.5, 0.5), (PONER, 0.0, 0.5), (LEVEL, 0.5, 0.5), (RBR, 0.5, 0.5), (perron(:B, 0.4), 0.0, 0.0))
            @test PP.model(PP.prep_cached(detrend_first(D), nothing), :fixed, 1.0).kappa == kd
            @test PP.model(PP.prep_cached(D, nothing), :fixed, 1.0).kappa == k1
        end
    end
    @testset "GLS detrending: the exponent" begin
        # against the ratio of determinants of the zero and a normal start, which does not depend on the variance of the start
        for D in (trend(0), trend(1), PONER, PR, RBR, perron(:C, 0.6)), c in (-1.0, -10.0), (s, t) in ((0.3, -1.0), (0.2, 0.4), (-20.0im, 1.0 + 8.0im))
            P = PP.prep_cached(D, -7.0); a, z, n = PP.model(P, :fixed, 1.0), PP.model(P), PP.model(P, :stationary)
            q = (1 - detfun(n, c, s, t) / detfun(z, c, s, t)) * -c
            @test abs(fixexp(a, c, s, t) - q) < 1e-10 * max(1, abs(q))
            a, z, n = (PP.vol_model(D, V2, [c, 2c]; gls = -7.0, start = st, g0 = 1.0) for st in (:fixed, :zero, :stationary))
            q = (1 - detfun(n, c, s, t) / detfun(z, c, s, t)) / 2n.v0
            @test abs(fixexp(a, c, s, t) - q) < 1e-10 * max(1, abs(q))
            PP.USE_STATIC[] = false                        # (the dense matrices)
            b = try; Mb = PP.model(P, :fixed, 1.0); fixexp(Mb, c, s, t); finally; PP.USE_STATIC[] = true; end
            @test abs(b - fixexp(PP.model(P, :fixed, 1.0), c, s, t)) < 1e-11 * max(1, abs(b))
        end
    end
    cases = ((trend(0), (; gls = -7.0)), (trend(1), (; gls = -13.5)), (PONER, (; gls = -13.5)), (PR, (; gls = -13.5)), (RBR, (; gls = -13.5)),
             (detrend_first(PR), (;)), (detrend_first(PONER), (;)), (detrend_first(perron(:B, 0.4)), (;)), (trend(1), (;)))
    @testset "$(D.name)$(isempty(kw) ? "" : ", GLS")$(D.detrend == :first ? ", first" : "")" for (D, kw) in cases
        fx(g) = (; start = :fixed, gamma0 = g, kw...)
        F = dist_cdf(D, xs, -5.0; fx(1.5)...)
        @test maximum(abs, PP.dist_cdf_old(D, xs, -5.0; fx(1.5)...) - F) < 1e-7                                # the inversion on paths
        @test maximum(abs, dist_cdf(D, xs, -5.0; vol = V1, fx(1.5)...) - F) < 1e-9                             # one regime cut in two
        @test maximum(abs, dist_cdf(D, xs, -5.0; fx(-1.5)...) - F) < 1e-13
        @test maximum(abs, normalaverage(g -> dist_cdf(D, xs, -5.0; fx(g)...), 0.1, 6) - dist_cdf(D, xs, -5.0; start = :stationary, kw...)) < 1e-8
        for (V, c) in ((V2, [-5.0, -10.0]), (V3, [-10.0, 0.0, -30.0]))
            G = normalaverage(g -> dist_cdf(D, xs, c; vol = V, fx(g)...), V.om[1]^2 / (-2c[1]), 10)
            @test maximum(abs, G - dist_cdf(D, xs, c; vol = V, start = :stationary, kw...)) < 1e-6
        end
        q = dist_quantile(D, 0.05, [-5.0, -10.0]; vol = V2, fx(1.0)...)
        @test abs(dist_cdf(D, [q], [-5.0, -10.0]; vol = V2, fx(1.0)...)[1] - 0.05) < 1e-9
        h = 1e-4; fd = diff(dist_cdf(D, [q - h, q + h], [-5.0, -10.0]; vol = V2, fx(1.0)...))[1] / 2h
        @test abs(fd - dist_pdf(D, [q], [-5.0, -10.0]; vol = V2, fx(1.0)...)[1]) < 1e-6
    end
    @testset "GLS detrending: at the unit root with an intercept, the exceptional point, the other functions" begin
        for D in (trend(0), trend(1)), V in (nothing, V2)
            @test maximum(abs, dist_cdf(D, xs, 0.0; gls = -13.5, vol = V, start = :fixed, gamma0 = 3.0) - dist_cdf(D, xs, 0.0; gls = -13.5, vol = V)) < 1e-10
        end
        # the density has a logarithmic peak at -(2 c0)^{1/2} with a function that is one at the origin, at -{2 c0 (1 +
        # gamma0^2)}^{1/2} for trend functions that vanish there, and none at the other of the two points
        c0 = 2.0; g = 0.5
        for (D, xe, xo) in ((PONER, -sqrt(2c0), -sqrt(2c0 * (1 + g^2))), (PR, -sqrt(2c0 * (1 + g^2)), -sqrt(2c0)))
            rise(x) = (f = dist_pdf(D, [x - 1e-5, x - 1e-7], -5.0; c0, gls = -7.0, start = :fixed, gamma0 = g); f[2] - f[1])
            @test rise(xe) > 0.03
            @test abs(rise(xo)) < 1e-4
        end
        for (D, kw) in ((trend(1), (; gls = -13.5)), (PR, (; gls = -13.5)), (detrend_first(perron(:B, 0.4)), (;)))
            k = (; start = :fixed, gamma0 = 1.0, kw...)
            # the coefficient statistic at y is the t-ratio at zero with c0 = y; the contour against the inversion of Gil-Pelaez
            @test maximum(abs, PP.coef_cdf(D, [-12.0, -4.0], -5.0; k...) - [dist_cdf(D, [0.0], -5.0; c0 = y, k...)[1] for y in (-12.0, -4.0)]) < 1e-8
            @test maximum(abs, PP.coef_cdf(D, [-12.0, -4.0], -5.0; k...) - PP.coef_cdf_gp(D, [-12.0, -4.0], -5.0; k...)) < 1e-7
        end
        @test ltratio_cdf(-3.0, trend(1), -5; gls = -13.5, g0 = 1.0) == dist_cdf(trend(1), [-3.0], -5.0; gls = -13.5, start = :fixed, gamma0 = 1.0)[1]
        # the mean against the integral of the distribution function
        for D in (trend(1), PR)
            k = (; gls = -13.5, start = :fixed, gamma0 = 1.0)
            z, w = PP.glrule(16); lo, hi, np = -14.0, 10.0, 60; h = (hi - lo) / np; X = [lo + h * (j + a) for a in z for j in 0:np-1]; W = repeat(w; inner = np); Fx = dist_cdf(D, X, -5.0; k...)
            @test abs(dist_moments(D, -5.0; k...)[1][1] - (hi - h * sum(W .* Fx))) < 1e-7
        end
    end
end
