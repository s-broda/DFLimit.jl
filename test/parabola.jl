# The t-ratio's distribution functions on the formula along parabolas (src/DFPar.jl): the refusal above c = 12, the
# removed keywords, verified = true, a vector c, the side on which the parabola turns with its point x*, a vector of
# arguments over the threads against the scalar calls, and the cache of laws.
using DFLimit, Test, Logging
const DP = DFLimit.DFDet
errp(f) = try; f(); ""; catch e; e isa ArgumentError ? e.msg : "other: " * sprint(showerror, e); end

@testset "the formula along parabolas" begin
    @testset "c above 12 is refused" begin
        for f in (() -> dist_cdf(trend(0), [-2.0], 12.5), () -> dist_pdf(trend(1), [0.0], 13.0; c0 = 13.0),
                  () -> dist_quantile(trend(-1), 0.5, 20.0), () -> ltratio_cdf(0.0, "DK", 16), () -> ltratio_pdf(0.0, perron(:C, 0.5), 14),
                  () -> ltratio_icdf(0.05, "DU", 30), () -> dist_cdf(trend(0), [-2.0], [0.0, 13.0]; vol = volpath([0.5], [1.0, 2.0])))
            @test occursin("the distribution is computed for c <= 12", errp(f))
        end
        @test isfinite(ltratio_cdf(0.5, "DK", 12; c0 = 12))
    end
    @testset "a fixed start above c = 4 is refused" begin
        for f in (() -> dist_cdf(trend(0), [-2.0], 4.5; start = :fixed, gamma0 = 0.5), () -> dist_pdf(trend(1), [0.0], 9.0; start = :fixed, gamma0 = -1.0),
                  () -> dist_quantile(trend(-1), 0.5, 5.0; start = :fixed, gamma0 = 2.0), () -> ltratio_cdf(0.0, "DK", 6; g0 = 1.0),
                  () -> ltratio_pdf(0.0, perron(:C, 0.5), 7; g0 = 0.3), () -> ltratio_icdf(0.05, "DT", 4.01; g0 = 1.5))
            @test occursin("with a fixed start the distribution is computed for c <= 4", errp(f))
        end
        @test isfinite(ltratio_cdf(0.5, "DU", 3; g0 = 1.5))                                   # (below the limit: computed)
        @test isfinite(dist_cdf(trend(0), [30.0], 4.0; start = :fixed, gamma0 = 2.0)[1])     # (at the limit: computed)
        @test isfinite(dist_cdf(trend(0), [-2.0], 9.0; start = :fixed, gamma0 = 0.0)[1])      # (gamma0 = 0 is the zero start)
        @test isfinite(ltratio_cdf(0.5, "DU", 9))
    end
    @testset "the keywords engine and method were removed" begin
        for k in (:engine, :method)
            kw = Dict(:engine => (; engine = :classical), :method => (; method = :single))[k]
            for f in (() -> ltratio_cdf(-2.0, "DU", -5; kw...), () -> ltratio_icdf(0.05, "DU"; kw...), () -> dist_cdf(trend(0), [-2.0], -5.0; kw...),
                      () -> dist_quantile(trend(0), 0.05, -5.0; kw...), () -> ltratio_pdf(-2.0, trend(2), -5; kw...))
                m = errp(f)
                @test occursin("the keyword $k was removed", m)
            end
        end
        @test occursin("rule", errp(() -> dist_cdf(trend(0), [-2.0], -5.0; rule = :present)))   # (only with verified = true)
    end
    @testset "verified = true" begin
        # agreeing: no warning, the formula's values
        x = [-3.0, -2.0, -1.0]
        F = @test_logs min_level = Logging.Warn ltratio_cdf(x, "DU", -5; verified = true)
        @test F == ltratio_cdf(x, "DU", -5)
        @test maximum(abs, F .- DFLimit.DFExact.ltratio_dist_old(2, x, "DU", -5; verified = true, engine = :classical)) < 1e-9
        G = @test_logs min_level = Logging.Warn dist_cdf(perron(:C, 0.5), x, -5.0; verified = true)
        @test G == dist_cdf(perron(:C, 0.5), x, -5.0)
        q = @test_logs min_level = Logging.Warn dist_quantile(trend(1), 0.05, -5.0; verified = true)
        @test abs(DP.dist_cdf_old(trend(1), [q], -5.0)[1] - 0.05) < 1e-9
        # no second evaluation (the classical engine refuses a fixed start g0 = 2.5 in case DK): an ArgumentError
        @test occursin("no second evaluation", errp(() -> ltratio_cdf(-2.0, "DK", 0; g0 = 2.5, verified = true)))
        @test isfinite(ltratio_cdf(-2.0, "DK", 0; g0 = 2.5))                                  # (one evaluation: computed)
    end
    @testset "a vector c (variance regimes)" begin
        V = volpath([0.3, 0.7], [1.0, 2.0, 0.5]); c = [-5.0, 0.0, -20.0]; xs = [-4.0, -2.5, -1.0, 0.5]
        for D in (trend(0), trend(1), perron(:C, 0.5))
            @test maximum(abs, dist_cdf(D, xs, c; vol = V) .- DP.dist_cdf_old(D, xs, c; vol = V)) < 1e-10
            @test maximum(abs, dist_pdf(D, xs, c; vol = V) .- DP.dist_pdf_old(D, xs, c; vol = V)) < 1e-9
        end
        @test ltratio_cdf(xs, "DU", c; vol = V) == dist_cdf(trend(0), xs, c; vol = V)
        @test occursin("needs a volatility path", errp(() -> dist_cdf(trend(0), xs, c)))
    end
    @testset "the side on which the parabola turns, and x*" begin
        # no deterministic terms, c0 = 2: x* = -2, the density infinite there; F continuous through it
        xst = -2.0; xs = [xst * (1 - 1e-3), xst, xst * (1 + 1e-3), -4.0, -1.0, -0.05]
        F = dist_cdf(trend(-1), xs, 0.0; c0 = 2.0); f = dist_pdf(trend(-1), xs, 0.0; c0 = 2.0)
        Fc = [DFLimit.DFExact.ltratio_dist_old(2, x, "DK", 0.0; c0 = 2.0, engine = :classical) for x in xs]
        @test maximum(abs, F .- Fc) < 1e-10
        @test f[2] == Inf && all(isfinite, f[[1, 3, 4, 5, 6]])
        fc = [DFLimit.DFExact.ltratio_dist_old(1, x, "DK", 0.0; c0 = 2.0, engine = :classical) for x in xs[[4, 5, 6]]]
        @test maximum(abs, f[[4, 5, 6]] .- fc) < 1e-8
        # an intercept (rank two: the density finite at x*), a fixed start (x* = -2 sqrt(lam c0), lam = 1/2 + g0^2/2 here 1)
        @test abs(ltratio_cdf(-2.0, "DU", -5; c0 = 2.0) - DP.dist_cdf_old(trend(0), [-2.0], -5.0; c0 = 2.0)[1]) < 1e-10   # (the classical engine: 3.6e-10)
        @test ltratio_pdf(-2 * sqrt(2.0), "DK", 0; c0 = 2.0, g0 = 1.0) == Inf
    end
    @testset "the turning side: the ray split against the windowed split (TURNOLD)" begin
        # the split closed by the ray from the turn (TURNOLD[] = false, the default) against the windowed split of version 0.6.0
        # (TURNOLD[] = true), on the side on which the parabola turns: c0 > 0 with q < 0 (with x* and its neighbourhood)
        # and c0 < 0 with q > 0; the designs, starts (a fixed start with |c g0| = 30: no interpolated stretch) and a variance path
        PD = DP.DFPar
        cases = ((trend(-1), 0.0, (; c0 = 2.0)), (trend(0), -7.0, (; c0 = 2.0)), (trend(1), -11.0, (; c0 = 3.3)),
                 (trend(-1), -2.0, (; c0 = 8.0)), (trend(0), -6.0, (; start = :stationary, c0 = 4.0)),
                 (trend(0), -8.0, (; start = :fixed, gamma0 = 0.6, c0 = 2.4)), (trend(-1), 0.0, (; start = :fixed, gamma0 = 1.0, c0 = 2.0)),
                 (perron(:A, 0.62), -3.0, (; c0 = 2.7)), (trend(1), -9.0, (; vol = volpath([0.2, 0.7], [1.0, 0.4, 2.5]), c0 = 1.1)),
                 (trend(0), 2.0, (; c0 = 2.0)), (trend(0), -7.0, (; c0 = -7.0)), (trend(1), -2.0, (; c0 = -15.0)),
                 (trend(1), -13.5, (; gls = -13.5, c0 = 1.6)), (trend(0), -30.0, (; start = :fixed, gamma0 = 1.0, c0 = 2.0)))
        for (D, c, kw) in cases
            Qn = PD.parab2(D, c; kw...)
            xs = if Qn.c0 > 0
                xst = -2 * sqrt(Qn.lam * Qn.c0)
                [-7.0, -5.0, -3.5, -2.6, -1.8, -1.1, -0.6, -0.15, xst * (1 - 1e-3), xst * (1 + 1e-3), xst * 0.97, xst * 1.03]
            else
                [0.15, 0.6, 1.1, 1.8, 2.6, 3.5, 5.0, 7.0]
            end
            Fn = PD.pcdf(Qn, xs); fn = PD.ppdf(Qn, xs)
            PD.TURNOLD[] = true
            Qo = try; PD.parab2(D, c; kw...); finally; PD.TURNOLD[] = false; end
            PD.TURNOLD[] = true
            Fo, fo = try; PD.pcdf(Qo, xs), PD.ppdf(Qo, xs); finally; PD.TURNOLD[] = false; end
            @test Qn.neng == 0 && Qo.neng == 0
            @test maximum(abs, Fn .- Fo) < 1e-10
            @test maximum(abs.(fn .- fo) ./ max.(1, abs.(fo))) < 1e-8
            Tn = Qn.tabs[Qn.c0 > 0 ? 1 : 2]
            @test Tn.turn && isfinite(Tn.lb) && Tn.unres <= PD.UNRESMAX[]    # (the new route: a break, a resolved table)
        end
    end
    @testset "the turning side above the unit root with c0 > c (no longer handed on)" begin
        # no deterministic terms, c = 7, c0 = 8: the peak at u_c = (c0 - c)/om lies on the turning stretches; the windowed
        # split handed every value to the classical engine.  And c = 11, c0 = 12 at the far arguments (the 1e-4 point is
        # -1.1e4), where the break's image lies past the longest rule in y.
        PD = DP.DFPar
        Q = PD.parab2(trend(-1), 7.0; c0 = 8.0)
        xs = collect(range(PD.pquantile(Q, 1e-4), -0.15, length = 12)); xst = -2 * sqrt(Q.lam * 8.0); push!(xs, xst * 0.99, xst * 1.01)
        F = PD.pcdf(Q, xs)
        Fc = [DFLimit.DFExact.ltratio_dist_old(2, x, "DK", 7.0; c0 = 8.0, engine = :classical) for x in xs]
        @test Q.neng == 0 && maximum(abs, F .- Fc) < 1e-10
        Q = PD.parab2(trend(-1), 11.0; c0 = 12.0)
        xs = [PD.pquantile(Q, p) for p in (1e-6, 1e-4, 0.05)]
        F = PD.pcdf(Q, xs)
        Fc = [DFLimit.DFExact.ltratio_dist_old(2, x, "DK", 11.0; c0 = 12.0, engine = :classical) for x in xs]
        @test xs[2] < -1000 && Q.neng == 0 && maximum(abs, F .- Fc) < 1e-10
    end
    @testset "the monotone side above the unit root with c0 < c (no longer handed on)" begin
        # c = 10 to 12, c0 = c - 1, q > 0: P(s) is near zero at the peak u_c = (c - c0)/om above the unit root, and its
        # coefficients interpolated in z left dPsi/dL off by 1e-7 and the table unresolved (6.5e-9 to 1.1e-8, every value
        # handed on).  With the peak's root factored out (PKROOT) the table resolves; against the classical line integral
        # where it takes the argument (the lower part of the law; above, its paths exceed the engine's bounds)
        PD = DP.DFPar
        for (D, cas, c) in ((trend(-1), "DK", 10.0), (trend(0), "DU", 12.0), (trend(1), "DT", 10.0))
            Q = PD.parab2(D, c; c0 = c - 1)
            xs = [PD.pquantile(Q, p) for p in (0.01, 0.05)]
            F = PD.pcdf(Q, xs); f = PD.ppdf(Q, xs)
            Fc = [DFLimit.DFExact.ltratio_dist_old(2, x, cas, c; c0 = c - 1, method = :single, engine = :classical) for x in xs]
            fc = [DFLimit.DFExact.ltratio_dist_old(1, x, cas, c; c0 = c - 1, method = :single, engine = :classical) for x in xs]
            @test Q.neng == 0 && Q.tabs[2].unres <= PD.TTOLD[]
            @test maximum(abs, F .- Fc) < 1e-12
            @test maximum(abs.(f .- fc) ./ fc) < 1e-9
        end
    end
    @testset "a fixed start with |c gamma0| >= 80 (no longer handed on)" begin
        # an intercept at c = -80, gamma0 = 1 with c0 = 2 (q < 0: the turning side) and c0 = -2 (q < 0: the monotone side),
        # a trend at c = -40, gamma0 = 3 (|c g0| = 120, c0 = 0) and no deterministic terms at c = -100, gamma0 = 1, c0 = 2.
        # The start's noncentral phase rate taken from a wrapped angle and the extrapolation near z = 0 beyond the start's
        # scale had left the tables unresolved (2e-8 to 5e-7) and every value handed on; the classical contour integral is
        # no reference there (its F off by 4e-7 at c0 = -2, its density by 0.4 at c0 = 5).  Against the formula on a grid
        # twice as fine (gsub 12, panel ratio 1.05, half the phase a panel)
        PD = DP.DFPar
        for (D, c, g0, c0) in ((trend(0), -80.0, 1.0, 2.0), (trend(0), -80.0, 1.0, -2.0), (trend(1), -40.0, 3.0, 0.0), (trend(-1), -100.0, 1.0, 2.0))
            kw = (; c0, start = :fixed, gamma0 = g0)
            Q = PD.parab2(D, c; kw...)
            xs = [PD.pquantile(Q, p) for p in (0.01, 0.5, 0.99)]
            F = PD.pcdf(Q, xs); f = PD.ppdf(Q, xs)
            Qf = PD.parab2(D, c; kw..., gsub = 12, ratio_up = 1.05, phmax = 0.5)
            Ff = PD.pcdf(Qf, xs); ff = PD.ppdf(Qf, xs)
            @test Q.neng == 0 && Qf.neng == 0
            @test all(T -> T === nothing || T.unres <= PD.UNRESMAX[], Q.tabs)
            @test maximum(abs, F .- Ff) < 3e-11
            @test maximum(abs.(f .- ff) ./ ff) < 1e-8
        end
        # the same unwrapped phase rate below |c g0| = 80: d(r) = 1 + r at c = 0, g0 = 1 (lam = 1), whose tables were
        # unresolved at 8e-5 and 3e-5 (F off by 5e-6) and whose values went to the general engine, which refuses it
        # (USHAPE_MAXNODES, test/general)
        Dr = Determ([0.0, 1.0], [reshape([1.0, 1.0], 2, 1)], "1+r")
        Q = PD.parab2(Dr, 0.0; start = :fixed, gamma0 = 1.0); Qf = PD.parab2(Dr, 0.0; start = :fixed, gamma0 = 1.0, gsub = 4, ratio_up = 1.2, phmax = 2.0)
        xs = [-2.0, -1.0, 0.5, 2.0]
        F = PD.pcdf(Q, xs); Ff = PD.pcdf(Qf, xs)
        @test Q.neng == 0 && maximum(abs, F .- Ff) < 1e-12 && all(T -> T.unres <= PD.TTOLD[], Q.tabs)
        @test dist_cdf(Dr, [-2.0], 0.0; start = :fixed, gamma0 = 1.0)[1] ≈ F[1] atol = 1e-14
    end
    @testset "near x* far below the unit root (A by the table's leaves)" begin
        # no deterministic terms at c = -80, c0 = 2 (A rises by e^11 a unit of L just below the break): the Gauss panels of
        # width 1 in L left F off by 5e-9 and f by 3e-7 near x* (found by the C port).  Against the classical conditional
        # integral and the windowed route of 0.6.0 (the classical line integral is itself off by 3e-7 at x*(1 + 1e-5)); the
        # density there is about 1e-12.  And a trend at c = -100, c0 = 6 (F was off by 1.6e-6) against the windowed route
        PD = DP.DFPar
        Q = PD.parab2(trend(-1), -80.0; c0 = 2.0); xst = -2 * sqrt(Q.lam * 2.0)
        xs = [xst * (1 + e) for e in (-1e-2, -1e-5, 0.0, 1e-5, 1e-2)]
        F = PD.pcdf(Q, xs); f = PD.ppdf(Q, xs[[1, 2, 4, 5]])
        Fc = with_logger(NullLogger()) do
            [DFLimit.DFExact.ltratio_dist_old(2, x, "DK", -80.0; c0 = 2.0, method = :double, engine = :classical) for x in xs]
        end
        @test Q.neng == 0 && maximum(abs, F .- Fc) < 1e-11 && maximum(abs, f) < 1e-10
        for (D, c, c0) in ((trend(-1), -80.0, 2.0), (trend(1), -100.0, 6.0))
            Qn = PD.parab2(D, c; c0); xst = -2 * sqrt(Qn.lam * c0)
            xs = [xst * (1 + e) for e in (-1e-2, -1e-5, 0.0, 1e-5, 1e-2)]
            Fn = PD.pcdf(Qn, xs)
            PD.TURNOLD[] = true
            Fo = try; PD.pcdf(PD.parab2(D, c; c0), xs); finally; PD.TURNOLD[] = false; end
            @test maximum(abs, Fn .- Fo) < 1e-11
        end
    end
    @testset "a fixed start far below the unit root on the turning side (A turning along the DE tail)" begin
        # no deterministic terms, gamma0 = 2, c = -60, c0 = 5 (|c g0| = 120): A keeps a phase of about one radian a unit of
        # x along the DE tail of its rule in y, which the rule of Ooura and Mori does not resolve (F off by up to 2.2e-5,
        # alternating, the density right; found by the main session).  Against the classical line integral, and the
        # density against the five-point difference of F
        PD = DP.DFPar
        Q = PD.parab2(trend(-1), -60.0; c0 = 5.0, start = :fixed, gamma0 = 2.0)
        xs = [PD.pquantile(Q, p) for p in (1e-3, 0.5, 0.999)]
        F = PD.pcdf(Q, xs); f = PD.ppdf(Q, xs)
        Fs = [DFLimit.DFExact.ltratio_dist_old(2, x, "DK", -60.0; c0 = 5.0, g0 = 2.0, method = :single, engine = :classical) for x in xs]
        h = 2e-3; fdd = [(-PD.pcdf(Q, x + 2h) + 8 * PD.pcdf(Q, x + h) - 8 * PD.pcdf(Q, x - h) + PD.pcdf(Q, x - 2h)) / (12h) for x in xs]
        @test Q.neng == 0 && maximum(abs, F .- Fs) < 1e-10 && maximum(abs, fdd .- f) < 1e-9
    end
    @testset "a fixed start gamma0 = 3 far below the unit root: the ray's Laguerre rule (no longer handed on)" begin
        # an intercept at c = -60, c0 = 2 and c = -100, c0 = 5, a trend at c = -100, c0 = 5 (|c g0| = 180 to 300): the ray's
        # integrand falls by 1.5e-4 over the first unit of lam s, which its Gauss-Laguerre rule does not resolve (the ray off
        # by 3.4e-7, the turning tables unresolved at 6e-9 to 1e-7, every value handed on).  Against the formula on a finer
        # grid, and the density against the five-point difference of F
        PD = DP.DFPar
        for (D, c, c0) in ((trend(0), -60.0, 2.0), (trend(0), -100.0, 5.0), (trend(1), -100.0, 5.0))
            kw = (; c0, start = :fixed, gamma0 = 3.0)
            Q = PD.parab2(D, c; kw...)
            xs = [PD.pquantile(Q, p) for p in (0.01, 0.5, 0.99)]
            F = PD.pcdf(Q, xs); f = PD.ppdf(Q, xs)
            Ff = PD.pcdf(PD.parab2(D, c; kw..., gsub = 12, ratio_up = 1.05, phmax = 0.5), xs)
            fdd = [(h = 2e-3 * min(F[i], 1 - F[i]) / f[i]; (-PD.pcdf(Q, x + 2h) + 8 * PD.pcdf(Q, x + h) - 8 * PD.pcdf(Q, x - h) + PD.pcdf(Q, x - 2h)) / (12h)) for (i, x) in enumerate(xs)]
            @test Q.neng == 0 && all(T -> T === nothing || T.unres <= PD.UNRESMAX[], Q.tabs)
            @test maximum(abs, F .- Ff) < 1e-10 && maximum(abs.(fdd .- f) ./ f) < 1e-6
        end
    end
    @testset "a fixed start: the break of the turning table, and NaN trips the guard" begin
        # break B at 0.3 with a fixed start (c = -7, gamma0 = 2, c0 = 2) and a trend above the unit root (c = 3, gamma0 = 5,
        # c0 = 7): the ray was taken where it passes near a zero of P, whose essential singularity in exp(g0^2 s N/P) revived
        # the integrand far beyond where |E z| e^{-lam s} is negligible (S and A to 1e151 and 1e233, tables with NaN, which
        # passed the guard).  The tables now finite and resolved, F against the formula on a finer grid, f against F's
        # five-point difference
        PD = DP.DFPar
        for (D, c, g0, c0) in ((perron(:B, 0.3), -7.0, 2.0, 2.0), (trend(1), 3.0, 5.0, 7.0))
            kw = (; c0, start = :fixed, gamma0 = g0)
            Q = PD.parab2(D, c; kw...)
            xs = [PD.pquantile(Q, p) for p in (0.01, 0.5, 0.99)]
            F = PD.pcdf(Q, xs); f = PD.ppdf(Q, xs)
            Ff = PD.pcdf(PD.parab2(D, c; kw..., gsub = 12, ratio_up = 1.05, phmax = 0.5), xs)
            fdd = [(h = 2e-3 * min(F[i], 1 - F[i]) / f[i]; (-PD.pcdf(Q, x + 2h) + 8 * PD.pcdf(Q, x + h) - 8 * PD.pcdf(Q, x - h) + PD.pcdf(Q, x - 2h)) / (12h)) for (i, x) in enumerate(xs)]
            for sg in (1, -1); T = PD.tabof(Q, sg); PD.buildbases!(Q, T, collect(1:PD.NB)); end
            @test Q.neng == 0 && all(T -> T.unres <= PD.UNRESMAX[], Q.tabs)
            @test maximum(abs, F .- Ff) < 1e-10 && maximum(abs.(fdd .- f) ./ f) < 1e-6
        end
        Q = PD.parab2(trend(0), -5.0; c0 = 2.0); T = PD.tabof(Q, 1); T.unres = NaN
        @test PD.unresolved(Q, -1.0)
    end
    @testset "GLS above the unit root: the peak's constant from the data (no longer handed on)" begin
        # a trend with GLS detrending (cbar = -13.5) at c = 5, c0 = 0 and -2: the near-zero of P that makes the peak above the
        # unit root lies at u_c = (c0 - K)/(sg om) with K about 3.33, not c, and the split missed it (the table unresolved at
        # 3e-3, every value handed on).  Against the formula on a finer grid, f against F's five-point difference
        PD = DP.DFPar
        for c0 in (0.0, -2.0)
            kw = (; c0, gls = -13.5)
            Q = PD.parab2(trend(1), 5.0; kw...)
            xs = [PD.pquantile(Q, p) for p in (0.01, 0.5, 0.99)]
            F = PD.pcdf(Q, xs); f = PD.ppdf(Q, xs)
            Ff = PD.pcdf(PD.parab2(trend(1), 5.0; kw..., gsub = 12, ratio_up = 1.05, phmax = 0.5), xs)
            fdd = [(h = 2e-3 * min(F[i], 1 - F[i]) / f[i]; (-PD.pcdf(Q, x + 2h) + 8 * PD.pcdf(Q, x + h) - 8 * PD.pcdf(Q, x - h) + PD.pcdf(Q, x - 2h)) / (12h)) for (i, x) in enumerate(xs)]
            for sg in (1, -1); T = PD.tabof(Q, sg); PD.buildbases!(Q, T, collect(1:PD.NB)); end
            @test Q.neng == 0 && all(T -> T.unres <= PD.UNRESMAX[], Q.tabs)
            @test maximum(abs, F .- Ff) < 1e-10 && maximum(abs.(fdd .- f) ./ f) < 1e-6
        end
    end
    @testset "a fixed start above the unit root: the peak's essential singularity (no longer handed on)" begin
        # a trend at c = 3, gamma0 = 5, c0 = 0 and no deterministic terms at c = 3, gamma0 = 5, c0 = 2: the start's factor
        # exp(g0^2 s N/P) makes the peak about 45 times narrower than 2 Rt/|c - c0|, and reaches panels the closing-in did not
        # split (F' - f off by 7e-6 with the guard silent, the table of no terms unresolved at 2e-5).  Against the formula on
        # a finer grid, f against F's five-point difference
        PD = DP.DFPar
        for (D, c0) in ((trend(1), 0.0), (trend(-1), 2.0))
            kw = (; c0, start = :fixed, gamma0 = 5.0)
            Q = PD.parab2(D, 3.0; kw...)
            xs = [PD.pquantile(Q, p) for p in (0.01, 0.5, 0.99)]
            F = PD.pcdf(Q, xs); f = PD.ppdf(Q, xs)
            Qf = PD.parab2(D, 3.0; kw..., gsub = 12, ratio_up = 1.05, phmax = 0.5)
            Ff = PD.pcdf(Qf, xs); ff = PD.ppdf(Qf, xs)
            fdd = [(h = 2e-3 * min(F[i], 1 - F[i]) / f[i]; (-PD.pcdf(Q, x + 2h) + 8 * PD.pcdf(Q, x + h) - 8 * PD.pcdf(Q, x - h) + PD.pcdf(Q, x - 2h)) / (12h)) for (i, x) in enumerate(xs)]
            for sg in (1, -1); T = PD.tabof(Q, sg); PD.buildbases!(Q, T, collect(1:PD.NB)); end
            @test Q.neng == 0 && all(T -> T.unres <= PD.UNRESMAX[], Q.tabs)
            @test maximum(abs, F .- Ff) < 1e-11 && maximum(abs.(f .- ff) ./ ff) < 1e-8 && maximum(abs.(fdd .- f) ./ f) < 1e-6
        end
    end
    @testset "a fixed start: the ray's rules near the essential singularity (no longer handed on)" begin
        # a cubic trend at c = 3, gamma0 = 5, c0 = 2: exp(g0^2 s N/P) changes on |P/P'|/(1 + |g0^2 s N/P|) along the ray, which
        # its panels (capped at 3|P/P'|) did not resolve just below the break (the ray off by 1.3e-7, the turning table
        # unresolved at 5e-9, 230 values handed on).  Against the formula on a finer grid
        PD = DP.DFPar
        kw = (; c0 = 2.0, start = :fixed, gamma0 = 5.0)
        Q = PD.parab2(trend(3), 3.0; kw...)
        xs = [PD.pquantile(Q, p) for p in (0.01, 0.5, 0.99)]
        F = PD.pcdf(Q, xs)
        Ff = PD.pcdf(PD.parab2(trend(3), 3.0; kw..., gsub = 12, ratio_up = 1.05, phmax = 0.5), xs)
        for sg in (1, -1); T = PD.tabof(Q, sg); PD.buildbases!(Q, T, collect(1:PD.NB)); end
        @test Q.neng == 0 && all(T -> T.unres <= PD.UNRESMAX[], Q.tabs) && maximum(abs, F .- Ff) < 1e-10
    end
    @testset "the turning side's rules in y: S and A agree on the break" begin
        # no deterministic terms, c = 0, c0 = 15: where the break's image y_b lies just past the end of S's rule and its
        # image for A (sqrt|mu| y_b) just before the end of A's larger rule, A's part was added without the jump of S that
        # cancels it: F jumped by 1.5e-5 at x = -35.13 and oscillated beyond.  Across the window, against the windowed route
        PD = DP.DFPar
        Q = PD.parab2(trend(-1), 0.0; c0 = 15.0)
        xs = collect(range(-35.3, -34.9, length = 21))
        F = PD.pcdf(Q, xs)
        PD.TURNOLD[] = true
        Fo = try; PD.pcdf(PD.parab2(trend(-1), 0.0; c0 = 15.0), xs); finally; PD.TURNOLD[] = false; end
        @test Q.neng == 0 && minimum(diff(F)) > 0 && maximum(abs, F .- Fo) < 1e-12
    end
    @testset "a large fixed start far below the unit root: A dies out past its break" begin
        # no deterministic terms, gamma0 = 5, c = -150 and -300, c0 = 7 (|c g0| = 750 and 1500): A falls like e^{-b y^2} past
        # its break, which the Euler and DE tails of the rule in y do not resolve (F off by up to 3e-3, below 0 and not
        # monotone in the lower tail, F' - f off by 2e-2 at the 1e-4 point; the tables right; near x* by 9e-5).  F in [0, 1]
        # and monotone across the law (to 1e-10 where F is 1 beyond x*), and f against F's five-point difference
        PD = DP.DFPar
        for c in (-150.0, -300.0)
            Q = PD.parab2(trend(-1), c; c0 = 7.0, start = :fixed, gamma0 = 5.0)
            xs = [PD.pquantile(Q, p) for p in (1e-4, 0.01, 0.5, 0.99, 1 - 1e-4)]
            g = collect(range(xs[1] - 2, 0.0, length = 200)); F = PD.pcdf(Q, g)
            Fx = PD.pcdf(Q, xs); f = PD.ppdf(Q, xs)
            fdd = [(h = 2e-3 * min(Fx[i], 1 - Fx[i]) / f[i]; (-PD.pcdf(Q, x + 2h) + 8 * PD.pcdf(Q, x + h) - 8 * PD.pcdf(Q, x - h) + PD.pcdf(Q, x - 2h)) / (12h)) for (i, x) in enumerate(xs)]
            @test Q.neng == 0 && minimum(F) > -1e-9 && maximum(F) < 1 + 1e-9 && minimum(diff(F)) > -1e-9
            @test maximum(abs.(fdd .- f) ./ f) < 1e-6 && xs[end] < xs[end-1] + 5
            # the user-level function is in [0, 1] (the rounding carries the formula's value to 1 + 1.1e-10 at c = -300)
            Fu = dist_cdf(trend(-1), vcat(g, [5.0, 20.0]), c; c0 = 7.0, start = :fixed, gamma0 = 5.0)
            @test all(0 .<= Fu .<= 1) && maximum(abs, Fu[1:200] .- F) < 1e-9
        end
    end
    @testset "a fixed start above the unit root: the panels near z = 0 summed, not extrapolated" begin
        # an intercept at c = 5, gamma0 = 5 and c = 6, gamma0 = 1, c0 = 0 (beyond the user functions' limit for a fixed start,
        # through parab2): the first panel's interpolated data and the extrapolation from an octave near z = 0 left the
        # monotone table unresolved (1e-7) and F' - f off by 2e-5 and 6e-6.  The tables resolved, f against F's five-point
        # difference, F against the formula on a finer grid
        PD = DP.DFPar
        for (c, g0) in ((5.0, 5.0), (6.0, 1.0))
            kw = (; c0 = 0.0, start = :fixed, gamma0 = g0)
            Q = PD.parab2(trend(0), c; kw...)
            xs = [PD.pquantile(Q, p) for p in (0.01, 0.5, 0.99)]
            F = PD.pcdf(Q, xs); f = PD.ppdf(Q, xs)
            Ff = PD.pcdf(PD.parab2(trend(0), c; kw..., gsub = 12, ratio_up = 1.05, phmax = 0.5), xs)
            fdd = [(h = 2e-3 * min(F[i], 1 - F[i]) / f[i]; (-PD.pcdf(Q, x + 2h) + 8 * PD.pcdf(Q, x + h) - 8 * PD.pcdf(Q, x - h) + PD.pcdf(Q, x - 2h)) / (12h)) for (i, x) in enumerate(xs)]
            @test Q.neng == 0 && all(T -> T === nothing || T.unres <= PD.UNRESMAX[], Q.tabs)
            @test maximum(abs, F .- Ff) < 1e-9 && maximum(abs.(fdd .- f) ./ f) < 1e-6
        end
    end
    @testset "a fixed start with c0 just below c: the turn's panels near a zero of P (no longer handed on)" begin
        # an intercept and no deterministic terms at c = 3, gamma0 = 5, c0 = 2.75 and 2.9: a zero of P lies near the turn,
        # where exp(g0^2 s N/P) changes on |P/P'|/(1 + |g0^2 s N/P|), which the turn's panels (up to 0.5 in theta) did not
        # resolve (S off by 2.6e-5, the turning table unresolved at 1e-8 to 2e-6, F' - f off by 5e-4 at c0 = 2.9, values
        # handed on).  The tables resolved, f against F's five-point difference, F against the formula on a finer grid
        PD = DP.DFPar
        for (D, c0) in ((trend(0), 2.75), (trend(-1), 2.9))
            kw = (; c0, start = :fixed, gamma0 = 5.0)
            Q = PD.parab2(D, 3.0; kw...)
            xs = [PD.pquantile(Q, p) for p in (0.01, 0.5, 0.99)]
            F = PD.pcdf(Q, xs); f = PD.ppdf(Q, xs)
            Ff = PD.pcdf(PD.parab2(D, 3.0; kw..., gsub = 12, ratio_up = 1.05, phmax = 0.5), xs)
            fdd = [(h = 2e-3 * min(F[i], 1 - F[i]) / f[i]; (-PD.pcdf(Q, x + 2h) + 8 * PD.pcdf(Q, x + h) - 8 * PD.pcdf(Q, x - h) + PD.pcdf(Q, x - 2h)) / (12h)) for (i, x) in enumerate(xs)]
            for sg in (1, -1); T = PD.tabof(Q, sg); PD.buildbases!(Q, T, collect(1:PD.NB)); end
            @test Q.neng == 0 && all(T -> T.unres <= PD.UNRESMAX[], Q.tabs)
            @test maximum(abs, F .- Ff) < 3e-10 && maximum(abs.(fdd .- f) ./ f) < 1e-6
        end
    end
    @testset "the peak above the unit root at the turn (c0 = 2c)" begin
        # a quadratic trend at c = 3.5, c0 = 7 and an intercept at c = 2, c0 = 4: the peak u_c = (c0 - c)/om lies on the turn
        # u_m = c0/(2 om), where dz/du = 0, its width in z came out 0 and the closing-in about it never ended.  Values in a
        # few seconds, F against the formula on a finer grid, f against F's five-point difference
        PD = DP.DFPar
        for (D, c, c0) in ((trend(2), 3.5, 7.0), (trend(0), 2.0, 4.0))
            Q = PD.parab2(D, c; c0)
            t = @elapsed (xs = [PD.pquantile(Q, p) for p in (0.01, 0.5, 0.99)]; F = PD.pcdf(Q, xs); f = PD.ppdf(Q, xs))
            Ff = PD.pcdf(PD.parab2(D, c; c0, gsub = 12, ratio_up = 1.05, phmax = 0.5), xs)
            fdd = [(h = 2e-3 * min(F[i], 1 - F[i]) / f[i]; (-PD.pcdf(Q, x + 2h) + 8 * PD.pcdf(Q, x + h) - 8 * PD.pcdf(Q, x - h) + PD.pcdf(Q, x - 2h)) / (12h)) for (i, x) in enumerate(xs)]
            @test t < 60 && Q.neng == 0 && maximum(abs, F .- Ff) < 1e-10 && maximum(abs.(fdd .- f) ./ f) < 1e-6
        end
    end
    @testset "a fixed start with two breaks or more: the numerator's coefficients from several circles" begin
        # Raymond Kan's laws of 19 December 2026.  nodedata took the coefficients of the polynomial N of the fixed start's
        # exponent from one circle inside the poles, where the leading ones are lost to rounding, and the formula uses N at
        # |s| in the hundreds: values of F and f wrong by up to order one above the unit root with two or three breaks, by
        # 1e-7 to 4e-5 at and below it with more, most of them without a warning.  The values are his (the C engine with
        # the change); the inversion on paths agrees with them to 2e-12.  No warning, nothing handed to the old engines,
        # and in the first law F increases and f is positive across the points where they were not
        PD = DP.DFPar
        A3 = perron(:A, [0.05, 0.5, 0.95]); six = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
        for (D, c, c0, g0, x, Fr, fr) in ((A3, 2.99, 2.99, 2.0, -2.6, 0.009160871806, 0.024555127310),
                                          (A3, 2.99, 2.99, 2.0, -2.455, 0.013386465893, 0.034155343364),
                                          (A3, 2.99, 2.99, 2.0, -2.0, 0.039027208835, 0.084057271266),
                                          (A3, 3.0, 3.0, 2.0, -2.455, 0.013291136217, 0.033945290826),
                                          (A3, 2.99, 1.0, 2.0, -1.41, 0.000031177921, 0.000069599602),
                                          (perron(:A, [0.25, 0.5, 0.75]), 3.37, 3.37, 1.0, -2.5, 0.029076575833, 0.052937903115),
                                          (perron(:A, [0.3, 0.7]), 3.95, 3.95, 1.0, -2.9, 0.005450903984, 0.012391518473),
                                          (perron(:B, [0.05, 0.1, 0.15]), -1.0, 0.0, 2.0, 0.0, 0.998174914505, 0.006131248109),
                                          (perron(:A, six), 0.0, 0.0, 2.0, -1.0, 0.985473023194, 0.038003474465),
                                          (perron(:C, six), -5.0, 0.0, 2.0, -0.3, 0.999680709498, 0.001280423856))
            kw = (; c0, start = :fixed, gamma0 = g0)
            F = @test_logs min_level = Logging.Warn dist_cdf(D, [x], c; kw...)
            f = @test_logs min_level = Logging.Warn dist_pdf(D, [x], c; kw...)
            @test abs(F[1] - Fr) < 1e-10 && abs(f[1] - fr) < 1e-10
            @test PD.parab2(D, c; kw...).neng == 0
        end
        xs = collect(range(-3.4, -1.8, length = 41))
        F = dist_cdf(A3, xs, 2.99; c0 = 2.99, start = :fixed, gamma0 = 2.0); f = dist_pdf(A3, xs, 2.99; c0 = 2.99, start = :fixed, gamma0 = 2.0)
        @test all(diff(F) .> 0) && all(f .> 0) && 0 < F[1] < 2e-3 && 0.05 < F[end] < 0.07
    end
    @testset "a fixed start far out keeps the route with the guard, and the formula there" begin
        # Far out the formula's rule in y ends too early (F off by 2e-7, 1.5e-6 and 1.1e-5 in the three laws below, by blocks and by
        # single arguments alike).  Above FARCG the arguments are taken one at a time, their scatter trips the guard, and the
        # inversion on paths returns the values.  REFERENCE: the integral over J(1) of the inverted transform of V in 400 bits,
        # no code of the package (dev/fastprofile/fixedref.jl)
        PD = DP.DFPar
        for (c, x, r) in ((-60.0, [-34.3, -33.3, -32.3], [0.02677342037011264, 0.51628331345873472, 0.98087593796395487]),
                          (-80.0, [-39.5, -38.5, -37.5], [0.021446321643389113, 0.47929186733769198, 0.97573591457374051]),
                          (-100.0, [-44.05, -43.01, -42.0], [0.020371433455648488, 0.50361616145937053, 0.97996650774943216]))
            F = @test_logs (:warn, r"values are taken from") match_mode = :any dist_cdf(trend(-1), x, c; start = :fixed, gamma0 = 6.0)
            @test maximum(abs, F .- r) < 1e-10
        end
        kf = (; start = :fixed, gamma0 = 5.0)
        @test !PD.parab2(trend(0), -19.9; kf...).far && PD.parab2(trend(0), -20.1; kf...).far && !PD.parab2(trend(0), -200.0).far
        V = volpath([0.5], [1.0, 2.0]); w = V.om[1]          # (gamma0 in units of the first regime's standard deviation)
        @test !PD.parab2(trend(0), -19.9; start = :fixed, gamma0 = 5w, vol = V).far && PD.parab2(trend(0), -20.1; start = :fixed, gamma0 = 5w, vol = V).far
        # the longer rule in y and the finer grid in z (off by default): the formula itself is right far out
        try
            PD.STARTPHASE[] = true; PD.LONGY[] = true
            Q = PD.parab2(trend(-1), -60.0; start = :fixed, gamma0 = 6.0)
            @test Q.nh == 128 && maximum(abs, [PD.fcdf(Q, x) for x in (-34.3, -33.3, -32.3)] .- [0.02677342037011264, 0.51628331345873472, 0.98087593796395487]) < 1e-9
        finally
            PD.STARTPHASE[] = false; PD.LONGY[] = false
        end
        @test PD.parab2(trend(0), -400.0).nh == PD.NHALF
    end
    @testset "a quantile: a converged Newton step just outside the bracket" begin
        # rounding can put the last step just outside the bracket; the search then bisected away from the root and stopped up
        # to tol max(1, |x|) from it
        PD = DP.DFPar
        Q = PD.parab2(trend(0), 0.0)
        for tol in (1e-9, 1e-7), p in 0.01:0.01:0.99
            q = PD.pquantile(Q, p; tol)
            @test abs(PD.pcdf(Q, q) - p) <= 0.05 * tol * max(1.0, abs(q)) * PD.ppdf(Q, q) + 1e-14
        end
    end
    @testset "quantiles about the turning point, where the density is infinite" begin
        # an iterate at x* = -2 sqrt(lam c0) itself (no terms: x* = -2 at c0 = 2, on the way from -1.5, and -1.5 itself at c0 = 1.125) has f = Inf and a step of 0, which is no convergence
        PD = DP.DFPar; V3 = volpath([0.3, 0.7], [1.0, 2.0, 0.5]); ps = [1e-4; 0.005:0.005:0.995; 1 - 1e-4]
        for (D, c0, c, vol) in ((trend(-1), 2.0, 0.0, nothing), (trend(-1), 1.125, 0.0, nothing), (trend(-1), 2.0, -5.0, nothing), (trend(-1), 0.5, 0.0, V3), (trend(0), 1.0, 0.0, nothing), (trend(1), 0.5, 0.0, nothing), (perron(:C, 0.3), 2.0, 0.0, nothing), (trend(0), 5.0, -5.0, nothing), (trend(0), 1.0, 0.0, V3))
            kw = vol === nothing ? (; c0) : (; c0, vol); Q = PD.parab2(D, c; kw...); xt = -2 * sqrt(Q.lam * c0); Fx = PD.pcdf(Q, xt); FF(q) = PD.pcdf(Q, q)
            pt = filter(p -> 1e-5 < p < 1 - 1e-5, [Fx; [Fx + s * 10.0^-k for s in (-1, 1) for k in 3:2:15]]); pp = [ps; pt]
            ok(p, q; e = 1e-10) = FF(q - e * max(1, abs(q))) - 1e-12 <= p <= FF(q + e * max(1, abs(q))) + 1e-12
            for x0 in (-1.5, xt - 0.5, xt + 0.5, xt, 2xt + 1.5); @test all(p -> ok(p, PD.pquantile(Q, p; x0)), x0 == -1.5 ? pp : [ps[1:20:end]; pt]); end
            q = dist_quantile(D, pp, c; kw...); @test all(ok.(pp, q; e = 1e-9)); vol === nothing && @test all(ok.(pp, dist_quantile_each(fill(D, length(pp)), pp, c; kw...); e = 1e-9))
        end
    end
    @testset "the guard's checks at the nodes, and verified = true where the two evaluations differ" begin
        # The table's indicator measures the smoothness of Psi and was zero in the laws above while F was off by order
        # one.  With a fixed start each node now compares the exponent from its stored coefficients with the linear
        # system's (`expchk`; Q.chk, at most 1.5e-11 in 624 laws) and looks at the transform's modulus (Q.lphi).  With the
        # numerator from the one circle again (NCIRC[] = false) the laws above read 3.9e-8 to 3.4e-3: the guard trips, a
        # warning names the reason and the old engine's value is returned.  What the one circle returns with the node
        # checks off depends on the rounding of the machine (at the argument below wrong by 4e-4 on one, by 3e-9 to order
        # one in the C engine, and on GitHub's machines the guard trips for another reason), so that nothing is tested on
        # it; the check itself read 5e-8 to 9e-8 on all the machines tried.  The guard's wiring is tested
        # with the shipped rule and a threshold of zero, and verified = true with a tolerance that cannot be met: NaN and a
        # warning with both values, where the formula's value was returned until 19 December 2026
        PD = DP.DFPar
        A3 = perron(:A, [0.05, 0.5, 0.95]); kw = (; c0 = 2.99, start = :fixed, gamma0 = 2.0); Fr = 0.013386465893
        Q = PD.parab2(A3, 2.99; kw...)
        @test 0 < Q.chk < 1e-10 && Q.lphi <= 0 && PD.nodesok(Q)
        Q0 = PD.parab2(perron(:C, [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]), -5.0)          # (no fixed start: nothing is checked)
        @test Q0.chk == 0 && Q0.lphi == 0
        Qn = PD.parab2(trend(0), -5.0; start = :fixed, gamma0 = 1.0); Qn.chk = NaN  # (NaN trips it)
        @test PD.unresolved(Qn, -1.0) && PD.unresolved(Qn, 1.0)
        try
            PD.NCIRC[] = false; DP.par_clear!()
            Qb = PD.parab2(A3, 2.99; kw...)
            @test !PD.nodesok(Qb)
            F = @test_logs (:warn, r"does not reproduce the fixed start's exponent at its nodes") match_mode = :any dist_cdf(A3, [-2.455], 2.99; kw...)
            @test abs(F[1] - Fr) < 1e-6                                              # (the inversion on paths)
            PD.NCIRC[] = true; PD.CHKMAX[] = 0.0; DP.par_clear!()                    # (the shipped rule, a threshold of zero)
            F = @test_logs (:warn, r"does not reproduce the fixed start's exponent at its nodes") match_mode = :any dist_cdf(A3, [-2.455], 2.99; kw...)
            @test abs(F[1] - Fr) < 1e-6
        finally
            PD.NCIRC[] = true; PD.CHKMAX[] = 1e-9; PD.PHIMAX[] = 1e-8; DP.par_clear!()
        end
        # (on some processor the two evaluations may agree to the last bit at an argument: there the value, elsewhere NaN)
        xv = [collect(range(-2.6, -2.3; length = 20)); NaN]; Fv = dist_cdf(A3, xv, 2.99; kw...)
        lg, F = Test.collect_test_logs(() -> dist_cdf(A3, xv, 2.99; kw..., verified = true, vtol = 1e-30))
        @test all(i -> isnan(F[i]) || F[i] == Fv[i], eachindex(xv)) && any(isnan, F[1:20]) && isnan(F[21])
        @test any(l -> l.level == Logging.Warn && occursin(Regex("differ by .* NaN is returned at the $(count(isnan, F[1:20])) argument"), string(l.message)), lg)
        lg, q = Test.collect_test_logs(() -> dist_quantile(A3, 0.0134, 2.99; kw..., verified = true, vtol = 1e-30))
        @test isnan(q) ? any(l -> occursin("NaN is returned", string(l.message)), lg) : q == dist_quantile(A3, 0.0134, 2.99; kw...)
        F = @test_logs min_level = Logging.Warn dist_cdf(A3, [-2.455, NaN], 2.99; kw..., verified = true)   # (agreeing: the formula's value)
        @test abs(F[1] - Fr) < 1e-10 && isnan(F[2])
    end
    @testset "a vector of arguments over the threads: the scalar calls" begin
        xs = collect(range(-4.0, 1.0, length = 200))
        for (D, c, kw) in ((trend(0), -5.0, (;)), (trend(-1), 0.0, (; c0 = 2.0)), (trend(1), -10.0, (; start = :stationary)))
            DP.empty_caches!()
            Fv = dist_cdf(D, xs, c; kw...)
            # (to rounding, not to the last bit: a sum may be vectorized differently in the two calls on another processor)
            @test maximum(abs, Fv .- [dist_cdf(D, [x], c; kw...)[1] for x in xs]) < 1e-14
            fv = dist_pdf(D, xs, c; kw...)
            @test maximum(abs, fv .- [dist_pdf(D, [x], c; kw...)[1] for x in xs]) < 1e-12
        end
        @test Threads.nthreads() >= 1
    end
    @testset "the cache of laws" begin
        DP.empty_caches!()
        @test isempty(DP.LAWS)
        a = ltratio_cdf(-2.0, "DT", -7)
        @test length(DP.LAWS) == 1 && ltratio_cdf(-2.0, "DT", -7) == a
        for c in -1.0:-1.0:-12.0; ltratio_cdf(-2.0, "DT", c); end
        @test length(DP.LAWS) <= DP.NLAWS
        DP.empty_caches!()
        @test isempty(DP.LAWS) && ltratio_cdf(-2.0, "DT", -7) == a
    end
end
