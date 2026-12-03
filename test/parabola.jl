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
    @testset "a fixed start above c = 3 is refused" begin
        for f in (() -> dist_cdf(trend(0), [-2.0], 3.5; start = :fixed, gamma0 = 0.5), () -> dist_pdf(trend(1), [0.0], 9.0; start = :fixed, gamma0 = -1.0),
                  () -> dist_quantile(trend(-1), 0.5, 4.0; start = :fixed, gamma0 = 2.0), () -> ltratio_cdf(0.0, "DK", 5; g0 = 1.0),
                  () -> ltratio_pdf(0.0, perron(:C, 0.5), 6; g0 = 0.3), () -> ltratio_icdf(0.05, "DT", 3.01; g0 = 1.5))
            @test occursin("with a fixed start the distribution is computed for c <= 3", errp(f))
        end
        @test isfinite(ltratio_cdf(0.5, "DU", 3; g0 = 1.5))                                   # (at the limit: computed)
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
    @testset "a vector of arguments over the threads: the scalar calls" begin
        xs = collect(range(-4.0, 1.0, length = 200))
        for (D, c, kw) in ((trend(0), -5.0, (;)), (trend(-1), 0.0, (; c0 = 2.0)), (trend(1), -10.0, (; start = :stationary)))
            DP.empty_caches!()
            Fv = dist_cdf(D, xs, c; kw...)
            @test Fv == [dist_cdf(D, [x], c; kw...)[1] for x in xs]
            fv = dist_pdf(D, xs, c; kw...)
            @test fv == [dist_pdf(D, [x], c; kw...)[1] for x in xs]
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
