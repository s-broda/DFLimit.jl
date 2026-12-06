# The merged package: the choice of engine (DFLimit.autoengine, the table "Which engine" of the README) cell by cell, the
# calls taking the engine of their cell, the two engines forced against each other where both are valid, and the classical
# functions with a design of the general engine in place of the case.
using DFLimit, Test, Logging
const MD = DFLimit; const DXM = DFLimit.DFExact; const GEM = DFLimit.DFDet
errm(f) = try; f(); ""; catch e; e isa ArgumentError ? e.msg : "other: " * sprint(showerror, e); end
quietly(f) = with_logger(NullLogger()) do; f(); end
spec(cas; g0 = 0.0) = MD.case_spec(cas, g0)

@testset "merged package: interface and choice of engine" begin
    # (round 4: the test sets of the router between the engines, the rule cell by cell, the calls taking their cell's
    # engine, the moved cells, the brittle region's warning and the rules with the extensions, are gone with the router)
    @testset "the general engine's warnings once per call (kept from the router's test set)" begin
        @test GEM.once_per_call(() -> (GEM.warn_first(:k), GEM.warn_first(:k), GEM.warn_first(:j))) == (true, false, true)
        @test (GEM.warn_first(:k), GEM.warn_first(:k)) == (true, true)                       # (outside a call: every time)
    end

    x = [-3.0, -2.0, -1.0]                                    # (the points of the test sets below, defined in a dropped one before)
    @testset "far from the unit root: the merged default against the stored values" begin
        # (test/engine/largec_ref.txt, the classical engine's values, which test_dfexact.jl holds it to 1e-10).  The moments of
        # the merged default come from the general engine at c0 = 0 and with a stationary start: within 1e-10 except with
        # c0 = c and a stationary start, where both engines move by 1e-8 to 5e-7 relative under refinement of their rules
        # and differ by up to 4.1e-9 with Accelerate or IntelVectorMath and by 5.4e-9 with the plain loops (Linux and
        # Windows without a vector library, where the sums round differently): 2e-8 there; with c0 = c and a zero start
        # below c = -100 both move by up to 1e-10 and differ by up to 5.2e-10 (the general engine takes case DT): 5e-10
        for l in eachline(joinpath(@__DIR__, "engine", "largec_ref.txt"))
            p = split(l); p[1] == "mom" || continue
            cas = String(p[2]); c, c0 = parse.(Float64, p[3:4]); mr = parse.(Float64, p[5:8])
            tol = (cas[1] == 'S' && c0 != 0) ? 2e-8 : (c0 != 0 && c <= -200) ? 5e-10 : 1e-10
            @test maximum(abs.(quietly(() -> ltratio_mom(4, cas, c; c0, method = :engine)) ./ mr .- 1)) < tol
        end
    end

    @testset "the classical functions with a design" begin
        @test ltratio_cdf(x, trend(0), -5) == ltratio_cdf(x, "DU", -5)                       # a classical design is its case
        @test ltratio_pdf(x, trend(1), -10; gls = -13.5) == ltratio_pdf(x, "DG", -10)
        @test ltratio_cdf(x, trend(1), -10; start = :stationary) == ltratio_cdf(x, "ST", -10)
        @test ltratio_cdf(x, trend(-1), -5; g0 = 1.5) == ltratio_cdf(x, "DK", -5; g0 = 1.5)
        # beyond the classical engine's checks a design goes to the general engine; the case string keeps the check
        @test quietly(() -> ltratio_cdf(-2.0, trend(-1), 0; g0 = 2.5)) == quietly(() -> dist_cdf(trend(-1), [-2.0], 0.0; start = :fixed, gamma0 = 2.5)[1])
        @test errm(() -> DXM.ltratio_dist_old(2, -2.0, "DK", 0; g0 = 2.5)) == DXM.FIXED_MSG      # (the classical engine's check)
        D = perron(:C, 0.3)
        @test ltratio_cdf(x, D, -5) == dist_cdf(D, x, -5.0) && ltratio_pdf(-2.0, D, -5) == dist_pdf(D, [-2.0], -5.0)[1]
        @test ltratio_cdf(x, D, -5; c0 = -5) == dist_cdf(D, x, -5.0; c0 = -5.0)
        @test abs(ltratio_icdf(0.05, D) - dist_quantile(D, 0.05; x0 = -4.0)) < 1e-8
        @test ltratio_mom(2, D, -5) == dist_moments(D, -5.0; p = 2)[1]
        @test coef_cdf([-20.0], D) == GEM.coef_cdf(D, [-20.0], 0.0)
        @test abs(coef_icdf(0.05, D) - coef_quantile(D, 0.05)) < 1e-8
        @test adfmax_cdf(-3.0, D) == GEM.adfmax_cdf(D, [-3.0], 0.0)[1]
        @test ltratio_lincdf(-0.3, -3.5, D, -5) == lin_cdf(D, [-0.3], -3.5, -5.0)[1]
        @test ltratio_region((type = "parabola", x = -3.0), D, -5) == dist_cdf(D, [-3.0], -5.0)[1]   # (the parabola is the t-ratio: the formula along parabolas)
        @test abs(ltratio_region((type = "parabola", x = -3.0), D, -5) - DFLimit.DFDet.dist_cdf_old(D, [-3.0], -5.0)[1]) < 1e-10
        @test ltratio_region((type = "parabola", x = -1.0, c0 = 3.0), D, -5; start = :stationary) == dist_cdf(D, [-1.0], -5.0; c0 = 3.0, start = :stationary)[1]
        @test ltratio_cdf(x, D, -5; start = :stationary) == dist_cdf(D, x, -5.0; start = :stationary)
        @test ltratio_cdf(-2.0, detrend_first(perron(:B, 0.5)), -5) == dist_cdf(detrend_first(perron(:B, 0.5)), [-2.0], -5.0)[1]
        @test power_envelope(-10.0, trend(0)) == power_envelope(-10.0, "DK") && power_envelope(-10.0, trend(1)) == power_envelope(-10.0, "DG")
        @test round(power_envelope(-10.0, perron(:C, 0.5)), digits = 4) == 0.1789                # paper/envelope.txt of df-deterministics
        # the argument errors of the interface
        @test occursin("the classical engine has the cases", errm(() -> DFLimit.DFExact.ltratio_dist_old(2, -2.0, D, 0; engine = :classical)))
        @test occursin("does not apply with engine = :general", errm(() -> DFLimit.DFExact.ltratio_dist_old(2, -2.0, "DU", 0; method = :double, engine = :general)))
        @test occursin("engine must be", errm(() -> DFLimit.DFExact.ltratio_dist_old(2, -2.0, "DU", 0; engine = :fast)))
        @test occursin("exclude each other", errm(() -> ltratio_cdf(-2.0, D, -5; g0 = 1.0, start = :stationary)))
    end

    @testset "regions and the linear form without deterministic terms, with a fixed start" begin
        # (the classical regions have the zero start only, and the fixed start was dropped: the zero start's 0.285 for
        # 0.975 below).  The parabola is the t-ratio, which the classical engine has with the fixed start
        bp = (type = "parabola", x = -2.0); bl = (type = "line", a = -3.5, b = -0.2639)
        @test abs(ltratio_region(bp, trend(-1), -5; g0 = 1.5) - DFLimit.DFExact.ltratio_dist_old(2, -2.0, "DK", -5; g0 = 1.5, engine = :classical)) < 1e-10
        Fl = lin_cdf(trend(-1), [-0.2639], -3.5, -5.0; start = :fixed, gamma0 = 1.5)[1]
        @test ltratio_region(bl, trend(-1), -5; g0 = 1.5) == Fl && abs(Fl - ltratio_region(bl, "DK", -5)) > 0.1
        @test occursin("case DK only", errm(() -> ltratio_region(bl, trend(-1), -5; g0 = 1.5, engine = :classical)))
        # the linear form likewise
        @test ltratio_lincdf(-0.2639, -3.5, trend(-1), -5; g0 = 1.5, method = :engine) == Fl
        @test abs(ltratio_lincdf(-0.2639, -3.5, trend(-1), -5; g0 = 1.5) - Fl) < 1e-10      # (the single inversion of Bao and Kan: 5.4e-12)
        @test occursin("cases DK and DG only", errm(() -> ltratio_lincdf(-0.2639, -3.5, trend(-1), -5; g0 = 1.5, engine = :classical)))
    end

    @testset "the quantile searches: the start from the moments from jets (mom_start)" begin
        # the quantiles of before to the search tolerance (2.4e-11 measured)
        m = MD.mom_start(2, "DU", -5.0; c0 = -2.0)
        @test m !== nothing && maximum(abs.(m ./ ltratio_mom(2, "DU", -5; c0 = -2.0, method = :engine) .- 1)) < 1e-9
        @test MD.mom_start(2, "DG", -5.0) === nothing && MD.mom_start(2, "DU", 25.0) === nothing
        for (cas, c, c0) in (("DU", -5.0, 0.0), ("DT", -5.0, -2.0), ("DK", -5.0, 2.0))
            q1 = ltratio_icdf([0.05, 0.5], cas, c; c0)
            MD.MOM_START[] = false
            q0 = try; ltratio_icdf([0.05, 0.5], cas, c; c0); finally; MD.MOM_START[] = true; end
            @test maximum(abs, q1 .- q0) < 1e-9
        end
    end

    @testset "the quantile searches: F and f in one evaluation where the general engine computes (route_dist2)" begin
        # the values of ltratio_cdf and ltratio_pdf bit for bit, and so the quantiles of the two evaluations
        for (cas, c, c0, g0) in (("DU", -5.0, 2.0, 0.0), ("SU", -5.0, -5.0, 0.0), ("DK", -5.0, 0.0, 1.0))
            Ff = MD.route_dist2(-2.5, cas, c; c0, g0)
            @test Ff !== nothing && Ff[1] == DXM.ltratio_dist_old(2, -2.5, cas, c; c0, g0) && Ff[2] == DXM.ltratio_dist_old(1, -2.5, cas, c; c0, g0)
            q1 = DXM.ltratio_icdf_old([0.05, 0.5], cas, c; c0, g0)
            MD.DIST2[] = false
            q0 = try; DXM.ltratio_icdf_old([0.05, 0.5], cas, c; c0, g0); finally; MD.DIST2[] = true; end
            @test q1 == q0
        end
        @test MD.route_dist2(-2.5, "DU", -5.0; c0 = 0.0) === nothing        # (the classical engine's point)
    end
end
