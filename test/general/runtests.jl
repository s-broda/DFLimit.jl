# The tests of the general engine (DFLimit.DFDet; the file test/runtests.jl of the repository df-deterministics, with this
# header), about a minute: the covariance Sigma against nested adaptive quadrature, the determinant against DFExact.Dfun
# in cases DK, DU, DT, the distribution function against DFLimit's ltratio_cdf, t_* at a double zero, the inertia of A,
# the parity with the classical engine, the speed stage, the path tables, and regression tests of critical values.  The
# comparisons with the classical functions force their engine (engine = :classical) where the rule of the merged package
# would take the general engine itself.
using DFLimit
using DFLimit.DFDet
using Test, QuadGK, LinearAlgebra, Logging, SpecialFunctions
const DX = DFLimit.DFExact

function sigma_bf(P, θ)
    D = P.D; br = P.br; N = P.N
    gval(i, r) = (j = DFDet.piece(D, r); evalpoly(r, view(P.g[j], :, i)))
    function Fv(s)
        F = zeros(ComplexF64, N)
        F[1] = exp(-θ * (1 - s))
        for i in 1:P.nj; F[1+i] = s < P.jl[i] ? exp(-θ * (P.jl[i] - s)) : 0; end
        for i in 1:P.p
            F[1+P.nj+i] = quadgk(r -> gval(i, r) * exp(-θ * (r - s)), s, [b for b in br if b > s]...; rtol = 1e-13, atol = 1e-15)[1]
        end
        F
    end
    S = zeros(ComplexF64, N, N)
    for a in 1:N, b in a:N
        S[a, b] = S[b, a] = quadgk(s -> (F = Fv(s); F[a] * F[b]), br...; rtol = 1e-12, atol = 1e-15)[1]
    end
    S
end

@testset "DFDet" begin
    @testset "Sigma" begin
        P = prep(perron(:C, 0.3))
        for θ in (0.01 + 0im, 2.0 - 3.0im, 0.0 + 3.0im, 30.0 - 60.0im)
            Sb = sigma_bf(P, θ)
            @test maximum(abs, sigma(P, θ) - Sb) < 1e-13 * maximum(abs, Sb)
        end
    end
    @testset "determinant, cases DK DU DT" begin
        for (model, p) in ((1, -1), (2, 0), (3, 1)), c in (0.0, -5.0)
            P = prep(trend(p))
            for (s, t) in ((0.3 + 2.0im, 0.5 - 7.0im), (-0.8 - 5.0im, -3.0 + 40.0im), (1.1 + 0.0im, 0.9 + 0.0im))
                Dc = DX.Dfun(model, c, s, t) * (model == 1 ? exp(c) : 1.0)
                @test abs(Dval(P, c, s, t) - Dc) < 1e-11 * abs(Dc)
            end
        end
    end
    @testset "inertia" begin
        @test (prep(trend(3)).rp, prep(trend(3)).rm) == (1, 1)
        P = prep(perron(:C, 0.3)); @test (P.r, P.rp, P.rm) == (4, 2, 2)
    end
    @testset "t_* at a double zero" begin
        ts, mult = tstar(prep(perron(:C, 0.5)), 0.0)
        @test abs(ts - 8pi^2) < 1e-8 && mult == 2
    end
    @testset "distribution function, cases DK DU DT" begin
        xs = [-3.5, -2.0, -0.7, 0.4]
        # (method = :auto takes the line integral with the explicit kernel at c0 = 0; :paths the inversion on paths)
        for (cas, p) in (("DK", -1), ("DU", 0), ("DT", 1)), m in (:auto, :paths)
            @test maximum(abs, DFLimit.DFDet.dist_cdf_old(trend(p), xs, -5.0; method = m) - DFLimit.DFExact.ltratio_dist_old(2, xs, cas, -5.0; engine = :classical)) < 1e-10
            @test maximum(abs, DFLimit.DFDet.dist_pdf_old(trend(p), xs, -5.0; method = m) - DFLimit.DFExact.ltratio_dist_old(1, xs, cas, -5.0; engine = :classical)) < 1e-10
        end
    end
    @testset "fixed start: Qf against DFLimit's qstart" begin
        for (p, m) in ((-1, 1), (0, 2), (1, 3)), c in (-5.0, 0.5)
            Mo = model(prep(trend(p)), :fixed, 1.0)
            for (s, t) in ((0.3 + 2.0im, 0.5 - 7.0im), (-0.8 - 5.0im, -3.0 + 40.0im))
                q = DX.qstart(m, c, s, t)
                @test abs(Qf(Mo, c, s, t) - q) < 1e-11 * max(1, abs(q))
                @test abs(DFDet.Qf_direct(prep(trend(p)), c, s, t) - q) < 1e-11 * max(1, abs(q))
            end
        end
        Mo = model(prep(perron(:C, 0.3)), :fixed, 2.0)
        @test abs(Qf(Mo, 0.0, 0.7 - 3.0im, 2.0 + 9.0im)) < 1e-12 && Mo.kappa == 0 && Mo.a == 0.5
        @test model(prep(trend(-1)), :fixed, 2.0).a == 2.5
    end
    @testset "fixed start: the shift, kappa in {0, 1/2} and the span criterion" begin
        pw(cols...) = Determ([0.0, 1.0], [reduce(hcat, [Float64.(c) for c in cols])], "")
        designs = [(Determ([0.0, 0.4, 1.0], [[1.0 1.0; 1.0 0.0], [1.0 0.0; 1.0 0.0]], "1 + r, 1{r < 0.4}"), 0.5),
                   (fdesign(r -> [exp(r)]), 0.0), (pw([0, 1]), 0.5), (pw([0, 1, 0], [0, 0, 1]), 0.5), (pw([1, 1], [0, 1]), 0.0),
                   (trend(-1), 0.5), (trend(1), 0.0), (perron(:C, 0.3), 0.0), (pw([1, 1, 0], [0, 0, 1]), 0.0),
                   (Determ([0.0, 0.5, 1.0], [[1.0 0.0; 0.0 0.0], [0.5 1.0; 1.0 0.0]], "1 + (r - 0.5)+, 1{r > 0.5}"), 0.0),
                   (fdesign(r -> [sin(2pi * r), cos(2pi * r)]), 0.0), (fdesign(r -> [cos(r)]), 0.5)]
        for (D, k) in designs
            P = prep(D)
            y, kr, res = DFDet.fixed_shift(P)
            @test res < 1e-12
            @test abs(kr - k) < 1e-10
            @test DFDet.kappa_span(D)[1] == k
            Mo = model(P, :fixed, 1.0)
            @test Mo.kappa == k && Mo.a == 0.5 + k
            if k == 0
                al = DFDet.kappa_span(D)[2]
                e = DFDet.shift_functionals(P, al); ph0 = dot(al, DFDet.dval(D, 0.0))
                @test norm(2 .* (P.A * e) .+ ph0 .* P.b) < 1e-12 * (norm(P.b) * abs(ph0) + norm(P.A * e))
            end
        end
    end
    @testset "stationary start: determinant against DFLimit" begin
        for (p, m) in ((-1, 1), (0, 2), (1, 3)), c in (-0.5, -8.0)
            Ms = model(prep(trend(p)), :stationary)
            for (s, t) in ((0.3 + 2.0im, 0.5 - 7.0im), (-0.8 - 5.0im, -3.0 + 40.0im))
                d = DX.Dfun(m, c, s, t; stat = true)
                @test abs(Dval(Ms, c, s, t) - d) < 1e-11 * abs(d)
            end
        end
        Ms = model(prep(perron(:A, 0.5)), :stationary); @test (Ms.r, Ms.rp, Ms.rm) == (4, 2, 2)
    end
    @testset "distribution function: fixed and stationary start" begin
        xs = [-3.5, -2.0, -0.7, 0.4]
        @test maximum(abs, dist_cdf(trend(1), xs, -5.0; start = :fixed, gamma0 = 2.0) - ltratio_cdf(xs, "DT", -5.0; g0 = 2.0)) < 1e-10
        @test maximum(abs, dist_cdf(trend(-1), xs, -5.0; start = :fixed, gamma0 = 1.5) - DFLimit.DFExact.ltratio_dist_old(2, xs, "DK", -5.0; g0 = 1.5, engine = :classical)) < 1e-10
        for m in (:auto, :paths)
            @test maximum(abs, DFLimit.DFDet.dist_cdf_old(trend(0), xs, -5.0; start = :stationary, method = m) - ltratio_cdf(xs, "SU", -5.0)) < 1e-10
            @test maximum(abs, DFLimit.DFDet.dist_pdf_old(trend(1), xs, -10.0; start = :stationary, method = m) - ltratio_pdf(xs, "ST", -10.0)) < 1e-10
        end
    end
    @testset "fixed start far from the unit root" begin
        # (the cases that failed with the earlier placement grid, by 11 and 2.4; now without a warning)
        xs = [-8.0, -5.0, -3.0, -1.0, 1.0]
        for (D, cas, g) in ((trend(0), "DU", 1.5), (trend(1), "DT", 3.0))
            F = @test_logs min_level = Logging.Warn DFLimit.DFDet.dist_cdf_old(D, xs, -40.0; start = :fixed, gamma0 = g)   # (the general engine)
            @test maximum(abs, F - DFLimit.DFExact.ltratio_dist_old(2, xs, cas, -40.0; g0 = g, verified = true)) < 1e-9
        end
        # the panels cut to the rate of log Mt (case DT at c = -50, g0 = 5: off by 9e-4 without)
        @test maximum(abs, dist_cdf(trend(1), [-3.0, 0.0, 3.0], -50.0; start = :fixed, gamma0 = 5.0) .- 1) < 1e-9
        P = prep(trend(0)); Mo = model(P, :fixed, 1.5)
        CP = DFDet.cpath_cached(Mo, -40.0)
        F, f, _, er = contour_eval(CP, [-3.0, 0.0])
        @test maximum(er.F) < 1e-10 && maximum(er.f) < 1e-10
    end
    @testset "fixed start: the upper tail near the unit root (the growth of the v-kernels in the placement at every c)" begin
        # (counted above the unit root only until November 2026: case DK at c = 0, g0 = 1 was off by 3e-7 at x = 9.7, 7e-3
        # at x = 12, 1e39 at x = 20, and with c0 = 2 by 55 at x = 4)
        F = dist_cdf(trend(-1), [9.732, 12.0, 20.0], 0.0; start = :fixed, gamma0 = 1.0)
        @test maximum(abs, F .- 1) < 1e-10
        F = dist_cdf(trend(-1), [4.0, 8.0], -0.5; c0 = 2.0, start = :fixed, gamma0 = 1.0)
        @test maximum(abs, F .- 1) < 1e-10
        xs = [-3.0, 0.0, 4.0, 12.0]
        @test maximum(abs, dist_cdf(trend(-1), xs, 0.0; c0 = -2.0, start = :fixed, gamma0 = 1.0) - DFLimit.DFExact.ltratio_dist_old(2, xs, "DK", 0.0; c0 = -2.0, g0 = 1.0, engine = :classical)) < 1e-10
    end
    @testset "the rules of one evaluation of the paths (path_region)" begin
        reg(D, c, c0; start = :zero, g0 = 0.0, gls = nothing) = DFDet.path_region(DFDet.startmodel(D, c, start, g0, gls), Float64(c), Float64(c0))
        @test reg(trend(0), -5.0, 2.0) == :thin && reg(perron(:C, 0.5), -13.5, 0.0) == :thin && reg(trend(1), -30.0, -5.0; start = :stationary) == :thin
        @test reg(trend(-1), 0.0, -5.0) == :inner && reg(trend(-1), 0.5, -5.0; start = :fixed, g0 = 1.0) == :finestep
        @test reg(trend(0), 0.5, -5.0; start = :fixed, g0 = 1.0) == :fine
        @test reg(trend(1), -30.0, 2.0; start = :fixed, g0 = 1.0) == :thin && reg(trend(0), 2.0, 0.0) == :thin && reg(perron(:B, 0.5), -60.0, 0.0) == :thin
        @test reg(trend(-1), 0.5, 0.0; start = :fixed, g0 = 1.0) == :inner && reg(trend(0), 0.5, 0.0; start = :fixed, g0 = 1.0) == :thin
        Mo = DFDet.startmodel(trend(-1), 0.5, :fixed, 1.0, nothing)
        @test DFDet.path_rule(:auto, false, Mo, 0.5, -10.0, nothing, pairs((;))) == (1.0, 48, 64, :finestep)
        @test DFDet.path_rule(:auto, true, Mo, 0.5, -10.0, nothing, pairs((;))) == (1.0, 48, 64, :present)      # verified: the present rule
        @test DFDet.path_rule(:thin, false, Mo, 0.5, -10.0, 0.7, pairs((n = 30,))) == (0.7, 30, 48, :given)      # hfac, n override
        # the step of :finestep (no deterministic terms): min(1/2, 2.5/(g0 |c0|)) times the present one, on its angle
        CP1 = DFDet.cpath_cached(Mo, 0.5); CP = DFDet.rule_path(Mo, 0.5, nothing, 1.0, :finestep, -10.0)
        @test CP.phi == CP1.phi && CP.h ≈ 0.25 * CP1.h
        @test_throws ArgumentError DFLimit.DFDet.dist_cdf_old(trend(0), [-2.0], -5.0; rule = :finest)
        # the thin rule against the present one (up to 7.6e-10 in F and 4e-9 of the peak in f on a dense grid; here up to 8e-12)
        xs = [-3.5, -2.3, -0.7, 0.4]                         # (not at the tangency x = -2 of the GLS design with c0 = 2, where f = Inf)
        for (D, c, kw) in ((trend(0), -5.0, (c0 = 2.0,)), (perron(:C, 0.5), -13.5, (;)), (trend(1), -5.0, (c0 = -2.0, start = :stationary)),
                           (trend(1), -5.0, (c0 = 2.0, gls = -13.5)), (trend(-1), -5.0, (c0 = 2.0, start = :fixed, gamma0 = 1.0)))
            F = dist_cdf(D, xs, c; kw...); Fp = DFLimit.DFDet.dist_cdf_old(D, xs, c; kw..., rule = :present)
            f = dist_pdf(D, xs, c; kw...); fp = DFLimit.DFDet.dist_pdf_old(D, xs, c; kw..., rule = :present)
            @test maximum(abs, F - Fp) < 1e-9 && maximum(abs, f - fp) < 1e-8
        end
        # :fine with a fixed start and c0 < 0 near the unit root, where the present rule was off by up to 1e-3 (the upper
        # tail of case DK at c = 0.5, c0 = -5, g0 = 1: 1.8e-3 at x = 34.04; the range check refused x = 45.1 at c0 = -10)
        xs = [7.435, 16.304, 25.173, 34.042]
        F = dist_cdf(trend(-1), xs, 0.5; c0 = -5.0, start = :fixed, gamma0 = 1.0)
        @test maximum(abs, F - DFLimit.DFExact.ltratio_dist_old(2, xs, "DK", 0.5; c0 = -5.0, g0 = 1.0, engine = :classical)) < 1e-10
        @test 0.99 < dist_cdf(trend(-1), [45.11], 0.5; c0 = -10.0, start = :fixed, gamma0 = 1.0)[1] <= 1
    end
    @testset "local null value c0" begin
        xs = [-3.5, -2.0, -0.7, 0.4, 2.5]
        for c0 in (3.0, -3.0)
            @test maximum(abs, dist_cdf(trend(1), xs, -5.0; c0) - ltratio_cdf(xs, "DT", -5.0; c0, verified = true)) < 1e-10
            @test maximum(abs, dist_pdf(trend(0), xs, -5.0; c0) - ltratio_pdf(xs, "DU", -5.0; c0, verified = true)) < 1e-10
        end
    end
    @testset "coefficient statistic and moments" begin
        ys = [-20.0, -8.0, -1.0]
        @test maximum(abs, DFDet.coef_cdf(trend(1), ys, -5.0) - DFLimit.coef_cdf(ys, "DT", -5.0; engine = :classical)) < 1e-10
        @test maximum(abs, coef_cdf_gp(trend(0), ys, 0.0) - DFLimit.coef_cdf(ys, "DU", 0.0; engine = :classical)) < 1e-10
        @test abs(DFDet.coef_quantile(trend(-1), 0.05) - (-8.039128903)) < 1e-8
        m, _ = dist_moments(trend(0), -5.0; c0 = -5.0)
        @test maximum(abs, m - DX.moments(2; c = -5.0, c0 = -5.0)) < 1e-9
        m, _ = dist_moments(trend(1), -5.0; start = :stationary)
        @test maximum(abs, m - DX.moments(3; c = -5.0, start = :stationary)) < 1e-9
    end
    @testset "above the unit root: the coefficient statistic to c = 20, the moments, Gil-Pelaez, the range of c" begin
        msg(f) = try; f(); ""; catch e; sprint(showerror, e); end
        # (the segments of the U-shapes shorter than 1e-12 got no panel at all: case DK at c = 20 gave 0.3128 for the 30%
        # point, without a warning; the classical engine gives 0.29999999961 and DFKan 0.29999999720 at this y)
        y = 19.999999940099205
        F20 = DFDet.coef_cdf(trend(-1), [y], 20.0)[1]
        @test abs(F20 - 0.3) < 2e-8
        @test abs(DFLimit.coef_cdf(y, "DK", 20.0; engine = :general) - F20) < 1e-12
        @test abs(DFLimit.coef_cdf(y, trend(-1), 20.0; engine = :general) - F20) < 1e-12
        @test abs(DFLimit.DFExact.ltratio_dist_old(2, 0.0, "DK", 20.0; c0 = y, engine = :general) - F20) < 1e-12
        @test abs(DFLimit.DFDet.dist_cdf_old(trend(-1), [0.0], 20.0; c0 = y)[1] - F20) < 1e-12   # (the general engine up to c = 20)
        # an intercept and a trend at c = 16, the end of the range with deterministic terms (within 2.2e-9 of the classical
        # engine at seven levels)
        for (cas, p) in (("DU", 0), ("DT", 1)), pr in (0.01, 0.5, 0.99)
            yq = DFLimit.coef_icdf(pr, cas, 16.0; engine = :classical, tol = 1e-13)
            @test abs(DFDet.coef_cdf(trend(p), [yq], 16.0)[1] - DFLimit.coef_cdf(yq, cas, 16.0; engine = :classical)) < 2e-8
        end
        # the moments above the unit root (the (1,1) entry of the matrix of the transform was formed with an absolute rounding
        # error of 1e-16: off by 6e-4 relative at c = 15 and by 0.95 at c = 20 on the default route)
        for (cas, p) in (("DK", -1), ("DT", 1)), c in (15.0, 16.0)
            mc = ltratio_mom(4, cas, c; engine = :classical)
            @test maximum(abs.(dist_moments(trend(p), c)[1] .- mc) ./ abs.(mc)) < 1e-11
        end
        mc = ltratio_mom(4, "DK", 20.0; engine = :classical)
        @test maximum(abs.(ltratio_mom(4, "DK", 20.0; method = :engine) .- mc) ./ abs.(mc)) < 1e-11
        # the circle of the moments with c0 != 0 continues the logarithm of e^{c + theta} det(...): with that of the
        # determinant alone, case DT at c = 0, c0 = -2 refused (theta imaginary at the real point of every circle)
        mc = ltratio_mom(4, "DT", 0.0; c0 = -2.0, engine = :classical)
        @test maximum(abs.(ltratio_mom(4, "DT", 0.0; c0 = -2.0, method = :engine) .- mc) ./ abs.(mc)) < 1e-9
        # Gil-Pelaez: refused where its grid does not resolve the transform (the 30% point of case DK at c = 10 has d/h = 3.1
        # with the default N, and at c = 12 0.5, where it was off by 1.1e-2), right with the N it names
        y10 = 9.999331938731642
        @test occursin("needs N >=", msg(() -> coef_cdf_gp(trend(-1), [y10], 10.0)))
        @test occursin("needs N >=", msg(() -> coef_cdf_gp(trend(-1), [11.999892584561692], 12.0)))
        @test abs(coef_cdf_gp(trend(-1), [y10], 10.0; N = 120000)[1] - DFLimit.coef_cdf(y10, "DK", 10.0; engine = :classical)) < 2e-8
        # the range of c: 20 without deterministic terms, 16 with them; the refusal names the statistic, and the default
        # route takes the classical engine above it
        m = msg(() -> DFDet.coef_cdf(trend(0), [17.0], 17.0))
        @test occursin("the coefficient statistic (coef_cdf) at c = 17", m) && occursin("up to c = 16", m) && occursin("engine = :classical", m)
        @test occursin("up to c = 20", msg(() -> DFDet.coef_cdf(trend(-1), [21.0], 21.0)))
        # (with a fixed start and deterministic terms 10: case DU at c = 12, g0 = 1 was off by 3e-5 without a warning)
        @test occursin("up to c = 10", msg(() -> DFDet.coef_cdf(trend(0), [12.0], 12.0; start = :fixed, gamma0 = 1.0)))
        @test isfinite(DFDet.coef_cdf(trend(-1), [20.0], 20.0; start = :fixed, gamma0 = 1.0)[1])
        @test occursin("the distribution is computed for c <= 12", msg(() -> dist_cdf(perron(:A, 0.5), [0.0], 18.0; c0 = 2.0)))
        @test occursin("the t-ratio (dist_cdf) at c = 18", msg(() -> DFLimit.DFDet.dist_cdf_old(perron(:A, 0.5), [0.0], 18.0; c0 = 2.0)))
        @test occursin("the moments of the t-ratio (dist_moments)", msg(() -> dist_moments(trend(1), 17.0)))
        @test occursin("the linear form", msg(() -> lin_cdf(trend(0), [0.0], 1.0, 17.0)))
        @test occursin("the general engine", msg(() -> DFLimit.coef_cdf(17.0, "DU", 17.0; engine = :general)))
        @test ltratio_mom(2, "DU", 18.0; method = :engine) == ltratio_mom(2, "DU", 18.0; engine = :classical)
        @test DFLimit.autoengine(:mom, DFLimit.case_spec("DU"), 17.0, 0.0, 0.0) === :classical
        @test DFLimit.autoengine(:mom, DFLimit.case_spec("DK"), 20.0, 0.0, 0.0) === :general
    end
    @testset "the density of the coefficient statistic with a fixed start above the unit root (the placement of G+)" begin
        # (the objective of `place` did not see the branch point -Re(t)/c0, where the kernel of the density has a double
        # pole: one evaluation was off by 5.7e-2, 9.6e-6, 0.12 and 5.9e-5 at these points; the values of DFKan's single
        # inversion)
        for (p, y, c, g0, f) in ((-1, 4.7896667009717016, 5.0, 0.5, 0.19213193458921624), (-1, 1.1217517791675216, 2.0, 1.0, 0.11506216456797136),
                                 (0, 5.0894405699792555, 5.0, 0.5, 1.2879293929910602), (0, 2.649672830593643, 2.0, 1.0, 0.13052636896998593))
            @test abs(DFDet.coef_pdf(trend(p), [y], c; start = :fixed, gamma0 = g0)[1] - f) < 1e-8
        end
    end
    @testset "designs: functions, Legendre trends, several breaks, from a matrix" begin
        xs = [-4.0, -3.0, -2.0]
        @test maximum(abs, dist_cdf(ltrend(3), xs) - dist_cdf(trend(3), xs)) < 1e-11
        @test maximum(abs, dist_cdf(fdesign(r -> [1.0, r, r > 0.4 ? 1.0 : 0.0, max(r - 0.4, 0.0)], [0.4]), xs, -5.0) - dist_cdf(perron(:C, 0.4), xs, -5.0)) < 1e-11
        D = design_from_matrix(regmat(perron(:C, 0.3), 500))
        @test D.br == [0.0, 0.3, 1.0]
        @test maximum(abs, dist_cdf(D, xs) - dist_cdf(perron(:C, 0.3), xs)) < 1e-11
        @test_throws ArgumentError design_from_matrix(hcat(ones(500), (1:500) ./ 500, [t == 250 ? 1.0 : 0.0 for t in 1:500]))
        # where a design jumps: level shifts, not joined changes of slope nor the computational breaks of fdesign
        @test jumps(trend(1)) == Float64[] && jumps(trend(-1)) == Float64[]
        @test jumps(perron(:A, 0.3)) == [0.3] && jumps(perron(:B, 0.3)) == Float64[] && jumps(perron(:C, 0.3)) == [0.3]
        @test jumps(fdesign(r -> [1.0, r, r > 0.4 ? 1.0 : 0.0, max(r - 0.7, 0.0)], [0.4, 0.7])) == [0.4]
        @test jumps(fdesign(r -> [1.0, sin(r)], Float64[])) == Float64[]
        @test jumps(detrend_first(perron(:C, 0.3))) == [0.3] == prep(perron(:C, 0.3)).jl
        # the rule is relative to the range of each regressor: the computational breaks of a Legendre basis of high degree
        # and of a regressor with large values are no jumps, a jump on top of a large constant is one, and a difference
        # below 1e-6 of the range is not
        @test all(isempty(jumps(ltrend(p))) for p in (8, 12, 20, 30))
        @test jumps(fdesign(r -> [1.0, exp(20r)])) == Float64[]
        @test jumps(fdesign(r -> [1.0, 1e8 + (r > 0.5)], [0.5])) == [0.5]
        Dj(e) = Determ([0.0, 0.5, 1.0], [[1.0 0.0; 0.0 1.0], [1.0 e; 0.0 1.0]], "a trend with a jump of $e")
        @test jumps(Dj(1e-5)) == [0.5] && jumps(Dj(5e-7)) == Float64[]
        # the GLS law of a Legendre trend of high degree is computed (an error before, from the false jumps)
        let D = ltrend(16), F = dist_cdf(D, [-10.5, -9.0, -7.5, -6.0], 0.0; gls = -13.5)
            @test all(diff(F) .> 0) && all(0 .<= F .<= 1)
        end
        P = prep(perron(:C, [0.25, 0.5, 0.75])); @test (P.r, P.rp, P.rm) == (8, 4, 4)
    end
    @testset "GLS detrending and c > 0" begin
        xs = [-3.0, -2.0, -1.0, 0.5]
        @test maximum(abs, dist_cdf(trend(1), xs, -5.0; gls = -13.5) - ltratio_cdf(xs, "DG", -5.0)) < 1e-10
        @test maximum(abs, dist_cdf(perron(:A, 0.4), xs, -5.0; gls = -13.5) - dist_cdf(trend(1), xs, -5.0; gls = -13.5)) < 1e-12
        @test maximum(abs, dist_cdf(trend(0), xs, -5.0; gls = -13.5) - dist_cdf(trend(-1), xs, -5.0)) < 1e-12
        xs = [-1.0, 1.0, 3.0]
        for m in (:auto, :paths); @test maximum(abs, DFLimit.DFDet.dist_cdf_old(trend(0), xs, 4.0; method = m) - ltratio_cdf(xs, "DU", 4.0)) < 1e-10; end
    end
    @testset "GLS detrending with c0, the coefficient statistic, moments; no start" begin
        xs = [-3.0, -2.0, -1.0, 0.5]
        @test maximum(abs, dist_cdf(trend(1), xs, -5.0; c0 = 3.0, gls = -13.5) - ltratio_cdf(xs, "DG", -5.0; c0 = 3.0, verified = true)) < 1e-10
        @test maximum(abs, dist_pdf(trend(1), xs, -10.0; c0 = -10.0, gls = -13.5) - ltratio_pdf(xs, "DG", -10.0; c0 = -10.0, verified = true)) < 1e-10
        ys = [-20.0, -8.0, -1.0]
        @test maximum(abs, DFDet.coef_cdf(trend(1), ys, -5.0; gls = -13.5) - DFLimit.coef_cdf(ys, "DG", -5.0; verified = true)) < 1e-10
        # the moments (the radius of the Cauchy circles capped at 2 with GLS detrending): d = (1) is case DK, and the mean of
        # d = (1, r) against the integral of its distribution function (check 3)
        m, _ = dist_moments(trend(0), 0.0; gls = -13.5)
        @test maximum(abs, m - DX.moments(1; c = 0.0)) < 1e-9
        m, _ = dist_moments(trend(1), 0.0; gls = -13.5)
        @test abs(m[1] - (-1.650715212)) < 1e-8 && abs(m[2] - 3.207920935) < 1e-8
        # (the fixed and the stationary start are computed, but for a level that is present only before a break: test/glsstart.jl)
        @test_throws ArgumentError dist_cdf(DFLimit.DFDet.Determ([0.0, 0.5, 1.0], [fill(1.0, 1, 1), fill(0.0, 1, 1)], "level"), xs, -5.0; gls = -13.5, start = :stationary)
    end
    @testset "the statistic that detrends first" begin
        # closed under differentiation: the same matrix and the same law as the one-step regression
        xs = [-4.0, -3.0, -1.5, 0.5]
        for D in (trend(1), trend(2), perron(:A, 0.3), perron(:C, 0.3))
            @test maximum(abs, prep(detrend_first(D)).A - prep(D).A) < 1e-12
            @test maximum(abs, dist_cdf(detrend_first(D), xs, -5.0) - dist_cdf(D, xs, -5.0)) < 1e-12
        end
        # the slope break: rank two, and the 5% critical values of the prototype (four decimals)
        P = prep(detrend_first(perron(:B, 0.3))); @test (P.r, P.rp, P.rm) == (2, 1, 1)
        @test DFDet.closed_under_derivative(perron(:C, 0.3)) && !DFDet.closed_under_derivative(perron(:B, 0.3))
        cv = [-3.4604, -3.6468, -3.7625, -3.8284, -3.8592, -3.8609, -3.8334, -3.7701, -3.6582]
        for (k, lam) in enumerate(0.1:0.1:0.9)
            q = dist_quantile(detrend_first(perron(:B, round(lam, digits = 1))), 0.05; x0 = -3.6)
            @test abs(q - cv[k]) < 1e-4
        end
        D = detrend_first(perron(:B, 0.5))
        # (the fixed and the stationary start: test/paper_parity.jl)
        @test_throws ArgumentError dist_cdf(D, xs, -5.0; gls = -13.5)
        @test_throws ArgumentError dist_moments(D, -5.0)
    end
    @testset "parity: ADFmax, the line U - aV <= b, the law of V, the power envelope, regions" begin
        xs = [-3.0, -2.0, -1.0, 0.0, 1.0]
        @test maximum(abs, DFDet.adfmax_cdf(trend(0), xs, 0.0) - DFLimit.adfmax_cdf(xs, "DU", 0.0)) < 1e-10
        @test maximum(abs, DFDet.adfmax_pdf(trend(1), xs, -10.0; start = :stationary) - DFLimit.adfmax_pdf(xs, "ST", -10.0)) < 1e-10
        # time reversal at c = 0 with an intercept: P(ADFmax <= x) = 2 P(tau <= x) - 1 for x >= 0
        D = perron(:C, 0.3)
        @test maximum(abs, DFDet.adfmax_cdf(D, [0.0, 0.7, 2.0], 0.0) - (2 .* dist_cdf(D, [0.0, 0.7, 2.0], 0.0) .- 1)) < 1e-12
        @test abs(DFDet.adfmax_quantile(trend(0), 0.05) - DFLimit.adfmax_icdf(0.05, "DU")) < 1e-8
        bs = [-2.0, -0.3, 0.0, 0.5, 2.0]
        @test maximum(abs, lin_cdf(trend(-1), bs, -3.5, -7.0) - [ltratio_lincdf(b, -3.5, "DK", -7.0) for b in bs]) < 1e-11
        @test maximum(abs, lin_cdf(trend(1), bs, 1.0, 0.0; gls = -13.5) - [ltratio_lincdf(b, 1.0, "DG", 0.0) for b in bs]) < 1e-11
        @test maximum(abs, v_cdf(trend(-1), [0.05, 0.3, 2.0], 0.0) - [ltratio_lincdf(y, NaN, "DK", 0.0) for y in (0.05, 0.3, 2.0)]) < 1e-11
        # above the unit root, where the path of the t-ratio is the vertical line, the law of V takes a hyperbola (v_path):
        # against the classical inversion in the bulk (in the upper tail it is off by 6e-10 at 5 E V at c = 4, 2.8e-10 at
        # 2.5 E V at c = 5, 1.8e-7 at c = 7), and at c = 7 against the closed form of M_V (DFExact.cf_from) inverted on a
        # hyperbola of its own
        for c in (4.0, 5.0)
            ys = DX.EVdk(c) .* [0.05, 0.3, 1.0]
            @test maximum(abs, v_cdf(trend(-1), ys, c) - ltratio_lincdf(ys, NaN, "DK", c; engine = :classical)) < 1e-11
        end
        let c = 7.0, ys = DX.EVdk(7.0) .* [0.05, 0.3, 1.0, 2.5, 5.0]
            ts = DX.tstar(1, c); tau = ts / 2; bb = 0.9 * tau / sin(0.5); h = 0.005
            us = collect(0:h:25.0); t = [complex(tau + bb * (cosh(u) - 1), bb * sinh(u)) for u in us]; dt = [complex(bb * sinh(u), bb * cosh(u)) for u in us]
            M = DX.cf_from(c, zeros(ComplexF64, length(t)), t); w = fill(h / pi, length(us)); w[1] /= 2
            ref = [1 - sum(w[k] * imag(M[k] * exp(-t[k] * y) * dt[k] / t[k]) for k in eachindex(us) if isfinite(M[k])) for y in ys]
            @test maximum(abs, v_cdf(trend(-1), ys, c) - ref) < 1e-10
            @test all(>(0), v_pdf(trend(-1), ys, c))
        end
        # the law of U (a = 0) at the edge of its support: P(U <= b) = erf(sqrt((2b + 1)/(2 s2))), s2 = (e^{2c} - 1)/(2c)
        # (case DK; in case DG the gamma law of U + 1/2); and small a against the classical code (the rays of the kernel
        # e^{-A s} reach 1/|A|, `tnode_specs!`)
        bs = [-0.5 + 1e-7, -0.49999, -0.4999, -0.499, -0.4, 0.0, 1.0]
        for c in (0.0, -5.0, 2.0)
            s2 = c == 0 ? 1.0 : expm1(2c) / (2c)
            @test maximum(abs, lin_cdf(trend(-1), bs, 0.0, c) - [erf(sqrt((2b + 1) / (2s2))) for b in bs]) < 1e-14
        end
        kg = DX.lincond_setup("DG", 0.0, -13.5).kap
        @test maximum(abs, lin_cdf(trend(1), bs, 0.0, 0.0; gls = -13.5) - [erf(sqrt(kg * (b + 0.5))) for b in bs]) < 1e-14
        for a in (1e-3, 0.1, -1e-3, -0.1)
            ba = [-0.49999, -0.4999, -0.499, -0.49]
            @test maximum(abs, lin_cdf(trend(-1), ba, a, -5.0) - ltratio_lincdf(ba, a, "DK", -5.0; engine = :classical)) < 2e-12
        end
        # the linear form on the vertical line (c = 5): the parts at the root of the parabola by Filon's rule, the line cut to
        # the oscillation of e^{-A s_k(t)} (`filon_roots`, `line_refine`); without them off by up to 3e-3
        let c = 5.0, m = DX.EVdk(5.0)
            for (a, bl) in ((-1.0, [-0.3, 0.0, 0.3m, m]), (2.5, [-0.3 * 2.5m, -0.49, 0.0]))
                @test maximum(abs, lin_cdf(trend(-1), bl, a, c) - ltratio_lincdf(bl, a, "DK", c; engine = :classical)) < 1e-12
            end
        end
        # the t-ratio above the unit root with c0 < 0 (the vertical line): the part at the root of X(v) = c0 v^2 + x v + a by
        # Filon's rule (`filon_roots_x`); without it F was off by 3e-5 to 6.5e-3 and f by more
        let xs = [22.91, 94.61, 166.3]
            @test maximum(abs, dist_cdf(trend(-1), xs, 5.0; c0 = -3.0) - DFLimit.DFExact.ltratio_dist_old(2, xs, "DK", 5.0; c0 = -3.0, engine = :classical)) < 1e-12
            fc = DFLimit.DFExact.ltratio_dist_old(1, xs, "DK", 5.0; c0 = -3.0, engine = :classical)
            @test maximum(abs.(dist_pdf(trend(-1), xs, 5.0; c0 = -3.0) .- fc) ./ fc) < 1e-9
        end
        # the density of U - aV against a difference quotient of its distribution function
        h = 1e-4
        @test abs(lin_pdf(trend(1), [0.3], -2.0, -5.0)[1] - (lin_cdf(trend(1), [0.3 + h], -2.0, -5.0)[1] - lin_cdf(trend(1), [0.3 - h], -2.0, -5.0)[1]) / 2h) < 1e-7
        @test abs(DFDet.power_envelope(trend(-1), [-7.0])[1] - DFLimit.power_envelope(-7.0, "DK")) < 1e-8
        @test abs(region_prob(trend(-1), (type = "line", a = -3.5, b = -0.26), -7.0) - ltratio_region((type = "line", a = -3.5, b = -0.26), "DK", -7.0)) < 1e-10
        @test_throws ArgumentError region_prob(trend(-1), (type = "wap", k = 3.6658, omega = 10), 0.0)
        @test_throws ArgumentError DFDet.power_envelope(perron(:A, 0.5), [-7.0])
    end
    @testset "parity: the range of c, verified, non-finite x, the infinite density" begin
        # far from the unit root (the hyperbola chosen by the largest term, ending at 20 c^2)
        for (D, cas, st) in ((trend(0), "DU", :zero), (trend(1), "ST", :stationary))
            m = ltratio_mom(2, cas, -300.0); xs = m[1] .+ sqrt(m[2] - m[1]^2) .* [-2.0, 0.0, 2.0]
            for m in (:auto, :paths)
                @test maximum(abs, DFLimit.DFDet.dist_cdf_old(D, xs, -300.0; start = st, method = m) - ltratio_cdf(xs, cas, -300.0; verified = true)) < 1e-10
                @test maximum(abs, DFLimit.DFDet.dist_pdf_old(D, xs, -300.0; start = st, method = m) - ltratio_pdf(xs, cas, -300.0; verified = true)) < 1e-10
            end
        end
        # the explosive side: the upper tail on the refined vertical line (c = 5, mean + 3 sd)
        for m in (:auto, :paths)
            @test abs(DFLimit.DFDet.dist_cdf_old(trend(1), [78.23], 5.0; method = m)[1] - ltratio_cdf(78.23, "DT", 5.0; verified = true)) < 1e-10
            @test abs(DFLimit.DFDet.dist_cdf_old(trend(-1), [193.8], 5.0; method = m)[1] - ltratio_cdf(193.8, "DK", 5.0; verified = true)) < 1e-10
        end
        xs = [-3.5, -2.0, -0.7]
        F = @test_logs min_level = Logging.Warn dist_cdf(perron(:B, 0.5), xs, -5.0; verified = true)
        @test maximum(abs, F - dist_cdf(perron(:B, 0.5), xs, -5.0)) < 1e-9
        F = dist_cdf(trend(1), [-Inf, NaN, -2.0, Inf], -5.0)
        @test F[1] == 0 && isnan(F[2]) && F[4] == 1 && abs(F[3] - dist_cdf(trend(1), [-2.0], -5.0)[1]) == 0
        @test dist_pdf(trend(-1), [-2.0, -1.5], 0.0; c0 = 2.0)[1] == Inf
        @test isfinite(dist_pdf(trend(0), [-2.0], 0.0; c0 = 2.0)[1])
        q = dist_quantile(trend(0), [0.05, 0.10]; x0 = -2.8)
        @test maximum(abs, q - DFLimit.DFExact.ltratio_icdf_old([0.05, 0.10], "DU"; engine = :classical)) < 1e-8
    end
    @testset "fixed start with c0 > 0 above the unit root; the line with c0 < 0 (Filon's rule; without it, the warning); GLS at a small cbar" begin
        m = ltratio_mom(2, "DU", 2.0; c0 = 3.0, g0 = 1.5); xs = m[1] .+ sqrt(m[2] - m[1]^2) .* [0.0, 2.0, 4.0]
        @test maximum(abs, dist_cdf(trend(0), xs, 2.0; c0 = 3.0, start = :fixed, gamma0 = 1.5) - ltratio_cdf(xs, "DU", 2.0; c0 = 3.0, g0 = 1.5, verified = true)) < 1e-10
        @test_logs min_level = Logging.Warn dist_cdf(trend(-1), [94.6], 5.0; c0 = -3.0)
        @test abs(dist_cdf(trend(-1), [94.6], 5.0; c0 = -3.0)[1] - DFLimit.DFExact.ltratio_dist_old(2, 94.6, "DK", 5.0; c0 = -3.0, engine = :classical)) < 1e-12
        let CP = DFDet.line_refined(DFDet.user_path(trend(-1), 5.0, :zero, 0.0, nothing, nothing, 1.0), [94.6])
            @test_logs (:warn, r"vertical line") match_mode = :any DFDet.contour_eval(CP, [94.6]; c0 = -3.0, filon = false)
        end
        @test abs(DFDet.power_envelope(trend(1), [-2.0])[1] - DFLimit.power_envelope(-2.0, "DG")) < 1e-8
    end
    @testset "bounded caches, no second refinement of a line" begin
        old = DFDet.CACHE_MAX[]; DFDet.CACHE_MAX[] = 3
        try
            for c in (-1.0, -2.0, -3.0, -4.0, -5.0); DFLimit.DFDet.dist_cdf_old(trend(0), [-2.0], c; method = :paths); end   # (the paths: the line integral keeps no outer contour)
            @test length(DFDet.CPCACHE) <= 3 && length(DFDet.CPORDER) == length(DFDet.CPCACHE)
        finally
            DFDet.CACHE_MAX[] = old
        end
        empty_caches!(); @test isempty(DFDet.CPCACHE) && isempty(DFDet.LINECACHE) && isempty(DFDet.PREPCACHE)
        CP = DFDet.cpath_cached(model(prep(trend(-1))), 5.0)
        CPr = DFDet.line_refined(CP, [200.0]); @test length(CPr.t) > length(CP.t)
        @test DFDet.line_refine(CPr, 4096.0) === CPr                  # a refined line is not refined again
    end
    @testset "speed stage: e_k, t_* far from the unit root, the BLAS threads" begin
        # e_k against the series in BigFloat, where the power series in double precision lost eight digits (D = 26, |z| = 20)
        function ekbig(z, D)
            setprecision(320) do
                zb = Complex{BigFloat}(z); e = [Complex{BigFloat}(1) / (k + 1) for k in 0:D]; term = Complex{BigFloat}(1)
                for n in 1:2000
                    term *= -zb / n
                    for k in 0:D; e[k+1] += term / (n + k + 1); end
                    abs(term) < big(1e-70) && break
                end
                ComplexF64.(e)
            end
        end
        for (D, z) in ((26, 20.0 + 0im), (26, 7.654 + 18.48im), (8, 5.0 - 2.0im), (3, 2.5 + 0.4im), (1, 0.3 - 1.1im))
            ex = ekbig(z, D); sc = [max(1.0, exp(-real(z))) / (k + 1) for k in 0:D]
            @test maximum(abs.(DFDet.ek!(zeros(ComplexF64, D + 1), z, D) - ex) ./ sc) < 5e-15
        end
        # case DK: D_V is proportional to cos(omega) - c sin(omega)/omega at theta = i omega, t_* = (c^2 + omega^2)/2
        for c in (-20.0, -300.0, -480.0)
            a, b = pi / 2, pi
            for _ in 1:200; m = (a + b) / 2; (cos(m) - c * sin(m) / m > 0) ? (a = m) : (b = m); end
            @test abs(tstar(model(prep(trend(-1))), c)[1] - (c^2 + a^2) / 2) < 1e-12 * c^2
        end
        nb = BLAS.get_num_threads()
        DFDet.cpath(model(prep(trend(1))), 0.0); @test BLAS.get_num_threads() == nb
    end
    @testset "static arrays: the transform against the dense code, the eigenvalues against LAPACK" begin
        for (D, st, g) in ((trend(1), :zero, 0.0), (perron(:C, [0.3, 0.7]), :zero, 0.0), (perron(:C, 0.3), :fixed, 1.0), (trend(1), :stationary, 0.0))
            Mo = model(prep(D), st, g); Ws = DFDet.MWork(Mo)
            DFDet.USE_STATIC[] = false; Wd = DFDet.MWork(Mo); DFDet.USE_STATIC[] = true
            @test Ws.sd !== nothing && Wd.sd === nothing
            for t in (complex(1.0, 0.0), complex(3.0, 40.0), complex(-50.0, 300.0))
                a = DFDet.mgfparts(Mo, -5.0, t, Ws); b = DFDet.mgfparts(Mo, -5.0, t, Wd)
                @test abs(a[2] - b[2]) < 1e-12
                ra = sort(1 ./ a[3]; by = z -> (real(z), imag(z))); rb = sort(1 ./ b[3]; by = z -> (real(z), imag(z)))
                @test maximum(abs.(ra - rb) ./ abs.(rb)) < 1e-12
                st == :fixed && @test abs(a[4].cf - b[4].cf) < 1e-12 && maximum(abs, a[4].w1 - b[4].w1) < 1e-12 * maximum(abs, b[4].w1)
            end
        end
        for R in (3, 4, 6, 8), k in 1:20
            A = [cis(0.7 * i * j + k) * exp(2 * sin(3i + 5j + 11k)) for i in 1:R, j in 1:R]     # deterministic, graded
            e = DFDet.seigvals(DFDet.SMatrix{R,R,ComplexF64}(A)); el = eigvals(A)
            @test e !== nothing && maximum(minimum(abs.(collect(e) .- z)) for z in el) < 1e-13 * maximum(abs, el)
        end
    end
    @testset "fixed start: the exponent in the terms of the proof, its bound; designs without a proper intercept" begin
        # E1(s) = -1/2 m'(Theta - Lambda^{-1}/(2s))^{-1} m with Theta = Lambda^{-1} H/2, and |Q - Q(inf)| <= 1/2 on |s| = B
        Mo = model(prep(perron(:C, 0.3)), :fixed, 1.5); CP = DFDet.cpath(Mo, -10.0)
        for k in (1, 20, 60)
            fx = CP.fx[k]; Bf = DFDet.fixbuf(Mo.r); Θ = (fx.H ./ Mo.Dv) ./ 2
            for s in (complex(0.3, 0.1), complex(-2.0, 5.0))
                q = -0.5 * transpose(fx.mt) * ((Θ - Diagonal(1 ./ Mo.Dv) ./ (2s)) \ fx.mt)
                @test abs(DFDet.fixE1(fx, s, Bf) - q) < 1e-10 * max(1, abs(q))
            end
            B, φ = DFDet.fixbound(fx, Mo.Dv, CP.t[k]); qinf = -0.5 * transpose(fx.mt) * (Θ \ fx.mt)
            @test isfinite(B) && maximum(abs(DFDet.fixE1(fx, B * cis(a), Bf) - qinf) for a in 0:0.5:6) <= 0.5
        end
        # d(r) = 1 + r: the positive roots leave Re s > 0 on the 45-degree hyperbola, the path is the vertical line
        D = Determ([0.0, 1.0], [reshape([1.0, 1.0], 2, 1)], "1+r")
        @test isnan(DFDet.cpath(model(prep(D)), 0.0).h)
        F = with_logger(NullLogger()) do; dist_cdf(D, [-2.0, -1.0], 0.0); end
        @test abs(F[1] - 0.32301) < 1e-4 && abs(F[2] - 0.81626) < 1e-4
    end
    @testset "the guard on the U-shapes, before the outer sum" begin
        # (1 + r, 1{r <= 0.4}) on the vertical line: a positive root runs off (86030 - 764901i at t = 1 + 2749i), and the
        # U-shapes need more than USHAPE_MAXNODES nodes from |t| = 6300 on, where the transform is still 1e-15.  The guard
        # in the U-shapes refused after 3 to 4 s and 0.8 GB; the guard on the outer path (`ushape_guard`) refuses before any
        # inner integral, with the same error (the path built in 0.2 s, a few MB)
        footprint() = Sys.isapple() ? (buf = zeros(UInt8, 96); ccall(:proc_pid_rusage, Cint, (Cint, Cint, Ptr{UInt8}), getpid(), 0, buf) == 0 ?
                                       Float64(reinterpret(UInt64, buf[73:80])[1]) : Float64(Sys.maxrss())) : Float64(Sys.maxrss())
        D = Determ([0.0, 0.4, 1.0], [[1.0 1.0; 1.0 0.0], [1.0 0.0; 1.0 0.0]], "1 + r, 1{r <= 0.4}")
        refuse(c) = try; with_logger(NullLogger()) do; DFLimit.DFDet.dist_cdf_old(D, [-2.0], c); end; nothing; catch err; err; end   # (the general engine's guard)
        refuse(0.0)                                      # (the code compiled; the path of c = 1 is built in the timed call)
        GC.gc(); f0 = footprint()
        el = @elapsed e = refuse(1.0)
        @test e isa ErrorException && occursin("the U-shapes of the zero start", e.msg) && occursin("USHAPE_MAXNODES", e.msg)
        # (the memory bound, not the time, shows that the guard refused before the inner integrals, 0.8 GB without it; the
        # time bound only protects against a hang: a tight one fails on a loaded machine)
        @test el < 60
        @test footprint() - f0 < 100 * 2^20
        # a fixed start: d(r) = 1 + r at c = 0, g0 = 1 (the wide U-shapes beyond the cap from |t| = 3400 on), refused before
        # the outer sum as well, with the count at the placed abscissas (the general engine itself: the formula along
        # parabolas no longer hands this law on, see test/parabola.jl)
        Dr = Determ([0.0, 1.0], [reshape([1.0, 1.0], 2, 1)], "1+r")
        DFDet.cpath(model(prep(Dr), :fixed, 1.0), 0.0)   # (the code compiled; the timed call builds the path again)
        el = @elapsed e = try; with_logger(NullLogger()) do; DFLimit.DFDet.dist_cdf_old(Dr, [-2.0], 0.0; start = :fixed, gamma0 = 1.0); end; nothing; catch err; err; end
        @test e isa ErrorException && occursin("the U-shapes of the fixed start", e.msg) && occursin("USHAPE_MAXNODES", e.msg)
        @test el < 60
        # the caps of the outer hyperbola (a factor hfac of its step far below one) and of the grid of the moments (c far
        # above the unit root)
        e = try; DFLimit.DFDet.dist_cdf_old(trend(0), [-2.0], -5.0; hfac = 1e-4); nothing; catch err; err; end
        @test e isa ErrorException && occursin("PATH_MAXNODES", e.msg)
        # (far above the unit root the range of c refuses first, before the cap of the grid of the moments)
        e = try; dist_moments(trend(0), 1e5); nothing; catch err; err; end
        @test e isa ArgumentError && occursin("up to c = 16", e.msg)
    end
    @testset "the rules far from the unit root from c = -60 on (FAR_CMIN)" begin
        # (on -100 <= c < -60 the 45-degree hyperbola left errors up to 1.4e-9 against the line integral; the angle of
        # fixed_phi and the caps of the segments from c = -60 on give 5e-13, case DK 3e-11)
        for (cas, p, st) in (("DK", -1, :zero), ("DU", 0, :zero), ("DT", 1, :zero), ("SU", 0, :stationary)), c in (-70.0, -85.0, -100.0)
            xs = DFLimit.DFExact.ltratio_icdf_old([0.01, 0.5, 0.99], cas, c; engine = :classical)
            # (the paths: method = :auto takes the line integral with the explicit kernel at c0 = 0)
            F = with_logger(NullLogger()) do; DFLimit.DFDet.dist_cdf_old(trend(p), xs, c; start = st, method = :paths); end
            @test maximum(abs, F .- DFLimit.DFExact.ltratio_dist_old(2, xs, cas, c; engine = :classical, method = :single)) < 1e-10
        end
    end
    @testset "non-finite arguments: a limit or an error that names the argument (as the C engine and MATLAB)" begin
        D = trend(0); DT = trend(1)
        q(f) = with_logger(NullLogger()) do; f(); end
        msg(f) = try; q(f); ""; catch e; sprint(showerror, e); end
        # coef_cdf_gp at y = +-Inf, NaN without the sum (at Inf the sum did not return), umax finite
        @test isequal(q(() -> coef_cdf_gp(D, [Inf, -Inf, NaN], -5.0)), [1.0, 0.0, NaN])
        @test occursin("umax must be", msg(() -> coef_cdf_gp(D, [-8.0], -5.0; umax = Inf)))
        # c, c0, gamma0, cbar
        @test occursin("c must be a finite real scalar", msg(() -> dist_cdf(D, [-2.0], NaN)))
        @test occursin("c0 must be a finite real scalar", msg(() -> dist_cdf(D, [-2.0], -5.0; c0 = Inf)))
        @test occursin("gamma0 must be a finite real scalar", msg(() -> dist_cdf(D, [-2.0], -5.0; start = :fixed, gamma0 = -Inf)))
        @test occursin("needs cbar < 0", msg(() -> dist_cdf(DT, [-2.0], -5.0; gls = -Inf)))
        @test occursin("c0 must be a finite real scalar", msg(() -> dist_moments(D, -5.0; c0 = NaN)))
        # the searches: the start value and the tolerance (Newton's method from +-Inf did not return)
        @test occursin("x0 must be a finite", msg(() -> dist_quantile(D, 0.05, -5.0; x0 = Inf)))
        @test occursin("tol must be a positive finite", msg(() -> dist_quantile(D, 0.05, -5.0; tol = Inf)))
        @test occursin("y0 must be a finite", msg(() -> coef_quantile(D, 0.05, -5.0; y0 = -Inf)))
        @test occursin("b0 must be a finite", msg(() -> lin_quantile(D, 0.05, -3.5, -5.0; b0 = Inf)))
        @test occursin("p must lie in (0, 1)", msg(() -> lin_quantile(D, NaN, -3.5, -5.0)))
        @test occursin("a must be a finite", msg(() -> lin_quantile(D, 0.05, Inf, -5.0)))
        @test occursin("x0 must be a finite", msg(() -> adfmax_quantile(D, 0.05, -5.0; x0 = -Inf)))
        @test occursin("p must lie in (0, 1)", msg(() -> adfmax_quantile(D, 1.5, -5.0)))
        # the law of V: 0 at y <= 0 and -Inf, 1 (density 0) at Inf, NaN at NaN
        @test isequal(q(() -> v_cdf(D, [-Inf, -1.0, 0.0, Inf, NaN], -5.0)), [0.0, 0.0, 0.0, 1.0, NaN])
        @test isequal(q(() -> v_pdf(D, [-Inf, -1.0, Inf, NaN], -5.0)), [0.0, 0.0, 0.0, NaN])
        # the linear form and the region below a line: a finite slope (NaN: the law of V)
        @test occursin("a must be a finite", msg(() -> lin_cdf(D, [-0.26], Inf, -5.0)))
        @test occursin("a must be a finite", msg(() -> lin_pdf(D, [-0.26], -Inf, -5.0)))
        @test occursin("slope a of the line", msg(() -> region_prob(D, (type = "line", a = NaN, b = -0.26), -5.0)))
        # the envelopes: 1 at -Inf, NaN at NaN, the level at Inf; the levels in (0, 1)
        @test isequal(q(() -> DFDet.power_envelope(D, [-Inf, NaN, Inf])), [1.0, NaN, 0.05])
        @test isequal(q(() -> pt_envelope(DT, [-Inf, NaN, Inf])), [1.0, NaN, 0.05])
        @test occursin("the level must lie in (0, 1)", msg(() -> DFDet.power_envelope(D, [-5.0]; level = NaN)))
        @test occursin("the level must lie in (0, 1)", msg(() -> local_power(D, [-5.0]; level = Inf)))
        @test occursin("c0 must be a finite", msg(() -> local_power(D, [-5.0]; c0 = NaN)))
        # the point-optimal statistic (c = +-Inf did not return), the LM statistic, MSB
        @test occursin("c must be a finite", msg(() -> pt_cdf(DT, [4.0], -13.5, Inf)))
        @test occursin("needs cbar < 0", msg(() -> pt_cdf(DT, [4.0], -Inf, -5.0)))
        @test occursin("umax must be", msg(() -> pt_cdf(DT, [4.0], -13.5, -5.0; umax = Inf)))
        @test occursin("c must be a finite", msg(() -> lm_cdf(DT, [-2.0], NaN)))
        @test occursin("c must be a finite", msg(() -> msb_cdf(DT, [0.2], Inf)))
        @test isequal(q(() -> msb_cdf(DT, [-Inf, Inf, NaN], -5.0)), [0.0, 1.0, NaN])
        # the router: the envelope at c = -Inf (1) and its level, the linear form at a = +-Inf, the regions of case DK at
        # a non-finite b (the classical code gave 0, also at NaN)
        @test isequal(q(() -> DFLimit.power_envelope([-Inf, NaN, Inf], "DK")), [1.0, NaN, 0.05])
        @test occursin("the level must lie in (0, 1)", msg(() -> DFLimit.power_envelope([-5.0], "DK"; alpha = NaN)))
        @test occursin("a must be a finite", msg(() -> ltratio_lincdf(-0.26, Inf, "DK", -5.0)))
        @test isequal([q(() -> ltratio_region((type = "line", a = -3.5, b = b), "DK", -5.0)) for b in (Inf, -Inf, NaN)], [1.0, 0.0, NaN])
        @test occursin("slope a of the line", msg(() -> ltratio_region((type = "line", a = Inf, b = -0.26), "DK", -5.0)))
    end
    @testset "verified: the fallback sees the errors raised in the threads of a node loop" begin
        # (verify_eval caught an ErrorException only, and the errors of the nodes arrive as a CompositeException of
        # TaskFailedExceptions; an interrupt or an exhausted memory still reaches the caller)
        CP = DFDet.cpath_cached(DFDet.startmodel(trend(0), -5.0, :zero, 0.0), -5.0)
        @test !isnan(CP.h)
        for (exc, caught) in ((ErrorException("the root groups are not separated (a test)"), true), (InterruptException(), false), (OutOfMemoryError(), false))
            seen = Symbol[]
            function evalf(CPv, o)
                lvl = CPv === CP ? :default : CPv.phi > CP.phi + 1e-9 ? :steeper : :same
                push!(seen, lvl)
                if lvl === :steeper
                    Threads.@threads :dynamic for k in 1:4
                        k == 3 && throw(exc)
                    end
                end
                [0.25]
            end
            if caught
                @test DFDet.verify_eval(evalf, CP, 1e-9) == [0.25] && seen == [:default, :steeper, :same]
            else
                @test_throws CompositeException DFDet.verify_eval(evalf, CP, 1e-9)
                @test seen == [:default, :steeper]
            end
        end
        # the predicate, which the start of the merged quantile search (gen_icdf) uses as well
        failed(exc) = (t = Threads.@spawn throw(exc); try; wait(t); catch e; e; end)
        @test DFDet.nofallback(InterruptException()) && DFDet.nofallback(CompositeException([failed(OutOfMemoryError())]))
        @test !DFDet.nofallback(ErrorException("x")) && !DFDet.nofallback(CompositeException([failed(ArgumentError("x"))]))
    end
    @testset "the path tables of cases DK, DU, DT at c = 0" begin
        xs = [-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0]
        for p in -1:1
            Mo = model(prep(trend(p)))
            @test DFDet.table_case(Mo, 0.0) == p && isfile(DFDet.table_file(p))
            CPt = DFDet.read_path_table(DFDet.table_file(p), Mo); CPc = DFDet.cpath(Mo, 0.0)
            @test length(CPt.t) == length(CPc.t) && maximum(abs, CPt.t - CPc.t) <= 1e-12 * maximum(abs, CPc.t)
            Ft, ft = contour_eval(CPt, xs)[1:2]; Fc, fc = contour_eval(CPc, xs)[1:2]
            @test maximum(abs, Ft - Fc) < 1e-13 && maximum(abs, ft - fc) < 1e-13
        end
        @test DFDet.table_case(model(prep(trend(2))), 0.0) == -2 && DFDet.table_case(model(prep(trend(1))), -1.0) == -2
        @test DFDet.table_case(model(prep(trend(1)), :fixed, 1.0), 0.0) == -2 && DFDet.table_case(model(prep_gls(trend(1), -13.5)), 0.0) == -2
        @test DFDet.table_case(model(prep(detrend_first(trend(1)))), 0.0) == -2
        empty_caches!(); F1 = dist_cdf(trend(0), xs)
        DFDet.USE_TABLES[] = false
        try
            empty_caches!(); F2 = dist_cdf(trend(0), xs); @test maximum(abs, F1 - F2) < 1e-13
        finally
            DFDet.USE_TABLES[] = true; empty_caches!()
        end
    end
    @testset "critical values" begin
        q = dist_quantile(perron(:A, 0.5), 0.05; x0 = -4.0)
        @test abs(q - (-3.7147)) < 1e-4
        # the time reversal at c = 0: lambda and 1 - lambda give the same law
        @test abs(dist_cdf(perron(:C, 0.2), [-4.0])[1] - dist_cdf(perron(:C, 0.8), [-4.0])[1]) < 1e-12
    end
end
