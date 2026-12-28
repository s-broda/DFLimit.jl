# The regimes by two sweeps (src/DFDet_step.jl, `StepModel`): the transform whose cost is linear in the number of regimes,
# which the regime calls take from `DFDet.STEP_MIN[]` regimes on.
#
# 1. The choice of the model: `VolModel` below the threshold, `StepModel` from it on; the seasonal statistics keep
#    `VolModel`; a fixed start takes `VolModel` at any number.
# 2. The two routes against each other at 18 and 55 regimes: the determinant at complex and real arguments (also with
#    the terminal value b_1 = 0, the form of the paper), t_*, the distribution function, the density and the 5% point,
#    for the linear trend, a break in level and slope (on and off a regime date), the statistic that detrends first, GLS
#    detrending, a stationary start, a c that changes with the regime and a c far from the unit root.  At 55 regimes
#    `VolModel` runs with a thinned estimate of t_* (`NYSTROM_M[] = 5`; its 128 nodes per regime would take 40 s a case).
# 3. Many regimes of equal variance are the engine without regimes: 240 and 661 regimes against `dist_cdf` without `vol`,
#    with a zero and a stationary start, and one regime per observation with unequal variances against its own blocks.
# 4. A regime of negligible variance does no harm on this route.
# 5. The checked computation and the classical functions take the route.
using DFLimit, Test, LinearAlgebra, Logging
const DD = DFLimit.DFDet
errmsg(f) = try; f(); ""; catch e; e isa ArgumentError ? e.msg : "other: " * sprint(showerror, e); end
rel(a, b) = abs(a - b) / abs(b)
"""f() with the regime calls on the given route (smin = `STEP_MIN[]`) and the given `NYSTROM_M[]`, both restored"""
function onroute(f, smin::Int; nys::Int = DD.NYSTROM_M[])
    s0 = DD.STEP_MIN[]; n0 = DD.NYSTROM_M[]
    DD.STEP_MIN[] = smin; DD.NYSTROM_M[] = nys
    try; f(); finally; DD.STEP_MIN[] = s0; DD.NYSTROM_M[] = n0; end
end
"""a path of B regimes of equal length with standard deviations that vary by a factor of about 40"""
roughpath(B::Int) = volpath(collect(1:B-1) ./ B, [exp(1.3 * sin(1.7k) + 0.6 * cos(0.37 * k * k)) for k in 1:B])

@testset "regimes by two sweeps: the choice of the model" begin
    D = trend(1)
    @test DD.STEP_MIN[] == 6
    @test DD.vol_args("f", D, 0.0, :zero, 0.0, nothing, roughpath(5), :auto) isa DD.VolModel
    @test DD.vol_args("f", D, 0.0, :zero, 0.0, nothing, roughpath(6), :auto) isa DD.StepModel
    @test DD.vol_args("f", D, 0.0, :zero, 0.0, nothing, roughpath(40), :auto; dense = true) isa DD.VolModel
    @test DD.vol_args("f", D, -3.0, :stationary, 0.0, nothing, roughpath(9), :auto) isa DD.StepModel
    @test DD.vol_args("f", perron(:B, 0.4), 0.0, :zero, 0.0, -17.0, roughpath(9), :auto) isa DD.StepModel
    @test DD.vol_args("f", D, 0.0, :zero, 0.0, nothing, volpath(Float64[]), :auto) === nothing
    @test occursin("fixed start", errmsg(() -> DD.vol_args("f", D, -2.0, :fixed, 1.0, nothing, roughpath(9), :auto)))
    @test DD.vol_args("f", D, -2.0, :fixed, 1.0, nothing, roughpath(9), :auto; fixed = true) isa DD.VolModel
    @test occursin("c < 0", errmsg(() -> dist_cdf(D, [-3.0], 0.0; vol = roughpath(9), start = :stationary)))
    @test onroute(() -> DD.vol_args("f", D, 0.0, :zero, 0.0, nothing, roughpath(40), :auto), typemax(Int)) isa DD.VolModel
    # the seasonal statistic with a path of many regimes: the same by its own route whatever the threshold
    V = roughpath(9); h1 = hegy_t3_cdf(trend(0), [-3.0]; vol = V)[1]
    @test onroute(() -> hegy_t3_cdf(trend(0), [-3.0]; vol = V)[1], typemax(Int)) == h1
end

@testset "regimes by two sweeps against the model with a functional per regime" begin
    cases = [("linear trend", trend(1), B -> 0.0, (;), -3.8),
             ("level and slope break off the regime dates", perron(:C, 0.4871), B -> 0.0, (;), -5.0),
             ("level and slope break on a regime date", perron(:C, 1 / 3), B -> 0.0, (;), -5.0),
             ("slope break, detrended first", detrend_first(perron(:B, 0.4871)), B -> 0.0, (;), -4.3),
             ("slope break, GLS detrended", perron(:B, 0.4871), B -> 0.0, (; gls = -17.85), -4.0),
             ("linear trend, stationary start", trend(1), B -> -5.0, (; start = :stationary), -4.3),
             ("level and slope break, c by regime", perron(:C, 0.4871), B -> [(-3.0, 0.0, -10.0)[mod1(i, 3)] for i in 1:B], (;), -5.5),
             ("level and slope break, stationary start", perron(:C, 0.4871), B -> -8.0, (; start = :stationary), -6.0),
             ("linear trend far from the unit root", trend(1), B -> -40.0, (;), -6.0)]
    for (B, which, nys) in ((18, eachindex(cases), 16), (55, (1, 2, 5, 6), 5))
        V = roughpath(B)
        for i in which
            name, D, cf, kw, x0 = cases[i]; c = cf(B); cr = c isa Real ? fill(c, B) : c
            st = get(kw, :start, :zero); gls = get(kw, :gls, nothing)
            # the transform itself
            VM = onroute(() -> DD.vol_model(D, V, cr; start = st, gls), typemax(Int); nys); M = DD.step_model(D, V, cr; start = st, gls)
            @test M isa DD.StepModel && (M.r, M.rp, M.rm) == (VM.r, VM.rp, VM.rm) && M.N < VM.N
            for (s, t) in ((0.3 + 0.0im, 1.0 + 5.0im), (-2.0 + 3.0im, 30.0 - 150.0im), (1.5 - 4.0im, -80.0 + 900.0im), (0.2 + 0.0im, -3.0 + 0.0im))
                De = DD.vol_dval(VM, s, t)
                @test rel(DD.step_dval(M, s, t), De) < 1e-9
                @test rel(DD.step_dval(M, s, t; lit = true), De) < 1e-9
            end
            ts = onroute(() -> DD.tstar(VM, 0.0)[1], typemax(Int); nys); tp, mult = DD.tstar(M, 0.0)
            @test rel(tp, ts) < 1e-10 && mult == 1
            for t in (0.4ts, 0.8ts)                                # the real axis, beyond the first zero of D_0 as well
                @test rel(DD.step_dval(M, 0.2, t), DD.vol_dval(VM, 0.2, t)) < 1e-8
            end
            # the distribution through the user's calls
            xs = collect(range(x0 - 3, x0 + 3; length = 13))
            F1, f1, q1 = onroute(typemax(Int); nys) do
                dist_cdf(D, xs, c; vol = V, kw...), dist_pdf(D, xs, c; vol = V, kw...), dist_quantile(D, 0.05, c; vol = V, x0, kw...)
            end
            F2, f2, q2 = onroute(2) do
                dist_cdf(D, xs, c; vol = V, kw...), dist_pdf(D, xs, c; vol = V, kw...), dist_quantile(D, 0.05, c; vol = V, x0, kw...)
            end
            @test maximum(abs, F1 .- F2) < 1e-11
            @test maximum(abs, f1 .- f2) < 1e-11
            @test abs(q1 - q2) < 1e-8
            @test 0 < F2[1] < F2[end] < 1 && all(diff(F2) .> 0)
        end
    end
end

@testset "regimes by two sweeps: many regimes" begin
    # equal variances: the engine without regimes
    for (D, x) in ((trend(1), -3.41), (perron(:C, 0.4), -4.2), (trend(0), -2.86))
        for B in (240, 661)
            V = volpath(collect(1:B-1) ./ B)
            @test DD.vol_args("f", D, 0.0, :zero, 0.0, nothing, V, :auto) isa DD.StepModel
            @test abs(dist_cdf(D, [x], 0.0; vol = V)[1] - dist_cdf(D, [x], 0.0)[1]) < 1e-10
            @test abs(dist_cdf(D, [x], -7.0; vol = V, start = :stationary)[1] - dist_cdf(D, [x], -7.0; start = :stationary)[1]) < 1e-10
        end
    end
    @test abs(dist_quantile(trend(1), 0.05, 0.0; vol = volpath(collect(1:660) ./ 661), x0 = -3.4) - dist_quantile(trend(1), 0.05, 0.0)) < 1e-8
    # one regime per observation with unequal variances: the path written with every regime cut in two is the same path
    om = [exp(1.3 * sin(1.7k) + 0.6 * cos(0.37 * k * k)) for k in 1:400]
    V1 = volpath(collect(1:399) ./ 400, om); V2 = volpath(collect(1:799) ./ 800, repeat(om; inner = 2))
    for (D, x) in ((trend(1), -3.6), (perron(:C, 0.4871), -5.0))
        F1 = dist_cdf(D, [x - 1, x, x + 1], 0.0; vol = V1); F2 = dist_cdf(D, [x - 1, x, x + 1], 0.0; vol = V2)
        @test maximum(abs, F1 .- F2) < 1e-11
        @test 0 < F1[1] < F1[2] < F1[3] < 1
    end
end

@testset "regimes by two sweeps: a regime of negligible variance" begin
    # (the model with a functional per regime loses the value from a ratio of standard deviations of about 1e7; here an
    # interior, a break-date and the last regime with a standard deviation of 1e-8 and of 1e-14 times its own give the
    # value of the limit 1e-6, to which the transform converges)
    om0 = [exp(1.3 * sin(1.7k) + 0.6 * cos(0.37 * k * k)) for k in 1:120]
    for (D, x) in ((trend(1), -3.6), (perron(:C, 0.4), -5.0)), pos in (37, 49, 120)
        F = map((1e-6, 1e-8, 1e-14)) do eps
            om = copy(om0); om[pos] *= eps
            @test_logs min_level = Logging.Warn dist_cdf(D, [x], 0.0; vol = volpath(collect(1:119) ./ 120, om))[1]
        end
        @test abs(F[2] - F[1]) < 1e-9 && abs(F[3] - F[1]) < 1e-9 && 0 < F[1] < 1
    end
end

@testset "regimes by two sweeps: the checked computation and the classical functions" begin
    V = roughpath(30); D = trend(1)
    F = dist_cdf(D, [-3.5], 0.0; vol = V)[1]
    @test_logs min_level = Logging.Warn (@test abs(dist_cdf(D, [-3.5], 0.0; vol = V, verified = true)[1] - F) < 1e-9)
    @test ltratio_cdf(-3.5, D; vol = V) == F
    @test abs(ltratio_icdf(F, D; vol = V) + 3.5) < 1e-7
    @test abs(ltratio_pdf(-3.5, D; vol = V) - dist_pdf(D, [-3.5], 0.0; vol = V)[1]) < 1e-14
    # the density is the derivative of the distribution function
    h = 1e-4; Fd = dist_cdf(D, [-3.5 - h, -3.5 + h], 0.0; vol = V)
    @test abs((Fd[2] - Fd[1]) / 2h - dist_pdf(D, [-3.5], 0.0; vol = V)[1]) < 1e-6
end
