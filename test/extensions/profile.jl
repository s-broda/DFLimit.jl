# `variance_profile`: the variance profile estimated from a series, one regime per observation (src/DFDet_step.jl).
#
# 1. A series with a known answer: increments that sum to zero about their mean are their own residuals.
# 2. The profile against a hand computation of the rule, without and with lagged differences (k = 0, 2), for a linear
#    trend and for a break in level and slope (the impulse fits the observation after the break; its squared residual is
#    that of the next observation; the first k + 1 take the mean of the first k + 1 residuals of the autoregression).
# 3. residuals = :level against a hand computation; what the profile does not depend on; the arguments.
# 4. The Treasury bill rate of the paper's illustration (test/ref/tb3ms.txt, 681 observations, 19 lags): the profile and
#    the p-values of the four statistics at it (computed by this code in November 2026 and quoted in the paper), through
#    the regime calls, which take the transform by two sweeps for a path of 681 regimes.
using DFLimit, Test, LinearAlgebra
const DD = DFLimit.DFDet
errmsg(f) = try; f(); ""; catch e; e isa ArgumentError ? e.msg : "other: " * sprint(showerror, e); end
"""the standard deviations of a path as `volpath` scales them: the integral of the variance is one"""
scaled(e2) = sqrt.(e2 ./ (sum(e2) / length(e2)))
"""the rule by hand: X the trend functions at t = 1..n (columns), jump the observation that follows a jump of d (0: none)"""
function byhand(y, X, k, jump)
    n = length(y); dy = diff(y); dX = X[2:end, :] .- X[1:end-1, :]
    dX = dX[:, [any(!=(0), dX[:, j]) for j in axes(dX, 2)]]
    u = dy - dX * (dX \ dy)                                    # u[i] belongs to t = i + 1
    e2 = zeros(n)
    if k == 0
        e2[2:n] = u .^ 2
    else
        Z = [u[i-j] for i in k+1:n-1, j in 1:k]; v = u[k+1:n-1]
        e2[k+2:n] = (v - Z * (Z \ v)) .^ 2
    end
    jump > 0 && (e2[jump] = e2[jump+1])
    e2[1:k+1] .= sum(e2[k+2:2k+2]) / (k + 1)
    e2
end

@testset "variance_profile: a known answer" begin
    n = 30; s = [(-1.0)^t * (1 + t / 10) for t in 2:n]; s .-= sum(s) / length(s)          # increments about their mean
    y = cumsum(vcat(2.0, 0.3 .+ s))
    V = variance_profile(y, trend(1))
    @test V isa VolPath && length(V.om) == n && V.lam ≈ collect(0:n) ./ n
    @test V.om ≈ scaled(vcat(s[1]^2, s .^ 2)) rtol = 1e-10
    @test sum(V.om .^ 2) / n ≈ 1
    @test variance_profile(y, trend(0)).om ≈ scaled(vcat((0.3 + s[1])^2, (0.3 .+ s) .^ 2)) rtol = 1e-10      # (an intercept alone: the differences themselves)
    @test variance_profile(y, trend(-1)).om ≈ variance_profile(y, trend(0)).om
end

@testset "variance_profile: the rule by hand" begin
    n = 50; t = collect(1.0:n); lam = 0.4; T1 = 20
    y = cumsum([sin(3.1k) + 0.4 * cos(0.7 * k * k) + 0.02k for k in 1:n]); y[T1+1:end] .+= 5.0     # a level shift after observation 20
    Xt = hcat(ones(n), t ./ n); Xc = hcat(ones(n), t ./ n, Float64.(t .> T1), max.(t ./ n .- lam, 0.0))
    for k in (0, 2)
        @test variance_profile(y, trend(1); lags = k).om ≈ scaled(byhand(y, Xt, k, 0)) rtol = 1e-9
        Vc = variance_profile(y, perron(:C, lam); lags = k)
        @test Vc.om ≈ scaled(byhand(y, Xc, k, T1 + 1)) rtol = 1e-9
        @test Vc.om[T1+1] == Vc.om[T1+2]                       # the observation after the break takes the next one's
        @test all(Vc.om[1:k+1] .== Vc.om[1])
        @test variance_profile(y, perron(:A, lam); lags = k).om[T1+1] == variance_profile(y, perron(:A, lam); lags = k).om[T1+2]
        # the size of the shift does not matter (the impulse fits it), nor do a level, a scale or a trend added to the series
        y2 = copy(y); y2[T1+1:end] .-= 17.0
        @test variance_profile(y2, perron(:C, lam); lags = k).om ≈ Vc.om rtol = 1e-8
        @test variance_profile(3 .* y .+ 7 .+ 0.5 .* t, perron(:C, lam); lags = k).om ≈ Vc.om rtol = 1e-8
        # the statistic that detrends first has the trend functions of its design
        @test variance_profile(y, detrend_first(perron(:B, lam)); lags = k).om == variance_profile(y, perron(:B, lam); lags = k).om
    end
    # residuals = :level: the one-step regression with the lagged level, an impulse after the break and k lagged differences
    k = 2; rows = k+2:n
    Z = hcat(Xc[rows, :], Float64.(rows .== T1 + 1), y[rows .- 1], [y[r-j] - y[r-j-1] for r in rows, j in 1:k]); dy = [y[r] - y[r-1] for r in rows]
    e2 = zeros(n); e2[rows] = (dy - Z * (Z \ dy)) .^ 2; e2[T1+1] = e2[T1+2]; e2[1:k+1] .= sum(e2[k+2:2k+2]) / (k + 1)
    VL = variance_profile(y, perron(:C, lam); lags = k, residuals = :level)
    @test VL.om ≈ scaled(e2) rtol = 1e-8
    @test maximum(abs, VL.om .- variance_profile(y, perron(:C, lam); lags = k).om) > 1e-3
end

@testset "variance_profile: arguments" begin
    y = cumsum([sin(3.1k) + 0.4 * cos(0.7 * k * k) for k in 1:60])
    @test occursin(":null", errmsg(() -> variance_profile(y, trend(1); residuals = :ols)))
    @test occursin("negative", errmsg(() -> variance_profile(y, trend(1); lags = -1)))
    @test occursin("finite", errmsg(() -> variance_profile(vcat(y, NaN), trend(1))))
    @test occursin("too few", errmsg(() -> variance_profile(y[1:12], trend(1); lags = 4)))
    @test occursin("zero", errmsg(() -> variance_profile(collect(1.0:40.0), trend(1))))               # a series without noise
    @test variance_profile(Float32.(y), trend(1); lags = 1) isa VolPath
    @test variance_profile(round.(Int, 100 .* y), trend(1); lags = 1) isa VolPath
end

@testset "variance_profile: the Treasury bill rate of the paper's illustration" begin
    y = [parse(Float64, l) for l in eachline(joinpath(@__DIR__, "..", "ref", "tb3ms.txt")) if !startswith(l, "#") && !isempty(strip(l))]
    n = length(y); lam = 342 / 681; k = 19; cbar = -17.786784140969
    @test n == 681 && y[1] == 1.47 && y[end] == 3.0
    # statistic, design, GLS, p-value at the profile (residuals = :null), 5% point, p-value with residuals = :level
    cases = [(-2.499932750929, trend(1), nothing, 0.3923450517, -3.86927356, 0.3966617779),
             (-5.263227741431, perron(:C, lam), nothing, 0.2174982635, -6.67741169, 0.2028635445),
             (-4.821229928648, detrend_first(perron(:B, lam)), nothing, 0.0214146390, -4.38783748, 0.0217446875),
             (-4.526852214234, perron(:B, lam), cbar, 0.0192581862, -4.04902412, 0.0197593149)]
    for (tau, D, gls, p, q, pl) in cases
        kw = gls === nothing ? (;) : (; gls)
        V = variance_profile(y, D; lags = k)
        @test length(V.om) == n && DD.vol_args("f", D, 0.0, :zero, 0.0, gls, V, :auto) isa DD.StepModel
        @test abs(dist_cdf(D, [tau], 0.0; vol = V, kw...)[1] - p) < 1e-7
        @test abs(dist_quantile(D, 0.05, 0.0; vol = V, x0 = -4.0, kw...) - q) < 1e-6
        @test abs(dist_cdf(D, [tau], 0.0; vol = variance_profile(y, D; lags = k, residuals = :level), kw...)[1] - pl) < 1e-7
        e2 = V.om .^ 2
        @test 0.48 < sum(e2[343:378]) / sum(e2) < 0.52          # the 36 months from October 1979 carry half the variance
    end
    Vc = variance_profile(y, perron(:C, lam); lags = k)
    @test Vc.om[343] == Vc.om[344] && all(Vc.om[1:20] .== Vc.om[1])
    @test abs(variance_profile(y, trend(1); lags = k).om[343] - 2.572141545798) < 1e-9
end
