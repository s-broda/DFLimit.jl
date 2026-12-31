# The two shortcuts (DFLimit.shortcuts!): the fixed coefficients of the three classical laws and the fit of F and f in q, against the extended-precision values
# and against the method.
using DFLimit, Test, Random
const SC0 = DFLimit.DFDet.DFPar.SHORTCUTS[]; DFLimit.shortcuts!(true)
const SCR = joinpath(@__DIR__, "..", "ref")
@testset "the classical laws by fixed coefficients" begin
    for (nm, D) in (("DK", trend(-1)), ("DU", trend(0)), ("DT", trend(1)))
        # (q < 0: F(q), q > 0: 1 - F(q), from dev/classical/generate.jl, 110 bits)
        r = [split(l) for l in eachline(joinpath(SCR, "classical_$nm.txt"))]; q = parse.(Float64, first.(r)); v = [parse(BigFloat, x[2]) for x in r]
        DFLimit.DFDet.empty_caches!(); F = dist_cdf(D, q, 0.0; shortcuts = true); @test isempty(DFLimit.DFDet.LAWS)      # (no table is built)
        @test maximum(abs(q[i] < 0 ? F[i] - v[i] : 1 - F[i] - v[i]) for i in eachindex(q)) < 1e-15
        @test maximum(abs(F[i] / v[i] - 1) for i in eachindex(q) if q[i] < 0) < 2e-14                                     # (relative, down to 1e-20)
        G = dist_cdf(D, q, 0.0; shortcuts = false); @test !isempty(DFLimit.DFDet.LAWS); @test maximum(abs, F .- G) < 1e-13
        x = sort(vcat(q, randn(MersenneTwister(1), 500) .* 3 .- 1.5)); g = dist_pdf(D, x, 0.0; shortcuts = false); f = dist_pdf(D, x, 0.0); @test maximum(abs, f .- g) < 2e-11
        @test all(>=(0), f) && issorted(dist_cdf(D, collect(-45.0:0.001:45.0), 0.0))
        @test dist_cdf(D, [-Inf, Inf, -1e300, 1e300, NaN], 0.0)[1:4] == [0.0, 1.0, 0.0, 1.0] && isnan(dist_cdf(D, [NaN], 0.0)[1]) && dist_pdf(D, [-Inf, Inf], 0.0) == [0.0, 0.0]
        @test maximum(abs, dist_cdf(D, x, 0.0) .- [dist_cdf(D, [y], 0.0)[1] for y in x]) < 1e-15                                                # (a vector: the scalar calls)
        p = [1e-10, 1e-8, 1e-5, 0.001, 0.01, 0.05, 0.1, 0.5, 0.9, 0.99, 0.9999, 1 - 1e-7, 1 - 1e-10]; z = dist_quantile(D, p, 0.0)
        for i in eachindex(p); w = dist_cdf(D, [z[i]], 0.0)[1] - p[i]; @test abs(w) <= 1e-10 * dist_pdf(D, [z[i]], 0.0)[1] + 4e-16; end
        dq = abs.(z[3:end-3] .- dist_quantile(D, p[3:end-3], 0.0; shortcuts = false)); @test all((dq .<= 1e-9) .| (dq .* dist_pdf(D, z[3:end-3], 0.0) .<= 1e-12))      # (in q, or in F where the density is small)
        @test maximum(abs, dist_cdf_each(D, x, 0.0) .- dist_cdf(D, x, 0.0)) < 1e-15 && maximum(abs, dist_quantile_each(D, p, 0.0) .- z) < 1e-12
        cas = nm; @test ltratio_cdf(-2.0, cas) == dist_cdf(D, [-2.0], 0.0)[1]; @test ltratio_icdf([0.01, 0.05], cas) == dist_quantile(D, [0.01, 0.05], 0.0)
        # (only these: any parameter leads to the method)
        for kw in ((; c0 = 1e-9), (; start = :fixed, gamma0 = 1e-9), (; vol = volpath([0.5], [1.0, 1.0])), (; gls = -7.0)); @test DFLimit.DFDet.par_classic(D, 0.0, get(kw, :c0, 0.0), get(kw, :start, :zero), get(kw, :gls, nothing), get(kw, :vol, nothing)) === nothing; end
        @test DFLimit.DFDet.par_classic(D, -1e-9, 0.0, :zero, nothing, nothing) === nothing
    end
    @test DFLimit.DFDet.par_classic(perron(:B, 0.5), 0.0, 0.0, :zero, nothing, nothing) === nothing
end
@testset "F and f of one law by polynomials in q for many arguments" begin
    x = [collect(range(-9.0, 5.0; length = 3000)); NaN; Inf; -Inf; -2.0; -60.0]
    for (D, c, kw) in ((trend(1), -10.0, (;)), (perron(:C, 0.3), -20.0, (;)), (perron(:A, 0.5), 0.0, (;)), (trend(1), 0.0, (; c0 = 5.0)), (trend(0), -5.0, (; c0 = -5.0)), (trend(1), -5.0, (; start = :fixed, gamma0 = 1.0)),
                       (trend(-1), 1.0, (; c0 = 2.0)), (trend(1), 0.0, (; gls = -13.5)), (trend(1), 0.0, (; vol = volpath([0.4], [1.0, 3.0]))))
        G = dist_cdf(D, x, c; kw..., shortcuts = false); g = dist_pdf(D, x, c; kw..., shortcuts = false); DFLimit.DFDet.empty_caches!()
        F = dist_cdf(D, x, c; kw..., shortcuts = true); f = dist_pdf(D, x, c; kw..., shortcuts = true); ok = isfinite.(g)
        @test isnan(F[3001]) && F[3002] == 1 && F[3003] == 0; @test maximum(abs, filter(isfinite, F .- G)) < 2e-12; @test isfinite.(f) == ok; @test maximum(abs, (f .- g)[ok]) < 2e-11
        @test isequal(F, dist_cdf(D, x, c; kw..., shortcuts = true))
        u = x[1:50:3000]; dist_cdf(D, x, c; kw...); @test maximum(abs, dist_cdf(D, u, c; kw...) .- [dist_cdf(D, [y], c; kw...)[1] for y in u]) < 1e-14                            # (few arguments a panel: the method, also after a fit)
        p = collect(range(0.001, 0.999; length = 60)); a = dist_quantile(D, p, c; kw..., shortcuts = true); b = dist_quantile(D, p, c; kw..., shortcuts = false); dq = abs.(a .- b); @test all((dq .<= 1e-9) .| (dq .* dist_pdf(D, b, c; kw...) .<= 2e-12))
    end
    @test DFLimit.shortcuts!(false) == false; a = dist_cdf(trend(0), [-2.86], 0.0); @test DFLimit.shortcuts!(true); @test a == dist_cdf(trend(0), [-2.86], 0.0; shortcuts = false)
end
DFLimit.shortcuts!(SC0)
