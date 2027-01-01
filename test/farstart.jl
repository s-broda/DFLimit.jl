# A fixed start, near zero and far from it, against stored values computed apart from the package: P(U <= b(V)) from the joint transform of U and V in
# 32 digits (test/ref/farstart_ref.txt, written by a program that shares no code with the package).  F to 1e-9, by the method alone and by the public functions, no warning, nothing refused;
# the density against the difference quotient of F; and what the rules do: ordinary starts keep the short rule and the coarse grid.
module TestFarStart
using Test, DFLimit, Logging
const DD = DFLimit.DFDet; const P = DD.DFPar
const DS = Dict("none" => trend(-1), "mu" => trend(0), "trend" => trend(1), "quad" => trend(2), "firsttrend" => detrend_first(trend(1)), (("$m$l" => perron(m, l / 10)) for m in (:A, :B, :C), l in (1, 5, 9))...,
                "firstB5" => detrend_first(perron(:B, 0.5)))
const V3 = volpath([0.3, 0.7], [1.0, 2.0, 0.5]); const UM = P.UNRESMAX[]
function laws()
    out = Tuple{Vector{Float64},Vector{Float64},Vector{Float64},String}[]; last = ""
    for l in eachline(joinpath(@__DIR__, "ref", "farstart_ref.txt"))
        startswith(l, "#") && continue
        s = split(l); k = join(s[1:6], " "); v = parse.(Float64, s[2:8])
        k == last || (push!(out, (v[1:5], Float64[], Float64[], String(s[1]))); last = k); push!(out[end][2], v[6]); push!(out[end][3], v[7])
    end
    out
end
kws(a) = (; start = :fixed, gamma0 = a[2], c0 = a[3], vol = a[4] == 1 ? V3 : nothing, gls = a[5] == 0 ? nothing : a[5])
@testset "a fixed start against the joint transform of U and V" begin
    L = laws(); @test length(L) >= 40
    for (a, x, F, d) in L
        D = DS[d]; c = a[1]
        @testset "$d c = $c gamma0 = $(a[2]) c0 = $(a[3])" begin
            G = @test_logs min_level = Logging.Warn dist_cdf(D, x, c; kws(a)...)
            @test maximum(abs, G - F) < 1e-9
            Q = P.parab2(D, c; kws(a)...); xs = -2sqrt(max(Q.lam * abs(Q.c0), 0.0)) * sign(Q.c0); y = abs(x[2] - xs) > 0.1 ? x[2] : x[1]; h = 1e-3          # (at x* the density has a peak too narrow for the quotient)
            f = (8 * (P.pcdf(Q, y + h) - P.pcdf(Q, y - h)) - (P.pcdf(Q, y + 2h) - P.pcdf(Q, y - 2h))) / 12h
            @test abs(P.ppdf(Q, y) / f - 1) < 1e-6 && Q.neng == 0
            p = F[2]; @test abs(dist_quantile(D, p, c; kws(a)...) - x[2]) < 1e-7 * max(1, abs(x[2]))
        end
    end
end
@testset "the rules of a fixed start" begin
    # near zero the rule in y keeps its 64 half periods and the grid its panels; further out both grow with the start; without one nothing changes
    a = P.parab2(trend(-1), -5.0; start = :fixed, gamma0 = 1.0); b = P.parab2(trend(-1), -10.0; start = :fixed, gamma0 = 50.0)
    @test a.nh == P.NHALF && a.gmax == a.gsub && b.nh > a.nh && b.gmax > b.gsub
    @test P.parab2(trend(0), -400.0).nh == P.NHALF && P.parab2(trend(0), -400.0).gmax == 1
end
@testset "a fixed start where the guard trips: no value, and a warning" begin
    # far above the unit root with a large start the exponentials leave double precision (at c = 1 and gamma0 = 50, whose table was left unresolved, there is a value now); the old engines return values far off there, so that none is taken from them
    DD.empty_caches!()
    F = @test_logs (:warn, r"NaN is returned") match_mode = :any dist_cdf(trend(-1), [26.0], 2.26; start = :fixed, gamma0 = 34.9)
    @test isnan(F[1])
    # (at c = 0.5 and gamma0 = 40 the start's factor overflowed in the sums node after node, and no longer does; the value from a grid five times as fine)
    F = @test_logs min_level = Logging.Warn dist_cdf(trend(-1), [26.0], 0.5; start = :fixed, gamma0 = 40.0)
    @test abs(F[1] - 0.43734164136) < 1e-10
    DD.empty_caches!()
    F = @test_logs (:warn, r"with regimes.*NaN is returned") match_mode = :any try
        P.UNRESMAX[] = -1.0; dist_cdf(trend(0), [-2.0], -5.0; start = :fixed, gamma0 = 1.0, vol = V3)
    finally
        P.UNRESMAX[] = UM
    end
    @test isnan(F[1]); DD.empty_caches!()
end
end
