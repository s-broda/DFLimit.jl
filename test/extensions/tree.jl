# Many regimes by merged blocks (src/DFDet_tree.jl, `TreeModel`): the route by which the formula along parabolas takes its
# transforms at imaginary t for every `StepModel`.
#
# 1. The transform against the two sweeps: log D_V and the coefficients of D(., t) at imaginary t, for the designs, starts and
#    c of order_n.jl and a design with trend functions of degree three.
# 2. The distribution function against the two sweeps (STEP_TREE[] = false) and against `VolModel`, also with c0 != 0; one
#    regime per observation; few long regimes (cut into several leaves); a tree that is asked for a larger |t| than built for.
using DFLimit, Test
const DDT = DFLimit.DFDet
treepath(B) = volpath(collect(1:B-1) ./ B, [exp(1.3 * sin(1.7k) + 0.6 * cos(0.37 * k * k)) for k in 1:B])
function rootcoefs(mu)
    r = length(mu); C = zeros(ComplexF64, r + 1); C[1] = 1
    for k in 1:r, m in k+1:-1:2; C[m] -= mu[k] * C[m-1]; end
    C
end
"the largest relative differences of D_V and of the coefficients over z"
function treediff(D, V, c, kw; tol = 1e-13, zs = (1e-2, 0.4, 1.5, 3.0, 7.0, 15.0, 30.0))
    M = DDT.step_model(D, V, c; kw...); T = DDT.tree_model(M, tol); W = DDT.MWork(T); W0 = DDT.MWork(M; nq = 14)
    for (l, z) in enumerate(zs); W.tau[l] = z^2; end
    DDT.tree_eval!(W, T, length(zs)); a = 0.0; b = 0.0
    for (l, z) in enumerate(zs)
        p = DDT.mgfparts(M, 0.0, complex(0.0, z^2), W0); C = rootcoefs(p[3]); Cl = W.C[:, l]
        a = max(a, abs(exp(W.lD[l] - p[2]) - 1)); b = max(b, maximum(abs.(Cl .- C) ./ abs.(C)))
    end
    a, b
end
ontree(f, on::Bool) = (s = DDT.STEP_TREE[]; DDT.STEP_TREE[] = on; DDT.empty_caches!(); try; f(); finally; DDT.STEP_TREE[] = s; DDT.empty_caches!(); end)

@testset "merged blocks: the transform" begin
    @test DDT.STEP_TREE[]
    for B in (6, 55, 400), (D, c, kw) in ((trend(0), 0.0, (;)), (trend(1), 0.0, (;)), (trend(3), -4.0, (;)), (perron(:C, 0.4871), 0.0, (;)), (perron(:C, 1 / 3), -10.0, (;)),
            (detrend_first(perron(:B, 0.4871)), 0.0, (;)), (perron(:B, 0.4871), 0.0, (; gls = -17.85)), (trend(1), -5.0, (; start = :stationary)),
            (perron(:C, 0.4871), -8.0, (; start = :stationary)), (trend(1), -200.0, (;)))
        a, b = treediff(D, treepath(B), c, kw)
        @test a < 1e-10
        @test b < 1e-10
    end
    # c by regime
    a, b = treediff(perron(:C, 0.4871), treepath(18), [(-3.0, 0.0, -10.0)[mod1(i, 3)] for i in 1:18], (;)); @test a < 1e-10 && b < 1e-10
    # beyond the |t| the tree was built for
    a, b = treediff(trend(1), treepath(55), 0.0, (;); tol = 1e-1); @test a < 1e-10 && b < 1e-10
end

@testset "merged blocks: the distribution function" begin
    for (D, x, kw) in ((trend(1), -3.8, (;)), (perron(:C, 0.4871), -5.0, (;)), (perron(:B, 0.4871), -4.0, (; gls = -17.85)), (detrend_first(perron(:B, 0.4871)), -4.3, (;))),
            (B, c, c0) in ((9, 0.0, 0.0), (300, 0.0, 0.0), (300, -10.0, 0.0), (300, -10.0, -10.0), (300, -5.0, 4.0))
        V = treepath(B); xs = collect(range(x - 3, x + 4; length = 9)); f() = (dist_cdf(D, xs, c; vol = V, c0, kw...), dist_pdf(D, xs, c; vol = V, c0, kw...))
        F1, f1 = ontree(f, true); F2, f2 = ontree(f, false)
        @test maximum(abs, F1 .- F2) < 1e-11
        @test maximum(abs, f1 .- f2) < 1e-10
        if B == 9
            s = DDT.STEP_MIN[]; DDT.STEP_MIN[] = typemax(Int); F3, _ = ontree(f, true); DDT.STEP_MIN[] = s
            @test maximum(abs, F1 .- F3) < 1e-11
        end
    end
end

@testset "many laws in one call" begin
    ys = [cumsum((1 .+ (1:150) ./ 50) .* sin.((1:150) .^ 2 .+ s)) for s in 1:12]; D = trend(1); Vs = [variance_profile(y, D; lags = 1) for y in ys]; x = collect(range(-4.0, -1.5; length = 12))
    v = [dist_cdf(D, [x[i]], 0.0; vol = Vs[i])[1] for i in 1:12]; DFLimit.DFDet.empty_caches!()
    @test maximum(abs, dist_cdf_each(D, x, 0.0; vol = Vs) .- v) < 1e-14                                      # (new laws, more than the cache holds)
    @test maximum(abs, dist_cdf_each(D, x, 0.0; vol = Vs) .- v) < 1e-14
    @test maximum(abs, dist_quantile_each(D, 0.05, 0.0; vol = Vs[1:3]) .- [dist_quantile(D, 0.05, 0.0; vol = V) for V in Vs[1:3]]) < 1e-12
    cs = -10.0:1.0:0.0; w = [dist_cdf(D, [-3.0], c)[1] for c in cs]; DFLimit.DFDet.empty_caches!()
    @test maximum(abs, dist_cdf_each(D, -3.0, cs) - w) < 1e-13
    @test dist_cdf_each([trend(0), D, D], [-2.0, -3.0, -3.5]) ≈ [dist_cdf(trend(0), [-2.0])[1]; dist_cdf(D, [-3.0, -3.5])] atol = 1e-13      # (equal laws together)
    r = dist_cdf_each(D, Ref([-3.0, -2.0]), [-5.0, 0.0]); @test r isa Vector{Vector{Float64}}
    @test r[2] ≈ dist_cdf(D, [-3.0, -2.0]) atol = 1e-13
    @test_throws ArgumentError dist_cdf_each(D, -3.0, 0.0)
    @test_throws ArgumentError dist_cdf_each(D, [-3.0, -2.0], [0.0, -1.0, -2.0])
    @test_throws ArgumentError dist_quantile_each(D, 1.5, [0.0, -1.0])
    DFLimit.DFDet.empty_caches!(); u = zeros(12); Threads.@threads for i in 1:12; u[i] = dist_cdf(D, [x[i]], 0.0; vol = Vs[i])[1]; end
    @test maximum(abs, u .- v) < 1e-14                                                                        # (tasks of the caller, each a new law)
end

@testset "one and few regimes, every start, against the route before the blocks" begin
    P = DDT.DFPar
    function by(f, new)
        old = (P.FIXTREE[], P.PSIBATCH[]); P.FIXTREE[] = new; P.PSIBATCH[] = new; DDT.empty_caches!()
        try; f(); finally; P.FIXTREE[], P.PSIBATCH[] = old; DDT.empty_caches!(); end
    end
    x = [collect(range(-8.0, 3.0; length = 60)); 0.0; 1e-3]; V3 = volpath([0.3, 0.7], [1.0, 2.0, 0.5])
    for (D, gls) in ((trend(-1), nothing), (trend(1), nothing), (trend(1), -13.5), (perron(:C, 0.3), nothing), (detrend_first(perron(:B, 0.4)), nothing)), vol in (nothing, V3),
            (c, c0, start, g0) in ((0.0, 0.0, :zero, 0.0), (-10.0, 0.0, :zero, 0.0), (-10.0, -10.0, :zero, 0.0), (-10.0, 0.0, :stationary, 0.0), (-5.0, 0.0, :fixed, 1.5), (-5.0, -4.0, :fixed, 0.7))
        start == :fixed && gls !== nothing && continue
        kw = (; c0, start, gamma0 = g0, gls, vol); f() = (dist_cdf(D, x, c; kw..., shortcuts = false), dist_pdf(D, x, c; kw..., shortcuts = false))
        F1, f1 = by(f, true); F2, f2 = by(f, false)
        @test maximum(abs, F1 .- F2) < (start == :fixed ? 1e-11 : 1e-12)
        @test maximum(abs, f1 .- f2) < 1e-9
    end
end

@testset "batches of arguments with a large fixed start against one argument at a time" begin
    # (the start's own phase turns the panels' phase positive, and may reach Filon's range on the first panel: both were wrong once)
    P = DDT.DFPar; D = DDT.Determ([0.0, 1.0], [reshape([1.0, 1.0], 2, 1)], "1 + r"); L = collect(range(-20.0, 14.0; length = 80))
    for (D, c, g0, gls) in ((D, -5.0, 2.36, -13.5), (D, -5.0, 2.43, -13.5), (D, -5.0, 2.5, -13.5), (trend(1), -5.0, 4.0, nothing), (perron(:C, 0.3), -4.0, 5.0, nothing)), sg in (1, -1)
        Q = P.parab2(D, c; start = :fixed, gamma0 = g0, gls); T = P.tabof(Q, sg); v = zeros(ComplexF64, 80); d = zeros(ComplexF64, 80)
        P.psivals!(v, d, L, zeros(Int, 80), Q, T, P.bdata(Q, sg, Val(Q.r + 1), Val(Q.r))); W = P.PWork(Q.r)
        @test maximum(i -> abs(P.psid(Q, L[i], sg, W)[1] - v[i]), 1:80) < 1e-7            # (the scatter of `psid` itself is up to 2e-9)
    end
end
