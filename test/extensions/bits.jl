# A value does not depend on the calls made before it, on the other arguments of the call, or on the threads: identical bits.
module TestBits
using Test, DFLimit, Random
const DD = DFLimit.DFDet
HANDED = [(perron(:A, 0.5), 2.24122760853715, 0.0, -29.763603626194765, 9), (trend(1), 2.37043878312494, -5.041822123701316, -18.87402008355023, 9), (trend(-1), 1.462865372585596, -9.348822308441232, 14.214510700850457, 9)]
V3 = volpath([0.3, 0.7], [1.0, 2.0, 0.5]); V40 = volpath(collect(1:39) ./ 40, [1 + 0.5sin(k) for k in 1:40])
LAWS = [(trend(-1), 0.0, (;)), (trend(0), -10.0, (;)), (trend(1), 0.0, (;)), (perron(:C, 0.3), -5.0, (;)), (trend(1), -7.0, (; gls = -13.5)), (trend(0), -8.0, (; start = :stationary)),
        (trend(1), -4.0, (; start = :fixed, gamma0 = 2.0)), (trend(0), -10.0, (; c0 = -10.0)), (trend(1), -20.0, (; c0 = -5.0)), (trend(1), 0.0, (; vol = V3)), (trend(0), -10.0, (; vol = V3, c0 = -10.0)),
        (trend(0), -5.0, (; vol = V40)), (trend(-1), 2.0, (;)), (trend(0), -3.0, (; start = :fixed, gamma0 = 1.5, vol = V3))]
vals(D, c, kw, x, p) = ([dist_cdf(D, [y], c; kw...)[1] for y in x], [dist_pdf(D, [y], c; kw...)[1] for y in x], [dist_quantile(D, y, c; kw...) for y in p])
@testset "the same bits whatever was computed before, and on any number of threads" begin
    rng = MersenneTwister(1); x = [-3.41, -1.2, -0.05, 0.7, 2.3]; ps = [0.05, 0.6]
    for (k, (D, c, kw)) in enumerate(LAWS)
        DD.empty_caches!(); r = vals(D, c, kw, x, ps)
        alone = [(DD.empty_caches!(); dist_cdf(D, [y], c; kw...)[1]) for y in x]                                # (each from a fresh cache)
        DD.empty_caches!(); for y in shuffle(rng, [range(-9.0, 5.0; length = 190); 10.0 .^ range(-3, 1.5; length = 5); -(10.0 .^ range(-3, 1.5; length = 5))]); rand(rng, Bool) ? dist_cdf(D, [y], c; kw...) : dist_pdf(D, [y], c; kw...); end
        after = vals(D, c, kw, x, ps)
        DD.empty_caches!(); vec = dist_cdf(D, shuffle(rng, collect(range(-9.0, 5.0; length = 90))), c; kw...); after2 = vals(D, c, kw, x, ps)
        for y in (-2.345, 0.01, 25.0)                                                                     # (another argument first)
            DD.empty_caches!(); dist_cdf(D, [y], c; kw...); @test (k, y, vals(D, c, kw, x, ps)) == (k, y, r)
        end
        DD.empty_caches!(); w = Vector{Any}(undef, 8); Threads.@threads for i in 1:8; w[i] = isodd(i) ? vals(D, c, kw, x, ps) : vals(D, c, kw, reverse(x), reverse(ps)); end
        @test (k, alone) == (k, r[1])
        @test (k, after) == (k, r)
        @test (k, after2) == (k, r)
        @test all(i -> w[i] == (isodd(i) ? r : reverse.(r)), 1:8)
        DD.empty_caches!(); @test vals(D, c, kw, x, ps) == r
    end
    for (D, c) in ((trend(0), 0.0), (trend(1), -10.0), (trend(-1), -3.0), (trend(1), 0.0))                                  # (a path of one regime is no path)
        DD.empty_caches!(); a = vals(D, c, (;), x, ps); DD.empty_caches!(); @test vals(D, c, (; vol = volpath(Float64[], [2.0])), x, ps) == a
    end
end
# laws of which some values are handed on by the guard: whether one is depends on what the value reads, not on what was asked before
@testset "a value handed on by the guard first" begin
    n = 0; P = DD.DFPar; y = collect(range(-9.0, 3.0; length = 8))
    quiet(f) = Base.CoreLogging.with_logger(f, Base.CoreLogging.NullLogger())
    for (D, c, c0, g, m) in ((perron(:A, 0.5), 3.2861705049872398, 13.299029264599085, -29.609855579017719, 450), HANDED...), short in (true, false)
        x = collect(range(5.0, 7.0; length = m)); kw = (; c0, start = :fixed, gamma0 = g, shortcuts = short); a, b, d, e, h, k = quiet() do
            DD.empty_caches!(); a = dist_cdf(D, x, c; kw...); DD.empty_caches!(); fr = [(DD.empty_caches!(); dist_cdf(D, [z], c; kw...)[1]) for z in y]; fd = [(DD.empty_caches!(); dist_pdf(D, [z], c; kw...)[1]) for z in y[2:3:end]]
            DD.empty_caches!(); for z in (-6.0, -20.0, 0.05, 30.0); dist_cdf(D, [z], c; kw...); end
            a, dist_cdf(D, x, c; kw...), fr, dist_cdf(D, y, c; kw...), fd, dist_pdf(D, y[2:3:end], c; kw...)
        end
        @test isequal(a, b); @test isequal(d, e); @test isequal(h, k)
        Q = P.parab2(D, c; c0, start = :fixed, gamma0 = g); quiet(() -> P.pcdf(Q, y)); 0 < Q.neng < 8 && (n += 1)
    end
    @test n >= 4                                     # (the laws do hand on some of their values, and not all)
end
if isdefined(DD, :dist_cdf_each)
    @testset "many laws in one call: the bits of the single calls" begin
        cs = collect(range(-30.0, 0.0; length = 20)); x = -2.86; DD.empty_caches!(); a = [dist_cdf(trend(0), [x], c)[1] for c in cs]; DD.empty_caches!(); b = DD.dist_cdf_each(trend(0), x, cs)
        @test a == b
    end
end
@testset "an argument alone and in a batch of sixteen" begin
    P = DD.DFPar
    if isdefined(P, :psivals!)
        rng = MersenneTwister(3)
        for (D, c, kw) in ((perron(:C, 0.3), -20.0, (; c0 = -3.0)), (trend(-1), -32.0, (; c0 = -3.12)), (trend(1), 0.0, (;)), (trend(0), -8.0, (; start = :fixed, gamma0 = 3.0)), (trend(1), -5.0, (; c0 = -9.0, vol = V3)))
            Q = P.parab2(D, c; kw...)
            for sg in (1, -1)
                T = P.tabof(Q, sg); T.turn && continue
                T.bd === nothing && (T.bd = P.bdata(Q, sg, Val(Q.r + 1), Val(Q.r)))
                L = sort!(-5 .+ 17 .* rand(rng, 75)); g = zeros(Int, 75); v = zeros(ComplexF64, 75); d = zero(v); P.psivals!(v, d, L, g, Q, T, T.bd); a = zeros(ComplexF64, 1); b = zero(a); W = P.PWork(Q.r)
                @test all(i -> (P.psivals!(a, b, L[i:i], [0], Q, T, T.bd); a[1] == v[i] && b[1] == d[i]), 1:75)
                @test maximum(abs(P.psid(Q, L[i], sg, W)[1] - v[i]) for i in 1:75) < 1e-12
            end
        end
    end
end
end
