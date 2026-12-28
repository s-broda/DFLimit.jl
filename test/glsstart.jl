# GLS detrending with the stationary start (src/DFDet.jl, `model_gls_stat`): the values of the prototype of the note on GLS
# detrending when the start does not vanish in the limit (dev/gls-start/glsstart.jl, which builds the matrices in another
# form and finds t_* by a scan; dev/gls-start/compare.jl prints them), the functions of the same pair against one another,
# and the refusals.
using DFLimit, Test, Logging
const GS = DFLimit.DFDet
const RONLY = GS.Determ([0.0, 1.0], [reshape([0.0, 1.0], 2, 1)], "d = r")
const RBREAK = GS.Determ([0.0, 0.5, 1.0], [[0.0 0.0; 1.0 0.0], [0.0 -0.5; 1.0 1.0]], "d = (r, (r - 1/2)+)")
const COSR = fdesign(r -> [cos(2r), r], Float64[])                 # cos(2r) is one at the origin
const BENT = GS.Determ([0.0, 0.4, 1.0], [reshape([1.0, 1.0], 2, 1), reshape([2.2, -2.0], 2, 1)], "1 + r, bent at 0.4")
const EARLY = GS.Determ([0.0, 0.5, 1.0], [[1.0 0.0; 0.0 1.0], [0.0 0.0; 0.0 1.0]], "a level before the break, a trend")
errgs(f) = try; f(); ""; catch e; e isa ArgumentError ? e.msg : "other: " * sprint(showerror, e); end

@testset "GLS detrending with a stationary start" begin
    # (the constant in the span; every function zero at the origin, a numerator of rank two; a function that is one at the
    # origin where the span has no constant)
    # design, cbar, x (the 5% point of the zero start at c = 0, or -2.5), P(tau <= x) at c = -5, -10, -20, and t_* there
    ref = (
        (trend(0), -7.0, -1.9408732523383097, (0.1859175237474843, 0.4301123718373890, 0.7622651957051590), (4.9525489436143, 9.7094275187809, 19.601081135923)),
        (trend(1), -13.5, -2.845630826159971, (0.0997416565865206, 0.2418967865077876, 0.6883665772492712), (18.789841599547, 35.054009952775, 72.750429858201)),
        (perron(:B, 0.4), -13.5, -3.4238051009237864, (0.0773070399768973, 0.1606266409186042, 0.5232943368844596), (41.522808065437, 70.201296936461, 144.12996300741)),
        (perron(:C, 0.6), -13.5, -3.3753399882417665, (0.0773590449303688, 0.1599563673820547, 0.5112389036129884), (30.425663396408, 51.428685713716, 105.21467252487)),
        (RONLY, -13.5, -2.845630826159971, (0.1278077480040656, 0.3365841443453568, 0.8711927792484305), (20.667927536162, 60.861953438661, 212.98922708168)),
        (RONLY, -2.0, -2.5, (0.2147156343942251, 0.4850495823407058, 0.9268488983543584), (17.2568903549, 45.009840502476, 106.5467950627)),
        (RBREAK, -13.5, -2.5, (0.4936077510809707, 0.7503646548605802, 0.9894430983087851), (28.451393690637, 70.976212457632, 224.43421231919)),
        (RBREAK, -2.0, -2.5, (0.3766312551187024, 0.6138373642996214, 0.9456710372684741), (25.110014814477, 59.972849540297, 135.30892450571)),
        (COSR, -13.5, -2.5, (0.1863410257760621, 0.3844622138288172, 0.7860958997893082), (14.210677039536, 25.16976830138, 50.156384794718)),
        (BENT, -7.0, -2.5, (0.0535436917765158, 0.1740016446821006, 0.5384992270604662), (5.0483987893806, 9.5256966681929, 18.974780917433)))
    @testset "the prototype's values, $(D.name)" for (D, cb, x, Fs, ts) in ref
        x == -2.5 || D === RONLY || @test abs(dist_quantile(D, 0.05, 0.0; gls = cb) - x) < 1e-9
        two = D === RONLY || D === RBREAK
        for (c, F, t) in zip((-5.0, -10.0, -20.0), Fs, ts)
            @test abs(dist_cdf(D, [x], c; gls = cb, start = :stationary)[1] - F) < 1e-10            # the formula along parabolas
            # (the inversion on paths, by its rule; at cbar = -2 its vertical line warns)
            Fo = with_logger(() -> GS.dist_cdf_old(D, [x], c; gls = cb, start = :stationary)[1], NullLogger())
            @test abs(Fo - F) < 1e-9
            @test ltratio_cdf(x, D, c; gls = cb, start = :stationary) == dist_cdf(D, [x], c; gls = cb, start = :stationary)[1]
            Mo = GS.startmodel(D, c, :stationary, 0.0, cb)
            @test (Mo.r, Mo.rp, Mo.rm) == (two ? (2, 1, 1) : (1, 1, 0))
            t1, mult = GS.tstar(Mo, c)
            @test abs(t1 / t - 1) < 1e-10 && mult == 1
        end
    end
    @testset "the law" begin
        for (D, cb) in ((trend(0), -7.0), (perron(:C, 0.6), -13.5), (RONLY, -13.5), (COSR, -13.5)), c in (-5.0, -20.0)
            kw = (; gls = cb, start = :stationary)
            q = dist_quantile(D, 0.05, c; kw...)
            @test abs(dist_cdf(D, [q], c; kw...)[1] - 0.05) < 1e-10
            @test abs(ltratio_icdf(0.05, D, c; kw...) - q) < 1e-9
            # the density integrates to the distribution function (Simpson's rule), the whole of it to one, and its moments are
            # those of `dist_moments`
            m = dist_moments(D, c; p = 2, kw...)[1]; sd = sqrt(m[2] - m[1]^2)
            z = collect(range(m[1] - 12sd, m[1] + 12sd; length = 1201)); h = z[2] - z[1]
            f = dist_pdf(D, z, c; kw...); w = [h / 3 * (k in (1, 1201) ? 1 : iseven(k) ? 4 : 2) for k in 1:1201]
            @test abs(sum(w .* f) - 1) < 1e-8
            @test abs(sum(w .* z .* f) - m[1]) < 1e-7 * sd && abs(sum(w .* z .^ 2 .* f) - m[2]) < 1e-7 * m[2]
            F = dist_cdf(D, [z[501], z[701]], c; kw...)
            w2 = [h / 3 * (k in (501, 701) ? 1 : iseven(k) ? 2 * 2 : 2) for k in 501:701]
            @test abs(sum(w2 .* f[501:701]) - (F[2] - F[1])) < 1e-8
        end
        # a jump in the level drops out of the GLS limit; the law depends on the span only
        xs = [-3.0, -2.0, -1.0, 0.5]; kw = (; gls = -13.5, start = :stationary)
        F = dist_cdf(trend(1), xs, -10.0; kw...)
        @test maximum(abs, dist_cdf(perron(:A, 0.4), xs, -10.0; kw...) - F) < 1e-10
        @test maximum(abs, dist_cdf(ltrend(1), xs, -10.0; kw...) - F) < 1e-10
        # any spanning functions: (1 + r, r) is (1, r), and (cos 2r - r, 2r) is (cos 2r, r)
        @test maximum(abs, dist_cdf(GS.Determ([0.0, 1.0], [[1.0 0.0; 1.0 1.0]], "(1 + r, r)"), xs, -10.0; kw...) - F) < 1e-10
        @test maximum(abs, dist_cdf(fdesign(r -> [cos(2r) - r, 2r], Float64[]), xs, -10.0; kw...) - dist_cdf(COSR, xs, -10.0; kw...)) < 1e-9
        # c0 > 0: the density has its infinite point -sqrt(2 c0) for a numerator of rank one only
        for (D, inf1) in ((trend(1), true), (COSR, true), (RONLY, false))
            xt = -2.0
            @test isinf(dist_pdf(D, [xt], -10.0; c0 = 2.0, kw...)[1]) == inf1
            @test maximum(abs, dist_cdf(D, [xt - 0.5, xt, xt + 0.5], -10.0; c0 = 2.0, kw...) - GS.dist_cdf_old(D, [xt - 0.5, xt, xt + 0.5], -10.0; c0 = 2.0, kw...)) < 1e-7
        end
        # how a design meets the start
        @test [GS.gls_origin(D)[1] for D in (trend(0), perron(:C, 0.6), COSR, BENT, RONLY, RBREAK, trend(-1), EARLY)] ==
              [:absorbed, :absorbed, :absorbed, :absorbed, :none, :none, :none, :underived]
        # without trend functions there is nothing to detrend
        @test maximum(abs, dist_cdf(trend(-1), xs, -10.0; kw...) - dist_cdf(trend(-1), xs, -10.0; start = :stationary)) < 1e-10
        # near the unit root the law tends to that of the zero start at c = 0 (the start is a level there)
        @test maximum(abs, dist_cdf(trend(1), xs, -1e-3; kw...) - dist_cdf(trend(1), xs, 0.0; gls = -13.5)) < 1e-4
        # verified = true: the checked inversion on paths agrees
        @test (@test_logs min_level = Logging.Warn dist_cdf(trend(1), xs, -10.0; verified = true, kw...)) == F
    end
    @testset "the functions of the same pair" begin
        D = perron(:B, 0.4); c = -10.0; kw = (; gls = -13.5, start = :stationary); ys = [-20.0, -10.0, -3.0]
        C = GS.coef_cdf(D, ys, c; kw...)
        @test maximum(abs, C - [dist_cdf(D, [0.0], c; c0 = y, kw...)[1] for y in ys]) < 1e-9       # {U <= y V}
        @test maximum(abs, C - [lin_cdf(D, [0.0], y, c; kw...)[1] for y in ys]) < 1e-9
        @test maximum(abs, C - mza_cdf(D, ys, c; kw...)) == 0
        @test maximum(abs, coef_cdf(ys, D, c; kw...) - C) < 1e-12
        q = mza_quantile(D, 0.05, c; kw...); @test abs(mza_cdf(D, [q], c; kw...)[1] - 0.05) < 1e-8
        q = msb_quantile(D, 0.05, c; kw...); @test abs(msb_cdf(D, [q], c; kw...)[1] - 0.05) < 1e-8
        @test abs(msb_cdf(D, [q], c; kw...)[1] - v_cdf(D, [q^2], c; kw...)[1]) < 1e-14
    end
    @testset "the refusals" begin
        x = [-2.0]; level = GS.Determ([0.0, 0.5, 1.0], [fill(1.0, 1, 1), fill(0.0, 1, 1)], "a level before the break")
        for D in (level, EARLY), f in (() -> dist_cdf(D, x, -5.0; gls = -13.5, start = :stationary), () -> GS.coef_cdf(D, x, -5.0; gls = -13.5, start = :stationary),
                                      () -> dist_cdf(D, x, -5.0; gls = -13.5, start = :fixed, gamma0 = 1.0))
            m = errgs(f)
            @test occursin("but not for a level that is present only before a break", m) && occursin("$(D.name) is such a design", m)
        end
        V = volpath([0.5], [1.0, 2.0])
        @test occursin("but not for a level that is present only before a break", errgs(() -> dist_cdf(EARLY, x, -5.0; gls = -13.5, start = :stationary, vol = V)))
        for f in (() -> pt_cdf(trend(1), [4.0], -13.5, -5.0; start = :stationary), () -> pt_pdf(trend(1), [4.0], -13.5, -5.0; start = :stationary),
                  () -> pt_quantile(trend(1), 0.05, -13.5; start = :stationary), () -> pt_power(trend(1), -13.5, -5.0; start = :fixed, gamma0 = 1.0),
                  () -> pt_envelope(trend(1), [-5.0]; start = :stationary), () -> power_envelope(-5.0, perron(:B, 0.5); start = :stationary))
            @test occursin("the point-optimal statistic is implemented for the zero start only", errgs(f))
        end
        @test pt_cdf(trend(1), [4.0], -13.5, -5.0; start = :zero) == pt_cdf(trend(1), [4.0], -13.5, -5.0)
        @test occursin("needs c < 0", errgs(() -> dist_cdf(trend(1), x, 0.0; gls = -13.5, start = :stationary)))
        @test occursin("detrends first already", errgs(() -> dist_cdf(detrend_first(trend(1)), x, -5.0; gls = -13.5, start = :stationary)))
    end
end
