# The engine's GLS limit with the stationary start against the prototype (glsstart.jl, a copy of the script of the note
# "GLS detrending when the start does not vanish in the limit" in the lead paper's repository): the transform at complex
# arguments (the matrices differ by the choice of basis, log D_V and the reciprocal roots do not), t_* against the
# prototype's scan, and F by the formula along parabolas and by the inversion on paths against the prototype's (the paths).
#   julia --project=. dev/gls-start/compare.jl
include(joinpath(@__DIR__, "glsstart.jl"))
const RONLY = DL.Determ([0.0, 1.0], [reshape([0.0, 1.0], 2, 1)], "d = r")
const RBREAK = DL.Determ([0.0, 0.5, 1.0], [[0.0 0.0; 1.0 0.0], [0.0 -0.5; 1.0 1.0]], "d = (r, (r - 1/2)+)")
const COSR = fdesign(r -> [cos(2r), r], Float64[])                 # delta_0 = cos(2r) (+ a multiple of r), no constant
const BENT = DL.Determ([0.0, 0.4, 1.0], [reshape([1.0, 1.0], 2, 1), reshape([2.2, -2.0], 2, 1)], "1 + r, bent at 0.4")
const DESIGNS = ((trend(0), -7.0, -1.9409), (trend(1), -13.5, -2.8456), (perron(:B, 0.4), -13.5, -3.4238), (perron(:C, 0.6), -13.5, -3.3753),
                 (RONLY, -13.5, -2.8456), (RONLY, -2.0, -2.5), (RBREAK, -13.5, -2.5), (RBREAK, -2.0, -2.5), (COSR, -13.5, -2.5), (BENT, -7.0, -2.5))
function main()
    for (D, cbar, x0) in DESIGNS
        m = gls_start(D, cbar)
        x = x0 == -2.5 ? x0 : dist_quantile(D, 0.05, 0.0; gls = cbar)
        println("$(D.name), cbar = $cbar, x = $x, $(DL.gls_origin(D)[1])")
        for c in (-0.01, -1.0, -5.0, -10.0, -20.0)
            Mo = DL.startmodel(D, c, :stationary, 0.0, cbar)
            W = DL.MWork(Mo); Wp = DL.MWork(m.stat); dt = 0.0
            for t in (0.3 + 0.0im, -5.0 + 2.0im, 1.0 + 40.0im, 200.0 + 900.0im)
                a = DL.mgfparts(Mo, c, t, W); b = DL.mgfparts(m.stat, c, t, Wp)
                key(z) = (real(z), imag(z))
                dt = max(dt, abs(exp(a[2] - b[2]) - 1), maximum(abs, sort(a[3]; by = key) - sort(b[3]; by = key)) / maximum(abs, b[3]))
            end
            ts = DL.tstar(Mo, c)[1]; pth = gs_path(m.stat, c)
            F = dist_cdf(D, [x], c; gls = cbar, start = :stationary)[1]
            Fo = DL.dist_cdf_old(D, [x], c; gls = cbar, start = :stationary)[1]
            Fp = gs_cdf(pth, [x])[1]
            @printf("  c = %6.2f roots (%d, %d) N = %d transform %.1e  t* = %.14g (%.1e)  F = %.16f %.16f %.16f  (%.1e, %.1e)\n", c,
                    Mo.rp, Mo.rm, Mo.N, dt, ts, ts / pth.ts - 1, F, Fo, Fp, F - Fp, Fo - Fp)
        end
    end
end
main()
