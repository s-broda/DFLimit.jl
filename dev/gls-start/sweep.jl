# GLS detrending with the stationary start over designs, cbar, c and c0: t_* against a scan of D_V (t_* is the first
# zero), and the formula along parabolas against the inversion on paths, next to the two cases the engine had before (GLS
# with a zero start; the stationary start without GLS) at the same points: the largest difference in F and f and the
# number of (c, c0) at which each method raises an error.   julia --project=. dev/gls-start/sweep.jl
using DFLimit, LinearAlgebra, Printf, Logging
const DL = DFLimit.DFDet
poly(cs, name) = DL.Determ([0.0, 1.0], [cs], name)
const DS = (("trend(0)", trend(0)), ("trend(1)", trend(1)), ("C .3 .7", perron(:C, [0.3, 0.7])),
            ("dummies", DL.Determ([0.0, 0.4, 1.0], [[1.0 0.0], [0.0 1.0]], "two dummies")), ("1+r, r^2", poly([1.0 0.0; 1.0 0.0; 0.0 1.0], "p")),
            ("cos 2r, r", fdesign(r -> [cos(2r), r], Float64[])), ("cos2, sin2", fdesign(r -> [cos(3r)^2, sin(3r)^2], Float64[])), ("r", poly(reshape([0.0, 1.0], 2, 1), "r")),
            ("r, (r-.5)+", DL.Determ([0.0, 0.5, 1.0], [[0.0 0.0; 1.0 0.0], [0.0 -0.5; 1.0 1.0]], "rb")))
function firstzero(Mo, c, te)
    W = DL.MWork(Mo)
    for j in 1:4000
        t = te * j / 2000
        real(exp(DL.mgfparts(Mo, c, complex(t), W)[2])) <= 0 && return t
    end
    NaN
end
tryv(f) = try; f(); catch e; (e isa InterruptException) && rethrow(); nothing; end
function cmp(D, xs, kw)
    dF = 0.0; df = 0.0; en = 0; eo = 0; bad = 0
    for c in (-0.1, -5.0, -20.0, -100.0), c0 in (0.0, 2.0, -3.0)
        a = tryv(() -> (dist_cdf(D, xs, c; c0, kw...), dist_pdf(D, xs, c; c0, kw...)))
        b = tryv(() -> (DL.dist_cdf_old(D, xs, c; c0, kw...), DL.dist_pdf_old(D, xs, c; c0, kw...)))
        en += a === nothing; eo += b === nothing
        a === nothing || (bad += !issorted(a[1] .+ 1e-9 .* (1:length(xs))) || any(x -> !(-1e-9 <= x <= 1 + 1e-9), a[1]))
        (a === nothing || b === nothing) && continue
        dF = max(dF, maximum(abs, a[1] .- b[1])); df = max(df, maximum(k -> isinf(a[2][k]) && isinf(b[2][k]) ? 0.0 : abs(a[2][k] - b[2][k]) / max(1, abs(b[2][k])), eachindex(xs)))
    end
    @sprintf("%.0e %.0e e%2d/%2d b%d", dF, df, en, eo, bad)
end
function main()
    xs = [-6.0, -4.0, -3.0, -2.0, -1.0, -0.2, 0.0, 0.5, 1.5, 3.0]
    println("columns: |dF|, |df|, errors of the formula / of the paths out of 12, formula not monotone or outside [0, 1]")
    println("design       cbar   ranks t*      new case                     GLS, zero start              stationary, no GLS")
    for (name, D) in DS, cbar in (-2.0, -13.5)
        ok = 0
        for c in (-0.01, -0.1, -2.0, -15.0, -60.0, -150.0, -480.0)
            Mo = DL.startmodel(D, c, :stationary, 0.0, cbar); ts, mult = DL.tstar(Mo, c); fz = firstzero(Mo, c, ts)
            ok += abs(fz / ts - 1) <= 6e-4 && mult == 1
        end
        Mo = DL.startmodel(D, -1.0, :stationary, 0.0, cbar)
        with_logger(NullLogger()) do
            @printf("%-11s %5.1f  (%d,%d) %d/7   %-28s %-28s %s\n", name, cbar, Mo.rp, Mo.rm, ok, cmp(D, xs, (; gls = cbar, start = :stationary)), cmp(D, xs, (; gls = cbar)), cmp(D, xs, (; start = :stationary)))
        end
        flush(stdout)
    end
end
main()
