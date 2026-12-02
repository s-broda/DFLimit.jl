# My own check of the move into the source (1 December 2026): the PUBLIC functions on the branch parabola-src.
#   ~/bin/jlcap --project=<worktree> dev/parabola_src/verify5.jl
# (1) refusals and keywords; (2) the public functions against the old ones (dist_cdf_old, the general engine, one point at
# a time) on cases of my earlier checks; (3) 1,000 values from scratch through dist_cdf for the designs of the paper's tables.
using DFLimit
const DD = DFLimit.DFDet
r(x) = round(x; sigdigits = 2)
quiet(f) = Base.CoreLogging.with_logger(f, Base.CoreLogging.NullLogger())
raises(f) = try; f(); "NO ERROR"; catch e; e isa ArgumentError ? "ArgumentError: " * first(sprint(showerror, e), 110) : string(typeof(e)); end
println(Threads.nthreads(), " thread(s); ", first(split(read(`pmset -g batt`, String), '\n')))
println("\n(1) Refusals")
println("  c = 13:            ", raises(() -> dist_cdf(trend(0), [-2.0], 13.0)))
println("  vector c with 13:  ", raises(() -> dist_cdf(trend(0), [-2.0], [0.0, 13.0]; vol = volpath([0.5], [1.0, 2.0]))))
println("  ltratio c = 12.5:  ", raises(() -> ltratio_cdf(-2.0, "DU", 12.5)))
println("  engine keyword:    ", raises(() -> ltratio_cdf(-2.0, "DU", -5.0; engine = :classical)))
println("  method keyword:    ", raises(() -> ltratio_cdf(-2.0, "DU", -5.0; method = :double)))
println("  c = 12 computes:   ", dist_cdf(trend(0), [-2.0], 12.0)[1], "   ltratio_cdf(-2, DU, 12) = ", ltratio_cdf(-2.0, "DU", 12.0))
println("  verified = true:   ", quiet(() -> ltratio_cdf(-2.86, "DU", 0.0; verified = true)), "   plain: ", ltratio_cdf(-2.86, "DU", 0.0))
println("  verified, no second evaluation: ", raises(() -> quiet(() -> ltratio_cdf(-2.0, "DK", -20.0; g0 = 2.5, verified = true))))
V3 = volpath([0.2, 0.7], [1.0, 0.4, 2.5])
XS = [-9.0, -6.5, -4.4, -3.1, -2.2, -1.3, -0.77, -0.31, -0.07, 0.0, 0.09, 0.41, 0.95, 1.7, 2.9]
CASES = Any[
 ("level and slope break at 0.37, c = -30", perron(:C, 0.37), -30.0, (;)),
 ("cubic trend, c = -15", trend(3), -15.0, (;)),
 ("linear trend, GLS at -13.5, c = -25", trend(1), -25.0, (; gls = -13.5)),
 ("intercept, stationary start, c = -2.5", trend(0), -2.5, (; start = :stationary)),
 ("intercept, fixed start 0.7, c = -8", trend(0), -8.0, (; start = :fixed, gamma0 = 0.7)),
 ("linear trend, c = -11, c0 = 3.3", trend(1), -11.0, (; c0 = 3.3)),
 ("no deterministic terms, c = -2, c0 = 8", trend(-1), -2.0, (; c0 = 8.0)),
 ("intercept, c = c0 = -7", trend(0), -7.0, (; c0 = -7.0)),
 ("slope break detrended first, 2 regimes, c = (-12, -1)", detrend_first(perron(:B, 0.45)), [-12.0, -1.0], (; vol = volpath([0.45], [1.0, 2.0]))),
 ("linear trend, 3 regimes, c = (-2, -15, -6)", trend(1), [-2.0, -15.0, -6.0], (; vol = V3)),
 ("intercept, c = 9", trend(0), 9.0, (;)),
]
println("\n(2) The public functions against the old general engine, one point at a time (largest difference of F, of f, of F at three quantiles)")
for (name, D, c, kw) in CASES
    try
        F = dist_cdf(D, XS, c; kw...); f = dist_pdf(D, XS, c; kw...)
        Fo, fo = quiet() do; [DD.dist_cdf_old(D, [x], c; kw...)[1] for x in XS], [DD.dist_pdf_old(D, [x], c; kw...)[1] for x in XS]; end
        qs = [dist_quantile(D, p, c; kw...) for p in (0.01, 0.05, 0.5)]
        Pq = quiet(() -> [DD.dist_cdf_old(D, [q], c; kw...)[1] for q in qs])
        println("  ", rpad(name, 56), " F ", r(maximum(abs.(F .- Fo))), "  f ", r(maximum(abs.(f .- fo))), "  quantiles ", r(maximum(abs.(Pq .- [0.01, 0.05, 0.5]))))
    catch e
        println("  ", rpad(name, 56), " RAISED: ", first(sprint(showerror, e), 140))
    end
end
println("  ltratio_cdf / ltratio_pdf / ltratio_icdf, case DT, c = -10: ", ltratio_cdf(-3.41, "DT", -10.0), " ", ltratio_pdf(-3.41, "DT", -10.0), " ", ltratio_icdf(0.05, "DT", 0.0),
        "   (dist_cdf: ", dist_cdf(trend(1), [-3.41], -10.0)[1], ", dist_quantile at c = 0: ", dist_quantile(trend(1), 0.05, 0.0), ")")
println("\n(3) 1,000 values of F from scratch through dist_cdf (minimum of 3; ms), and a loop of 1,000 scalar calls after that (ms)")
vb(l, ratio) = volpath([l], [1.0, ratio])
T = Any[]
for (nm, D) in (("none", trend(-1)), ("intercept", trend(0)), ("trend", trend(1)), ("quadratic", trend(2)), ("cubic", trend(3))), c in (0.0, -20.0); push!(T, ("T1 $nm c=$c", D, c, (;))); end
for (nm, typ) in (("level break", :A), ("slope break", :B), ("level+slope break", :C)), l in (0.1, 0.5, 0.9), c in (0.0, -20.0); push!(T, ("T1 $nm $l c=$c", perron(typ, l), c, (;))); end
for (nm, D, kw) in (("none", trend(-1), (;)), ("intercept", trend(0), (;)), ("trend", trend(1), (;)), ("trend GLS", trend(1), (; gls = -13.5))), (l, ratio) in ((0.1, 1 / 3), (0.5, 3.0), (0.9, 3.0))
    push!(T, ("T2 $nm sd x$(r(ratio)) at $l", D, 0.0, (; kw..., vol = vb(l, ratio))))
end
for c in (0.0, -60.0, 2.0)
    push!(T, ("T3 trend c=$c", trend(1), c, (;))); push!(T, ("T3 level+slope break 0.502 c=$c", perron(:C, 0.502), c, (;)))
    push!(T, ("T3 slope break detrended first c=$c", detrend_first(perron(:B, 0.502)), c, (;))); push!(T, ("T3 slope break GLS c=$c", perron(:B, 0.502), c, (; gls = -13.5)))
end
mintime(f, n) = (f(); minimum(@elapsed(f()) for _ in 1:n))
tmax = 0.0; tmin = Inf; smax = 0.0; dmax = 0.0
for (nm, D, c, kw) in T
    qq = [dist_quantile(D, p, c; kw...) for p in (1e-6, 5e-4, 1 - 5e-4, 1 - 1e-6)]
    grid = vcat(collect(range(qq[1], qq[2], length = 51))[1:50], collect(range(qq[2], qq[3], length = 900)), collect(range(qq[3], qq[4], length = 51))[2:51])
    t = mintime(() -> (DD.empty_caches!(); dist_cdf(D, grid, c; kw...)), 3)
    F = dist_cdf(D, grid, c; kw...)
    ts = mintime(() -> (s = 0.0; for x in grid; s += dist_cdf(D, [x], c; kw...)[1]; end; s), 3)
    Fo = quiet(() -> [DD.dist_cdf_old(D, [grid[i]], c; kw...)[1] for i in 100:200:1000])
    global tmax = max(tmax, t); global tmin = min(tmin, t); global smax = max(smax, ts); global dmax = max(dmax, maximum(abs.(F[100:200:1000] .- Fo)))
    t > 0.025 && println("  above 25 ms: ", nm, " ", r(1e3t))
end
println("  ", length(T), " designs of the three tables: 1,000 values from scratch ", round(1e3tmin; digits = 1), " to ", round(1e3tmax; digits = 1), " ms; 1,000 scalar calls at most ", round(1e3smax; digits = 1),
        " ms; largest difference from the old engine at 5 of the 1,000 values: ", r(dmax))
