# The measurements behind DFDet.STEP_MIN, the number of regimes from which the regime calls take the transform by two
# sweeps (src/DFDet_step.jl) instead of the model of src/DFDet_vol.jl: a first value from empty caches (the model, t_*,
# the outer contour, one distribution function) and a further value on the cached contour, by both routes, for paths of 2
# to 32 regimes of equal length with standard deviations 0.5 + |sin k|.  Warm (each case is run once before it is timed);
# the minimum of 5 (of 2 where a run takes more than a second).
#   julia --project=. -t 4 dev/order_n_threshold.jl      (writes dev/order_n_threshold.txt)
using DFLimit, Printf
const DD = DFLimit.DFDet
function first_value(D, V, x, c, kw, smin)
    DD.STEP_MIN[] = smin
    run() = (DD.empty_caches!(); @elapsed dist_cdf(D, [x], c; vol = V, kw...))
    run(); t = run(); n = t > 1 ? 2 : 5
    tf = min(t, minimum(run() for _ in 1:n))
    F = dist_cdf(D, [x], c; vol = V, kw...)[1]
    tv = minimum(@elapsed(dist_cdf(D, [x], c; vol = V, kw...)) for _ in 1:5)
    tf, tv, F
end
function main()
    cases = [("linear trend", trend(1), -3.4, 0.0, (;)), ("level and slope break at 0.4", perron(:C, 0.4), -4.2, 0.0, (;)),
             ("slope break at 0.4, detrended first", detrend_first(perron(:B, 0.4)), -3.9, 0.0, (;)), ("slope break at 0.4, GLS at -17", perron(:B, 0.4), -3.5, 0.0, (; gls = -17.0)),
             ("linear trend, stationary start, c = -5", trend(1), -3.4, -5.0, (; start = :stationary)), ("intercept", trend(0), -2.9, 0.0, (;))]
    open(joinpath(@__DIR__, "order_n_threshold.txt"), "w") do io
        @printf(io, "threads %d; seconds: first value (VolModel / StepModel), further value (VolModel / StepModel), difference of the two values\n", Threads.nthreads())
        for (name, D, x, c, kw) in cases
            println(io, name)
            for B in (2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 24, 32)
                V = volpath(collect(1:B-1) ./ B, [0.5 + abs(sin(k)) for k in 1:B])
                t1, v1, F1 = first_value(D, V, x, c, kw, typemax(Int)); t2, v2, F2 = first_value(D, V, x, c, kw, 2)
                @printf(io, "  %2d regimes: first %8.4f / %8.4f (ratio %6.2f) | further %7.4f / %7.4f | %.1e\n", B, t1, t2, t1 / t2, v1, v2, abs(F1 - F2)); flush(io)
            end
        end
    end
end
main()
