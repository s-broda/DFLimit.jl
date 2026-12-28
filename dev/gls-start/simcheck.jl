# The engine's limit with the stationary start under GLS detrending against simulated regressions (`sim_gls` of
# glsstart.jl), at n = 2000 and 8000; the standard error of a simulated probability is at most 0.0008 at 400,000
# replications.   julia --project=. dev/gls-start/simcheck.jl
include(joinpath(@__DIR__, "glsstart.jl"))
const C1 = DL.Determ([0.0, 1.0], [reshape([1.0, 1.0], 2, 1)], "1 + r")
const C2 = DL.Determ([0.0, 1.0], [[1.0 0.0; 1.0 0.0; 0.0 1.0]], "(1 + r, r^2)")
const RO = DL.Determ([0.0, 1.0], [reshape([0.0, 1.0], 2, 1)], "r")
function main()
    println("design          cbar     c     x      exact   n = 2000   n = 8000   (simulated less exact)")
    for (D, cbar, xs) in ((trend(0), -7.0, [-1.9408732523383097]), (C1, -13.5, [-3.0, -2.0]), (C2, -13.5, [-3.0, -2.0]), (RO, -13.5, [-2.845630826159971]))
        c = -10.0; nrep = 400_000
        F = dist_cdf(D, xs, c; gls = cbar, start = :stationary)
        sims = [sim_gls(D, n, nrep; cbar, c, first = :ers, start = :stationary, seed = 47) for n in (2000, 8000)]
        for (k, x) in enumerate(xs)
            @printf("%-14s %5.1f %5.1f %7.4f %8.5f   %+.5f   %+.5f   (%s, s.e. %.5f)\n", D.name, cbar, c, x, F[k], ecdf(sims[1], x) - F[k], ecdf(sims[2], x) - F[k],
                    DL.gls_origin(D)[1], sqrt(F[k] * (1 - F[k]) / nrep))
        end
        flush(stdout)
    end
end
main()
