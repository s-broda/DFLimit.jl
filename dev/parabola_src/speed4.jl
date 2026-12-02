# The public t-ratio functions after the move into the package (round 4), against dev/parabola/Parab2.jl called directly in
# the same session: one value from scratch (the caches of the package emptied: empty_caches! and the classical engine's;
# Parab2 builds its law again), 1,000 values from scratch (the grid of thousand2.jl), and a loop of 1,000 scalar calls
# (the public functions with their cache of laws; Parab2 on one law).  The cases of versus2.jl.  Minima of 3 (1,000
# values: of 2), after a warm-up of every case.
#   JLCAP_THREADS=1 ~/bin/jlcap --project=<the worktree> dev/parabola_src/speed4.jl > dev/parabola_src/speed4_t1.txt
include(joinpath(@__DIR__, "..", "parabola", "Parab2.jl"))
using .Parab2, DFLimit, Printf
const DD = DFLimit.DFDet; const DX = DFLimit.DFExact
function scratch!()
    DD.empty_caches!()
    for d in (DX.LAYOUTS, DX.LAYOUTSK, DX.CTRPATH, DX.STEPGRID, DX.TSTAR, DX.IIABS, DX.LINCOND); empty!(d); end
    nothing
end
mintime(f, n) = (f(); minimum(@elapsed(f()) for _ in 1:n))
quiet(f) = Base.CoreLogging.with_logger(f, Base.CoreLogging.NullLogger())
const VOL200 = volpath(collect(range(0.005, 0.995; length = 199)), [1.0 + 0.5 * sin(6 * k / 200) for k in 1:200])
# (label, design, c, the keywords of ltratio_cdf, the keywords of parab2)
const CASES = (
    ("no deterministic terms, c = 0",           trend(-1), 0.0,  (;), (;)),
    ("intercept, c = 0",                        trend(0),  0.0,  (;), (;)),
    ("linear trend, c = 0",                     trend(1),  0.0,  (;), (;)),
    ("linear trend, c = -10",                   trend(1), -10.0, (;), (;)),
    ("linear trend, c = -80",                   trend(1), -80.0, (;), (;)),
    ("intercept, c = 2",                        trend(0),  2.0,  (;), (;)),
    ("intercept, stationary start, c = -10",    trend(0), -10.0, (; start = :stationary), (; start = :stationary)),
    ("intercept, fixed start 1, c = -10",       trend(0), -10.0, (; g0 = 1.0), (; start = :fixed, gamma0 = 1.0)),
    ("linear trend, GLS at -13.5, c = -10",     trend(1), -10.0, (; gls = -13.5), (; gls = -13.5)),
    ("level and slope break at 0.5, c = 0",     perron(:C, 0.5), 0.0, (;), (;)),
    ("level and slope break at 0.5, c = -10",   perron(:C, 0.5), -10.0, (;), (;)),
    ("two breaks at 0.3 and 0.7, c = -20",      perron(:C, [0.3, 0.7]), -20.0, (;), (;)),
    ("linear trend, sd triples at 0.3, c = -10", trend(1), -10.0, (; vol = volpath([0.3], [1.0, 3.0])), (; vol = volpath([0.3], [1.0, 3.0]))),
    ("linear trend, 200 variance regimes, c = -10", trend(1), -10.0, (; vol = VOL200), (; vol = VOL200)),
    ("intercept, c = c0 = -5",                  trend(0), -5.0,  (; c0 = -5.0), (; c0 = -5.0)),
    ("linear trend, c = c0 = -10",              trend(1), -10.0, (; c0 = -10.0), (; c0 = -10.0)),
)


function main()
    batt = strip(split(read(`pmset -g batt`, String), '\n')[1])
    @printf("%d thread(s); %s.  Times in ms: the public function / Parab2 directly\n", Threads.nthreads(), batt)
    @printf("%-46s | %-22s | %-24s | %-26s | %s\n", "model", "one value from scratch", "1,000 values from scratch", "1,000 scalar calls (cached)", "max diff")
    for (nm, D, c, ke, kn) in CASES
        quiet() do
            H = parab2(D, c; kn...)
            q5 = pquantile(H, 0.05); p = [pquantile(H, pk) for pk in (1e-6, 5e-4, 1 - 5e-4, 1 - 1e-6)]
            g = vcat(collect(range(p[1], p[2], length = 51))[1:50], collect(range(p[2], p[3], length = 900)), collect(range(p[3], p[4], length = 51))[2:51])
            a1 = mintime(() -> (scratch!(); ltratio_cdf(q5, D, c; ke...)), 3); b1 = mintime(() -> pcdf(parab2(D, c; kn...), q5), 3)
            a2 = mintime(() -> (scratch!(); ltratio_cdf(g, D, c; ke...)), 2); b2 = mintime(() -> pcdf(parab2(D, c; kn...), g), 2)
            ltratio_cdf(q5, D, c; ke...); Q = parab2(D, c; kn...); pcdf(Q, g)
            a3 = mintime(() -> (for x in g; ltratio_cdf(x, D, c; ke...); end), 2); b3 = mintime(() -> (for x in g; pcdf(Q, x); end), 2)
            d = maximum(abs.(ltratio_cdf(g, D, c; ke...) .- pcdf(Q, g)))
            @printf("%-46s | %7.2f / %7.2f      | %8.1f / %8.1f      | %8.1f / %8.1f        | %.0e\n", nm, 1e3a1, 1e3b1, 1e3a2, 1e3b2, 1e3a3, 1e3b3, d)
        end
        flush(stdout)
    end
end
main()
