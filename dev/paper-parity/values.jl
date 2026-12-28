# A table of values for the ports of the engine: F by the formula along parabolas.
using DFLimit, Printf
const DV = DFLimit.DFDet
one1(name, v) = DV.Determ([0.0, 1.0], [reshape(Float64.(v), 2, 1)], name)
function main()
    r = one1("r", [0, 1]); r1 = one1("1 + r", [1, 1]); V = volpath([0.35], [3.0, 1.0])
    println("| design | statistic | regimes | c | start | x | F |\n|---|---|---|---|---|---|---|")
    for (D, st, kw) in ((trend(1), "GLS -13.5", (; gls = -13.5)), (r1, "GLS -13.5", (; gls = -13.5)), (r, "GLS -13.5", (; gls = -13.5)), (detrend_first(r1), "first", (;)), (detrend_first(r), "first", (;)), (detrend_first(perron(:B, 0.4)), "first", (;)), (trend(1), "one-step", (;))),
        (vol, c) in ((nothing, -10.0), (V, [-5.0, -10.0])), s in ((; start = :stationary), (; start = :fixed, gamma0 = 1.5))
        (st == "one-step" && vol === nothing) && continue
        F = dist_cdf(D, [-2.5], c; vol, kw..., s...)[1]
        @printf("| %s | %s | %s | %s | %s | -2.5 | %.13f |\n", replace(D.name, " (detrended first)" => ""), st, vol === nothing ? "none" : "0.35: 3, 1", c, s.start == :fixed ? "fixed, 1.5" : "stationary", F)
    end
end
main()
