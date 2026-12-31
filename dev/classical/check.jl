# The coefficients (src/DFClassic_coefs.jl) and the engine against the extended-precision reference at points off the nodes; sizes; times.
#   ~/bin/jlcap --project=dev dev/classical/check.jl
using DFLimit, Printf, BenchmarkTools; const DD = DFLimit.DFDet; DFLimit.shortcuts!(false)
power() = (s = read(`pmset -g batt`, String); occursin("AC Power", s) ? "mains" : "battery"); stamp() = readchomp(setenv(`date "+%a %d %b %Y, %H:%M %Z"`, "TZ" => "Europe/Zurich"))
 const C = DD.DFPar.DFClassic; BenchmarkTools.DEFAULT_PARAMETERS.seconds = 0.6
function check()
    println(stamp(), ", ", power(), ", ", Threads.nthreads(), " threads")
    for (nm, L, D, cas) in (("DK", C.DK, trend(-1), "DK"), ("DU", C.DU, trend(0), "DU"), ("DT", C.DT, trend(1), "DT"))
        r = [split(l) for l in eachline(joinpath(@__DIR__, "..", "..", "test", "ref", "classical_$nm.txt"))]; q = parse.(Float64, first.(r)); v = [parse(BigFloat, x[2]) for x in r]
        F = C.cdf(L, q); e = [q[i] < 0 ? F[i] - v[i] : 1 - F[i] - v[i] for i in eachindex(q)]; rl = [Float64(abs(F[i] / v[i] - 1)) for i in eachindex(q) if q[i] < 0]
        G = dist_cdf(D, q, 0.0; shortcuts = false); g = [q[i] < 0 ? G[i] - v[i] : 1 - G[i] - v[i] for i in eachindex(q)]
        # the density: against central differences of nothing here, but against the method and the old engine's own
        x = collect(range(-9.0, 5.0; length = 1501)); f = C.pdf(L, x); h = dist_pdf(D, x, 0.0; shortcuts = false); o = [DFLimit.DFExact.ltratio_dist_old(1, y, cas, 0.0; verified = false) for y in x[1:10:end]]
        n = map(R -> length(R.a), (L.lo, L.mid, L.up))
        @printf("%s: panels %s, %d coefficients; F against the reference: coefficients %.1e (relative for q < 0 %.1e), the method %.1e; density: coefficients to method %.1e, to the old engine %.1e\n", nm, n, 16 * sum(n), maximum(abs, e), maximum(rl), maximum(abs, g), maximum(abs, f - h), maximum(abs, f[1:10:end] - o))
        z = [-2.86]; m6 = collect(range(-9.0, 5.0; length = 10^6)); m3 = collect(range(-9.0, 5.0; length = 1000)); y = Ref(-2.86); p = Ref(0.05)
        DFLimit.shortcuts!(true); tq = @belapsed C.quantile($L, $p[]); ts = @belapsed C.cdf($L, $y[]); tt = @belapsed C.cdf($L, -7.3); td = @belapsed C.pdf($L, $y[]); tu = @belapsed dist_cdf($D, $z, 0.0); tuq = @belapsed dist_quantile($D, 0.05, 0.0)
        @printf("    coefficients: a value %.1f ns (tail %.1f), density %.1f, quantile %.0f; through dist_cdf %.0f ns, dist_quantile %.0f ns", 1e9ts, 1e9tt, 1e9td, 1e9tq, 1e9tu, 1e9tuq)
        t3 = @belapsed dist_cdf($D, $m3, 0.0); t6 = @belapsed dist_cdf($D, $m6, 0.0); @printf("; 1,000 %.1f us, 1,000,000 %.2f ms\n", 1e6t3, 1e3t6); DFLimit.shortcuts!(false)
        a1 = minimum(begin; DD.empty_caches!(); @elapsed dist_cdf(D, z, 0.0; shortcuts = false); end for _ in 1:9); a3 = minimum(begin; DD.empty_caches!(); @elapsed dist_cdf(D, m3, 0.0; shortcuts = false); end for _ in 1:9)
        aq = minimum(begin; DD.empty_caches!(); @elapsed dist_quantile(D, 0.05, 0.0; shortcuts = false); end for _ in 1:9); a6 = minimum(begin; DD.empty_caches!(); @elapsed dist_cdf(D, m6, 0.0; shortcuts = false); end for _ in 1:2)
        @printf("    THE METHOD (shortcuts = false, tabulation included): first value %.3f ms, quantile %.3f ms, 1,000 %.2f ms, 1,000,000 %.0f ms\n", 1e3a1, 1e3aq, 1e3a3, 1e3a6); flush(stdout)
    end
    for f in ("src/DFClassic_coefs.jl", "dev/classical/coefs.txt"); println(f, " ", filesize(joinpath(@__DIR__, "..", "..", f)), " bytes"); end
end
check()
