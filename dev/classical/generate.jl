# Writes the fixed coefficients of the three classical laws (src/DFClassic_coefs.jl and dev/classical/coefs.txt) from the extended-precision reference (reference.jl):
#   ~/bin/jlcap --project=dev dev/classical/generate.jl
# Three regions a law: the lower tail (log F), the centre (F), the upper tail (log(1 - F)); in each, panels of one width, on each of which the function is a polynomial of
# degree DEG in s in [-1, 1], ascending powers.  The Chebyshev coefficients are computed in extended precision, cut at DEG, turned into powers and rounded to double last.
# No part of the package is used.  It writes the reference at points off the nodes as well (test/ref/classical_*.txt; check.jl compares the coefficients and the engine with it);
# rerun, it writes the same files.
include("reference.jl")
const DEG = 15; const NN = 30; const QLOW = 1.6e-4         # (the node closest to 0 is at 1.7e-4)
struct Law; R::Rules; T::Vector{Table}; end          # (the tables of the two signs)
Law(R::Rules, r::Int) = Law(R, [Table(R, r, sg, xmax(R, QLOW)) for sg in (1, -1)])
low(L::Law, q) = tailprob(L.R, L.T[1], q)            # F(q), q <= -QLOW
upp(L::Law, q) = tailprob(L.R, L.T[2], q)            # 1 - F(q), q >= QLOW
cdf(L::Law, q) = q < 0 ? low(L, q) : 1 - upp(L, q)
tmap(f, x) = (v = Vector{BigFloat}(undef, length(x)); Threads.@threads(for i in eachindex(x); v[i] = f(x[i]); end); v)
"powers of s from Chebyshev coefficients"
function powers(c)
    n = length(c); a = [zeros(BigInt, n) for _ in 1:n]; a[1][1] = 1; n > 1 && (a[2][2] = 1)
    for k in 3:n; a[k][2:n] .= 2 .* a[k-1][1:n-1]; a[k] .-= a[k-2]; end
    sum(c[k] .* a[k] for k in 1:n)
end
"the panels of g on [a, b], width w: the powers (doubles) and the largest term cut"
function region(g, a, b, w)
    m = round(Int, (b - a) / w); cn = [cos(big(pi) * (2j - 1) / (2NN)) for j in 1:NN]; A = zeros(DEG + 1, m); cut = Float64[]
    q = [big(a) + big(w) * (i - 1 + (1 + cn[j]) / 2) for j in 1:NN, i in 1:m]; v = reshape(tmap(g, vec(q)), NN, m)
    for i in 1:m
        c = [(k == 0 ? 1 : 2) * sum(v[j, i] * cos(big(pi) * k * (2j - 1) / (2NN)) for j in 1:NN) / NN for k in 0:NN-1]
        push!(cut, Float64(sum(abs, c[DEG+2:end]))); A[:, i] .= Float64.(powers(c[1:DEG+1]))
    end
    A, cut
end
#       r, name, lower tail from, centre from, to, upper tail to; widths
const LAWS = ((0, "DK", -10.0, -2.0, 1.5, 9.5), (1, "DU", -10.5, -3.5, 0.5, 8.5), (2, "DT", -11.0, -4.0, 0.5, 7.5))
const WT = 1.0; const WC = 0.125         # (widths: the tails, the centre)
"the transform on the turned ray against the real axis"
raycheck(R, r) = maximum(Float64(abs(fval(R, r, sg, big(x), big(0.0)) - fval(R, r, sg, big(x), big(pi) / 6))) for sg in (1, -1), x in (8.0, 12.0, 20.0))
function generate()
    f = open(joinpath(@__DIR__, "..", "..", "src", "DFClassic_coefs.jl"), "w"); t = open(joinpath(@__DIR__, "coefs.txt"), "w")
    println(f, "# Written by dev/classical/generate.jl: do not edit.  Each region: (q where it begins, width of a panel, powers of s = -1..1 on a panel, a column a panel).")
    println(t, "# Written by dev/classical/generate.jl. For each law and region: name, region (1 log F, 2 F, 3 log(1-F)), q where it begins, width, number of panels, then a line a panel: the coefficients of s^0..s^$DEG, s in [-1,1].")
    for (r, nm, a, b, c, d) in LAWS
        t0 = time(); L, L2 = setprecision(() -> Law(Rules(FINE), r), BigFloat, FINE.bits), setprecision(() -> Law(Rules(COARSE), r), BigFloat, COARSE.bits)
        setprecision(BigFloat, FINE.bits) do
            # (F has all its derivatives at 0 but is not analytic there: the values up to 0 on both sides, no interpolation across it)
            F(q) = cdf(L, q); S(q) = q > 0 ? upp(L, q) : 1 - low(L, q)
            println(nm, ": the turned ray against the real axis: ", @sprintf("%.1e", raycheck(L.R, r)))
            println(nm, ": tables ", round(Int, time() - t0), " s, ", length(L.T[1].lo), " pieces, up to x = ", Float64(xmax(L.R, QLOW))); flush(stdout)
            RG = (region(q -> log(F(q)), a, b, WT), region(F, b, c, WC), region(q -> log(S(q)), c, d, WT)); st = ((a, WT), (b, WC), (c, WT))
            println(nm, ": panels ", [size(g[1], 2) for g in RG], ", terms cut (sum) ", [@sprintf("%.1e at %d", findmax(g[2])...) for g in RG], ", values ", round(Int, time() - t0), " s")
            println(f, "const COEF_$nm = (")
            for k in 1:3
                A = RG[k][1]; println(f, "    (", st[k][1], ", ", st[k][2], ", ["); for i in 1:DEG+1; println(f, "    ", join(A[i, :], " "), i <= DEG ? "" : "]),"); end
                println(t, nm, " ", k, " ", st[k][1], " ", st[k][2], " ", size(A, 2)); for i in 1:size(A, 2); println(t, join(A[:, i], " ")); end
            end
            println(f, ")"); flush(f); flush(t)
            # the reference against its coarser setting, at points off the nodes
            q = Float64[x for x in [range(a + 0.07, d - 0.03; length = 120); 0.0004 .+ range(-7.9, 5.1; length = 80); -0.2; -0.1; -0.03; -0.005; -0.0005; 0.0005; 0.004; 0.05; 0.11; 0.23] if abs(x) > QLOW]
            v = tmap(x -> x < 0 ? low(L, x) : upp(L, x), q); w = setprecision(() -> tmap(x -> x < 0 ? low(L2, x) : upp(L2, x), q), BigFloat, COARSE.bits)
            println(nm, ": the reference against its coarser setting: absolute ", @sprintf("%.1e", Float64(maximum(abs, v - w))), ", relative in the tail ", @sprintf("%.1e", Float64(maximum(abs, (v - w) ./ v))))
            open(joinpath(@__DIR__, "..", "..", "test", "ref", "classical_$nm.txt"), "w") do h; for i in eachindex(q); println(h, q[i], " ", string(BigFloat(v[i]; precision = 110))); end; end      # (x < 0: F; x > 0: 1 - F)
        end
        flush(stdout)
    end
    close(f); close(t)
end
generate()
