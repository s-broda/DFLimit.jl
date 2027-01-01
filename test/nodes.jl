# the transform a panel at a time (DFPar_nodes.jl) against node after node: the turning side and the peak above the unit root; and the laws of one regime
# by blocks (`blockmodel`) against their closed form
module TestNodes
using Test, DFLimit
const DD = DFLimit.DFDet; const P = DD.DFPar

const NL = [(trend(-1), -10.0, (; c0 = -10.0)), (trend(1), -5.0, (; c0 = -5.0)), (perron(:C, 0.4), -20.0, (; c0 = -20.0)), (trend(0), -10.0, (; c0 = -10.0, vol = volpath([0.3, 0.7], [1.0, 2.0, 0.6]))),
    (trend(0), -10.0, (; c0 = -10.0, start = :fixed, gamma0 = 2.0)), (trend(0), -10.0, (; c0 = -10.0, start = :stationary)), (trend(1), -10.0, (; c0 = -10.0, gls = -13.5)), (trend(-1), 1.0, (;)), (trend(1), 5.0, (;)),
    (trend(0), 2.0, (; c0 = 2.0)), (trend(0), 2.0, (; c0 = 5.0)), (trend(0), 4.0, (; start = :fixed, gamma0 = 2.0, c0 = 1.0)), (trend(1), 2.0, (; gls = -13.5, c0 = 3.0)), (trend(0), -10.0, (; c0 = 5.0))]
@testset "the panels of sixteen nodes against node after node" begin
    for (D, c, kw) in NL, sg in (1, -1)
        Q = P.parab2(D, c; kw...); turn = sg * Q.c0 > 0; (turn || !P.batchable(Q)) || continue
        N = P.ndata(Q); T = P.NWork(N); W = P.PWork(Q.r); lb = turn ? P.turnbreak(Q, sg) : Inf
        turn && @test P.nturnbreak(Q, N, sg) == lb
        for L in -9.0:1.3:13
            a = turn ? P.psid_ray(Q, L, sg, W, L <= lb) : P.psid(Q, L, sg, W); b = turn ? P.npsid_ray(T, Q, N, L, sg, L <= lb) : P.npsid(T, Q, N, L, sg)
            @test abs(a[1] - b[1]) <= 1e-12 && abs(a[2] - b[2]) <= 1e-12
        end
    end
end
closed(f) = try; P.FIXTREE[] = false; f(); finally; P.FIXTREE[] = true; end
@testset "one regime by blocks against the closed form" begin
    for (D, c, kw) in ((trend(0), 1.0, (;)), (trend(1), 6.0, (; c0 = 6.0)), (perron(:C, 0.3), 3.0, (; c0 = -5.0)), (trend(0), 2.0, (; start = :fixed, gamma0 = 2.0)), (trend(1), 3.0, (; gls = -13.5)), (trend(0), 10.0, (;)),
                       (trend(1), -5.0, (; gls = -10.0, start = :fixed, gamma0 = 3.0)), (trend(0), -10.0, (; gls = -7.0, start = :fixed, gamma0 = 2.0, c0 = -10.0)),
                       (ltrend(9), -5.0, (;)), (trend(12), 0.0, (; gls = -13.5)), (perron(:B, collect(0.1:0.12:0.9)), -5.0, (; c0 = -5.0)),
                       (perron(:B, collect(1:5) ./ 20), 2.0, (; start = :fixed, gamma0 = 2.0)), (perron(:C, collect(1:7) ./ 20), -5.0, (; start = :fixed, gamma0 = 2.0)))
        @testset "$(D.name) c = $c $kw" begin
            Mo = P.startmodel(D, c, get(kw, :start, :zero), get(kw, :gamma0, 0.0), get(kw, :gls, nothing))
            @test Mo isa DD.Model && P.blockmodel(Mo, D, c, get(kw, :gls, nothing), 1e-13) isa DD.TreeModel
            Q = P.parab2(D, c; kw...); x = [P.pquantile(Q, p; tol = 1e-3) for p in (0.01, 0.4, 0.97)]; C = closed(() -> P.parab2(D, c; kw...))
            @test maximum(abs, [P.pcdf(Q, y) - P.pcdf(C, y) for y in x]) < 1e-11 && maximum(abs, [P.ppdf(Q, y) - P.ppdf(C, y) for y in x]) < 1e-10
        end
    end
end
end
