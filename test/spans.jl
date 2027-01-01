# The law depends on the span of the trend functions alone: polynomial trends of high order in powers, in Legendre polynomials and cut into eight pieces with
# coefficients made in 256 bits (no cancellation: the judge); dependent, zero and nearly dependent trend functions.
using DFLimit, Test
const X = DFLimit.DFDet

function local_legendre(k, m)
    setprecision(256) do
        L = [BigFloat[1], BigFloat[-1, 2]]
        for n in 1:k-1
            a = L[end]; b = L[end-1]; c = zeros(BigFloat, n + 2)
            for i in eachindex(a); c[i] -= (2n + 1) * a[i]; c[i+1] += 2 * (2n + 1) * a[i]; end
            for i in eachindex(b); c[i] -= n * b[i]; end
            push!(L, c ./ (n + 1))
        end
        C = map(0:m-1) do j
            h = BigFloat(j) / m; M = zeros(k + 1, k + 1)
            for q in 0:k, i in 0:q; M[i+1, q+1] = Float64(sum(L[q+1][l+1] * binomial(big(l), i) * h^(l - i) for l in i:q)); end
            M
        end
        X.Determ(collect((0:m) ./ m), C, "Legendre polynomials to $k in $m pieces", true)
    end
end

const PATH = volpath([0.4], [1.0, 2.5])
@testset "polynomial trends of order $k" for k in (3, 5, 7, 8, 9, 12)
    J = local_legendre(k, 8); q = [-5.5, -4.0, -3.0] .- (k > 8)
    for kw in ((;), (; vol = PATH), (; gls = -10.0), (; gls = -10.0, vol = PATH), (; start = :fixed, gamma0 = 2.0)), c in (0.0, -10.0)
        F = dist_cdf(J, q, c; kw...)
        for D in (trend(k), ltrend(k)); @test maximum(abs, dist_cdf(D, q, c; kw...) - F) < 1e-10; end
    end
    @test maximum(abs, dist_cdf(detrend_first(trend(k)), q, -10.0) - dist_cdf(detrend_first(J), q, -10.0)) < 1e-10
    @test maximum(abs, dist_pdf(trend(k), q, -10.0) - dist_pdf(J, q, -10.0)) < 1e-8
end
@testset "the value that was wrong until 0.6.0, and the other statistics" begin
    @test dist_cdf(trend(8), [-4.0], 0.0)[1] ≈ 0.7051 atol = 5e-5            # (0.5774)
    for f in (D -> pt_cdf(D, [10.0, 20.0], -20.0, 0.0), D -> lm_cdf(D, [-5.0, -4.5], 0.0), D -> msb_cdf(D, [0.1], 0.0; gls = -20.0))
        @test f(trend(8)) ≈ f(ltrend(8)) atol = 1e-6
    end
end
@testset "dependent and nearly dependent trend functions" begin
    D(C) = X.Determ([0.0, 1.0], [C], "a"); q = [-3.0, -2.0]
    for kw in ((;), (; vol = PATH), (; gls = -10.0)), (E, Z) in ((D([1.0 0 1 2; 0 1 0 3]), trend(1)), (D([1.0 0 0; 0 1 0]), trend(1)), (D([1e-9 0; 0 1e9]), trend(1)), (D([0.0 1; 0 0]), trend(0)),
                    (fdesign(r -> [1.0, sin(8pi * r)^2, cos(8pi * r)^2]; K = 3), fdesign(r -> [1.0, cos(16pi * r)]; K = 2)))
        @test dist_cdf(E, q, -5.0; kw...) ≈ dist_cdf(Z, q, -5.0; kw...) atol = 1e-11
    end
    # exp(3r) and a neighbour 1e-7 away: the law of exp(3r) and r exp(3r), up to the distance
    @test (@test_logs (:warn, r"nearly linearly dependent") match_mode = :any dist_cdf(fdesign(r -> [1.0, r, exp(3r), exp(3.0000001r)]; K = 4), q, -5.0)) ≈
          dist_cdf(fdesign(r -> [1.0, r, exp(3r), r * exp(3r)]; K = 4), q, -5.0) atol = 1e-7
    # powers from order 14 on: right still, with a warning that names the cure
    @test (@test_logs (:warn, r"ltrend") match_mode = :any dist_cdf(trend(15), [-6.0, -5.0], 0.0)) ≈ dist_cdf(ltrend(15), [-6.0, -5.0], 0.0) atol = 1e-9
    @test X.resolved(trend(4)).C == trend(4).C
    @test X.nreg(X.resolved(trend(20))) >= 20
end
