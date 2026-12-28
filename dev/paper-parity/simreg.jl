# Simulated regressions for the three statistics from any start under regimes, for the checks of this folder.
# u_t = (1 + c_i/n) u_{t-1} + om_i e_t on regime i, om scaled so that the mean of om^2 is one; u_0 = 0, gamma0 sqrt(n)
# (:fixed) or normal with the stationary variance of the first regime (:stationary).
using LinearAlgebra, Random
const DL = DFLimit.DFDet
"""the t-ratio for phi = 1 + c0/n: stat = :onestep (y_t on d(t/n), y_{t-1}), :first (`detrend_first`: detrended, then
without the observations after a jump) or :gls (detrended at cbar, the first observation with weight one; :weighted with
(1 - abar^2)^{1/2})"""
function simreg(D::Determ, n::Int, nrep::Int; stat::Symbol = :onestep, cbar::Float64 = -13.5, c = 0.0, vol = volpath(Float64[]), start::Symbol = :zero,
                gamma0::Float64 = 0.0, c0::Float64 = 0.0, seed::Int = 1)
    X = DL.regmat(D, n); K = size(X, 2); nr = length(vol.om); cr = c isa Real ? fill(Float64(c), nr) : Float64.(c)
    rg = [DL.vol_regime(vol, t / n) for t in 1:n]; phi = 1 .+ cr[rg] ./ n; om = vol.om[rg]
    sd0 = start == :stationary ? om[1] / sqrt(1 - phi[1]^2) : 0.0; u00 = start == :fixed ? gamma0 * sqrt(n) : 0.0
    skip = falses(n); stat in (:gls, :weighted) || for T in DL.jumpdates(DL.prep(D), n); skip[T+1] = true; end
    abar = 1 + cbar / n; Xa = copy(X); Xa[2:end, :] .-= abar .* X[1:end-1, :]
    w1 = stat == :weighted ? sqrt(1 - abar^2) : 1.0; Xa[1, :] .*= w1
    ga = stat in (:gls, :weighted) ? pinv(Xa) : pinv(X)                          # K x n: the coefficients
    keep = [t for t in 2:n if !skip[t]]
    Q1 = Matrix(qr(X[keep, :]).Q)[:, 1:K]                           # the one-step regression: d partialled out
    out = Vector{Float64}(undef, nrep); chunks = collect(Iterators.partition(1:nrep, cld(nrep, 4 * Threads.nthreads())))
    Threads.@threads :dynamic for ic in eachindex(chunks)
        rng = Random.Xoshiro(seed * 1_000_003 + ic); m = length(keep)
        y = zeros(n); ya = zeros(n); yt = zeros(n); b = zeros(K); l = zeros(m); d = zeros(m); q = zeros(K)
        for rep in chunks[ic]
            u = u00 + sd0 * randn(rng)
            for t in 1:n; u = phi[t] * u + om[t] * randn(rng); y[t] = u; end
            if stat == :onestep
                for (i, t) in enumerate(keep); l[i] = y[t-1]; d[i] = y[t] - y[t-1]; end
                mul!(q, Q1', l); mul!(l, Q1, q, -1, 1); mul!(q, Q1', d); mul!(d, Q1, q, -1, 1)
            else
                if stat in (:gls, :weighted)
                    ya[1] = w1 * y[1]; for t in 2:n; ya[t] = y[t] - abar * y[t-1]; end
                    mul!(b, ga, ya)
                else
                    mul!(b, ga, y)
                end
                yt .= y; mul!(yt, X, b, -1, 1)
                for (i, t) in enumerate(keep); l[i] = yt[t-1]; d[i] = yt[t] - yt[t-1]; end
            end
            syy = dot(l, l); syd = dot(l, d); sdd = dot(d, d); bh = syd / syy
            out[rep] = (bh - c0 / n) / sqrt((sdd - bh * syd) / (m - 1 - (stat == :onestep ? K : 0)) / syy)
        end
    end
    out
end
ecdf(v, x) = count(<=(x), v) / length(v)
