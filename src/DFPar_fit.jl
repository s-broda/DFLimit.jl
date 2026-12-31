# A second-level table: F (and the density f) of ONE law as polynomials in q, for calls with many arguments.  F is analytic in q but for c0 > 0 at kink = -2 (lam c0)^{1/2}
# (a square root there), an end of panels.  Panels of width FITW, 24 on each side of the anchor; a panel takes 17, 33 and 65 values by the method (nested Chebyshev points),
# is checked at three points between them, and is stored as FITS polynomials of degree 15 in powers.  Where the check fails the panel is not used and the
# method's own values are.  A panel is used by a call exactly if FITMIN of the call's arguments lie in it, so that a call's values do not depend on earlier calls;
# a scalar call never uses it.  A shortcut: `DFLimit.shortcuts!`.
const FITW = 2.0; const FITS = 8; const FITMAX = 24
const FITMIN = Ref(100)                              # the arguments in a panel from which it is used
const FITCHK = Ref(1e-12)                            # the difference from the method's values between the nodes at which a panel is taken
const QUANMIN = Ref(40)                              # the number of quantiles of one law from which they start from the fit
mutable struct QFit; a0::Float64; st::Vector{Int8}; c::Vector{NTuple{16,Float64}}; end      # (panel k: st 0 not tried, 1 good, 2 not good)
QFit(Q::PQ2) = QFit(Q.c0 > 0 ? -2 * sqrt(Q.lam * Q.c0) - FITMAX * FITW : -FITMAX * FITW, zeros(Int8, 2FITMAX), fill(ntuple(_ -> NaN, 16), 2FITMAX * FITS))
const CP16 = let n = 16, x = [cos(pi * (2j - 1) / 32) for j in 1:16]      # values at 16 Chebyshev points -> powers of s
    T = zeros(n, n); T[1, 1] = 1; T[2, 2] = 1; for k in 3:n; T[2:n, k] .= 2 .* T[1:n-1, k-1]; T[:, k] .-= T[:, k-2]; end
    x, T, [(k == 0 ? 1 : 2) / n * cos(k * pi * (2j - 1) / 32) for k in 0:n-1, j in 1:n]       # (two steps: their product has entries of 1e4 that cancel, 4e-12 of F)
end
clen(c, s) = (b1 = 0.0; b2 = 0.0; for k in length(c):-1:2; b1, b2 = muladd(2s, b1, c[k] - b2), b1; end; muladd(s, b1, c[1] - b2))
"the panels ks of the fit A, of which none has been tried: values by fv, all of one round in one call"
function fitpanels!(A::QFit, ks::Vector{Int}, fv, tol::Float64)
    x = CC65[1]; pend = [(k, 0, zeros(65)) for k in ks]; ask = Float64[]; done = Tuple{Int,Vector{Float64}}[]; nxt(n) = n == 0 ? (1:4:65) : n == 17 ? (3:4:63) : (2:2:64)
    at(k, s) = A.a0 + FITW * (k - 1 + (s + 1) / 2)
    while !isempty(pend)
        empty!(ask); for (k, n, _) in pend, j in nxt(n); push!(ask, at(k, x[j])); end
        w = fv(ask); m = 0; next = similar(pend, 0)
        for (k, n, v) in pend
            for j in nxt(n); m += 1; v[j] = w[m]; end
            n = n == 0 ? 17 : 2n - 1; cv = (n == 17 ? CC17[2] : n == 33 ? CC33[2] : CC65[2]) * view(v, 1:64÷(n-1):65); t = max(abs(cv[n]), abs(cv[n-1]), abs(cv[n-2]))
            if t <= tol; push!(done, (k, cv)) elseif n < 65; push!(next, (k, n, v)) else; A.st[k] = 2; end      # (NaN: not good)
        end
        pend = next
    end
    isempty(done) && return nothing
    ck = (-0.8137, 0.0291, 0.7719); w = fv([at(k, s) for (k, _) in done for s in ck])
    for (i, (k, cv)) in enumerate(done)
        if !all(abs(clen(cv, ck[j]) - w[3i-3+j]) <= FITCHK[] for j in 1:3); A.st[k] = 2; continue; end
        for l in 1:FITS; A.c[FITS*(k-1)+l] = NTuple{16,Float64}(CP16[2] * (CP16[3] * [clen(cv, (2l - 1 + s) / FITS - 1) for s in CP16[1]])); end
        # (the powers of the FITS parts, at the same three points)
        A.st[k] = all(abs(fitval(A, at(k, ck[j])) - w[3i-3+j]) <= FITCHK[] for j in 1:3) ? 1 : 2
    end
    nothing
end
@inline fitpanel(A::QFit, q::Float64) = (z = (q - A.a0) / FITW; 0 <= z < 2FITMAX ? unsafe_trunc(Int, z) + 1 : 0)
@inline function fitval(A::QFit, q::Float64)
    z = (q - A.a0) * (FITS / FITW); i = unsafe_trunc(Int, z); s = 2 * (z - i) - 1
    @inbounds DFClassic.poly(A.c[i+1], s)
end
"F (which = 1) or f (2) at qs from the panels of Q's fit where they are used, the rest by the method fd"
function fitted(Q::PQ2, qs::AbstractVector{<:Real}, which::Int, fd)
    q = Float64[x for x in qs]; n = length(q); cnt = zeros(Int, 2FITMAX)
    A = Q.fits[which]; A === nothing && (A = Q.fits[which] = QFit(Q)); A = A::QFit
    @inbounds for i in 1:n; k = fitpanel(A, q[i]); k > 0 && (cnt[k] += 1); end
    ks = [k for k in 1:2FITMAX if cnt[k] >= FITMIN[] && A.st[k] == 0]
    isempty(ks) || fitpanels!(A, ks, x -> fd(Q, x), which == 1 ? 1e-13 : 5e-13)
    use = Bool[A.st[k] == 1 && cnt[k] >= FITMIN[] for k in 1:2FITMAX]; any(use) || return fd(Q, q)
    out = Vector{Float64}(undef, n); nb = cld(n, 4096); rest = [Int[] for _ in 1:nb]
    blk(j) = fitblock!(out, q, A, use, rest[j], 4096 * (j - 1) + 1, min(4096j, n))
    if n >= 20000 && nthr() > 1; Threads.@threads for j in 1:nb; blk(j); end; else; for j in 1:nb; blk(j); end; end
    r = reduce(vcat, rest); isempty(r) || (out[r] = fd(Q, q[r]))
    out
end
function fitblock!(out, q, A::QFit, use, rest, a, b)
    @inbounds for i in a:b; k = fitpanel(A, q[i]); if k > 0 && use[k]; out[i] = fitval(A, q[i]); else; push!(rest, i); end; end
end
"the quantiles ps: from the fit by Newton's method, then one Newton step with the method's F"
function pquantiles(Q::PQ2, ps::Vector{Float64}; x0::Real = -1.5, tol::Real = 1e-11)
    out = [NaN for _ in ps]; one(i) = (out[i] = pquantile(Q, ps[i]; x0, tol))
    (length(ps) < QUANMIN[] || above(Q) || Q.far) && (foreach(one, eachindex(ps)); return out)
    qa = pquantile(Q, minimum(ps); x0, tol); qb = pquantile(Q, maximum(ps); x0, tol)
    A = Q.fits[1]; A === nothing && (A = Q.fits[1] = QFit(Q)); B = Q.fits[2]; B === nothing && (B = Q.fits[2] = QFit(Q)); A = A::QFit; B = B::QFit
    ka = fitpanel(A, qa); kb = fitpanel(A, qb); (ka == 0 || kb == 0) && (foreach(one, eachindex(ps)); return out)
    # (a panel for every four quantiles at least)
    if 4 * (kb - ka + 1) > length(ps); foreach(one, eachindex(ps)); return out; end
    kA = [k for k in ka:kb if A.st[k] == 0]; isempty(kA) || fitpanels!(A, kA, x -> pcdf_direct(Q, x), 1e-13)
    kB = [k for k in ka:kb if B.st[k] == 0]; isempty(kB) || fitpanels!(B, kB, x -> ppdf_direct(Q, x), 5e-13)
    if !all(A.st[k] == 1 && B.st[k] == 1 for k in ka:kb); foreach(one, eachindex(ps)); return out; end
    e = [A.a0 + FITW * (ka - 1) + (i - 1) * FITW / FITS for i in 1:(kb-ka+1)*FITS+1]; e[end] = prevfloat(e[end]); Fe = [fitval(A, x) for x in e]
    for i in eachindex(ps)
        p = ps[i]; k = clamp(searchsortedlast(Fe, p), 1, length(e) - 1); a = e[k]; b = e[k+1]; x = (a + b) / 2
        for _ in 1:30; d = (p - fitval(A, x)) / fitval(B, x); xn = clamp(x + d, a, b); d = xn - x; x = xn; abs(d) < 1e-9 * max(1.0, abs(x)) && break; end
        out[i] = x
    end
    # (in the far tails the last step may be long against tol: the direct search there)
    d = (ps .- pcdf_direct(Q, out)) ./ [fitval(B, x) for x in out]
    for i in eachindex(ps); abs(d[i]) <= 1e-7 * max(1.0, abs(out[i])) ? (out[i] += d[i]) : one(i); end
    out
end
