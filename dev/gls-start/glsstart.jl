# GLS detrending when the initial observation does not vanish in the limit (prototype).
#
# Two statistics: the first observation enters the GLS regression with the weight one (Elliott, Rothenberg and Stock
# 1996; `first = :ers`) or with the weight (1 - abar^2)^{1/2} (Elliott 1999; `first = :elliott`).  In both the detrended
# path is J_g = J - (Theta g)' ell_x, with ell_x = (ell, J(0)) and g an orthonormal basis, so that
#
#     U_g + 1/2 = ell_x' A_x ell_x,   A_x = (a_1 a_1' - a_0 a_0')/2,   a_1 = e_1 - Theta g(1),   a_0 = e_N - Theta g(0),
#     V_g = int J^2 + ell_x' B_x ell_x,   B_x = Theta Theta' - Theta S - S' Theta'   (S ell_x = z = int g J).
#
# The pair is of the form of the paper's general pair with J(0) among the functionals, and the engine's transform of the
# stationary start takes the matrices as they are (nothing in DFLimit.jl is changed; internals are called).

using DFLimit, LinearAlgebra, Random, Printf, Statistics
const DL = DFLimit.DFDet

"""
    gls_start(D, cbar; first = :ers) -> (zero = Model, stat = Model, info)

The models of the GLS statistic for the design D: `zero` the start J(0) = 0, `stat` the stationary start (extended
matrices).  info: k (directions estimated at the rate sqrt(n)), eps (the span holds a continuous function that is one at
the origin; :ers only), the ranks.
"""
function gls_start(D::DL.Determ, cbar::Real; first::Symbol = :ers)
    first in (:ers, :elliott) || error("first must be :ers or :elliott")
    cbar = Float64(cbar); cbar < 0 || error("cbar < 0")
    K = DL.nreg(D); np = DL.npc(D); br = copy(D.br)
    K >= 1 || error("a design with deterministic terms")
    d0 = DL.dval(D, 0.0)
    jumps = DL.jumpsizes(D)[2]
    Zc = isempty(jumps) ? Matrix{Float64}(I, K, K) : nullspace(reduce(vcat, permutedims.(jumps)); atol = 1e-10)
    ers = first == :ers
    w = ers ? Inf : -2cbar                                   # the limit of n times the squared weight
    eps0 = false; g0 = zeros(K)
    if ers
        v = Zc' * d0
        if norm(v) > 1e-10 * max(1.0, norm(d0))
            eps0 = true; g0 = Zc * v ./ dot(v, v)            # continuous, d(0)' g0 = 1
        elseif norm(d0) > 1e-10
            error("d(0) != 0, but every continuous function in the span vanishes at the origin: not covered")
        end
        Mr = reduce(vcat, [permutedims(d0), permutedims.(jumps)...])
        Z = nullspace(Mr; atol = 1e-10 * max(1.0, maximum(abs, Mr)))
    else
        Z = Zc
    end
    k = size(Z, 2)
    ev(Cs, j, r) = [evalpoly(r - DL.poff(D, j), view(Cs[j], :, i)) for i in 1:size(Cs[j], 2)]
    Cd = [D.C[j] * Z for j in 1:np]; Cd1 = DL.dcoef.(Cd); Cd2 = DL.dcoef.(Cd1)
    C0 = [reshape(D.C[j] * g0, :, 1) for j in 1:np]; C01 = DL.dcoef.(C0)
    Cpsi = [Cd1[j] .- cbar .* Cd[j] for j in 1:np]
    Cpsi0 = [C01[j] .- cbar .* C0[j] for j in 1:np]
    Gp = DL.gram([hcat(Cpsi[j], Cpsi0[j]) for j in 1:np], br, D.loc)
    Xi = Gp[1:k, 1:k]; q0 = Gp[1:k, k+1]
    delta0 = ev(Cd, 1, 0.0); delta1 = ev(Cd, np, 1.0)
    psi0 = ev(Cpsi, 1, 0.0); psi1 = ev(Cpsi, np, 1.0)
    jl = Float64[]; vs = Vector{Float64}[]
    for j in 1:np-1
        lam = br[j+1]
        dd = ev(Cd, j + 1, lam) .- ev(Cd, j, lam)
        maximum(abs, dd; init = 0.0) < 1e-8 || error("delta not continuous at $lam")
        s1 = ev(Cd1, j + 1, lam) .- ev(Cd1, j, lam)
        maximum(abs, s1; init = 0.0) > 1e-12 && (push!(jl, lam); push!(vs, s1))
    end
    nj = length(jl)
    F = eps0 ? [hcat(Cd[j], Cd2[j], C0[j]) for j in 1:np] : [hcat(Cd[j], Cd2[j]) for j in 1:np]
    Gf = DL.gram(F, br, D.loc)
    E = eigen(Symmetric(Gf))
    keep = E.values .> 1e-11 * maximum(E.values)
    Uo = E.vectors[:, keep]; lv = E.values[keep]; p = length(lv)
    g = [F[j] * Uo * Diagonal(1 ./ sqrt.(lv)) for j in 1:np]
    Phi = Uo * Diagonal(sqrt.(lv)); Phid = Phi[1:k, :]; Phi2 = Phi[k+1:2k, :]
    phi0 = eps0 ? Phi[2k+1, :] : zeros(p)
    gat0 = ev(g, 1, 0.0); gat1 = ev(g, np, 1.0)
    N = 1 + nj + p; Nx = N + 1; iz = (2 + nj):N
    Hx = zeros(k, Nx)
    Hx[:, 1] .= psi1
    for i in 1:nj; Hx[:, 1+i] .= -vs[i]; end
    Hx[:, iz] .= -(Phi2 .- cbar^2 .* Phid)
    # the column of J(0) in eta.  Weight one: the first observation, u_1 with the regressor d(1/n), adds psi(0) J(0) to the
    # sum, which cancels the boundary term of the integral when no continuous function of the span is one at the origin;
    # when there is one, delta_0, the path is J - J(0) delta_0 and the column is -(psi(0) + int psi psi_0).  Elliott's
    # weight: the boundary term -psi(0) J(0) and the first observation's w delta(0) J(0).
    Hx[:, Nx] .= ers ? (eps0 ? -(psi0 .+ q0) : zeros(k)) : (-psi0 .+ w .* delta0)
    Xiw = ers ? Xi : Xi .+ w .* (delta0 * delta0')
    Theta = k == 0 ? zeros(Nx, p) : Hx' * (Xiw \ Phid)
    eps0 && (Theta[Nx, :] .+= phi0)
    S = zeros(p, Nx); S[:, iz] .= Matrix(I, p, p)
    a1 = zeros(Nx); a1[1] = 1; a1 .-= Theta * gat1
    a0 = zeros(Nx); a0[Nx] = 1; a0 .-= Theta * gat0
    Ax = (a1 * a1' .- a0 * a0') ./ 2
    Bx = Theta * Theta' .- Theta * S .- S' * Theta'; Bx = (Bx .+ Bx') ./ 2
    function eig(A)
        Ae = eigen(Symmetric(A))
        kp = abs.(Ae.values) .> 1e-10 * maximum(abs, Ae.values)
        Ae.vectors[:, kp], Ae.values[kp]
    end
    A = Ax[1:N, 1:N]; B = Bx[1:N, 1:N]
    L, Dv = eig(A); Lx, Dvx = eig(Ax)
    P = DL.Prep(D, k, p, nj, N, size(F[1], 1) - 1, br, g, jl, A, B, L, Dv, length(Dv), count(>(0), Dv), count(<(0), Dv),
                Matrix(Gp), zeros(N), [DL.poff(D, j) for j in 1:np], cbar)
    Mz = DL.Model(P, :zero, 0.0, N, A, B, L, Dv, length(Dv), count(>(0), Dv), count(<(0), Dv), 0.5, zeros(N), 0.5)
    Ms = DL.Model(P, :stationary, 0.0, Nx, Ax, Bx, Lx, Dvx, length(Dvx), count(>(0), Dvx), count(<(0), Dvx), 0.5, zeros(Nx), 0.5)
    (zero = Mz, stat = Ms, info = (; k, eps = eps0, p, nj, rank0 = (count(>(0), Dv), count(<(0), Dv)),
                                    rankx = (count(>(0), Dvx), count(<(0), Dvx))))
end

# the engine's estimate of t_* is laid for its own designs; here t_* is the first sign change of D_V on a fine grid
struct GSModel <: DL.TransformModel
    Mo::DL.Model
    r::Int; rp::Int; rm::Int; start::Symbol
    ts::Float64
end
DL.MWork(M::GSModel; kw...) = DL.MWork(M.Mo; kw...)
DL.mgfparts(M::GSModel, c::Float64, t::ComplexF64, W) = DL.mgfparts(M.Mo, c, t, W)
DL.tstar(M::GSModel, c::Real) = (M.ts, 1)
DL.dense_la(M::GSModel) = DL.dense_la(M.Mo)
DL.inner_model(M::GSModel) = M.Mo

function tstar_scan(Mo::DL.Model, c::Real)
    c = Float64(c); W = DL.MWork(Mo)
    f(t) = real(exp(DL.mgfparts(Mo, c, complex(t), W)[2]))
    h = 2e-3 * (1 + c * c / 2); a = 0.0
    for j in 1:200_000
        b = j * h
        if f(b) <= 0
            for _ in 1:100
                m = (a + b) / 2
                f(m) > 0 ? (a = m) : (b = m)
                b - a < 1e-13 * b && break
            end
            return (a + b) / 2
        end
        a = b
    end
    error("no zero of D_V found")
end

"""the outer contour of the model at c (built once per model and c)"""
function gs_path(Mo::DL.Model, c::Real; c0::Real = 0.0)
    ts = tstar_scan(Mo, c)
    hf, n, nt, rl = DL.path_rule(:auto, false, Mo, c, c0, nothing, pairs((;)))
    CP = DL.cpath(GSModel(Mo, Mo.r, Mo.rp, Mo.rm, Mo.start, ts), c; hfac = hf)
    (; CP, n, nt, ts)
end
function gs_cdf(pth, xs::Vector{Float64}; c0::Real = 0.0)
    DL.contour_eval(DL.line_refined(pth.CP, xs; c0), xs; c0, n = pth.n, ntail = pth.nt)[1]
end
function gs_quantile(pth, p::Real; lo = -8.0, hi = 3.0)
    for _ in 1:60
        m = (lo + hi) / 2
        gs_cdf(pth, [m])[1] < p ? (lo = m) : (hi = m)
        hi - lo < 1e-9 && break
    end
    (lo + hi) / 2
end

"""
    sim_gls(D, n, nrep; cbar, c, first = :ers, start = :zero, seed = 1) -> statistics

The finite-sample statistic: u_t = phi u_{t-1} + e_t, phi = 1 + c/n, the start u_0 zero or stationary (N(0, 1/(1 -
phi^2))); the GLS regression at abar = 1 + cbar/n with the first observation weighted by one (:ers) or by (1 -
abar^2)^{1/2} (:elliott); the t-ratio of Delta ytilde_t on ytilde_{t-1}, t = 2..n.
"""
function sim_gls(D::DL.Determ, n::Int, nrep::Int; cbar::Real, c::Real, first::Symbol = :ers, start::Symbol = :zero, seed::Int = 1)
    X = DL.regmat(D, n); K = size(X, 2)
    abar = 1 + cbar / n; phi = 1 + c / n
    w1 = first == :ers ? 1.0 : sqrt(1 - abar^2)
    Xa = copy(X); Xa[2:end, :] .-= abar .* X[1:end-1, :]; Xa[1, :] .*= w1
    Fq = qr(Xa); Q = Matrix(Fq.Q); Rm = Fq.R
    sd0 = start == :stationary ? 1 / sqrt(1 - phi^2) : 0.0
    out = Vector{Float64}(undef, nrep)
    chunks = collect(Iterators.partition(1:nrep, cld(nrep, 4 * Threads.nthreads())))
    Threads.@threads :dynamic for ic in eachindex(chunks)
        rng = Random.Xoshiro(seed * 1_000_003 + ic)
        e = zeros(n); y = zeros(n); ya = zeros(n); yt = zeros(n); qa = zeros(K); bet = zeros(K)
        for rep in chunks[ic]
            randn!(rng, e)
            u = sd0 * randn(rng)
            for i in 1:n; u = phi * u + e[i]; y[i] = u; end
            ya[1] = w1 * y[1]
            for i in 2:n; ya[i] = y[i] - abar * y[i-1]; end
            mul!(qa, transpose(Q), ya); bet .= Rm \ qa
            mul!(yt, X, bet); @. yt = y - yt
            syy = 0.0; syd = 0.0; sdd = 0.0
            for i in 2:n
                l = yt[i-1]; d = yt[i] - yt[i-1]
                syy += l * l; syd += l * d; sdd += d * d
            end
            b = syd / syy
            out[rep] = b / sqrt((sdd - b * syd) / (n - 2) / syy)
        end
    end
    out
end

ecdf(v, x) = count(<=(x), v) / length(v)
