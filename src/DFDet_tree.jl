# =====================================================================================================================
# Many regimes: the transform on the imaginary axis by blocks of regimes, the regimes merged beforehand
# =====================================================================================================================
# The two sweeps of DFDet_step.jl visit every regime at every t.  Here the regimes are merged once per law into blocks, and
# one evaluation at t visits about sqrt(2 |t| / TREE_X) blocks whatever the number of regimes.
#
# On a block [a, b] of regimes let Phi(r, u) be the transfer matrix of u' = [c omega^2; -2t -c] u from u to r.  The block
# enters the transform through
#
#     M = Phi(b, a),    R_i = int g_i(r) Phi_1.(r, a) dr,    V_i = int g_i(r) Phi(b, r) e_2 dr,
#     L_ji = int int_{r < u} g_j(u) g_i(r) Phi_12(u, r) dr du          (g_i the trend functions, all integrals over [a, b]),
#
# together the (2 + p) x (2 + p) matrix E = [M V; R L].  A block 1 followed by a block 2 is the block
#
#     E = [M_2; R_2] [M_1 V_1] + [0 V_2; R_1 L_1 + L_2].                                                             (*)
#
# Every entry is an entire function of t with real Taylor coefficients (those of theta^2 = c^2 - 2 t omega^2 in cosh(theta x)
# and sinh(theta x)/theta), of the size x^k/(2k)! with x = 2 |t| (int omega^2)(b - a), so that for x <= TREE_X = 32 nineteen
# or so coefficients give it to rounding.  The coefficients of one regime are closed forms (`tree_leaf!`), those of a block
# follow from (*) by multiplication of polynomials (`tree_merge!`) along a binary tree; no quadrature and no exponential.
# A block carries the t up to which it may be used, x <= TREE_X and |c| (b - a) <= TREE_C (less above the unit root); an evaluation takes the largest
# blocks that its t allows.  Blocks end at the jumps of the trend functions, whose J(a) are functionals.
#
# The evaluation (`tree_eval!`) is that of `step_parts!` with blocks for sub-steps: Psi backward and F forward, with
# T_i = R_i Psi(a), F_i = R_i F(a) (psi and F as the vectors of the solution at the left end of the block) and the running sum
# H_i of the F_i,
#
#     W Cov{z_i, z_j} = sum over blocks { T_i (H_j + F_j) + T_j H_i } - W L_ji:
#
# F(u) Psi(r) - F(r) Psi(u) = - W Phi_12(r, u) turns the product of the two integrals over the block into the one over the
# ordered pairs.  At t = i tau a polynomial with real coefficients is two real Horner sums in -tau^2.  TREE_W values of t are
# taken together, in loops over them that the compiler vectorizes.  The linear algebra at the end is of the order of the
# design (3 to 6), without LAPACK, and the coefficients of D(., t) come from the Hessenberg form instead of the eigenvalues.
#
# The table of the formula along parabolas (`DFPar.parab2`), which needs the transform at t = i z^2 only, takes this route for
# every `StepModel`; STEP_TREE[] = false returns to the two sweeps, which everything else (t_*, the paths of the checked
# computation) uses in any case.
"""STEP_TREE[]: the table of the formula along parabolas takes its transforms at many regimes from the merged blocks (true) or from the
two sweeps (false); the same values to rounding"""
const STEP_TREE = Ref(true)
"""the largest 2 |t| (int omega^2) (length) and the largest |c| (length) of a block; the size of the first term left out of its
Taylor series.  Where a c is above zero the smaller limits TREE_XUP and TREE_CUP hold: there E[.] carries e^{c h} with a transform of the size
e^{-c h}, and a longer block loses the digits between (a cubic trend, c = 3.6, gamma0 = 2.4: F off by 9e-10 at (32, 4))"""
const TREE_X = Ref(32.0)
const TREE_C = Ref(4.0)
const TREE_XUP = Ref(16.0)
const TREE_CUP = Ref(1.0)
const TREE_DEL = Ref(1e-17)
const TREE_W = 16                                    # the number of t taken together
# every a b + c of an expression as muladd(a, b, c) (as MuladdMacro.jl; not within indices): one rounding instead of two, one
# instruction where the machine has it
fuse_terms!(ts, x, sg) = (x isa Expr && x.head === :call && x.args[1] in (:+, :-) && length(x.args) >= 3) ?
    (fuse_terms!(ts, x.args[2], sg); foreach(a -> push!(ts, (a, x.args[1] === :- ? -sg : sg)), x.args[3:end]); ts) : push!(ts, (x, sg))
function fuse_sum(ts)
    isp((x, _)) = x isa Expr && x.head === :call && x.args[1] === :* && length(x.args) >= 3
    fac((x, sg)) = (a = fuse(x.args[2]); (sg < 0 ? :(-$a) : a, length(x.args) == 3 ? fuse(x.args[3]) : Expr(:call, :*, map(fuse, x.args[3:end])...)))
    val(t) = t[2] < 0 ? :(-$(fuse(t[1]))) : fuse(t[1])
    ts = copy(ts); j = something(findfirst(!isp, ts), 1)                # (the first term that is no product starts the sum)
    acc = val(popat!(ts, j))
    for t in ts
        if isp(t); a, b = fac(t); acc = :(muladd($a, $b, $acc)); else; acc = t[2] < 0 ? :($acc - $(fuse(t[1]))) : :($acc + $(fuse(t[1]))); end
    end
    acc
end
function fuse(x)
    x isa Expr || return x
    x.head === :ref && return x
    x.head === :call && x.args[1] in (:+, :-) && length(x.args) >= 3 && return fuse_sum(fuse_terms!(Any[], x, 1))
    if x.head in (:(+=), :(-=)) && (x.args[1] isa Symbol || x.args[1].head === :ref)
        return Expr(:(=), x.args[1], fuse_sum(fuse_terms!(Any[(x.args[1], 1)], x.args[2], x.head === :(+=) ? 1 : -1)))
    end
    Expr(x.head, map(fuse, x.args)...)
end
macro fused(x); esc(fuse(x)); end

const UPTILT = Ref(true)                             # (false: the terminal value of `step_parts!` above the unit root too)
const TREE_NTHR = 1500
const TREE_DMAX = 40

const INVFAC = [1 / prod(Float64.(1:k); init = 1.0) for k in 0:170]
@inline invfac(k::Int) = @inbounds INVFAC[k+1]

mutable struct TreeModel <: TransformModel
    M::StepModel
    tcap::Float64                                    # the tree serves |t| <= tcap (rebuilt by `tree_grow!` when more is asked for)
    del::Float64
    X::Float64; cm::Float64                          # the limits TREE_X and TREE_C, or TREE_XUP and TREE_CUP
    # the leaves (the regimes, cut where a regime is too long for one block): length, omega^2, c, piece, left end, jump date
    l::Vector{Float64}; om2::Vector{Float64}; c::Vector{Float64}; pc::Vector{Int}; r0::Vector{Float64}; jidx::Vector{Int}
    # the nodes: offset into E, degree, the largest |t|, (int omega^2)(length), the two parts (a leaf: minus its number, 0)
    off::Vector{Int}; deg::Vector{Int}; tn::Vector{Float64}; Vh::Vector{Float64}; lft::Vector{Int}; rgt::Vector{Int}
    roots::Vector{Int}; rootj::Vector{Int}           # the roots, one a stretch between jumps, and the jump at their left end
    E::Vector{Float64}                               # the coefficients: rows x columns x (0:deg) a node (`tree_ld`)
end
inner_model(T::TreeModel) = inner_model(T.M)
Base.getproperty(T::TreeModel, s::Symbol) = s === :start ? getfield(T, :M).start : s === :g0 ? getfield(T, :M).g0 : getfield(T, s)

"the degree at which the Taylor series of a block with 2 |t| (int omega^2)(length) = x is cut: x^d/(2d + 1)! <= del"
function tree_deg(x::Float64, del::Float64)
    d = 1; a = x / 6
    while a > del && d < TREE_DMAX; d += 1; a *= x / ((2d) * (2d + 1)); end
    d
end
"""the z up to which the transform at i z^2 is needed: |D| about exp(sum l (Re theta + c)), so |D|^{-1/2} < tol from
sum l (Re theta + c) = 2 log(1/tol) on; a margin for the factors that are not exponential"""
function tree_zcap(M::StepModel, tol::Float64)
    lev = 2 * log(1 / tol) + 8; z = 8.0
    while z < 1e4
        s = 0.0; t = 2 * z * z
        @inbounds @simd for i in eachindex(M.l)
            c2 = M.c[i]^2; s += M.l[i] * (sqrt((sqrt(c2 * c2 + (t * M.om2[i])^2) + c2) / 2) + M.c[i])
        end
        s >= lev && break
        z *= 1.2
    end
    z
end

tree_model(M::StepModel, tol::Float64; reuse::Bool = false) = tree_build(M, tree_zcap(M, tol)^2, TREE_DEL[]; reuse)
"""the coefficients' memory: with reuse the task's own, which the next model of the same task overwrites (`parab2`, whose model lives
until its grid is made; some megabytes a law, which the garbage collector would otherwise have to follow)"""
function tree_mem(len::Int, reuse::Bool)
    reuse || return Vector{Float64}(undef, len)
    E = get!(() -> Float64[], task_local_storage(), :dflimit_tree)::Vector{Float64}
    length(E) < len && (resize!(empty!(E), len); sizehint!(E, len))
    E
end
"the rows of a coefficient matrix as stored: 2 + p, filled up to an even number (the products go by pairs of rows)"
tree_ld(p::Int) = 2 * ((3 + p) >> 1)
function tree_build(M::StepModel, tcap::Float64, del::Float64; reuse::Bool = false)
    n0 = length(M.l); up = any(>(0), M.c); X = up ? TREE_XUP[] : TREE_X[]; cm = up ? TREE_CUP[] : TREE_C[]; p = M.P.p
    n = 0
    @inbounds for i in 1:n0; n += tree_cut(M, i, tcap, X, cm); end
    l = Vector{Float64}(undef, n); om2 = Vector{Float64}(undef, n); c = Vector{Float64}(undef, n); r0 = Vector{Float64}(undef, n)
    pc = Vector{Int}(undef, n); jidx = Vector{Int}(undef, n); k = 0
    @inbounds for i in 1:n0
        ns = tree_cut(M, i, tcap, X, cm); h = M.l[i] / ns
        for m in 1:ns
            k += 1; l[k] = h; om2[k] = M.om2[i]; c[k] = M.c[i]; pc[k] = M.pc[i]; r0[k] = M.r0[i] + (m - 1) * h; jidx[k] = m == 1 ? M.jidx[i] : 0
        end
    end
    T = TreeModel(M, tcap, del, X, cm, l, om2, c, pc, r0, jidx, Int[], Int[], Float64[], Float64[], Int[], Int[], Int[], Int[], Float64[])
    for v in (T.off, T.deg, T.tn, T.Vh, T.lft, T.rgt); sizehint!(v, 2n); end
    # the nodes first (degrees and places), then their coefficients, the subtrees below `jobs` on the threads
    i1 = 1; len = 0; jobs = Int[]; small = max(48, n >> 3); nt = n >= TREE_NTHR && !haskey(task_local_storage(), :dflimit_serial) ? Threads.nthreads() : 1       # (below it waking them costs as much)
    while i1 <= n
        i2 = i1; while i2 < n && jidx[i2+1] == 0; i2 += 1; end
        nd, _, _, _, len = tree_node!(T, i1, i2, len, jobs, nt > 1 ? small : typemax(Int))
        push!(T.roots, nd); push!(T.rootj, jidx[i1]); i1 = i2 + 1
    end
    T.E = tree_mem(len, reuse)
    if length(jobs) > 2
        Threads.@threads :dynamic for j in jobs; tree_fill!(T, TreeLeafWork(M.P), j, Val((p + 3) >> 1), 0); end
        for nd in T.roots; tree_fill!(T, TreeLeafWork(M.P), nd, Val((p + 3) >> 1), small); end
    else
        W = TreeLeafWork(M.P); for nd in T.roots; tree_fill!(T, W, nd, Val((p + 3) >> 1), 0); end
    end
    T
end
"into how many leaves regime i is cut"
@inline tree_cut(M::StepModel, i::Int, tcap::Float64, X::Float64, cm::Float64) =
    @inbounds max(1, ceil(Int, M.l[i] * sqrt(2 * tcap * M.om2[i] / X)), ceil(Int, abs(M.c[i]) * M.l[i] / cm))
"""the nodes over the leaves i1:i2, without their coefficients: (number, int omega^2, length, int |c|, length of E so far); a leaf's
lft is minus its number; `jobs` collects the largest nodes of at most `small` leaves"""
function tree_node!(T::TreeModel, i1::Int, i2::Int, len::Int, jobs::Vector{Int}, small::Int)
    top = i2 - i1 < small; sm = top ? 0 : small
    if i1 == i2
        h = T.l[i1]; V = T.om2[i1] * h; ch = abs(T.c[i1]) * h; a = -i1; b = 0
    else
        im_ = (i1 + i2) >> 1
        a, Va, ha, ca, len = tree_node!(T, i1, im_, len, jobs, sm); b, Vb, hb, cb, len = tree_node!(T, im_ + 1, i2, len, jobs, sm)
        V = Va + Vb; h = ha + hb; ch = ca + cb
    end
    Vh = V * h; tn = ch > T.cm * (1 + 1e-9) ? -1.0 : min(T.tcap, T.X * (1 + 1e-9) / (2 * Vh))      # (tn < 0: not to be used)
    d = tn < 0 ? -1 : tree_deg(2 * tn * Vh, T.del); p = T.M.P.p
    push!(T.off, len); push!(T.deg, d); push!(T.tn, tn); push!(T.Vh, Vh); push!(T.lft, a); push!(T.rgt, b)
    nd = length(T.off); top && small < typemax(Int) && small > 0 && push!(jobs, nd)
    nd, V, h, ch, len + (d + 1) * tree_ld(p) * (2 + p)
end
"the coefficients of the node nd and of those below it that have more than `done` leaves"
function tree_fill!(T::TreeModel, W, nd::Int, ::Val{NV}, done::Int) where {NV}
    a = T.lft[nd]
    a < 0 && return done > 0 ? 1 : (tree_leaf!(T, W, nd, -a); 1)
    b = T.rgt[nd]
    n = tree_fill!(T, W, a, Val(NV), done) + tree_fill!(T, W, b, Val(NV), done)
    n > done && T.tn[nd] >= 0 && tree_merge!(T.E, T.off[nd], T.off[a], T.off[b], T.deg[nd], T.deg[a], T.deg[b], 2 + T.M.P.p, Val(NV))
    n
end

"work space for the leaves: the trend functions on the leaf, and the numbers that depend on (c h)^2 only, kept from leaf to leaf"
mutable struct TreeLeafWork
    q::Matrix{Float64}                               # coefficients in (r - r0)/h
    ga::Float64; ng::Int; d::Int                     # (c h)^2, the number of coefficients and the degree they are made for
    Cc::Vector{Float64}; Sc::Vector{Float64}
    mC::Matrix{Float64}; mS::Matrix{Float64}; vC::Matrix{Float64}; vS::Matrix{Float64}; w::Array{Float64,3}
end
function TreeLeafWork(P::Prep)
    m = maximum(size(G, 1) for G in P.g; init = 1); K = TREE_DMAX + 1; z() = zeros(m, K)
    TreeLeafWork(zeros(m, P.p), NaN, 0, -1, zeros(K), zeros(K), z(), z(), z(), z(), zeros(m, m, K))
end
"""the integrals of one regime for the powers t^k, k <= d, that depend on (c h)^2 = ga only: with x = r/h, y = -2 omega^2 h^2,
C = cosh(theta r) = sum_e (theta h)^e x^e/e! and S = sinh(theta r)/theta over even e, (theta h)^{2m} = {(c h)^2 + y t}^m; the
integrals against x^a are int_0^1 x^a x^e = 1/(e + a + 1), int_0^1 x^a (1 - x)^e/e! = a!/(e + a + 1)! and
int_0^1 u^b int_0^u x^a (u - x)^{e+1}/(e + 1)! dx du = a!/{(e + a + 2)! (e + a + b + 3)}"""
@noinline function tree_consts!(W::TreeLeafWork, ga::Float64, ng::Int, d::Int)
    W.ga = ga; W.ng = ng; W.d = d; mC = W.mC; mS = W.mS; vC = W.vC; vS = W.vS; w = W.w
    @inbounds for k in 1:d+1
        Cc = 0.0; Sc = 0.0
        for a in 1:ng; mC[a, k] = 0; mS[a, k] = 0; vC[a, k] = 0; vS[a, k] = 0; for b in 1:ng; w[b, a, k] = 0; end; end
        B = 1.0; jj = 0
        while true                                   # B = binomial(k - 1 + jj, k - 1) (c h)^{2 jj}
            e = 2 * (k - 1 + jj); f0 = B * invfac(e); f1 = B * invfac(e + 1); fa = B
            Cc += f0; Sc += f1
            for a in 0:ng-1
                a > 0 && (fa *= a)
                mC[a+1, k] += f0 / (e + a + 1); mS[a+1, k] += f1 / (e + a + 2)
                vC[a+1, k] += fa * invfac(e + a + 1); v2 = fa * invfac(e + a + 2); vS[a+1, k] += v2
                for b in 0:ng-1; w[b+1, a+1, k] += v2 / (e + a + b + 3); end
            end
            jj += 1; B *= ga * (k - 1 + jj) / jj
            (B * invfac(e + 2) <= 1e-18 * Cc || e > 120) && break
        end
        W.Cc[k] = Cc; W.Sc[k] = Sc
    end
    nothing
end
"the coefficients of one regime (or piece of one) of length h with constant omega^2 and c, in closed form (`tree_consts!`)"
@fused function tree_leaf!(T::TreeModel, W::TreeLeafWork, nd::Int, i::Int)
    P = T.M.P; p = P.p; ld = tree_ld(p); E = T.E
    @inbounds begin
        h = T.l[i]; w2 = T.om2[i]; c = T.c[i]; j = T.pc[i]; d = T.deg[nd]; o = T.off[nd]; q = W.q
        G = P.g[j]; dx = T.r0[i] - P.off[j]; ng = size(G, 1); ch = c * h; ga = ch * ch
        # (equal regimes have lengths equal to rounding only)
        (abs(ga - W.ga) <= 1e-13 * ga && ng <= W.ng && d <= W.d) || tree_consts!(W, ga, max(ng, W.ng), max(d, W.d, 6))
        for s in 1:p                                 # the Taylor shift to r0 (repeated Horner), then the scale h
            for a in 1:ng; q[a, s] = G[a, s]; end
            for a in 1:ng-1, b in ng-1:-1:a; q[b, s] = muladd(dx, q[b+1, s], q[b, s]); end
            f = 1.0; for a in 2:ng; f *= h; q[a, s] *= f; end
        end
        y = -2 * w2 * h * h; yk = 1.0; st = ld * (2 + p); mC = W.mC; mS = W.mS; vC = W.vC; vS = W.vS; w = W.w; prv = 0.0; w2h = w2 * h; w2h2 = w2h * h; w2h3 = w2h2 * h
        for k in 1:d+1
            ok = o + st * (k - 1); Sc = W.Sc[k]; Cc = W.Cc[k]
            E[ok+1] = yk * (Cc + ch * Sc); E[ok+2] = prv; prv = -2 * h * yk * Sc
            E[ok+ld+1] = w2h * yk * Sc; E[ok+ld+2] = yk * (Cc - ch * Sc)
            if ng == 2                               # (linear pieces, the usual case, written out)
                c1 = h * yk; c2 = w2h2 * yk; c3 = w2h3 * yk
                m1 = muladd(ch, mS[1, k], mC[1, k]) * c1; m2 = muladd(ch, mS[2, k], mC[2, k]) * c1; n1 = mS[1, k] * c2; n2 = mS[2, k] * c2
                a1 = vS[1, k] * c2; a2 = vS[2, k] * c2; b1 = muladd(-ch, vS[1, k], vC[1, k]) * c1; b2 = muladd(-ch, vS[2, k], vC[2, k]) * c1
                w11 = w[1, 1, k] * c3; w21 = w[2, 1, k] * c3; w12 = w[1, 2, k] * c3; w22 = w[2, 2, k] * c3
                for s in 1:p
                    g1 = q[1, s]; g2 = q[2, s]; os = ok + ld * (1 + s)
                    E[ok+2+s] = muladd(g1, m1, g2 * m2); E[ok+ld+2+s] = muladd(g1, n1, g2 * n2)
                    E[os+1] = muladd(g1, a1, g2 * a2); E[os+2] = muladd(g1, b1, g2 * b2)
                    z1 = muladd(g1, w11, g2 * w12); z2 = muladd(g1, w21, g2 * w22)
                    for u in 1:p; E[os+2+u] = muladd(z1, q[1, u], z2 * q[2, u]); end
                end
            else
                for s in 1:p
                    r1 = 0.0; r2 = 0.0; v1 = 0.0; v2 = 0.0; os = ok + ld * (1 + s)
                    for a in 1:ng
                        g = q[a, s]; r1 = muladd(g, muladd(ch, mS[a, k], mC[a, k]), r1); r2 = muladd(g, mS[a, k], r2)
                        v1 = muladd(g, vS[a, k], v1); v2 = muladd(g, muladd(-ch, vS[a, k], vC[a, k]), v2)
                    end
                    E[ok+2+s] = h * yk * r1; E[ok+ld+2+s] = w2h2 * yk * r2
                    E[os+1] = w2h2 * yk * v1; E[os+2] = h * yk * v2
                    for u in 1:p; E[os+2+u] = 0.0; end
                    for b in 1:ng
                        acc = 0.0; for a in 1:ng; acc = muladd(q[a, s], w[b, a, k], acc); end
                        acc *= w2h3 * yk
                        for u in 1:p; E[os+2+u] = muladd(acc, q[b, u], E[os+2+u]); end
                    end
                end
            end
            if isodd(p); for s in 1:2+p; E[ok+ld*s] = 0.0; end; end      # (the filled-up row)
            yk *= y
        end
    end
    nothing
end
# pairs of doubles, for the products
const Dbl2 = NTuple{2,VecElement{Float64}}
@inline d2fma(a::Dbl2, b::Dbl2, c::Dbl2) = ccall("llvm.fmuladd.v2f64", llvmcall, Dbl2, (Dbl2, Dbl2, Dbl2), a, b, c)
@inline d2add(a::Dbl2, b::Dbl2) = (VecElement(a[1].value + b[1].value), VecElement(a[2].value + b[2].value))
@inline d2mul(a::Dbl2, b::Dbl2) = (VecElement(a[1].value * b[1].value), VecElement(a[2].value * b[2].value))
@inline d2(x::Float64) = (VecElement(x), VecElement(x))
@inline d2load(p::Ptr{Float64}, i::Int) = unsafe_load(Ptr{Dbl2}(p + 8i))
@inline d2store!(p::Ptr{Float64}, i::Int, v::Dbl2) = unsafe_store!(Ptr{Dbl2}(p + 8i), v)
@inline d2acc(s::NTuple{NV,Dbl2}, z::Ptr{Float64}, y::Dbl2) where {NV} = ntuple(m -> (Base.@_inline_meta; d2fma(d2load(z, 2m - 2), y, s[m])), Val(NV))
const D2Acc{NV} = NTuple{2,NTuple{NV,Dbl2}}
"one term of the convolution for NC columns: the two columns of Z = [M; R] at zb times the pairs y of the columns at ya"
@inline d2cols(S::NTuple{NC,D2Acc{NV}}, zb::Ptr{Float64}, ya::Ptr{Float64}, ld::Int) where {NC,NV} =
    ntuple(j -> (Base.@_inline_meta; yj = ya + 8ld * (j - 1); (d2acc(S[j][1], zb, d2(unsafe_load(yj))), d2acc(S[j][2], zb + 8ld, d2(unsafe_load(yj + 8))))), Val(NC))
@inline d2colstore!(p::Ptr{Float64}, S::NTuple{NC,D2Acc{NV}}, ld::Int) where {NC,NV} =
    (ntuple(j -> (Base.@_inline_meta; pj = p + 8ld * (j - 1); ntuple(m -> (Base.@_inline_meta; d2store!(pj, 2m - 2, d2add(S[j][1][m], S[j][2][m])); 0), Val(NV))), Val(NC)); nothing)
@inline d2addto!(p::Ptr{Float64}, a::Ptr{Float64}, ::Val{N}) where {N} =
    (ntuple(m -> (Base.@_inline_meta; d2store!(p, 2m - 2, d2add(d2load(p, 2m - 2), d2load(a, 2m - 2))); 0), Val(N)); nothing)
"""the block of the blocks a and b (a first): the polynomial product (*), offsets o, oa, ob and degrees d, da, db, q = 2 + p columns,
2 NV rows as stored; the coefficient of t^k for four or two columns at a time, its sum over k_1 + k_2 = k kept in registers"""
function tree_merge!(Ev::Vector{Float64}, o::Int, oa::Int, ob::Int, d::Int, da::Int, db::Int, q::Int, ::Val{NV}) where {NV}
    ld = 2NV; st = ld * q
    GC.@preserve Ev begin
        E = pointer(Ev); po = E + 8o; pa = E + 8oa; pb = E + 8ob
        for k in 0:d
            ka = max(0, k - db); kb = min(k, da); pk = po + 8st * k; ya = pa + 8st * ka; zb = pb + 8st * (k - ka); j = 0
            while j < q
                nc = q - j >= 4 ? 4 : q - j >= 2 ? 2 : 1
                if nc == 4; tree_cols!(pk, ya, zb, ld, st, kb - ka + 1, Val(NV), Val(4))
                elseif nc == 2; tree_cols!(pk, ya, zb, ld, st, kb - ka + 1, Val(NV), Val(2))
                else; tree_cols!(pk, ya, zb, ld, st, kb - ka + 1, Val(NV), Val(1)); end
                j += nc; pk += 8ld * nc; ya += 8ld * nc
            end
            pk = po + 8st * k
            if NV > 1 && k <= da                     # + [0 0; R_1 L_1]
                for i in 0:q-1; d2addto!(pk + 8ld * i + 16, pa + 8 * (st * k + ld * i + 2), Val(NV - 1)); end
            end
            if k <= db                               # + [0 V_2; 0 L_2]
                for i in 2:q-1; d2addto!(pk + 8ld * i, pb + 8 * (st * k + ld * i), Val(NV)); end
            end
        end
    end
    nothing
end
@inline function tree_cols!(pk::Ptr{Float64}, ya::Ptr{Float64}, zb::Ptr{Float64}, ld::Int, st::Int, n::Int, ::Val{NV}, ::Val{NC}) where {NV,NC}
    z = ntuple(_ -> d2(0.0), Val(NV)); S = ntuple(_ -> (z, z), Val(NC))
    for _ in 1:n; S = d2cols(S, zb, ya, ld); ya += 8st; zb -= 8st; end
    d2colstore!(pk, S, ld)
end

# ------------------------------------------------------------------ the evaluation ---------------------------------
"the work space of `tree_eval!`: arrays with TREE_W values of t first, real and imaginary parts apart"
mutable struct TreeWork
    tau::Vector{Float64}; x::Vector{Float64}         # t = i tau, -tau^2
    blk::Vector{Int}; bj::Vector{Int}                # the blocks taken and the jump at their left ends
    Mr::Array{Float64,3}; Mi::Array{Float64,3}       # the transfer matrices: lanes x 4 x blocks
    pr::Array{Float64,3}; pi::Array{Float64,3}       # Psi's vector at the left ends: lanes x 2 x blocks
    ls::Matrix{Float64}                              # its log scale
    fr::Matrix{Float64}; fi::Matrix{Float64}; as::Vector{Float64}     # F's vector and log scale
    Rr::Array{Float64,3}; Ri::Array{Float64,3}       # R: lanes x 2 x p
    Lr::Vector{Float64}; Li::Vector{Float64}
    Tr::Matrix{Float64}; Ti::Matrix{Float64}; Hr::Matrix{Float64}; Hi::Matrix{Float64}; Fr::Matrix{Float64}; Fi::Matrix{Float64}
    er::Vector{Float64}; ei::Vector{Float64}         # the factor e^{scales}/W
    qr::Matrix{Float64}; qi::Matrix{Float64}; qs::Matrix{Float64}; qidx::Vector{Int}       # F at the point functionals met, its log scale
    gr::Matrix{Float64}; gi::Matrix{Float64}         # and the factor e^{scales} F/W with which it meets the T_i
    wr::Vector{Float64}; wi::Vector{Float64}         # the Wronskian (without its scale)
    Sr::Array{Float64,3}; Si::Array{Float64,3}       # Sigma: lanes x N x N
    lw::Vector{ComplexF64}; b1::Vector{ComplexF64}
    Ar::Array{Float64,3}; Ai::Array{Float64,3}; Xr::Array{Float64,3}; Xi::Array{Float64,3}; Zr::Array{Float64,3}; Zi::Array{Float64,3}       # `tree_close!` on all lanes
    act::Vector{Bool}; dr::Vector{Float64}; di::Vector{Float64}; pg::Vector{Float64}; b1r::Vector{Float64}; b1i::Vector{Float64}
    S::Matrix{ComplexF64}; A::Matrix{ComplexF64}; X::Matrix{ComplexF64}; HH::Matrix{ComplexF64}; pc::Matrix{ComplexF64}
    lD::Vector{ComplexF64}; C::Matrix{ComplexF64}    # the results: log D_V and the coefficients of D(., t)/D_V
    # a fixed start: the mean of the functionals per unit of J(0) under the tilt, its Riccati value phi(0), and the results cf and N
    # (E exp(s U + t V) = D^{-1/2} exp{g0^2 (cf + s N(s)/P(s))} times e^{-lam s})
    mr::Matrix{Float64}; mi::Matrix{Float64}; f0::Vector{ComplexF64}; cf::Vector{ComplexF64}; Nc::Matrix{ComplexF64}
    H0::Matrix{ComplexF64}; v1::Vector{ComplexF64}; v2::Vector{ComplexF64}; w1::Vector{ComplexF64}; sb::Vector{ComplexF64}
    G::Matrix{ComplexF64}; cd::Matrix{ComplexF64}; cn::Matrix{ComplexF64}; up::Bool      # `tree_deflate!`, `adjform!`; is a c above zero?
end
function MWork(T::TreeModel)
    M = T.M; w = TREE_W; p = M.P.p; N = M.N; r = M.r; nq = M.P.nj + 1; z2(a, b) = zeros(a, b); z3(a, b, c) = zeros(a, b, c)
    TreeWork(zeros(w), zeros(w), Int[], Int[], z3(w, 4, 0), z3(w, 4, 0), z3(w, 2, 0), z3(w, 2, 0), z2(w, 0), z2(w, 2), z2(w, 2), zeros(w),
             z3(w, 2, p), z3(w, 2, p), zeros(w), zeros(w), z2(w, p), z2(w, p), z2(w, p), z2(w, p), z2(w, p), z2(w, p), zeros(w), zeros(w),
             z2(w, nq), z2(w, nq), z2(w, nq), Int[], z2(w, nq), z2(w, nq), zeros(w), zeros(w), z3(w, N, N), z3(w, N, N), zeros(ComplexF64, w), zeros(ComplexF64, w),
             z3(w, N, N), z3(w, N, N), z3(w, N, r + 1), z3(w, N, r + 1), z3(w, N, r), z3(w, N, r), fill(true, N), zeros(w), zeros(w), zeros(w), zeros(w), zeros(w),
             zeros(ComplexF64, N, N), zeros(ComplexF64, N, N), zeros(ComplexF64, N, r + 1), zeros(ComplexF64, r, r), zeros(ComplexF64, r + 1, r + 1),
             zeros(ComplexF64, w), zeros(ComplexF64, r + 1, w),
             z2(w, N), z2(w, N), zeros(ComplexF64, w), zeros(ComplexF64, w), zeros(ComplexF64, max(r, 1), w), zeros(ComplexF64, r, r), zeros(ComplexF64, r), zeros(ComplexF64, r), zeros(ComplexF64, r), zeros(ComplexF64, N),
             zeros(ComplexF64, r, 5), zeros(ComplexF64, r + 1, 1), zeros(ComplexF64, r + 1, 1), any(>(0), M.c))
end
"the largest blocks below node nd that serve |t| = tau, from left to right"
function tree_select!(W::TreeWork, T::TreeModel, nd::Int, tau::Float64, jl::Int)
    if tau <= T.tn[nd] * (1 + 1e-12)
        push!(W.blk, nd); push!(W.bj, jl); return nothing
    end
    T.lft[nd] < 0 && error("tree_select!: |t| = $tau beyond the range of the model")
    tree_select!(W, T, T.lft[nd], tau, jl); tree_select!(W, T, T.rgt[nd], tau, 0)
end
"the polynomial of degree d with coefficients E[o+1+st k], k = 0:d, at t = i tau on all lanes: two Horner sums in x = -tau^2"
@inline function tree_poly!(re::Array{Float64}, im_::Array{Float64}, or::Int, oi::Int, E::Vector{Float64}, o::Int, st::Int, d::Int, tau::Vector{Float64}, x::Vector{Float64})
    GC.@preserve re im_ E tau x tree_poly_(pointer(re) + 8or, pointer(im_) + 8oi, pointer(E) + 8o, st, d, pointer(tau), pointer(x))
end
@inline d2fmav(a::NTuple{8,Dbl2}, x::NTuple{8,Dbl2}, c::Dbl2) = ntuple(m -> (Base.@_inline_meta; d2fma(a[m], x[m], c)), Val(8))
@noinline function tree_poly_(re::Ptr{Float64}, im_::Ptr{Float64}, E::Ptr{Float64}, st::Int, d::Int, tau::Ptr{Float64}, xp::Ptr{Float64})
    x = ntuple(m -> (Base.@_inline_meta; d2load(xp, 2m - 2)), Val(8))                 # (TREE_W = 16 lanes)
    k = d - (d & 1); a = ntuple(_ -> d2(unsafe_load(E + 8st * k)), Val(8)); c = isodd(d) ? unsafe_load(E + 8st * d) : 0.0; b = ntuple(_ -> d2(c), Val(8))
    e = E + 8st * (k - 2)                            # (the even index k and the odd one k + 1 go down together)
    for _ in 1:k>>1
        a = d2fmav(a, x, d2(unsafe_load(e))); b = d2fmav(b, x, d2(unsafe_load(e + 8st))); e -= 16st
    end
    polystore!(re, im_, a, b, tau)
end
@inline polystore!(re, im_, a::NTuple{8,Dbl2}, b::NTuple{8,Dbl2}, tau) =
    (ntuple(m -> (Base.@_inline_meta; d2store!(re, 2m - 2, a[m]); d2store!(im_, 2m - 2, d2mul(b[m], d2load(tau, 2m - 2))); 0), Val(8)); nothing)

"""
    tree_eval!(W, T)

log D_V(t) (into W.lD) and the coefficients C_0 = 1, ..., C_r of D(s,t)/D_V(t) in s (into W.C) at the TREE_W points
t = i W.tau[l], by the blocks of the tree T.
"""
@fused function tree_eval!(W::TreeWork, T::TreeModel)
    M = T.M; P = M.P; p = P.p; N = M.N; ld = tree_ld(p); st = ld * (2 + p); iz0 = 1 + P.nj; E = T.E; w = length(W.tau)              # (= TREE_W)
    tau = W.tau; x = W.x; tm = 0.0
    @inbounds for l in 1:w; x[l] = -tau[l] * tau[l]; tm = max(tm, abs(tau[l])); end
    empty!(W.blk); empty!(W.bj)
    for k in eachindex(T.roots); tree_select!(W, T, T.roots[k], tm, T.rootj[k]); end
    K = length(W.blk)
    if size(W.ls, 2) < K
        m = max(K, 2 * size(W.ls, 2), 32)
        W.Mr = zeros(w, 4, m); W.Mi = zeros(w, 4, m); W.pr = zeros(w, 2, m); W.pi = zeros(w, 2, m); W.ls = zeros(w, m)
    end
    Mr = W.Mr; Mi = W.Mi; pr = W.pr; pi_ = W.pi; ls = W.ls
    cn = M.c[end]
    # the terminal value: that of `step_parts!`; above the unit root one that vanishes with t, like |t|/c (with the other one W grows like e^c where D_V
    # is e^{-c} + |t| e^c/(2 c^2), so that det M_0 lost the digits of e^{2c}, 1e-7 at c = 10; with none the covariances grow like e^{2c})
    @inbounds for l in 1:w
        W.b1[l] = cn > 0 && UPTILT[] ? -(1 + 0.5im) * (2 * abs(tau[l]) / (cn + sqrt(cn^2 + 2 * abs(tau[l])))) : -(1 + 0.5im) * (cn + sqrt(complex(cn^2, -2 * tau[l])))
    end
    # backward: u(a) = M^{-1} u(b), M^{-1} = [M22 -M12; -M21 M11]
    er = W.er; ei = W.ei                             # (here: the vector at the right end, components in er, ei and wr, wi)
    wr = W.wr; wi = W.wi; as = W.as
    @inbounds for l in 1:w; er[l] = 1; ei[l] = 0; wr[l] = real(W.b1[l]); wi[l] = imag(W.b1[l]); as[l] = 0; end
    @inbounds for k in K:-1:1
        nd = W.blk[k]; o = T.off[nd]; d = min(T.deg[nd], tree_deg(2 * tm * T.Vh[nd], T.del)); ob = w * 4 * (k - 1)
        tree_poly!(Mr, Mi, ob, ob, E, o, st, d, tau, x); tree_poly!(Mr, Mi, ob + w, ob + w, E, o + 1, st, d, tau, x)       # M11, M21
        tree_poly!(Mr, Mi, ob + 2w, ob + 2w, E, o + ld, st, d, tau, x); tree_poly!(Mr, Mi, ob + 3w, ob + 3w, E, o + ld + 1, st, d, tau, x)
        @simd ivdep for l in 1:w
            a = er[l]; b = ei[l]; c = wr[l]; e = wi[l]
            m11 = Mr[l, 1, k]; n11 = Mi[l, 1, k]; m21 = Mr[l, 2, k]; n21 = Mi[l, 2, k]; m12 = Mr[l, 3, k]; n12 = Mi[l, 3, k]; m22 = Mr[l, 4, k]; n22 = Mi[l, 4, k]
            ar = m22 * a - n22 * b - m12 * c + n12 * e; ai = m22 * b + n22 * a - m12 * e - n12 * c
            br = m11 * c - n11 * e - m21 * a + n21 * b; bi = m11 * e + n11 * c - m21 * b - n21 * a
            er[l] = ar; ei[l] = ai; wr[l] = br; wi[l] = bi
        end
        if k % 8 == 1                                # (a block grows the vector by e^8 at most: a new scale every eighth)
            for l in 1:w
                sc = max(abs(er[l]) + abs(ei[l]), abs(wr[l]) + abs(wi[l])); as[l] += log(sc); si = 1 / sc
                er[l] *= si; ei[l] *= si; wr[l] *= si; wi[l] *= si
            end
        end
        @simd ivdep for l in 1:w; pr[l, 1, k] = er[l]; pi_[l, 1, k] = ei[l]; pr[l, 2, k] = wr[l]; pi_[l, 2, k] = wi[l]; ls[l, k] = as[l]; end
    end
    v0 = M.v0
    @inbounds for l in 1:w                           # the Wronskian is e^{ls[l, 1]} W; from here on (wr, wi) = 1/W
        Wc = complex(pr[l, 1, 1] - v0 * pr[l, 2, 1], pi_[l, 1, 1] - v0 * pi_[l, 2, 1])
        W.lw[l] = ls[l, 1] + log(Wc); iW = inv(Wc); wr[l] = real(iW); wi[l] = imag(iW)
    end
    fix = M.start == :fixed; mr = W.mr; mi = W.mi
    if fix                                           # E J(r) = Psi(r)/Psi(0) under the tilt, phi(0) = Psi_2(0)/Psi_1(0)
        fill!(mr, 0); fill!(mi, 0)
        @inbounds for l in 1:w
            ip = inv(complex(pr[l, 1, 1], pi_[l, 1, 1])); W.f0[l] = complex(pr[l, 2, 1], pi_[l, 2, 1]) * ip
            W.b1r[l] = real(ip); W.b1i[l] = imag(ip); e = exp(-ls[l, 1]); mr[l, 1] = e * real(ip); mi[l, 1] = e * imag(ip)
        end
    end
    # forward
    fr = W.fr; fi = W.fi; Hr = W.Hr; Hi = W.Hi; Tr = W.Tr; Ti = W.Ti; Fr = W.Fr; Fi = W.Fi; Rr = W.Rr; Ri = W.Ri; Lr = W.Lr; Li = W.Li
    Sr = W.Sr; Si = W.Si; qr = W.qr; qi = W.qi; qs = W.qs; qidx = W.qidx
    fill!(Sr, 0); fill!(Si, 0); fill!(Hr, 0); fill!(Hi, 0); fill!(as, 0); empty!(qidx)
    @inbounds for l in 1:w; fr[l, 1] = v0; fr[l, 2] = 1; fi[l, 1] = 0; fi[l, 2] = 0; end
    M.start == :stationary && push!(qidx, M.N)
    if !isempty(qidx); @inbounds for l in 1:w; qr[l, 1] = v0; qi[l, 1] = 0; qs[l, 1] = 0; end; end
    if !isempty(qidx)                                # J(0) with itself: F(0) Psi(0)/W (its scale is W's)
        @inbounds for l in 1:w
            v = v0 * complex(pr[l, 1, 1], pi_[l, 1, 1]) * complex(wr[l], wi[l]); Sr[l, N, N] = real(v); Si[l, N, N] = imag(v)
        end
    end
    @inbounds for k in 1:K
        nd = W.blk[k]; o = T.off[nd]; d = min(T.deg[nd], tree_deg(2 * tm * T.Vh[nd], T.del))
        if W.bj[k] > 0                               # the functional J(a): with the points before, itself, and z so far
            ix = 1 + W.bj[k]; push!(qidx, ix); nq = length(qidx)
            for l in 1:w; qr[l, nq] = fr[l, 1]; qi[l, nq] = fi[l, 1]; qs[l, nq] = as[l]; end
            for l in 1:w
                ps = complex(pr[l, 1, k], pi_[l, 1, k]) * complex(wr[l], wi[l])
                for m in 1:nq
                    v = exp(qs[l, m] + ls[l, k] - ls[l, 1]) * complex(qr[l, m], qi[l, m]) * ps
                    Sr[l, qidx[m], ix] = real(v); Si[l, qidx[m], ix] = imag(v); Sr[l, ix, qidx[m]] = real(v); Si[l, ix, qidx[m]] = imag(v)
                end
                e = exp(as[l] + ls[l, k] - ls[l, 1])
                for i in 1:p; v = e * complex(Hr[l, i], Hi[l, i]) * ps; Sr[l, ix, iz0+i] += real(v); Si[l, ix, iz0+i] += imag(v); end
            end
        end
        for i in 1:p
            or = 2w * (i - 1)
            tree_poly!(Rr, Ri, or, or, E, o + 1 + i, st, d, tau, x); tree_poly!(Rr, Ri, or + w, or + w, E, o + ld + 1 + i, st, d, tau, x)
        end
        if k == 1 || (k - 1) % 8 == 0 || k % 8 == 2  # the factor e^{scales}/W changes with a scale only
            for l in 1:w; e = exp(as[l] + ls[l, k] - ls[l, 1]); er[l] = e * wr[l]; ei[l] = e * wi[l]; end
        end
        if !isempty(qidx) && (k == 1 || k % 8 == 2 || W.bj[k] > 0)
            for m in eachindex(qidx), l in 1:w       # (the same for the points before: F there, with its scale and Psi's)
                e = exp(qs[l, m] + ls[l, k] - ls[l, 1])
                W.gr[l, m] = e * (wr[l] * qr[l, m] - wi[l] * qi[l, m]); W.gi[l, m] = e * (wr[l] * qi[l, m] + wi[l] * qr[l, m])
            end
        end
        for i in 1:p                                 # T_i = R_i Psi(a) e^{scales}/W, F_i = R_i F(a)
            @simd ivdep for l in 1:w
                a = Rr[l, 1, i]; b = Ri[l, 1, i]; c = Rr[l, 2, i]; e = Ri[l, 2, i]
                Fr[l, i] = a * fr[l, 1] - b * fi[l, 1] + c * fr[l, 2] - e * fi[l, 2]
                Fi[l, i] = a * fi[l, 1] + b * fr[l, 1] + c * fi[l, 2] + e * fr[l, 2]
                Tr[l, i] = a * pr[l, 1, k] - b * pi_[l, 1, k] + c * pr[l, 2, k] - e * pi_[l, 2, k]
                Ti[l, i] = a * pi_[l, 1, k] + b * pr[l, 1, k] + c * pi_[l, 2, k] + e * pr[l, 2, k]
            end
        end
        if fix
            for l in 1:w
                e = exp(ls[l, k] - ls[l, 1]); a = e * W.b1r[l]; b = e * W.b1i[l]
                if W.bj[k] > 0; ix = 1 + W.bj[k]; mr[l, ix] = a * pr[l, 1, k] - b * pi_[l, 1, k]; mi[l, ix] = a * pi_[l, 1, k] + b * pr[l, 1, k]; end
                for i in 1:p; mr[l, iz0+i] += a * Tr[l, i] - b * Ti[l, i]; mi[l, iz0+i] += a * Ti[l, i] + b * Tr[l, i]; end
            end
        end
        for m in eachindex(qidx)                     # the points before the block with its z
            ix = qidx[m]
            for i in 1:p
                @simd ivdep for l in 1:w
                    a = W.gr[l, m]; b = W.gi[l, m]
                    Sr[l, ix, iz0+i] = muladd(a, Tr[l, i], muladd(-b, Ti[l, i], Sr[l, ix, iz0+i])); Si[l, ix, iz0+i] = muladd(a, Ti[l, i], muladd(b, Tr[l, i], Si[l, ix, iz0+i]))
                end
            end
        end
        for i in 1:p
            @simd ivdep for l in 1:w
                a = Tr[l, i]; b = Ti[l, i]; Tr[l, i] = a * er[l] - b * ei[l]; Ti[l, i] = a * ei[l] + b * er[l]
            end
        end
        for j in 1:p, i in 1:j                       # (i <= j)
            tree_poly!(Lr, Li, 0, 0, E, o + (1 + j) + ld * (1 + i), st, d, tau, x)
            @simd ivdep for l in 1:w
                hr = Hr[l, j] + Fr[l, j]; hi = Hi[l, j] + Fi[l, j]
                Sr[l, iz0+i, iz0+j] += Tr[l, i] * hr - Ti[l, i] * hi + Tr[l, j] * Hr[l, i] - Ti[l, j] * Hi[l, i] - Lr[l]
                Si[l, iz0+i, iz0+j] += Tr[l, i] * hi + Ti[l, i] * hr + Tr[l, j] * Hi[l, i] + Ti[l, j] * Hr[l, i] - Li[l]
            end
        end
        for i in 1:p; @simd ivdep for l in 1:w; Hr[l, i] += Fr[l, i]; Hi[l, i] += Fi[l, i]; end; end
        @simd ivdep for l in 1:w
            a = fr[l, 1]; b = fi[l, 1]; c = fr[l, 2]; e = fi[l, 2]
            m11 = Mr[l, 1, k]; n11 = Mi[l, 1, k]; m21 = Mr[l, 2, k]; n21 = Mi[l, 2, k]; m12 = Mr[l, 3, k]; n12 = Mi[l, 3, k]; m22 = Mr[l, 4, k]; n22 = Mi[l, 4, k]
            fr[l, 1] = m11 * a - n11 * b + m12 * c - n12 * e; fi[l, 1] = m11 * b + n11 * a + m12 * e + n12 * c
            fr[l, 2] = m21 * a - n21 * b + m22 * c - n22 * e; fi[l, 2] = m21 * b + n21 * a + m22 * e + n22 * c
        end
        if k % 8 == 0
            for l in 1:w
                sc = max(abs(fr[l, 1]) + abs(fi[l, 1]), abs(fr[l, 2]) + abs(fi[l, 2])); as[l] += log(sc); si = 1 / sc
                fr[l, 1] *= si; fi[l, 1] *= si; fr[l, 2] *= si; fi[l, 2] *= si
                for i in 1:p; Hr[l, i] *= si; Hi[l, i] *= si; end
            end
        end
    end
    @inbounds for l in 1:w                           # the point r = 1: Psi = 1, no tail
        iW = complex(wr[l], wi[l])
        for m in eachindex(qidx); v = exp(qs[l, m] - ls[l, 1]) * complex(qr[l, m], qi[l, m]) * iW; Sr[l, 1, qidx[m]] = real(v); Si[l, 1, qidx[m]] = imag(v); end
        e1 = exp(as[l] - ls[l, 1]) * iW; v = e1 * complex(fr[l, 1], fi[l, 1]); Sr[l, 1, 1] = real(v); Si[l, 1, 1] = imag(v)
        for i in 1:p; v = e1 * complex(Hr[l, i], Hi[l, i]); Sr[l, 1, iz0+i] = real(v); Si[l, 1, iz0+i] = imag(v); end
    end
    tree_closev!(W, T)
    nothing
end
"A -= B C, or with sg = 1 A += B C, on the lanes 1:w, the arrays from the offsets oa, ob, oc on"
@fused @inline function lanemul!(Ar, Ai, oa::Int, Br, Bi, ob::Int, Cr, Ci, oc::Int, w::Int, sg::Float64)
    @inbounds @simd ivdep for l in 1:w
        a = sg * Br[ob+l]; b = sg * Bi[ob+l]; c = Cr[oc+l]; d = Ci[oc+l]
        Ar[oa+l] = muladd(a, c, muladd(-b, d, Ar[oa+l])); Ai[oa+l] = muladd(a, d, muladd(b, c, Ai[oa+l]))
    end
end
"""the closing linear algebra (see `tree_close!`) on all lanes at once, by elimination without row exchanges; a lane where a pivot is small
beside the column below it goes to `tree_close!`, which exchanges.  The rows of M_0 where B and E_11 are zero (least
squares: the functionals J(a) at the jumps and J(0)) are those of the unit matrix and need no elimination"""
@fused function tree_closev!(W::TreeWork, T::TreeModel)
    M = T.M; N = M.N; r = M.r; iz = 2 + M.P.nj; pz = M.P.p; w = length(W.tau); Lx = M.Lx; B = M.B; Sr = W.Sr; Si = W.Si
    Ar = W.Ar; Ai = W.Ai; Xr = W.Xr; Xi = W.Xi; Zr = W.Zr; Zi = W.Zi; dr = W.dr; di = W.di; pg = W.pg; tau = W.tau; b1r = W.b1r; b1i = W.b1i
    wN = w * N; o2(i, j) = w * (i - 1) + wN * (j - 1); ac = W.act; act(i) = @inbounds ac[i]
    for i in 1:N; ac[i] = i == 1 || any(k -> !iszero(B[i, k]), 1:N); end
    @inbounds begin
        for l in 1:w; b1r[l] = real(W.b1[l]); b1i[l] = imag(W.b1[l]); dr[l] = 1; di[l] = 0; pg[l] = 1; end
        for j in 1:N, i in 1:j-1                     # (the lower triangle; the pairs of J(0), the last, with the z are there already)
            a, b = (j == N && M.start == :stationary && iz <= i < iz + pz) ? (i, j) : (j, i)
            oa = o2(a, b); ob = o2(b, a); @simd ivdep for l in 1:w; Sr[oa+l] = Sr[ob+l]; Si[oa+l] = Si[ob+l]; end
        end
        for j in 1:N, i in 1:N                       # M_0 = I - 2 t B Sigma + b_1 E_11 Sigma
            oa = o2(i, j); e = Float64(i == j)
            @simd ivdep for l in 1:w; Ar[oa+l] = 0; Ai[oa+l] = 0; end
            for k in 1:N
                b = B[i, k]; b == 0 && continue; os = o2(k, j)
                @simd ivdep for l in 1:w; Ar[oa+l] = muladd(b, Sr[os+l], Ar[oa+l]); Ai[oa+l] = muladd(b, Si[os+l], Ai[oa+l]); end
            end
            @simd ivdep for l in 1:w; a = Ar[oa+l]; b = Ai[oa+l]; f = 2 * tau[l]; Ar[oa+l] = muladd(f, b, e); Ai[oa+l] = -f * a; end      # (-2 i tau)
            i == 1 && lanemul!(Ar, Ai, oa, b1r, b1i, 0, Sr, Si, o2(1, j), w, 1.0)
        end
        for j in 1:r, i in 1:N; oa = o2(i, j); e = Lx[i, j]; @simd ivdep for l in 1:w; Xr[oa+l] = e; Xi[oa+l] = 0; end; end
        nx = r
        if M.start == :fixed                         # one more right-hand side, (t B - b_1/2 E_11) times the mean (and t b/2, b = Mi.bq)
            nx = r + 1; mr = W.mr; mi = W.mi
            for i in 1:N
                oa = o2(i, nx); @simd ivdep for l in 1:w; Xr[oa+l] = 0; Xi[oa+l] = 0; end
                for k in 1:N; b = B[i, k]; b == 0 && continue; for l in 1:w; Xr[oa+l] -= b * tau[l] * mi[l, k]; Xi[oa+l] += b * tau[l] * mr[l, k]; end; end
                bi = M.Mi.bq[i] / 2; bi == 0 || (for l in 1:w; Xi[oa+l] += bi * tau[l]; end)
                i == 1 && (for l in 1:w; Xr[oa+l] -= 0.5 * (b1r[l] * mr[l, 1] - b1i[l] * mi[l, 1]); Xi[oa+l] -= 0.5 * (b1r[l] * mi[l, 1] + b1i[l] * mr[l, 1]); end)
            end
        end
        for k in 1:N
            act(k) || continue
            ok = o2(k, k)
            for i in k+1:N                           # (the check on the pivot)
                act(i) || continue
                oi = o2(i, k)
                @simd ivdep for l in 1:w
                    pg[l] = min(pg[l], (Ar[ok+l]^2 + Ai[ok+l]^2) - 1e-3 * (Ar[oi+l]^2 + Ai[oi+l]^2))
                end
            end
            @simd ivdep for l in 1:w                 # the determinant, and the pivot's reciprocal in its place
                a = Ar[ok+l]; b = Ai[ok+l]; u = dr[l]; v = di[l]; dr[l] = muladd(u, a, -(v * b)); di[l] = muladd(u, b, v * a)
                m = 1 / muladd(a, a, b * b); Ar[ok+l] = a * m; Ai[ok+l] = -b * m
            end
            for i in k+1:N
                act(i) || continue
                oi = o2(i, k)
                @simd ivdep for l in 1:w; a = Ar[oi+l]; b = Ai[oi+l]; c = Ar[ok+l]; d = Ai[ok+l]; Ar[oi+l] = muladd(a, c, -(b * d)); Ai[oi+l] = muladd(a, d, b * c); end
                for j in 1:N                         # (the columns of the rows not eliminated, left of k as well)
                    (j > k || !act(j)) && lanemul!(Ar, Ai, o2(i, j), Ar, Ai, oi, Ar, Ai, o2(k, j), w, -1.0)
                end
                for j in 1:nx; lanemul!(Xr, Xi, o2(i, j), Ar, Ai, oi, Xr, Xi, o2(k, j), w, -1.0); end
            end
        end
        for j in 1:nx, i in N:-1:1
            act(i) || continue
            oa = o2(i, j); oi = o2(i, i)
            for k in 1:N                             # (the rows not eliminated: X there is L's, known from the start)
                (k > i || !act(k)) && k != i && lanemul!(Xr, Xi, oa, Ar, Ai, o2(i, k), Xr, Xi, o2(k, j), w, -1.0)
            end
            @simd ivdep for l in 1:w; a = Xr[oa+l]; b = Xi[oa+l]; c = Ar[oi+l]; d = Ai[oi+l]; Xr[oa+l] = muladd(a, c, -(b * d)); Xi[oa+l] = muladd(a, d, b * c); end
        end
        for j in 1:r                                 # H = 2 Dv L' (Sigma X), into A
            for i in 1:N
                oz = o2(i, j); @simd ivdep for l in 1:w; Zr[oz+l] = 0; Zi[oz+l] = 0; end
                for k in 1:N; lanemul!(Zr, Zi, oz, Sr, Si, o2(i, k), Xr, Xi, o2(k, j), w, 1.0); end
            end
        end
        for j in 1:r, i in 1:r
            oa = o2(i, j); @simd ivdep for l in 1:w; Ar[oa+l] = 0; Ai[oa+l] = 0; end
            for k in 1:N
                f = 2 * M.Dv[i] * Lx[k, i]; oz = o2(k, j)
                @simd ivdep for l in 1:w; Ar[oa+l] = muladd(f, Zr[oz+l], Ar[oa+l]); Ai[oa+l] = muladd(f, Zi[oz+l], Ai[oa+l]); end
            end
        end
        H = W.HH
        for l in 1:w
            if !(pg[l] > 0); tree_close!(W, T, l); continue; end
            W.lD[l] = W.lw[l] + M.C1 + log(complex(dr[l], di[l]))
            if nx > r
                for j in 1:r, i in 1:r; H[i, j] = complex(Ar[l, i, j], Ai[l, i, j]); end
                copyto!(W.H0, H); charcoef!(W.C, l, H, W.pc, r)
                for j in 1:nx, i in 1:N; W.X[i, j] = complex(Xr[l, i, j], Xi[l, i, j]); end
                tree_start!(W, T, l)
            elseif r == 1
                W.C[1, l] = 1; W.C[2, l] = -complex(Ar[l], Ai[l])
            elseif r == 2
                a = complex(Ar[l], Ai[l]); b = complex(Ar[wN+l], Ai[wN+l]); c = complex(Ar[w+l], Ai[w+l]); d = complex(Ar[wN+w+l], Ai[wN+w+l])
                W.C[1, l] = 1; W.C[2, l] = -(a + d); W.C[3, l] = a * d - b * c
            else
                for j in 1:r, i in 1:r; H[i, j] = complex(Ar[l, i, j], Ai[l, i, j]); end
                charcoef!(W.C, l, H, W.pc, r)
            end
        end
    end
    nothing
end
"""the closing linear algebra of lane l: log D_V = int c + log W + log det M_0, M_0 = I - 2 (t B - b_1/2 E_11) Sigma, and the
coefficients of det(I - s H), H = 2 Dv L' Sigma M_0^{-1} L"""
function tree_close!(W::TreeWork, T::TreeModel, l::Int)
    M = T.M; N = M.N; r = M.r; iz = 2 + M.P.nj; pz = M.P.p; S = W.S; A = W.A; X = W.X; H = W.HH; Lx = M.Lx; B = M.B
    @inbounds begin
        for j in 1:N, i in 1:j                       # (the upper triangle is filled, but for the pairs of J(0), the last, with the z)
            a, b = (j == N && M.start == :stationary && iz <= i < iz + pz) ? (j, i) : (i, j)
            v = complex(W.Sr[l, a, b], W.Si[l, a, b]); S[i, j] = v; S[j, i] = v
        end
        t = complex(0.0, W.tau[l]); b1 = W.b1[l]
        for j in 1:N, i in 1:N
            acc = 0.0im; for k in 1:N; acc += B[i, k] * S[k, j]; end
            A[i, j] = -2 * t * acc + (i == 1 ? b1 * S[1, j] : 0.0im) + (i == j)
        end
        for j in 1:r, i in 1:N; X[i, j] = Lx[i, j]; end
        fix = M.start == :fixed; nx = fix ? r + 1 : r
        if fix; for i in 1:N; acc = 0.0im; for k in 1:N; acc += B[i, k] * complex(W.mr[l, k], W.mi[l, k]); end; X[i, nx] = t * (acc + M.Mi.bq[i] / 2) - (i == 1 ? b1 / 2 * complex(W.mr[l, 1], W.mi[l, 1]) : 0.0im); end; end
        # Gaussian elimination with partial pivoting, the determinant's logarithm and X = M_0^{-1} L
        ld = 0.0im; neg = false
        for k in 1:N
            pv = k; am = abs2(A[k, k]); for i in k+1:N; a = abs2(A[i, k]); a > am && (am = a; pv = i); end
            if pv != k
                neg = !neg
                for j in k:N; A[k, j], A[pv, j] = A[pv, j], A[k, j]; end
                for j in 1:nx; X[k, j], X[pv, j] = X[pv, j], X[k, j]; end
            end
            ld += log(A[k, k]); ip = inv(A[k, k])
            for i in k+1:N
                f = A[i, k] * ip
                for j in k+1:N; A[i, j] -= f * A[k, j]; end
                for j in 1:nx; X[i, j] -= f * X[k, j]; end
            end
            A[k, k] = ip
        end
        for j in 1:nx, i in N:-1:1
            acc = X[i, j]; for k in i+1:N; acc -= A[i, k] * X[k, j]; end
            X[i, j] = acc * A[i, i]
        end
        W.lD[l] = W.lw[l] + M.C1 + ld + (neg ? complex(0.0, pi) : 0.0im)
        for j in 1:r                                 # H = 2 Dv L' (Sigma X)
            for i in 1:N; acc = 0.0im; for k in 1:N; acc += S[i, k] * X[k, j]; end; A[i, 1] = acc; end
            for i in 1:r; acc = 0.0im; for k in 1:N; acc += Lx[k, i] * A[k, 1]; end; H[i, j] = 2 * M.Dv[i] * acc; end
        end
    end
    M.start == :fixed && copyto!(W.H0, H)
    charcoef!(W.C, l, H, W.pc, r)
    M.start == :fixed && tree_start!(W, T, l)
    nothing
end
"""the fixed start's part at lane l, from X = M_0^{-1} [L, (t B - b_1/2 E_11) m] (m the mean per unit of J(0)): cf = phi(0)/2 + m' X_{r+1}, and
the coefficients of N(s) = w' Dv adj(I - s H') w, w = X_{1:r}' m + L' y, by `adjform!`.  With the start in the
denominator (GLS detrending, `model_gls_fixed`) V has J(0) b' (ell + J(0) y) + J(0)^2 cq more, b = Mi.bq: t b/2 in the right-hand side r + 1, and
cf + t (cq + b' y + b' m/2 + (Sigma b)' X_{r+1}), w + t X_{1:r}' Sigma b"""
function tree_start!(W::TreeWork, T::TreeModel, l::Int)
    M = T.M; N = M.N; r = M.r; X = W.X; y = M.Mi.yb; Lx = M.Lx; w = W.w1; v = W.v1; u = W.v2; H = W.H0
    @inbounds begin
        acc = 0.0im; for i in 1:N; acc += complex(W.mr[l, i], W.mi[l, i]) * X[i, r+1]; end
        W.cf[l] = W.f0[l] / 2 + acc
        bq = M.Mi.bq; lin = M.Mi.cq != 0 || any(!iszero, bq); t = complex(0.0, W.tau[l]); sb = W.sb
        if lin
            acc = complex(M.Mi.cq)
            for i in 1:N
                sb[i] = 0; for k in 1:N; sb[i] += complex(W.Sr[l, i, k], W.Si[l, i, k]) * bq[k]; end
                acc += bq[i] * (y[i] + complex(W.mr[l, i], W.mi[l, i]) / 2) + sb[i] * X[i, r+1]
            end
            W.cf[l] += t * acc
        end
        for j in 1:r
            acc = 0.0im; for i in 1:N; acc += complex(W.mr[l, i], W.mi[l, i]) * X[i, j] + Lx[i, j] * y[i]; end
            lin && (for i in 1:N; acc += t * sb[i] * X[i, j]; end)
            w[j] = acc; v[j] = acc
        end
        r > 1 && W.up && tree_deflate!(W, T, l) && return nothing
        for j in 1:r; v[j] = M.Dv[j] * w[j]; end
        copyto!(W.cd, 1, W.C, (l - 1) * size(W.C, 1) + 1, r + 1); adjform!(u, W, 0, r, v, 0, w)
        for k in 1:r; W.Nc[k, l] = u[k]; end
    end
    nothing
end
"""q = the n coefficients of x' adj(I - s A) y, A' = H[i0+1:i0+n, i0+1:i0+n], x and y from their elements i1 + 1 and i2 + 1 on, with the coefficients of
det(I - s A) in W.cd: from a second determinant,

    det(I - s (A - kap y x')) = det(I - s A) + kap s x' adj(I - s A) y,

kap such that the two matrices are of one size.  (The recursion v_k = A v_{k-1} + C_k y of before loses digits with every step: a fixed start with
twelve trend functions or more had its density off by 1e-9 to 1e-6.)  q may be x"""
function adjform!(q, W::TreeWork, i0::Int, n::Int, x, i1::Int, y, i2::Int = i1)
    H = W.H0; B = W.HH; D = W.cn
    @inbounds begin
        a = 0.0; ax = 0.0; ay = 0.0
        for j in 1:n, i in 1:n; a = max(a, abs2(H[i0+i, i0+j])); end
        for i in 1:n; ax = max(ax, abs2(x[i1+i])); ay = max(ay, abs2(y[i2+i])); end
        if n == 1 || ax == 0 || ay == 0 || a == 0
            acc = 0.0im; for i in 1:n; acc += x[i1+i] * y[i2+i]; end
            for k in 1:n; q[k] = k == 1 ? acc : 0.0im; end
            return nothing
        end
        kap = sqrt(a / (ax * ay))
        for j in 1:n; f = kap * y[i2+j]; for i in 1:n; B[i, j] = H[i0+i, i0+j] - f * x[i1+i]; end; end
        charcoef!(D, 1, B, W.pc, n)
        for k in 1:n; q[k] = (D[k+1, 1] - W.cd[k+1, 1]) / kap; end
    end
    nothing
end
"""N(s) = (Dv w)' adj(I - s A) w, A = H', and det(I - s A) where one eigenvalue mu of A is far above the others, as it is above the unit root, where it grows
like e^{2c}: the recursion in `tree_start!` multiplies by A r - 1 times and keeps nothing of the leading coefficients, which the integrand needs at a large s
(a level and a trend with a break, c = 9, gamma0 = 6: exp(g0^2 s N/P) overflowed).  The eigenvector z (largest component one) by iteration, and with
S = [1 0; z_2 I]

    S^{-1} A S = [mu b'; 0 A_2],   det(I - s A) = (1 - s mu) P_2(s),   N = x_1 y_1 P_2 + s x_1 b' v(s) + (1 - s mu) x_2' v(s),

x = S' Dv w, y = S^{-1} w, v(s) = adj(I - s A_2) y_2 (`adjform!`).  false where the iteration does not settle: then no eigenvalue is far above the others
and the recursion loses nothing"""
function tree_deflate!(W::TreeWork, T::TreeModel, l::Int)
    M = T.M; r = M.r; H = W.H0; w = W.w1; G = W.G; z = view(G, :, 1); y = view(G, :, 2); x = view(G, :, 3); v = view(G, :, 4); u = view(G, :, 5); mu = 0.0im; q = 1; ok = false
    @inbounds begin
        for i in 1:r; z[i] = 1; end
        for it in 1:24
            for i in 1:r; acc = 0.0im; for j in 1:r; acc += H[j, i] * z[j]; end; u[i] = acc; end
            q = 1; for i in 2:r; abs2(u[i]) > abs2(u[q]) && (q = i); end
            u[q] == 0 && return false
            mu = u[q] / z[q]; iu = inv(u[q]); d = 0.0; for i in 1:r; a = u[i] * iu; d = max(d, abs(a - z[i])); z[i] = a; end
            d <= 1e-15 && (ok = true; break)
        end
        ok || return false
        for i in 1:r; y[i] = w[i]; x[i] = M.Dv[i] * w[i]; end
        if q != 1                                    # (the largest component first)
            for j in 1:r; H[1, j], H[q, j] = H[q, j], H[1, j]; end
            for i in 1:r; H[i, 1], H[i, q] = H[i, q], H[i, 1]; end
            z[1], z[q] = z[q], z[1]; y[1], y[q] = y[q], y[1]; x[1], x[q] = x[q], x[1]
        end
        acc = 0.0im; for j in 1:r; acc += H[j, 1] * z[j]; end; mu = acc      # (the eigenvalue from the settled vector)
        for i in 2:r; x[1] += z[i] * x[i]; y[i] -= z[i] * y[1]; end
        n = r - 1; B = W.HH; c = W.cd                # A_2' = H[2:r, 2:r] - b z_2', its transpose kept as H is; b' = the first row of A, H[2:r, 1]
        for i in 1:n, j in 1:n; B[j, i] = H[j+1, i+1] - z[i+1] * H[j+1, 1]; end
        for i in 1:n, j in 1:n; H[j+1, i+1] = B[j, i]; end
        charcoef!(c, 1, B, W.pc, n)
        for k in 0:r; W.C[k+1, l] = (k <= n ? c[k+1, 1] : 0.0im) - (k > 0 ? mu * c[k, 1] : 0.0im); end
        for i in 1:n; u[i] = H[i+1, 1]; end; adjform!(v, W, 1, n, u, 0, y, 1)      # b' v(s), then x_2' v(s)
        adjform!(u, W, 1, n, x, 1, y, 1)
        pb = 0.0im; px = 0.0im                       # b' v_{k-1}, x_2' v_{k-1}
        for k in 0:n
            b = 0.0im; a = 0.0im
            if k < n; b = G[k+1, 4]; a = G[k+1, 5]; end
            W.Nc[k+1, l] = x[1] * y[1] * c[k+1, 1] + x[1] * pb + a - mu * px; pb = b; px = a
        end
    end
    true
end
"""the coefficients of det(I - s H) in s into column l of C: H to Hessenberg form by elimination with pivoting, then the
recursion for its leading characteristic polynomials (H and Q are overwritten)"""
function charcoef!(C::Matrix{ComplexF64}, l::Int, H::Matrix{ComplexF64}, Q::Matrix{ComplexF64}, r::Int)
    @inbounds begin
        for k in 1:r-2
            pv = k + 1; am = abs2(H[k+1, k]); for i in k+2:r; a = abs2(H[i, k]); a > am && (am = a; pv = i); end
            am == 0 && continue
            if pv != k + 1
                for j in 1:r; H[k+1, j], H[pv, j] = H[pv, j], H[k+1, j]; end
                for i in 1:r; H[i, k+1], H[i, pv] = H[i, pv], H[i, k+1]; end
            end
            for i in k+2:r
                f = H[i, k] / H[k+1, k]; f == 0 && continue
                for j in k:r; H[i, j] -= f * H[k+1, j]; end
                for m in 1:r; H[m, k+1] += f * H[m, i]; end
            end
        end
        # q_i(s) = det(I - s H_i): q_i = (1 - s h_ii) q_{i-1} - sum_m s^{m+1} h_{i-m,i} (prod of m subdiagonals) q_{i-m-1}
        Q[1, 1] = 1; for m in 1:r; Q[m+1, 1] = 0; end
        for i in 1:r
            for m in 1:r+1; Q[m, i+1] = Q[m, i]; end
            for m in 1:i; Q[m+1, i+1] -= H[i, i] * Q[m, i]; end
            sb = complex(1.0)
            for m in 1:i-1
                sb *= H[i-m+1, i-m]; f = H[i-m, i] * sb
                for k in 0:i-m-1; Q[k+m+2, i+1] -= f * Q[k+1, i-m]; end
            end
        end
        for m in 1:r+1; C[m, l] = Q[m, r+1]; end
    end
    nothing
end
"rebuild the tree in place for |t| up to tcap"
function tree_grow!(T::TreeModel, tcap::Float64)
    N = tree_build(T.M, tcap, T.del)
    for f in fieldnames(TreeModel); setfield!(T, f, getfield(N, f)); end
    nothing
end
"""the values at t = i tau_l, l = 1, ..., m <= TREE_W, tau_l set by the caller in W.tau (the rest is filled up)"""
function tree_eval!(W::TreeWork, T::TreeModel, m::Int)
    tm = 0.0
    @inbounds for l in 1:TREE_W; l > m && (W.tau[l] = W.tau[m]); tm = max(tm, abs(W.tau[l])); end
    tm > T.tcap && tree_grow!(T, 1.5 * tm)
    tree_eval!(W, T)
end
"the engine's form at one t on the imaginary axis (the grid's probe near zero): log D_V and the reciprocal roots"
function mgfparts(T::TreeModel, c::Float64, t::ComplexF64, W::TreeWork)
    real(t) == 0 || throw(ArgumentError("a TreeModel has the transform at imaginary t only"))
    fill!(W.tau, imag(t)); tree_eval!(W, T, TREE_W); r = T.M.r
    # the reciprocal roots: the eigenvalues of the companion matrix of x^r + C_1 x^{r-1} + ... + C_r
    K = zeros(ComplexF64, r, r); for m in 1:r; K[1, m] = -W.C[m+1, 1]; m < r && (K[m+1, m] = 1); end
    nothing, W.lD[1], r == 0 ? ComplexF64[] : eigvals(K), nothing
end
