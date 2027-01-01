# DFLimit.jl

[![CI](https://github.com/s-broda/DFLimit.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/s-broda/DFLimit.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/s-broda/DFLimit.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/s-broda/DFLimit.jl)

The exact limiting distributions of the Dickey-Fuller unit root statistics in Julia.

`DFLimit` computes the distribution function, density, quantiles and moments of the limits of the Dickey-Fuller
t-ratios and coefficient statistics, under the unit root and under local alternatives, phi = 1 + c/n, for any
piecewise smooth deterministic terms: none, an intercept, polynomial trends of any order, trigonometric terms, and
breaks in level and slope at known dates. The values come from the exact representations of two papers. The lead paper,

> Bao, Y., Broda, S. A. and Kan, R., "Exact Limiting Distributions of Unit Root t-Ratios", working paper, 2026,
> available at <https://doi.org/10.2139/ssrn.7745921>,

gives the joint moment generating function for any such terms and the inversion formula that turns it into the
distribution of the t-ratio; its companion,

> Bao, Y., Broda, S. A. and Kan, R., "Low-Rank Representations of the Classical Dickey-Fuller Limits, with an Extension
> to Predictive Regressions", working paper, 2026, available at <https://doi.org/10.2139/ssrn.7725619>,

gives the representations of the three classical regressions (no deterministic terms, an intercept, an intercept and
a trend), in which the numerator has rank one or two (the line integral and the conditional integral), and the
probabilities of regions of the plane of the numerator and the denominator.

```julia
import Pkg; Pkg.add("DFLimit")
```

The package covers

* any deterministic terms, as a design (see "Two engines" below); the three classical regressions also by a
  two-letter case code;
* a zero, a fixed or a stationary initial observation; the statistic centred at the unit root or at a local null
  value c0; detrending by least squares or by GLS (Elliott, Rothenberg and Stock, 1996);
* a variance and a persistence of the innovations that change over the sample, at known dates or along a path
  estimated from the data; the covariate-augmented t-ratio of Hansen (1995), the predictive regression, and the first
  seasonal t-ratio of Hylleberg, Engle, Granger and Yoo (1990) (see "Extensions of the limit" below);
* the ADFmax test of Leybourne (1995); the point-optimal statistic, the LM statistic, MZ_alpha and MSB for any design;
  local power and the asymptotic power envelope;
* the probabilities of regions {U <= g(V)} of the limit experiment (point-optimal and weighted-average-power tests)
  and the distribution of the linear form U - aV.

The package is the reference implementation, multithreaded and in pure Julia; the engine of the companion paper,
`DFExact.jl`, has its home here (`src/`). The same functions, with the same names and arguments, exist in MATLAB and,
all but the boundary type `"fun"` of `ltratio_region`, in R and Python.

| function | computes |
|---|---|
| `ltratio_cdf(x, cas, c = 0; c0, g0, verified)` | distribution function P[t <= x] of the limit |
| `ltratio_pdf(x, cas, c = 0; c0, g0, verified)` | its density |
| `ltratio_icdf(p, cas, c = 0; c0, g0, tol, x0, verified)` | quantiles (asymptotic critical values) |
| `ltratio_mom(p, cas, c = 0; c0, g0)` | moments E[t^j], j = 1..p |
| `coef_cdf(y, cas, c = 0; c0, ...)`, `coef_icdf(p, cas, c = 0; tol, ...)` | the coefficient statistic n(phi^ - phi0) |
| `coef_pdf(y, cas, c = 0; c0, g0)`, `coef_mom(p, cas, c = 0; c0, g0)` | its density and moments |
| `adfmax_cdf(x, cas, c = 0)`, `adfmax_pdf`, `adfmax_icdf(p, cas, c = 0; tol, x0)` | the ADFmax statistic (cases DU, DT, SU, ST) |
| `ltratio_region(bnd, cas = "DK", c = 0)` | P{U <= g(V)} for a line, the parabola of the t-ratio, the WAP boundary or a function g |
| `ltratio_lincdf(b, a, cas, c = 0; cbar, N, umax)` | the distribution of U - aV (a = NaN: of V), case DK or DG |
| `power_envelope(c, cas = "DK"; alpha)` | the asymptotic power envelope of Elliott, Rothenberg and Stock (1996), case DK (= DU) or DG |
| `ltratio_bisect(f, lo, hi, tol = 1e-9)` | bisection, as used by `power_envelope` |

The case `cas` is a two-letter code: `D` (fixed start, `g0`, default 0) or `S` (stationary start, c <= -1e-4),
followed by `K` (no deterministic terms, tau), `U` (intercept, tau_mu) or `T` (intercept and trend, tau_tau);
`"DG"` is the GLS-detrended trend case (DF-GLS, cbar = -13.5); in place of the case a design of the general engine
may be given (see "Two engines" below). The distribution function, the density and the quantiles of the t-ratio are computed by one method, the form along
parabolas of the lead paper's inversion formula ("One method for the t-ratio's distribution" below): there is no choice of
method or engine, and the keywords `method` and `engine` of versions up to 0.5.0 raise an `ArgumentError`.
`verified = true` computes every value a second time by the old checked engines; where the two differ by more than `vtol`
(1e-9 by default) it warns, naming both values, and returns NaN there; where the old engines refuse the case it raises an
`ArgumentError`. The distribution is
computed for c <= 12, and with a fixed start (`g0`, `gamma0` not zero) for c <= 4; beyond, these functions raise an
`ArgumentError` (the transform is no longer resolved in double precision). `x`, `y` and the probabilities `p` may be arrays. The boundary `bnd` of `ltratio_region` is a NamedTuple (or a
Dict): `(type = "line", a, b)`, `(type = "parabola", x, c0)`, `(type = "wap", k, omega)` or `(type = "fun", g)` with
`g` a function of a scalar, optionally with `v0` and `brks`.

The functions return the values only (the MATLAB functions also return an `info` structure); every one has a
docstring (`?ltratio_cdf`). Below c = -550, and with a fixed start g0 outside the region in which the programs are
checked, they raise an `ArgumentError` that says so. The engine's functions that are not exported are reached through
the module `DFLimit.DFExact`, among them the representations, which take the model number 1, 2, 3, 4 for K, U, T,
G: the line integral `DFLimit.DFExact.cdf(q, model; c, c0, g0, start = :zero)` (`start = :stationary` for a
stationary start), `DFLimit.DFExact.density` and `DFLimit.DFExact.moments(model; c, c0, g0, start)`, the
conditional integral `DFLimit.DFExact.tr_limdist(x, model, c; c0, g0, start, pdf)` and the contour integral
`DFLimit.DFExact.tr_contour(x, model, c; c0, g0, pdf)` (the comments of `src/DFExact.jl` describe them, and
`dev/README.md` the range of c in which the rules are set).

## One method for the t-ratio's distribution

`ltratio_cdf`, `ltratio_pdf`, `ltratio_icdf`, `dist_cdf`, `dist_pdf`, `dist_quantile` and, through them, `local_power`
compute by the form along parabolas of the inversion formula of the lead paper (`src/DFPar.jl`, the module
`DFLimit.DFDet.DFPar`): for every design, every local null value c0 on both sides, a zero, a fixed and a stationary
start, GLS detrending, the statistic that detrends first, and variance paths with a scalar or a vector c. For a law (a
design with its c, c0, start and so on) the characteristic function integrated along the parabolas w = omega u^2 - c0 u,
a function of omega alone, is tabulated in log|omega| where an argument needs it, and a value of the distribution
function or of the density is then one integral of a kernel that is the same for every law.

The first value of a law pays for the table: 0.5 to 2 ms for the designs of the lead paper's tables at and below the
unit root on one thread (1 to 2 ms at c = 2), and 2 to 7 ms on the side
on which the parabola turns back (c0 > 0 with x < 0, c0 < 0 with x > 0). Every further value takes about three
microseconds, about eight on the turning side. The whole distribution function at 1,000 arguments takes 3.5 to 5 ms from
scratch on one thread and 2 to 8 ms on four, for those designs at and below the unit root (6 to 7 ms at c = 2 on one
thread; January 1, 2027, on mains power, with the shortcuts off, so that every value comes from the formula), and 10
to 14 ms (6 on four, for an intercept and c = c0 = -10) on the side on which the parabola turns.
There the function of omega has an oscillating part, which is separated at the turn of the parabola by a ray on which
it decays, and the two smooth parts are tabulated.
The last eight laws are kept in a cache, so that a loop of scalar calls does not rebuild the table
(`DFLimit.DFDet.empty_caches!()` clears it), and a vector of arguments is spread over the threads. The quantiles are
found by a safeguarded Newton search from `x0 = -1.5` to `tol = 1e-11`.

Values come from the old engines in three situations only. The other functions of the package (`ltratio_mom`,
`coef_cdf` and its companions, `ltratio_lincdf`, `power_envelope`, `ltratio_region` except the parabola, which is the
t-ratio, the ADFmax functions, the point-optimal statistic) are computed as before; a normal component (`rho != 1`) is
computed by the same formula with the shift of the argument (below), and by the old engines only with `method = :lines`
or `:mixture`, `verified = true`, `rho = -1`, or c outside the formula's range. `verified = true` adds a second evaluation by
the old checked engines, the classical engine for a case string and the general engine otherwise, and compares (NaN and
a warning where they differ by more than `vtol`). And
where the guard of a law trips (its table is not resolved, or with a fixed start the exponent of the transform is not
reproduced at a node of its grid), the value is handed to those engines with a warning that names the case; with a fixed
start it is NaN instead, with the same warning (above the unit root from gamma0 = 13 at c = 4, 15 at c = 3 and 24 at c = 2 on, later with more
trend functions, and from gamma0 of about 60 to 100 at smaller c, with c0 far above c in single laws from 9; at and below it from |c gamma0| of about 800 or gamma0 of about 100, with no deterministic terms and c0 = c near zero
from gamma0 = 30). Above c = 12 the six functions raise an `ArgumentError`, and with a fixed start above
c = 4: beyond, the tables of some designs fail, and the old engines are documented to 3e-6 only and refuse some of
the cases.

## Two engines

> **The t-ratio's distribution no longer uses this.** `ltratio_cdf`, `ltratio_pdf`, `ltratio_icdf`, `dist_cdf`, `dist_pdf` and
> `dist_quantile` compute by one method, the form along parabolas (README, "One method for the t-ratio's distribution");
> they take no `method` or `engine`. What follows describes the two engines of versions up to 0.5.0, which now serve
> the other functions, a normal component with `method = :lines` or `:mixture`, `verified = true` and the few cases
> that the form along parabolas hands on.

The package holds two engines. The classical engine, `DFLimit.DFExact` (`src/DFExact.jl`), is that of the companion
paper: the line and conditional integral representations for the three classical cases and case DG, and for a fixed
start in cases DU, DT the contour integral (the inversion on paths of the lead paper, the integral over v in closed
form). The
general engine, `DFLimit.DFDet` (`src/DFDet.jl`, the file of the repository df-deterministics, with its outer paths of
the classical cases at the unit root in `data/paths`), is that of the lead paper: it computes the same limits for any
deterministic terms (piecewise polynomial or smooth functions of r = t/n with known break dates, the statistic that
detrends first, GLS detrending) by the inversion formula on paths around the singularities of the joint moment
generating function. They stay two submodules, each its own file as at its home (the statistics of the lead paper
beyond the t-ratio are a file of their own, `src/DFDet_paper2.jl`, evaluated in the module `DFDet`): the engines were
written separately and share many
internal names, and kept apart each can be brought up to date by copying its file. The one file that knows both is
`src/merged.jl`: the interface, the router that the classical user-level functions consult after their own checks of
the arguments (`DFExact.ROUTE`), and the rule `DFLimit.autoengine`.

### One interface

| call | computes |
|---|---|
| `ltratio_cdf(x, D, c = 0; c0, g0, start, gls, vol, verified)`, `ltratio_pdf` | the t-ratio of any design D |
| `ltratio_icdf(p, D, c = 0; ...)`, `ltratio_mom(p, D, c = 0; ...)` | its quantiles and moments |
| `coef_cdf(y, D, c = 0; ...)`, `coef_icdf(p, D, c = 0; ...)` | the coefficient statistic |
| `adfmax_cdf(x, D, c = 0; start)`, `adfmax_pdf`, `adfmax_icdf` | ADFmax |
| `ltratio_lincdf(b, a, D, c = 0; gls)` | P(U - aV <= b) (a = NaN: P(V <= b)) |
| `ltratio_region(bnd, D, c = 0)` | P{U <= g(V)}: a line or the parabola of the t-ratio |
| `power_envelope(c, D; alpha)` | the Gaussian power envelope of the design |

The design `D` is `trend(p)` (p = -1: no deterministic terms, 0: an intercept, 1: a linear trend, and any p),
`perron(:A, lambda)`, `perron(:B, lambda)`, `perron(:C, lambda)` (lambda a break date or a vector of them),
`fdesign(f, breaks)` (regressors given by a function), `ltrend(p)` (an orthonormal polynomial trend),
`design_from_matrix(X)` (from the regressor matrix of a regression) or `detrend_first(D)` (the statistic that detrends
first); the start is `g0` (a fixed start J(0) = g0) or `start = :stationary`, and `gls = cbar` GLS-detrends at abar =
1 + cbar/n. With `gls`, `ltratio_cdf(x, trend(1), c; gls = -13.5, start = :stationary)` is the local power of the
DF-GLS test when the initial observation is drawn from the stationary law, and with `g0` that for a given one. The
start enters in the two cases of the lemma on GLS detrending in the lead paper. If the span of the trend
functions contains a continuous function delta_0 that is one at the origin (an intercept is the main instance, delta_0
= 1), the limit is that of the zero start at the path J - J(0) delta_0; with an intercept the critical values, those
at c = 0, do not change. For trend functions that vanish at the origin, such as a trend through the origin, the start
remains in the limit, and the numerator is {J_g(1)^2 - J(0)^2 - 1}/2. A design with a level that is present only
before a break raises an `ArgumentError` with `gls` and a start that is not zero (that limit is not derived). GLS
detrending with a fixed start and trend functions that do not vanish at the origin takes |c gamma0| (int
delta_0^2)^{1/2} (|c gamma0| for an intercept; with regimes over omega_1) up to 200, and up to 50 with c0 not zero
(`DFDet.DFPar.GLS_FIXED_CG`, `GLS_FIXED_CG0`; an `ArgumentError` beyond), and returns NaN with a warning where a guard
of the formula trips.
`weight_first(D)` in place of D, together with `gls = cbar`, weights the first observation of the regression of GLS
detrending by (1 - abar^2)^{1/2}, as under a stationary start (Elliott 1999), instead of one: `ltratio_cdf(x,
weight_first(trend(0)), c; gls = -10, start = :stationary)`. It takes any design, also a level that is present only
before a break, with a zero and with the stationary start, and with regimes; a fixed start is refused.
A design that is a classical case is that case: `ltratio_cdf(x, trend(0), c)` is `ltratio_cdf(x, "DU", c)`, `trend(1)`
with `start = :stationary` is case ST and with `gls = -13.5` case DG. A case string and the design of the same case
return the same values. For the functions that
keep the engines (the coefficient statistic, the moments, ADFmax, the linear form, the regions and the power envelope) the rule
`autoengine` and the keywords `engine` and `method` are as in 0.5.0. The general engine is checked from c = -480 to 10, and
above the unit root, for the coefficient statistic, the moments and the t-ratio centred at the true value (c0 = c), up to c = 16 with
deterministic terms (10 with them and a fixed start) and up to c = 20 without them (`DFLimit.DFDet.gen_cmax`): beyond, one
root of its transform is of the
order 2c e^{-2c} and the others are no longer resolved in double precision, and every function of the general engine
raises an `ArgumentError` that names the statistic, c and the bound; the rule takes the classical engine there. Far above
the unit root, for c > 5.5, the inversion on paths by one evaluation may be off by more than 1e-5 in the upper tail for
a design beyond the classical cases and for a fixed start with deterministic terms (Perron's model C at c = 7 by 1.5e-5
in F, a linear trend with a fixed start at c = 7 by 8.7e-5), and the general engine warns there (`verified = true`
checks it). Each of the general engine's warnings of a brittle computation (this one, the vertical line's parts at a root
of the parabola, the rounding estimate and the end of the outer contour) comes at most once per call, also where the call
evaluates many times (the steps of a quantile search, the quantiles of a vector of probabilities, the normal average of
`rho`; `DFDet.once_per_call`).

The general engine's own functions are exported as well: `dist_cdf(D, xs, c; c0, start, gamma0, gls, vol, verified)`, `dist_pdf`,
`dist_quantile`, `dist_moments`, `coef_pdf`, `coef_quantile`, `coef_cdf_gp`, `lin_cdf`, `lin_pdf`, `lin_quantile`,
`v_cdf`, `v_pdf`, `adfmax_quantile`, `region_prob`, `local_power`, `simulate_tratio`, `simulate_gls`, `simulate_first`
and the designs; its `coef_cdf`, `adfmax_cdf`, `adfmax_pdf` and `power_envelope`, whose names are the classical
functions', are `DFLimit.DFDet.coef_cdf` and so on. The statistics of the lead paper beyond the t-ratio are
functions of the general engine: the point-optimal statistic of Elliott, Rothenberg and Stock and the power envelope
for any design (`pt_cdf(D, qs, cbar, c)`, `pt_pdf`, `pt_quantile(D, p, cbar)`, `pt_power(D, cbar, c)`,
`pt_envelope(D, cs)`, also through `power_envelope(c, D)`; for the intercept and the linear trend it is the envelope of
the classical construction to 1e-8), the LM statistic of Schmidt and Phillips and of Amsler and Lee (`lm_cdf(D, xs, c)`,
`lm_quantile(D, p)`, `lm_power(D, cs)`; 5% value -3.0230 for the linear trend; for trend functions whose span contains
the constant and a linear trend, an `ArgumentError` otherwise, `DFDet.span_has_constant`) and the companions of the GLS-detrended
t-ratio, MZ_alpha (`mza_cdf(D, ys, c; gls)`, `mza_quantile`) and MSB (`msb_cdf(D, xs, c; gls)`, `msb_quantile`),
which take `start = :stationary` as the t-ratio does; the point-optimal functions have the zero start only.

The point-optimal functions take `weight_first(D)` as well: the test of Elliott (1999), whose power at c = cbar,
`pt_envelope(weight_first(D), cs; start = :stationary)`, is the Gaussian power envelope under a stationary start, for
every design with an intercept. Without an intercept it is refused (the law at the unit root would depend on the first
observation), as is a fixed start.

### Which engine

> **The t-ratio's distribution no longer uses this.** `ltratio_cdf`, `ltratio_pdf`, `ltratio_icdf`, `dist_cdf`, `dist_pdf` and
> `dist_quantile` compute by one method, the form along parabolas (README, "One method for the t-ratio's distribution");
> they take no `method` or `engine`. What follows describes the two engines of versions up to 0.5.0, which now serve
> the other functions, a normal component with `method = :lines` or `:mixture`, `verified = true` and the few cases
> that the form along parabolas hands on.

`dev/engine_table.jl` (`dev/engine_table.txt`) times both engines in each cell (4 threads, the warm time of one call,
the minimum of 7 timed calls after a warm-up, of 3 from 1 s on; F and f at x = mean + (-2, -1, 0, 1, 2) sd for the t-ratio) and compares their values; where
they differ by more than 1e-8 it compares each with the other's checked computation (`verified = true`). The rule,
`autoengine` in `src/merged.jl`, takes the faster engine at the same accuracy, and the right one where they disagree.
It was re-derived on November 26, 2026, after the thinner rules of one evaluation had halved the time of the general
engine's paths: from interleaved timings of the two engines in each cell (the two choices alternated in one process,
warm, the minimum of 12 rounds each; two runs, a cell moved only where the other choice was at least 1.3 times faster in
both) and from checks of the new choice's one evaluation against the other engine's checked computation on 41 points
from the 0.01% to the 99.99% point over the cell's region (within 1e-7 in F, in f of the peak and in the quantiles'
probabilities). The times in the table below are those of `dev/engine_table.txt` (the run of November 26, 2026 on
mains power with nothing else running, an M4 laptop, four threads, about ten minutes for the whole table; the ranges
over the table's cells of each row).

Within the general engine, `dist_cdf`, `dist_pdf` and `dist_quantile` (and the classical functions with a design, through
them) choose between two representations by the keyword `method`: `:auto` (the default, `DFDet.line_auto`) takes the
line integral with the explicit kernel where it covers the design and c0 = 0, except above the unit root for 0 < c <= 1.5
with one regressor (the intercept) and 0 < c <= 2 with two or more, and with c0 > 0 at the points x < 0 where the outer
contour of the paths is the vertical line (`DFDet.line_vline`; the quantiles keep the paths there); the inversion on paths
around the roots otherwise; `:line` forces the line
integral (an `ArgumentError` with the reason where it does not cover the design, the start or the options) and `:paths`
the inversion on paths. The line integral covers the designs whose numerator has rank one or two: no deterministic terms,
the continuous designs that do not vanish at the origin and whose span is closed under differentiation (polynomial
trends of any order, an intercept with sines and cosines), and `detrend_first` of a continuous design that does not
vanish at the origin, with a zero or a stationary start and least squares detrending (not GLS detrending, a fixed start
or a design with a jump). It is the classical engine's integrator with P(t) and the two roots supplied by the general
engine's transform (`src/DFDet_line.jl`). On warm calls at c0 = 0 (November 26, 2026, on mains power; F and f at five
points and the 5% quantile, four threads; c = 0, -10, -50) it is up to 3.9 times faster than the paths at and below the
unit root (median 1.4), except far from it with two or more regressors, where the paths are as fast or faster (at c =
-50 1.05 to 1.25 times for F and f with the quadratic trend, the intercept with a sine and a cosine and the trend with a
stationary start, and 1.04 to 1.6 times for the 5% quantile in most designs). Above the unit root the paths are 1.3 to
3.7 times faster than the line integral (and 1.8 to 2.4 times faster than the classical engine for the intercept and the
trend) while their outer hyperbola keeps its angle of 45 degrees: for the intercept up to c = 1.5, for the trends, the
trend detrended first and the intercept with a sine and a cosine up to c = 2 or 2.5, for the quadratic trend up to c =
3; beyond, as the hyperbola steepens, the line integral is the faster again (1.3 times for the intercept at c = 2, 1.2
to 9 times for every design at c = 3 except the quadratic trend), and without deterministic terms it stays the faster
from c = 1 on. With c0 != 0 the line integral is 4.4 to 11 times slower, hence the paths there, except with c0 > 0 on the
vertical line: there the parabola X(v) of a point x < 0 has two positive roots, whose parts the line's rule does not
resolve, and the paths' one evaluation was off by up to 1e-3 in the lower tail (an intercept with a sine and a cosine at
c = 5, c0 = 2), where the line integral is accurate. A case string or a classical design with `engine = :general`
therefore takes the general engine's line integral at c0 = 0 below the unit root (as the general column of the table
below, except case DG, which the line integral does not cover) and its paths above it as described; with `method =
:paths` it takes the paths.

| cell | engine | classical (ms) | general (ms) | largest difference | why |
|---|---|---|---|---|---|
| t-ratio, c0 = 0, zero or stationary start below the unit root, cases DK, DU, DT, SK, SU, ST, DG; above it case DK, case DU for c > 1.5, case DT for c > 2 | classical | 2.8 to 52 | 2.8 to 76 | 1.7e-13 | in case DG 11 to 12 times faster (the general engine has no line integral with GLS detrending); elsewhere below the unit root the general engine's line integral is 1.0 to 1.24 times faster, below the threshold of 1.3 |
| t-ratio, c0 = 0, zero start, case DU for 0 < c <= 1.5, case DT for 0 < c <= 2 | general (its paths) | 25 to 38 | 14 to 18 | 1.4e-11 | 1.6 to 2.3 times faster (November 26, 2026) |
| zero start, c0 < 0, case DK for -5 < c <= 2 | general | 132 to 581 | 11 to 87 | 2.1e-10 | 5.6 to 28 times faster (the classical engine's line integral with its general kernel) |
| zero start, c0 < 0, case DT for -50 <= c <= -10 | general | 55 to 77 | 20 to 28 | 8.6e-12 | 1.3 to 2.7 times faster, at x = 0 too |
| zero start, c0 < 0 otherwise (c >= -100) | classical | 7.6 to 55 | 12 to 45 | 7.4e-10 (c = -100) | in case DK from c = -5 on (its conditional integral) 1.05 to 2.6 times faster; in case DU and in case DT nearer the unit root the gains of either engine vary with c and c0 |
| zero start, c0 > 0, c <= 1 (case DT: c <= 2) | general | 59 to 369 | 11 to 79 | 9.5e-11 | 2.4 to 9.5 times faster (at c = -100, which the rule gave the classical engine until November 26, 2026, 2.4 to 5 times; in case DT at c = 1.5, 2 3.6 to 7 times) |
| the same, case DK, within 1e-3 of the tangency x* = -sqrt(2 c0) above it | classical | | | | the density is infinite at x*; just above it the general engine's density is off by up to 1.5e-3 relative (x* + 1e-9), the classical by 5e-10; below x* the general engine is the right one (the classical density off by 10% at x* - 1e-9 at c = -20, c0 = 0.5) |
| zero start, c0 > 0 otherwise (c > 1, case DT c > 2) | classical | 13 to 56 | 28 to 42 | 3.5e-11 | 2.1 times faster in case DU at c = 2 |
| zero start, c0 != 0, c < -100 | general | 194 to 495 | 33 to 58 | 2.6e-11 | 5.4 to 6.8 times faster |
| stationary start, c0 != 0, c <= -3e-3 | general | 83 to 8466 | 16 to 53 | 1.6e-10 (case SK at c = -0.1, the classical engine's one evaluation) | 4.3 to 230 times faster (case SK at c = c0 = -0.1: 8.5 s against 31 ms); values below 1e-3 go back to the classical conditional integral, whose error is relative |
| stationary start, c0 != 0, c > -3e-3 | classical | 262 to 1012 | 23 to 50 | 8.1e-10 (c = -1e-3) | next to zero the general engine is off by 1e-10 to 7e-8 in cases SU, ST |
| above the unit root, c0 < 0 (c > 2) | classical | 44 to 418 | 113 to 463 | 2.2e-13 | 4.8 to 11 times faster in cases DU, DT (c = 5) |
| above the unit root, the bulk at c >= 7 | classical | 199 to 663 | 374 to 20287 | 1.4e-13 | 1.1 to 32 times faster |
| fixed start, case DK, c <= 1, (c g0)^2/2 <= 400 or \|g0\| <= 1.5 with \|c g0\| <= 50 and c >= -100, except c0 < 0 with c > -1 | general | 75 to 277 | 26 to 77 | 3.7e-11 | 2.0 to 5.8 times faster; beyond (c g0)^2/2 <= 400 1.4 to 6 times (November 26, 2026; the rule tested g0 <= 0.5 with c >= -100 there and did not take the absolute value of g0) |
| the same with c0 < 0 and c > -1 | classical | | | | the general engine's one evaluation of before November 2026 was off in the upper tail by up to 2.7e-6 at the 99.99% point and 2.9e-2 beyond (c = 0.5, c0 = -5 and -10, g0 = 1), the classical engine within 1e-12 of its checked computation and the conditional integral |
| fixed start, cases DU, DT, c < -10: c0 > 0 below c = -20 or where \|c g0\| > 20, any c0 below c = -20 where \|c g0\| > 60 | general | | | 1e-10 in F; the density the derivative of F to 1e-10 of the peak | the classical contour integral's one evaluation was off (November 2026): in the density by up to 2.2e-2 of the peak (case DU, c = -60, g0 = 1.5, c0 = 5), in F by 3.9e-5 (c0 = -2); its checked computation in the density by up to 8.4e-6; the general engine 0.35 to 0.86 times the time down to c = -45, up to 6 times at c = -75 to -100 |
| fixed start, case DK otherwise, cases DU, DT otherwise | classical | 35 to 334 | 39 to 400 | 5.4e-11 | 1.15 to 1.2 times faster in cases DU, DT and in case DK at c = 2, and its warnings of the brittle regimes; with \|g0\| = 2 or \|c g0\| > 50 in case DK the gains vary |
| moments (`method = :engine`), zero or fixed start, c0 = 0 | general | 13 to 199 | 8.5 to 14 | 4.2e-14 relative | 1.4 to 15 times faster |
| moments, stationary start, c0 = 0: case SK at c <= -3e-3, cases SU, ST at c <= -1 | general | 8.1 to 18 | 8.7 to 14 | 1.7e-13 relative | 1.2 to 1.3 times faster in cases SU, ST at c = -5; in case SK the classical engine is 1.2 times faster, below the threshold |
| moments, c0 != 0: stationary start for c <= -5, case SU, zero start in cases DK, DU, and in case DT for c < -5 | classical | 8.7 to 76 | 34 to 236 | 1.6e-9 relative (c = c0 = -300) | 1.8 to 10 times faster (November 26, 2026; far from the unit root neither engine is converged: both move by 1e-8 to 5e-7 relative under finer rules) |
| moments, c0 != 0 nearer the unit root: stationary start for -5 < c <= -3e-3 (cases SK; ST from c = -1 on), case DT for c >= -5 | general | 380 to 2444 | 93 to 133 | | in case ST at c = c0 = -1 25 times faster, in case DT at c = 0, c0 = -2 2.8 times; next to zero the general engine's moments lose accuracy in cases SU, ST (1e-10 at c = -0.1 to 4e-7 at c = -3e-3), the classical engine there |
| quantiles at c0 = 0: a fixed start, case DT for c <= 2, case DU for 0 <= c <= 1.5, cases SU, ST for c <= -0.5 | general | 35 to 462 | 28 to 133 | 1.0e-10 | 1.1 to 6.3 times faster (one path, F and f in one pass); above the unit root by the paths 2.3 to 2.5 times; with a stationary start 1.3 to 1.7 times (next to zero the general search is off, by 2.6e-7 in case ST at c = -1e-3) |
| quantiles otherwise | classical | 13 to 100 | 11 to 191 | 5.0e-12 | 7.3 times faster in case DG; in cases DK, DU (below the unit root), SK the gains of the general search vary from 1.1 to 1.6; each evaluation of the search routed, and where the rule gives the point to the general engine, F and f from one pass of its paths (`route_dist2`) |
| the coefficient statistic (`method = :engine`) | as the t-ratio at x = 0 with the null value c0 + y, except with a zero start (cases DK, DU, DT, -100 < c <= 2): c0 + y > 0 classical, c0 + y < 0 in case DK for c > -5 general | 5.9 to 84 | 7.7 to 75 | 3.9e-12 (7.6e-11 for the quantile) | one point per call at x = 0: with c0 + y > 0 the classical line integral 2 to 12 times faster, with c0 + y < 0 in case DK for c > -5 the general engine 1.4 to 2.7 times; in case DT for -50 <= c <= -10 the general engine 1.6 to 3.1 times |
| P(V <= b) (`ltratio_lincdf` with a = NaN), case DK | general | 5.5 to 314 | 0.03 to 0.17 | 4.8e-15 below c = 4; above, the classical inversion is off by 5.9e-10 (c = 4) to 1.8e-7 (c = 7) | 34 to 4000 times faster, and above the unit root the more accurate |
| P(U - aV <= b), case DK | classical | 5.3 to 18 | 5 to 274 | 9.6e-13 | up to 29 times faster (above the unit root 11 to 29 times) |
| P(U - aV <= b), case DG, a != 0, c > 0 with cbar <= -1, and every c > 4 | general | 50 to 241 | 35 to 110 | 7.1e-12 | 2.2 times faster above the unit root (cbar = -1, c = 2); beyond c = 4 the classical code refuses |
| P(U - aV <= b), case DG otherwise (at and below the unit root at every cbar; a = 0) | classical | 14 to 25 | 22 to 100 | 7.7e-12 | 2 to 11.5 times faster below the unit root (November 26, 2026; the general engine took cbar <= -2 there until then); the closed form at a = 0 |
| the power envelope, case DK at c <= -0.01 | general | 78 to 169 | 83 to 104 | 2.8e-12 | the critical value to 1e-10 (the classical engine bisects it to 1e-9); 1.07 times slower to 1.5 times faster; by default the single inversion of Bao and Kan computes |
| the power envelope, case DG, and case DK nearer zero | classical | 128 to 1542 | 508 to 693 | 2.1e-9 | in case DG 4.7 to 21 times faster at c = -2 to -20 (November 26, 2026; the general engine took c <= -1 until then); case DK at c = -1e-4: the general engine is off by 1.1e-9 |
| ADFmax, stationary start, c <= -0.1 | general | 105 to 190 | 48 to 56 | 3e-12 | 2.3 to 3.4 times faster; next to zero (c = -1e-4) it is off by 2e-9 |
| ADFmax, zero start | classical | 22 to 33 | 48 to 51 | 2.6e-12 | 1.6 to 2.3 times faster |
| regions (`ltratio_region`): the parabola of the t-ratio at c0 = 0, c <= 0 | general | 1.4 to 2.2 | 0.39 to 0.57 | 1.2e-13 | 2.5 to 27 times faster (its line integral; November 26, 2026) |
| regions otherwise: the line, the parabola with c0 != 0 or above the unit root, the WAP boundary and a function g | classical | 1.1 to 1.5 | 1.9 to 3.2 | 1e-12 | 3.1 times faster for the line, 1.3 to 2.6 times for the parabola with c0 != 0; the classical engine is the only one for the WAP boundary and a function g |
| above the range of the general engine (c > 16 with deterministic terms, c > 10 with them and a fixed start, c > 20 without) | classical | | | | the general engine refuses there |
| every design beyond the classical cases or beyond the classical engine's checks | general | | | | the only engine |
| the extensions of the limit (the keywords `vol` and `rho` != 1), any design | general; `rho = -1` for a classical case by the rule at -x | | | | the classical engine refuses them; `rho = -1` is the t-ratio's own law reflected, which the rule's cells cover; the normal average of 0 < \|rho\| < 1 calls the general engine's distribution function at all its points in one call, which shares the outer contour over them (the rule's cells were measured on five points) |

Where the classical engine computes, its values are those of `engine = :classical` bit for bit; where the rule takes the general engine
for a case string, the values move within the differences above (in the cells moved on November 26, 2026 within 1e-7). The borders were swept: the stationary start at c =
-3e-3 (cases SU, ST: the general engine within 4e-11 of the classical at c = -3e-3, off by 8e-10 at c = -1e-3), the
moments next to zero (case SK down to c = -3e-3, cases SU, ST down to c = -1), the power envelope (case DK within 3e-12
of the classical down to c = -0.01) and the tangency of case DK (the window 1e-3 above x*). The tests follow the rule
(`test/runtests.jl`, `test/engine`): one stored value changed, the power envelope of case DK at c = -7, now
0.49940198281562 (it was 0.49940198260314117, the classical engine's bisection of the critical value to 1e-9; the same
construction with the critical value bisected to 1e-14 is within 8e-13 of the new value), and the checks of the
classical engine's own computations (ADFmax with a stationary start, the moments, quantiles and default values of its
test grid far from the unit root, the power envelope) force `engine = :classical`, so that they keep their stored
values. Three defects of the general engine are repaired in `src/DFDet.jl` (see NEWS): the law of V on the vertical
line (off by 2e-3 at c = 5, and with GLS detrending at small |cbar| by up to 1.1e-3 in the upper tail), the law of U at
the edge of its support (4.4e-7), and the parts at the root of the
parabola on the vertical line, which now go to Filon's rule (the linear form was off by up to 4e-3 above the unit root
and by 1e-4 with GLS detrending at small |cbar|, the t-ratio with c0 < 0 by 8.5e-5 and its density by 1e-2). On the
line ADFmax and parabolas with two roots (c0 > 0 with x < 0) keep the Gauss-Legendre rule and its warning.

Above the unit root the t-ratio with c0 != c has its upper tail at x of the order (c - c0) e^c/(2c). There the line
integral's inner rule exceeds the bounds of the engine (from x ~ 700), and in case DK the classical engine takes the
conditional integral with its checks whatever its flag (its one evaluation is off by up to 14 there, and before
November 23, 2026 the default route returned it where the checked value was flagged: values outside [0, 1]); for c > 4 the
three cases take the conditional integral at x > 300 too, where the line integral's cost grows like x^4 (in cases DU, DT
at c = 16 it exhausted the memory at the median), and case DK with c0 > c at x < -20, where the line integral is off by up
to 1.5e-3. Against an independent computation (the law of V given J(1), `scratch/fut/bridge_ref.jl`) the values of case DK
are within 1.3e-8 up to c = 14, those of cases DU, DT within 5e-7 of the large-c law at c = 13 and 14; above c = 14 the
classical engine refuses such points with an `ArgumentError` (the conditional integral is off by 7.7e-5 in case DK at
c = 16 and gives 1e44 in case DT, and the general engine's line exceeds its bounds). The general engine cuts its line to
the oscillation with c0 (it was off by 1.1e-3 at c = 10, c0 = 9). Every distribution function (`ltratio_cdf`, `coef_cdf`,
`dist_cdf`, `DFDet.coef_cdf`) ends with a check of its values: below -1e-8 or above 1 + 1e-8 an error that names the call.
The line integral's fixed node layouts serve -50 <= x <= 15, its adaptive rules the far tails beyond (where the layouts
lost up to 2e-3), and no panel of their partitions ends within 1e-9 of the end of the partition (a panel a few ulps long
put its nodes on the support edge of the kernel: NaN at the ulps above x = -500/4^k); the general engine's paths take any
tiny x.

### The rules of one evaluation

> **The t-ratio's distribution no longer uses this.** `ltratio_cdf`, `ltratio_pdf`, `ltratio_icdf`, `dist_cdf`, `dist_pdf` and
> `dist_quantile` compute by one method, the form along parabolas (README, "One method for the t-ratio's distribution");
> they take no `method` or `engine`. What follows describes the two engines of versions up to 0.5.0, which now serve
> the other functions, a normal component with `method = :lines` or `:mixture`, `verified = true` and the few cases
> that the form along parabolas hands on.

One evaluation of the general engine's inversion on paths (`dist_cdf`, `dist_pdf`, `dist_quantile` and, through them,
the classical functions where the rule `autoengine` takes the general engine) takes a thinner rule than before November
2026 where it holds (`DFDet.PATH_RULES`, `DFDet.path_region`; keyword `rule`, :auto by default): the outer hyperbola
with 1.5 times the step and the U-shapes with 16 nodes per panel and 32 on the tails of their rays for 24 and 40 (32 and
48 for 48 and 64 with a fixed start), 0.49 times the time of one evaluation (the median over 404 configurations, 0.44 to
0.69, warm calls on mains power, November 26, 2026; the thin inner rule on the present hyperbola 0.72). The regions, a rule in (the start, whether the design has
deterministic terms, c, c0) that the C engine and the MATLAB programs can take over:

| region | rule | why |
|---|---|---|
| c > -1, c0 < 0, zero or stationary start | the thin inner rule on the present hyperbola | the thinner outer step lost 1.3e-8 of the peak of the density (case DK at c = 0, c0 = -5) |
| c > -1, c0 < 0, fixed start, deterministic terms | the thin inner rule on the present hyperbola with half its step | the thinner outer step lost up to 3.1e-6 (case DU at c = 2, c0 = -5) |
| c > -1, c0 < 0, fixed start, no deterministic terms | the present inner rule on the present hyperbola, the step min(1/2, 2.5/(g0 \|c0\|)) times its own where it is flatter than 70 degrees (1.7 to 7 times the cost at g0 = 0.5 and 1, the cost of the present rule at g0 = 2) | the present step was off by up to 0.86 in the upper tail (c = 0.5, g0 = 1, c0 = -20; 1.8e-3 at c0 = -5), this one within 7e-12 of the classical engine (g0 from 0.5 to 2, c from -0.5 to 1, c0 from -1 to -20) |
| c > -1, c0 = 0, fixed start, no deterministic terms | the thin inner rule on the present hyperbola | the thinner outer step lost 1.4e-8 of the peak of the density at mean + 5.75 sd (c = 0.5) |
| c > 2 with a fixed start, c > 5; c < -60 with c0 other than 0 and c | the present rule | beyond the range of the sweep (at c = 5 with a fixed start the thin rule differed from the present one by 5.6e-6 of the peak of the density, Perron's model C with two breaks; at c = -480, case DK, c0 = 2, by 7.7e-9) |
| elsewhere | the thin rule | |

On the vertical line (above the unit root, where no hyperbola keeps the positive roots right of the origin) the line
keeps its panels and only the inner rule thins. `rule = :present` gives the rule of before, `verified = true` takes it
(and its variants), and `hfac`, `n`, `ntail` override the rule. A sweep of 822 configurations (no deterministic terms,
an intercept, linear and quadratic trends, Perron's model B with one break and model C with two, the linear trend
GLS-detrended at -13.5 and detrending first; zero, fixed (g0 = 1) and stationary starts; c from 2 to -60 and c0 in {0,
2, -2, 5, -5, c}; F and f at the 1e-5 to 1 - 1e-5 points; `scratch/rules/sweep1.jl` of the branch kan-integration) set
the regions, and a dense one checked them (`scratch/rules/dense3.jl`: 736 configurations, x from the mean - 6 sd to the
mean + 6 sd in steps of 0.5 sd, c from 2 to -60 and at 5 and -480; the rule within 7.6e-10 of the present rule in F and
4e-9 of the peak in f wherever it is not the present one or a finer one). The criterion: within max(1e-9, twice the
present rule's own error) in F and max(1e-8 of the largest density, twice its own) in f, against a reference with half
the outer step and twice the inner nodes. A first thin rule with 12 and 24 nodes held at the sweep's points but lost up
to 9e-8 of the peak of the density between them near the unit root (case DK at c = 0.5 near the mode), which 16 and 32
nodes do not. Far from the unit root the reference is not the more accurate: in case DK at c = -60, c0 = 2 the present
rule is within 1.7e-10 of the classical engine's checked computation, the reference 6.7e-10. On the line with c0 > 0 at
x < 0 (two roots of the parabola) the line keeps its Gauss-Legendre rule and its warning, and the present rule is off by
up to 2.7e-5 there (case DK at c = 5, c0 = 2), as is the thin one; `method = :auto` takes the line integral at these
points where it covers the design (`DFDet.line_vline`). The extensions take the same rules: the volatility transform
that of `path_region` for the zero-start model of its design at the smallest c of its regimes, the normal average of
`rho` that of each of its calls of the distribution function.

The classical engine's contour integral (a fixed start in cases DU, DT; `DFExact.ctr_rule`, keyword `rule` of
`tr_contour`) takes, for one evaluation, 32 nodes per panel and ray of the U-shapes for 64 and the outer step 1.5 times
as long where they hold: 0.39 times the time near the unit root (median; 0.38 to 0.41; warm calls on mains power,
November 26, 2026), the 32 nodes on the present step above the unit root (c > 1, 0.57 times), 64 nodes on the longer
step with c0 > 0 below c = -2.5 and everywhere below c = -10 (0.69 times), and the present rule where |c g0| > 20 (there the longer step lost up to 2.4e-2 in F, case DT at c =
-30, g0 = 3). Against the checked computation on a dense grid of x (129 configurations: cases DU with g0 0.5 and 1.5,
DT with 1 and 3, c from 2 to -60, c0 in {0, 2, -2, -5, c}) every configuration holds the criterion, within 6.2e-11 in
F. Far from the unit root the present rule's own one evaluation was off: with c0 > 0 in the density by up to 5e-6 of
the peak (case DU at c = -30, g0 = 0.5, c0 = 2), 4.2e-3 (c = -75, c0 = 5) and 2.2e-2 (c = -60, g0 = 1.5, c0 = 5), and
where |c g0| > 60 with any c0 in the distribution function by up to 3.9e-5 (case DU, c = -60, g0 = 1.5, c0 = -2) and
6.3e-6 (c = -100, g0 = 0.9); its checked computation was off in the density by up to 8.4e-6 of the peak. The rule of
the engines (`autoengine`) gives these cells to the general engine: with c0 > 0 below c = -20 (below c = -10 where |c
g0| > 20), and with any c0 below c = -20 where |c g0| > 60. There the general engine's density is the derivative of the
distribution function on which the two engines agree (to 1e-10 of the peak, by Richardson's central difference;
`scratch/rules/probe_ctr_far5.jl`), and it takes 0.35 to 0.86 times the time of the classical one evaluation down to c =
-45, up to 1.9 times at c = -60 and 1.1 to 6 times at c = -75 and -100 (November 26, 2026, on mains power).

The classical engine's conditional integral (one evaluation, `DFExact.cond_rule`) takes 48 nodes on the path of each
inner inversion and of the integral over l for 96 with a stationary start for c <= -2, with a zero start in cases DU, DT
for c >= -5 and in case DK for c <= -13.5 (medians of warm calls, F and f at 13 points, November 26, 2026, on mains
power: 0.60 times the time with a stationary start, 0.78 and 0.84 in cases DU, DT with a zero start, 0.76 in case DK,
where the conditional integral takes 22 to 64 ms), and 64 with a stationary start for c > -2; a fixed start (measured at one configuration only) and c > 2
keep 96. Against the rule with 192 nodes and the outer tolerance 1e-14 on a dense grid of x (150 configurations: cases
DK, DU, DT with a zero start, c from 2 to -100, and SK, SU, ST, c from -0.5 to -50, c0 in {2, -2, -5, c}) the regions
hold the criterion. Elsewhere 48 nodes lost up to 1e-3 far from the unit root with a zero start in cases DU, DT (1.8e-8
of the peak of the density at c = -13.5), 7e-8 of the peak in case SK at c = -0.5, and 7e-7 with a fixed start (case DU,
c = 2, c0 = -2, g0 = 0.5). The outer tolerance 1e-10 in place of 1e-12 held as well but gained nothing measurable (0.85
against 0.90 with a zero start) and is not taken.

## The devices of Bao and Kan

The half-plane statistics of the six classical cases, the coefficient statistic (`coef_cdf`, `coef_pdf`, `coef_icdf`,
`coef_mom`), the linear form U - aV (`ltratio_lincdf`) and the power envelope (`power_envelope`), and the moments of
the t-ratio (`ltratio_mom`) are computed by default with the numerical devices of Yong Bao and Raymond Kan, "Exact
Finite-Sample Distribution and Moments of the Least Squares Estimator in First-Order Autoregressions: O(1)
Algorithms", ported to the limits of this package in the module `DFLimit.DFKan` (`src/DFKan*.jl`). The joint
characteristic function of the limit pair comes in closed forms that are free of cancellation on both sides of the
unit root, with the branch of the square root fixed at each point from factors whose arguments are known, and in
Taylor-mode arithmetic (jets), so that its derivatives come out of the same assembly. A statistic that rejects on a
half-plane is then one inversion along a ray, by adaptive quadrature over decades with the tail beyond S = 400/|w| (w
the slope of the dominant phase) completed by repeated integration by parts, the derivatives of the slowly varying
factor read off a jet of order eight. The moments of the t-ratio are one-dimensional integrals over s of the j-th
derivative of the moment generating function along its affine path, which one jet of order j gives at each node of an
adaptive quadrature in log s (`method = :jets`; before, Cauchy integrals on a circle); the quantile searches of the
t-ratio (`ltratio_icdf`, also where the rule gives them to the general engine) start from the normal approximation
with these moments (`DFLimit.mom_start`; before, the engines' circles; `DFLimit.MOM_START[] = false` restores that).
Every value comes with an error estimate: `err = true` returns `(values, errors)`, `tol` (1e-12) is the absolute
tolerance, and a warning names the values whose estimate exceeds it. `method = :engine` is the computation of before
(the engines, by the rule of `autoengine`; the t-ratio at x = 0 for the coefficient statistic), which reproduces those
values, and engine = :classical or :general, the engines' own keywords and case DG take it as well; `method =
:inversion` forces the single inversion; `verified = true` recomputes by the engines' checked computation the values
whose estimate exceeds the tolerance.

| function | the single inversion by default | largest difference from the engines | which is right where they differ | warm time (ms), single inversion against `method = :engine` |
|---|---|---|---|---|
| `coef_cdf`, `coef_icdf` | the six cases with zero, fixed and stationary starts, -550 <= c <= 20 | 2.4e-11 in cases SK, SU, ST; in cases DK, DU, DT 3.1e-10 (c = -550), 1.8e-9 (case DU, c = -1e-3, the 1% point) and 4e-9 at c = 20, where the law lies within 1e-6 of y = c and the rounding of y moves F (1,836 points at nine quantiles; at each the single inversion with the tolerances 1e-10 and 1e-12 agrees to 1e-15) | case DU, c = -60, g0 = 1.5: the engines' one evaluation off by up to 1.5e-6, the single inversion within 4.3e-12 of their checked computation | 0.03 to 1 against 0.2 to 11 (up to 420 times faster, median 24; about as fast, 0.7 to 1.1 times, in the upper tail near the unit root); quantiles 0.3 to 2.8 against 18 to 320 |
| `coef_pdf`, `coef_mom` | the same cases (new functions) | the density within 2.1e-13 of the general engine's (`DFDet.coef_pdf`); the first two moments within 1.3e-12 of the integrals of the density | | 0.04 to 1.6 |
| `ltratio_lincdf` | case DK with a zero start for -100 <= c <= 4, the six cases through their designs (fixed start included) for -100 <= c <= 2, a != 0 | 5.5e-11 against the classical code (2.2e-11 at the tolerance 1e-12), 1e-12 against the general engine | with a fixed start above the unit root the general engine's one evaluation is off by up to 6e-2 (case DK, c = 1, a = -7, the 99% point) and 2.9e-3 (case DU, c = 2): the single inversion agrees with its checked computation and with the plain quadrature without the tail to 1e-14 | 0.05 to 1.1 against 3.3 to 7.1 (6 to 100 times faster) |
| `ltratio_mom` (jets) | the six cases, any c0 and fixed start, c <= 20 | 1.4e-11 relative near the unit root (8.2e-12 to 1.4e-11 at c = 0, -3, -5), 3.2e-10 against the stored values far from it at c0 = 0, 1e-8 to 1.3e-7 with c0 = c far from it (2e-7 at c = c0 = -480 with a stationary start) | with c0 = c far from the unit root the engines' circles are not converged: they move towards the jets under refinement, and at c = c0 = -60 the integral of x^j times the density is within 1.5e-9 of the jets and 5.2e-9 of the circles; with a fixed start above the unit root the engines' one evaluation is off by up to 0.65 relative (case DK, c = 2, c0 = -2, g0 = 1), and their circles with four times the nodes and a quarter of the step agree with the jets to 3.4e-13; at c = 10, 20 with c0 = c by up to 33 relative (case DT) | 0.3 to 1.2 against 8 to 45 for four moments (11 to 100 times faster) |
| `ltratio_icdf` (the start) | the six cases with zero, fixed and stationary starts, c <= 20 | 2.4e-11 (the search tolerance 1e-10), except case DK with c0 = 2 far from the unit root: 4.3e-10 at c = -20 and 5.5e-9 at c = -60, where the distribution function the search inverts is known to about 1e-9 | | whole calls (four quantiles) 0.32 to 0.93 times as long (median 0.74; case DK at c = 0: 47 to 15 ms) |
| `power_envelope` | case DK (DU), c <= -1e-4 | 2.7e-12 against the general engine (critical value to 1e-10) from c = -1e-4 to -500 | the classical bisection of the critical value to 1e-9 is off by up to 1.1e-9 | 1.3 to 13 against 25 to 123 (9 to 57 times faster) |

The general engine has the same inversion for the statistics of a design whose transform it evaluates point by point:
the point-optimal statistic (`pt_cdf`, `pt_pdf`, `pt_quantile`, `pt_power`, `pt_envelope`, and through them
`power_envelope` for designs beyond the classical cases) and `coef_cdf_gp` (the coefficient statistic by Gil-Pelaez, the
independent check of the contour integral), with the branch of the square root of the determinant fixed at each point
from the pivots of the precision matrix, Bao and Kan's lemma on accretive matrices (`DFDet.DetCF`, `src/DFKan_det.jl`),
in place of its continuation along the fixed grid of 60,000 points. `method = :grid` (or the keywords N, umax) gives the
grid of before with its refusals. The point-optimal statistic agrees with the contour integral of the general engine on
its quadratic form (the paths around the roots, an independent evaluation) to 3.3e-12 from c = -30 to 4 (an intercept at
cbar = -7, a linear trend at -13.5, Perron's model B at -17.8, a quadratic trend at -20; the 1 to 99% points), where the
grid is off by up to 3.8e-10 at c = 3 and refuses at c = 4 and 5; the single inversion takes 1.5 to 11 ms a value against
46 to 460 ms for the grid. Above c = 4 it can take seconds a value (Perron's model B: 0.01 to 0.04 s at c = 5, 1.1 to 2.2 s at c = 6), and the grid with
its refusal stays the default there; the single inversion has no limit on q (the grid refused |q| > 1000). The quantile
searches keep the transform values along the ray (5% points 13 to 68 ms against 47 to 458, envelopes at three values of c 39 to 244 ms
against 302 to 2457). `coef_cdf_gp` agrees with the contour integral (`DFDet.coef_cdf`) to 9.6e-13 from c = -30 to 5 for polynomial
trends, Perron's model C with one and two breaks and a stationary start (2.5e-11 with GLS detrending, where the grid and the
contour integral differ by 1.6e-10), in 3 to 38 ms a value against 133 to 813 for the grid; above c = 5 (6.5 s a value at c =
10) and with a fixed start the grid stays.

The same devices fix the branches inside the engines: the classical engine's P(t), M_0(t) and the labels of the roots of
its line and contour integrals (`DFExact.tparts_point`) and the argument of log P(t) in the provider of the general
engine's line integral are determined at each point instead of being continued along the grids, to rounding (5.7e-14) the
values of before, at the same cost.

At a = 0 (the law of U alone, whose transform decays like a power, with the edge of its support where the tail start runs
away) the linear form stays with the engines' closed form; at c = 7 in case DK the classical code differs from the single
inversion by 2e-8 at the 99.9% point with a = 2, which no third computation settled, so the default there is unchanged.
Times are warm minima (7 timed calls after a warm-up, 3 from 1 s on) on four threads of an M4 laptop on mains power with
nothing else running (November 26, 2026), against `method = :engine` or the grid in the same session.

## Extensions of the limit

Three extensions, computed by the general engine on its own machinery (the outer contour of a transform, the inner
integrals around the roots, the rules of one evaluation, the checked computation), each with a page of the documentation:

| call | computes |
|---|---|
| `ltratio_cdf(x, cas, c; vol)`, `ltratio_pdf`, `ltratio_icdf`, `dist_cdf(D, xs, c; vol)`, `dist_pdf`, `dist_quantile` | the t-ratio when the innovation standard deviation, and with c a vector of one value per regime the local-to-unity parameter, is piecewise constant between known dates: `vol = volpath(breaks, omega)`, with `gls`, `detrend_first` and `start` as without it |
| `variance_profile(y, D; lags, residuals = :null)` | the variance path estimated from the series y for the design D, one regime per observation, as a `VolPath`: the squared residuals of the differences on the differenced trend functions and then on their own `lags` lags (the unit root imposed; `residuals = :level`: those of the regression with the lagged level), the estimator of the paper's proposition on an estimated variance path. `dist_cdf(D, [tau], 0.0; vol = variance_profile(y, D; lags))` is the p-value of the t-ratio tau when the variance changes in an unknown way |
| the same functions with `rho` and `c0`; `cadf_c0(c, rho, R)`, `predictive_c0(c, rho, b)` | rho tau_{c0} + sqrt(1 - rho^2) Z (Z standard normal and independent): the limit of the covariate-augmented t-ratio of Hansen (1995) and of the t-ratio of the slope in a predictive regression with a regressor local to unity |
| `hegy_t3_cdf(D, xs, c; c0, vol)`, `hegy_t3_pdf`, `hegy_t3_quantile` | the first t-ratio, of Dickey-Fuller shape, of the regression of Hylleberg, Engle, Granger and Yoo at a harmonic frequency (a pair of complex unit roots) |

A volatility path covers any design with c <= 0, for the one-step regression, GLS detrending (`gls`) and the statistic
that detrends first (`detrend_first`), each with a zero, a stationary (`start = :stationary`, the stationary start of
the first regime) or a fixed start. A fixed start under regimes is computed by the formula along parabolas alone:
`verified = true` has no second evaluation and raises an `ArgumentError`, as does a start with the largest |c| times
|gamma0|/omega_1 above 500 (`DFDet.VOL_FIXED_CG`), and where a guard of the formula trips the value is NaN, with a
warning. The volatility transform is the engine's with a diagonal tilt at the regime boundaries, so the outer contour,
the inner integrals and the rules are the engine's.
From six regimes on (`DFDet.STEP_MIN`), but for a fixed start, the same transform is computed by two sweeps over the regimes, with the design's
own functionals only (`DFDet.StepModel`): its cost is linear in the number of regimes, so that a path with one regime per
observation, as `variance_profile` builds it from a series, is practical; at and below the unit root neighboring regimes
are merged into blocks (`DFDet.TreeModel`), and a first value at 681 regimes takes about a millisecond, a further one
microseconds; the two computations agree to 1e-11 or better. With rho the default computation
(`method = :auto`, or `:shift`) is the formula along parabolas with the shift of the argument: the parabolic transform of
rho tau_{c0} + sqrt(1 - rho^2) Z is that of tau_{c0} at (omega + i (1 - rho^2)/2)/rho^2, up to a real constant, so the value
at x is the t-ratio's formula at x/rho with the transform on the line Im omega = (1 - rho^2)/(2 rho^2), and on that line the
transform is the Poisson average of its values on the real axis, which the law of tau_{c0} tabulates already. A first value
costs the law's tables, 8 to 47 ms on one thread for the designs DK, DU, DT (every rho, c0 and start, above the unit root
included), and a further value about eight microseconds; F and f agree with the inversion on two lines to 2e-12 and 1e-10
on 149 laws (`dev/companion/s8_src_check.jl`). The inversion on two lines with the normal component in the kernel
(`method = :lines`, 58 to 480 ms a value, 4 s at rho = 0.999) and the normal average of the t-ratio's distribution
function on the old engines (`method = :mixture`) remain; `verified = true` and c outside the formula's range (above 12,
above 4 with a fixed start) take them by the rule of before. rho = 1 is the t-ratio itself, a negative rho its
reflection. The extensions take the
general engine whatever the rule `autoengine` (`engine = :classical` refuses them), except `rho = -1` for a classical
case, which is the t-ratio at -x by the rule; inside the general engine the normal average's distribution function takes
the engine's `method = :auto` (the line integral at c0 = 0 where it covers the design, the paths at c0 != 0, the line
integral at the points x < 0 with c0 > 0 on the vertical line). The outer contour is steepened while either group of
roots leaves its side of the imaginary axis (the volatility transform needs it); for the engine's designs this changes
no path (464 configurations of ten designs with zero, fixed, stationary starts and GLS detrending, c from -480 to 14,
`scratch/next/contour_scan.jl` of the branch next). The first seasonal
t-ratio, of Dickey-Fuller shape, is a single integral of residues over the engine's outer contour for any design (the
second t-ratio and the F statistic of the same regression are not part of this release). The values of the three
prototypes (in the repository df-deterministics), checked there against simulations of the regressions,
independent quadrature and published tables, are reproduced to their printed digits, and so is the companion paper's
table of the sizes of the predictive regression's t-tests.

```julia
julia> ltratio_cdf(-2.8615688636519616, "DU"; vol = volpath([0.1], [1.0, 3.0]))   # the size of the 5% test, variance tripling at 0.1
0.02278491904449314

julia> ltratio_icdf(0.05, "DU"; rho = sqrt(0.5))     # the 5% value of Hansen's covariate-augmented test, rho^2 = 0.5
-2.586746934481624

julia> hegy_t3_quantile(trend(0), 0.05)              # the 5% value of the first seasonal t-ratio with seasonal dummies
-3.3442470388202103
```

## Example

```julia
julia> using DFLimit

julia> ltratio_icdf([0.01, 0.05, 0.10], "DU")         # asymptotic critical values of tau_mu
3-element Vector{Float64}:
 -3.430353000605524
 -2.8615688636519616
 -2.566791069677308

julia> ltratio_cdf(-2.86157, "DU", -5)                # limiting power of the 5% test at c = -5
0.11651356209338504

julia> ltratio_cdf(-2.86157, "SU", -5)                # the same with a stationary start
0.12496412271269264

julia> ltratio_cdf(0, "DK", 2; c0 = 2)                # t-ratio centred at the true value
0.6504355619776843

julia> ltratio_cdf(-2, "DU", -5; g0 = 1.5)            # fixed start
0.864977240077059

julia> ltratio_pdf(-2, "DT", -5)                      # density
0.5088008223323366

julia> ltratio_mom(4, "DT")                           # first four moments of tau_tau
4-element Vector{Float64}:
  -2.181355818598303
   5.320675920705155
 -14.035800103555014
  39.55443049617824

julia> coef_cdf(-14.0936, "DU", -10)                  # power of the 5% coefficient test at c = -10
0.45925256320763047

julia> adfmax_icdf(0.05, "DU")                        # 5% critical value of ADFmax with a constant
-2.435416499432509

julia> ltratio_region((type = "wap", k = 3.6658, omega = 10), "DK")   # size of the WAP test of the companion paper
0.049999622834651807

julia> power_envelope(-7)                             # the power envelope at c = -7
0.4994019828155684
```

The engine is multithreaded and uses all the threads that Julia was started with: `julia -t auto` (or the environment variable
`JULIA_NUM_THREADS=auto`). On a Mac `auto` counts the performance cores only, and it pays to ask for all cores, `julia -t 10`
on an M4 with four performance and six efficiency cores: many laws in one call (`dist_cdf_each`), or 100,000 arguments of one law,
then take about a quarter less time than on four threads; one value of one law takes the same on any number. The classical engine and the
inversion on paths run their loops on `DFLimit.DFExact.NWORKERS[]` tasks, by default the smaller of the number of threads and
the number of cores; set it to change that.

The batched sums of the line integral take the exponentials of all their nodes at once from a vector library where one
is at hand. On macOS that is Apple's Accelerate framework, part of the system, which the package uses without being
asked. On x86-64 Linux and Windows it is IntelVectorMath (MKL), an optional dependency: install it in your environment
(`pkg> add IntelVectorMath`) and load it in the session, `using IntelVectorMath` before or after `using DFLimit`, and
Julia loads the package extension `DFLimitIntelVectorMathExt`, which makes the engine use it. Without either the engine
uses plain loops. `DFLimit.DFExact.vecmath()` says which is in use: `"Accelerate"`, `"IntelVectorMath"` or `"none"`.

## Installation

The package needs Julia 1.10 or later. It is registered in Julia's General registry; install it from the package
prompt (press `]` at the `julia>` prompt) with

```
pkg> add DFLimit
```

or, equivalently, `using Pkg; Pkg.add("DFLimit")`. The development version, which may hold changes that are not yet
released, comes from the GitHub repository: `pkg> add DFLimit#main` (or
`Pkg.add(url = "https://github.com/s-broda/DFLimit.jl")`), or, from a local clone,
`Pkg.develop(path = "/path/to/DFLimit.jl")`. The dependencies (SpecialFunctions, QuadGK, StaticArrays, PrecompileTools
and standard libraries) are installed with it. The first `using DFLimit` precompiles the package, which takes about half
a minute: it runs a few of the functions once, so that their first call in a session does not wait several seconds for
compilation. `Pkg.test("DFLimit")` runs the tests (about five minutes on four threads; they compare the values with
values stored by the companion paper's code, and end with the engine's own checks in `test/engine/`). The longer checks
of the engine and the scripts that write its stored values are in `dev/` (see `dev/README.md`). The documentation is
built with Documenter from `docs/`: `julia --project=docs -e 'using Pkg; Pkg.develop(path = "."); Pkg.instantiate()'`,
then `julia --project=docs docs/make.jl`, which writes the pages to `docs/build`.

## Other implementations

The same functions exist as MATLAB programs in the package dflimit-matlab, which also holds the C engine, a port of
this engine checked against its values, with a MEX gateway for MATLAB. The R package
[`dflimit`](https://github.com/s-broda/dflimit) and the Python package dflimit-py are built on that C engine. The
companion paper's repository has the scripts that reproduce its tables and figures (`julia/replication/`, on this
package).

## Licence and citation

MIT (see `LICENSE`). Please cite the lead paper when using the package, and the companion paper as well where you use
the representations of the classical cases (`CITATION.bib` has both).

The engine in `src/DFExact.jl` and `src/df_series.jl` was developed in the directory `julia/` of the companion paper's
repository up to DF-Limit commit b484d4f; this package is its home since.
