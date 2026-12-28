# Two engines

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

## One interface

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
start enters in the two cases of the proposition on GLS detrending in the lead paper. If the span of the trend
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
