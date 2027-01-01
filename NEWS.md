# News

## 0.7.0 (unreleased)

### Polynomial trends of order eight or more (1 January 2027)

- `trend(p)` with p of eight or more returned the law of a smaller set of trend functions, without a warning, in 0.5.0 and 0.6.0: with
  `trend(8)` the distribution function at c = 0, x = -4 was 0.577 and is 0.705. Every function that takes a design was affected, least squares and
  GLS detrending alike, and so were other designs whose trend functions are nearly dependent as they are written: powers of r or of t in `fdesign` and
  `design_from_matrix` from order eight, a trend of high order with breaks, exp(3r) next to exp(3.0000001r). (`ltrend(p)` was right.) The span of the trend
  functions is now found from the singular values of their coefficients. `trend(p)` and `ltrend(p)` agree to 1e-11 or better up to p = 12; orders five to seven,
  which were off by up to 1e-7, do too. From p = 14 `trend(p)` gives a warning that its powers do not resolve the span in double precision and names `ltrend`. Trend functions of very different size (1 and
  1e6 r) lost the smaller one in the same way, and do not any more; a trend function that is zero, or a combination of the others, no longer raises an error.

### Fixed starts far from zero (31 December 2026)

- The t-ratio's distribution with a fixed start far from zero (`start = :fixed` with a large |c gamma0| or a large gamma0) was inaccurate in
  0.6.0 and before, by up to about 1e-2 at and below the unit root and about 0.2 above it (c = c0 from 2, gamma0 from 10). It is corrected where the
  formula's checks pass; where they fail the value is NaN, with a warning that names the check, as it was under regimes already. With a fixed start no value is taken
  from the older engines any more.
- The values above the unit root are checked on 1,925 random laws (c up to 10, gamma0 up to 60, seven designs) against finer grids: the largest error of a value
  that is returned is 2e-9. On a second map with GLS detrending and a fixed start of ordinary size above the unit root, where errors were up to 1e-5, up to 4e-7 is left.
- Where there is no value. Above the unit root, from a gamma0 on at which the integrals need exponentials beyond double precision, whatever c0: at c = 4 from about 13 for
  no deterministic terms, an intercept and a trend, 14 to 23 for a trend with a break; at c = 3 from about 15 to 17 for no terms and an intercept;
  at c = 2.5 from about 20 for no terms and 25 for an intercept, at c = 2 from 24 for no terms. Also above the unit root, by the older check, on part or all of the line, from gamma0 of about
  80 on (no terms, c0 = 5, c = 0.25: 60), and for x below zero with c0 far above c in single laws from 9 (a trend, c = 1.6, c0 = 10.56; an intercept from 12). At and below it: with no terms from |c gamma0| of about 800, and for c above -5 from gamma0 of about 100, with c0 = c
  close to the unit root from 30; with an intercept from |c gamma0| of about 800, for c0 = c at c = -3 from gamma0 = 150; with a trend from |c gamma0| of about 1,500. Under regimes gamma0
  counts in units of the first regime's standard deviation. With GLS detrending single laws are refused (an intercept, c = -40, gamma0 = 1, c0 = -1, standard
  deviations 3 and 1 with the break at 0.1). On 2,232 random laws with c0 not zero and gamma0 up to 6, three quarters of them with GLS detrending or regimes, none is.
- A law that is refused is refused within about a second, the farthest in two (up to 7 before), and at once where the exponentials are the reason.
- 1,000 arguments of a law whose oscillating part is negligible take a fraction of the time: 17 ms in place of 108 for an intercept, c = c0 = -10, gamma0 = 2.

### The side on which the parabola turns, and laws above the unit root, faster (1 January 2027)

- Where the parabola turns back (c0 > 0 with x < 0, c0 < 0 with x > 0), and above the unit root, the transform's integral is summed a panel of sixteen nodes
  at a time (`src/DFPar_nodes.jl`): a first value on these sides takes about two thirds of the time. No value changes by more than about 1e-14, and some with a large fixed start, whose sums overflowed (no deterministic
  terms, c = 0.5, gamma0 = 40), are no longer refused.
- Laws of one regime above the unit root take the transform from the blocks of `src/DFDet_tree.jl` as those at and below it do: a first value at c = 2 takes 1 to 2 ms
  in place of 4 to 8. With a fixed start and c above about 3.5 values change by up to 3e-10: the closed form of before lost
  that much, the blocks agree with a computation in 32 digits to about 1e-12.
- So do the last laws that did not: trend functions of degree eight or more, more than twelve of them, and GLS detrending with a fixed start that enters the
  denominator. A first value with twelve to eighteen trend functions or `trend(9)` takes 4 to 8 ms in place of 50 to 70.
- The blocks are longer at and below the unit root, which saves a tenth to a half of the grid's time. No value changes by more than about 1e-12.

### The transform by blocks, and many arguments or many laws in one call (30 December 2026)

- The parabolic transform is computed from blocks of merged regimes (`src/DFDet_tree.jl`, the model `DFDet.TreeModel`):
  over a block the solution of the differential equation is expanded once, for all arguments of the transform, and
  sixteen of them are evaluated together. The cost hardly depends on the number of regimes any more, so that the first
  p-value at an estimated variance path (`variance_profile`) takes about as long as one at a constant variance, about a
  millisecond in place of half a second for the Treasury bill rate of the lead paper's illustration. A law with one
  regime or a few takes the same route, with every start, GLS detrending and the statistic that detrends first. The model
  of before (`DFDet.DFPar.FIXTREE[] = false`) remains as a check.
- The table of the transform is filled for sixteen arguments at a time (`src/DFPar_batch.jl`), and the integral of one
  value from the table takes less than half the time. No value changes by more than about 1e-13, except with a fixed
  start, where the two routes differ by up to 3e-11, as much as either differs from a computation with tighter
  settings.
- A value does not depend on the calls made before it, on the other arguments of the call or on the number of threads: a law's table
  is filled the same way whatever is asked first (`test/extensions/bits.jl`).
- A quantile could stop up to `tol` times max(1, |q|) from the root where the last step of the search fell just outside its bracket.
- New functions `dist_cdf_each` and `dist_quantile_each`: many laws in one call, one value each (or a vector for each),
  the laws spread over the threads: p-values of many series each with its own variance path, or a power curve over c.
- Two shortcuts for the t-ratio, which leave the method aside or evaluate it less often: the three laws without a
  parameter (no deterministic terms, an intercept, a linear trend; c = c0 = 0, a zero start, a constant variance) come
  from fixed coefficients that were computed in extended precision (`src/DFClassic.jl`, `src/DFClassic_coefs.jl`; the
  generator and the same numbers as plain text are in `dev/classical`), and a call with many arguments of one law takes
  polynomials fitted to the method's own values where it asks for a hundred or more on a stretch of two units.
  `DFLimit.shortcuts!(false)`, or the keyword `shortcuts = false` of `dist_cdf`, `dist_pdf`, `dist_quantile`,
  `dist_cdf_each`, `dist_quantile_each`, `ltratio_cdf`, `ltratio_pdf` and `ltratio_icdf`, turns both off; every value
  then comes from the method. `verified = true` always uses the method.

### GLS detrending with a stationary start (27 December 2026)

- `gls = cbar` together with `start = :stationary` (c < 0): the limit of the DF-GLS t-ratio when the initial
  observation is drawn from the stationary law, in the two cases of the lemma on GLS detrending of the lead
  paper. If the span of the trend functions contains a continuous function delta_0 that is one at the origin (an
  intercept is the main instance), the limit is that of the zero start at the path J - J(0) delta_0, and the numerator
  keeps rank one. For trend functions that vanish at the origin the path is J itself and the numerator, {J_g(1)^2 -
  J(0)^2 - 1}/2, has rank two with one root of each sign. The matrices are built by `DFDet.model_gls_stat`. The
  t-ratio's functions take it (`ltratio_cdf`, `ltratio_pdf`, `ltratio_icdf`, `ltratio_mom`, `dist_cdf`, `dist_pdf`,
  `dist_quantile`, `dist_moments`), and so do the functions of the same pair: the coefficient statistic (`coef_cdf`,
  `coef_pdf`, `coef_icdf`), the linear form and the law of the denominator (`lin_cdf`, `v_cdf`, `ltratio_lincdf`),
  MZ_alpha and MSB (`mza_cdf`, `msb_cdf` and their quantiles; `msb_quantile` takes the keyword `start`).
- With an intercept critical values and p-values at the unit root do not change; the local power does. At the 5% point
  with an intercept and cbar = -7 the power at c = -10 is 0.430 with a stationary start and 0.758 with a zero start.
- Refused with `gls` and a start that is not zero: a design with a level that is present only before a break (its
  trend functions do not vanish at the origin, but the continuous ones in their span do; not derived). The
  point-optimal functions (`pt_cdf`, `pt_pdf`, `pt_quantile`, `pt_power`, `pt_envelope`) name their restriction to the
  zero start when they are called with a start.

### The stationary start for every statistic, with and without regimes (27 December 2026)

- `start = :stationary` for the statistic that detrends first (`detrend_first`), with and without a variance path, and
  for GLS detrending (`gls`) with a variance path (`vol`), where it is the stationary start of the first regime. The
  start enters the numerator of the statistic that detrends first as it does in the one-step regression, with that
  statistic's own matrix (the corollary on a normal start of the lead paper).

### The fixed start for every statistic, with and without regimes (27 December 2026)

- `start = :fixed` with `gamma0` for the statistic that detrends first and with GLS detrending (the lemma on the start
  in U_d and the proposition on a fixed start under GLS detrending in the lead paper's supplement). For the statistic
  that detrends first the engine's fixed start applies with that statistic's matrix. Under GLS detrending, with a
  continuous function of the span that is one at the origin the start is in the denominator as well
  (`DFDet.model_gls_fixed`), and the exponent of the transform gains two terms linear in t; for trend functions that
  vanish at the origin it is in the numerator alone. With an intercept critical values at the unit root do not depend
  on the start.
- GLS detrending with a fixed start and trend functions that do not vanish at the origin takes |c gamma0| (int
  delta_0^2)^{1/2} (|c gamma0| for an intercept; with regimes over omega_1) up to 200, and up to 50 with c0 not zero
  (`DFDet.DFPar.GLS_FIXED_CG`, `GLS_FIXED_CG0`; an `ArgumentError` beyond), and returns NaN with a warning where a
  guard of the formula trips.
- `start = :fixed` with `gamma0` under regimes (`vol`) for each of the three statistics, by the formula along
  parabolas (refused before). There is no second evaluation: `verified = true` raises an `ArgumentError`. The largest
  |c| times |gamma0|/omega_1 may be at most 500, and where a guard of the formula trips the value is NaN, with a
  warning.
- No other value changes.

### GLS detrending with the first observation weighted (27 December 2026)

- `weight_first(D)` in place of D, together with `gls = cbar`, weights the first observation of the regression of GLS
  detrending by (1 - abar^2)^{1/2}, as under a stationary start (Elliott 1999), instead of one: `ltratio_cdf(x,
  weight_first(trend(0)), c; gls = -10, start = :stationary)`. It takes any design, also a level that is present only
  before a break, with a zero and with the stationary start, and with regimes; a fixed start is refused, and so are
  `weight_first(detrend_first(D))` and `detrend_first(weight_first(D))`. The GLS statistic with weight one is unchanged.
  `simulate_gls` simulates the regression.
- The point-optimal functions take `weight_first(D)` as well: the test of Elliott (1999), whose power at c = cbar,
  `pt_envelope(weight_first(D), cs; start = :stationary)`, is the Gaussian power envelope under a stationary start,
  for every design with an intercept. Without an intercept it is refused (the law at the unit root would depend on the
  first observation), as is a fixed start.

## 0.6.0 (2026-12-20)

### A fixed start with two breaks or more: wrong values without a warning (19 December 2026)

- With a fixed start (`gamma0` not zero) and a design with two breaks or more, `dist_cdf`, `dist_pdf` and
  `dist_quantile` could return wrong values without a warning. With two or three breaks the errors sit in a window
  above the unit root, c from about 3 to 4: for model A with breaks at 0.05, 0.5 and 0.95, c = c0 = 2.99 and a start
  of 2, F(-2.455) came out as 0.01380 where it is 0.01339, and the density as 0.0243 where it is 0.0342 (in the C
  engine the same law was wrong by order one). With four breaks or more they also occur at and below the unit root,
  there in the upper part of the distribution and small (with six breaks up to 1e-6 in F and 2.5e-4 in f in the
  examples found), so that they looked plausible.
- The cause: the coefficients of the numerator of the fixed start's exponent were interpolated on one circle inside
  the poles, where the leading ones are lost to rounding, and the formula along parabolas uses them at arguments in
  the hundreds. `nodedata` (`src/DFPar.jl`) now samples several circles and takes each coefficient from the one on
  which its measured error is smallest. The guard did not see the error, since it measures the smoothness of the
  table. Found and repaired by Raymond Kan.
- Laws with a zero or a stationary start do not change. The other laws with a fixed start change by less than 1e-10.
- A test set with ten such values (`test/parabola.jl`): the tests passed with the error before, and fail with it now.
- The guard looks at the transform itself. With a fixed start, each node of the grid now compares the exponent from
  its stored coefficients with a direct evaluation by the linear system, at up to fourteen arguments from below the
  smallest pole to far above the largest, and looks at the modulus of the transform there, which cannot exceed one. A
  law in which the first differs by more than 1e-9, or the second exceeds one by more than 1e-8, is handed to the old
  engines with a warning that names the reason, as a law with an unresolved table is. In 624 laws with a fixed start
  the first reads 1.5e-11 at most; in the ten laws above, with the coefficients taken from one circle as before, it
  reads 3.9e-8 to 3.4e-3, so that every one of them would have been caught (the modulus exceeds one in three of them
  only). The checks cost 1 to 5 per cent of the set-up of a law with a fixed start and nothing for a further value;
  laws without a fixed start do not run them. Proposed by Raymond Kan.
- `verified = true` no longer returns the formula's value where the two evaluations differ by more than `vtol`: it
  returns NaN at those arguments, with the warning that names both values (a quantile whose check fails is NaN as
  well). In the laws above the value returned until now was the wrong one of the two. Where the second evaluation
  has no value, NaN is returned too, with a warning. A larger `vtol` accepts a looser agreement.
- Where the guard trips and the inversion on paths has no value either (NaN, or a singular system in its tracking of
  the roots), NaN is returned with a warning that says so, instead of an exception from inside the engine.

### Where a design jumps (14 and 15 December 2026)

- `jumps(D)` returns the break points at which a design jumps (a shift in the level; not a joined change of slope, not
  a computational break of `fdesign`), by the rule the engine itself uses when it prepares a design. A routine that
  runs the regression needs them: the statistic that detrends first has a dummy for the observation after each jump.
- `regmat(D, n)`, the regressors of a design at t/n, t = 1, ..., n, is exported by the package (it was exported by
  the module `DFLimit.DFDet` only), as the R and Python packages export theirs.
- `dist_cdf` and `ltratio_cdf` return values in [0, 1]: far in the tails the rounding could carry a value across 0 or
  1 by about 1e-10 at most. The quantiles are unchanged.
- What counts as a jump is now relative to the regressor: a break is a jump when some regressor's values on its two sides
  differ by more than `1e-6` of that regressor's range (and by more than its rounding), where it was `1e-12` in absolute
  value. `ltrend(p)` with p = 8 or more and a regressor with large values (`exp(20r)`) had their computational breaks
  counted as jumps; the law of the one-step statistic does not change (to 1e-11), and the GLS law of `ltrend(16)`, an
  error before, is computed.

### One method for the t-ratio's distribution

- **The form along parabolas.** `ltratio_cdf`, `ltratio_pdf`, `ltratio_icdf` (case strings and designs), `dist_cdf`,
  `dist_pdf`, `dist_quantile` and, through them, `local_power` compute by the form along parabolas of the lead paper's
  inversion formula (`src/DFPar.jl`): the characteristic function integrated along parabolas is tabulated once for a
  law and every value is one integral of a fixed kernel. It covers every design, c0 on both sides, the three starts,
  GLS detrending, the statistic that detrends first and variance paths with a scalar or a vector c. For the designs of
  the lead paper's tables the distribution function at 1,000 arguments takes 11 to 21 ms from scratch on one thread
  (6 to 15 ms on four) and a further value about ten microseconds; on the side on which the parabola turns back (c0 > 0
  with x < 0, c0 < 0 with x > 0) the first value takes 5 to 10 ms on one thread and a further one about ten
  microseconds as well. On that side the oscillating part of the tabulated function is separated at the turn of the
  parabola by a ray on which it decays (before December 3, 2026 by a smooth window, at 70 to 170 ms for a first value
  and 0.1 to 0.2 ms for a further one; `DFLimit.DFDet.DFPar.TURNOLD[] = true` restores that computation). Above the
  unit root with c0 > c the values are no longer handed to the old engines; with an intercept, c = 4 and c0 = 6 the
  window was off by 5e-9.
- **Laws that were handed to the old engines and no longer are** (December 3, 2026). Above the unit root with c0 just
  below c (c = 10 to 12, c0 = c - 1, positive arguments) the coefficients of the determinant were interpolated across
  its peak to 5e-11 only; the peak's root is now taken out before interpolating, and a first value takes 8 to 19 ms
  where the hand-over took 0.3 s a value (and returned values off by up to 0.44 with no deterministic terms). With a
  fixed start and |c gamma0| of 80 and more a phase rate was aliased and the series near zero ignored the start's
  scale; both are corrected, and the law d(r) = 1 + r with a fixed start, refused before, is computed. Values of other
  laws move by at most 7e-11 (above the unit root with 0 <= c0 < c) and 1e-11 (fixed starts from |c gamma0| = 25);
  the rest are bit for bit those of before. On the side on which the parabola turns two rules were corrected: near
  x* far below the unit root (off by 5e-9 at c = -80, c0 = 2 with no deterministic terms), and the tail of the
  oscillating part with a fixed start far below the unit root (F off by 2e-5 at gamma0 = 2, c = -60, c0 = 5).
- **Nothing handed to the old engines** (December 3, 2026, evening). The remaining laws whose tables were not
  resolved are computed by the formula: fixed starts far below the unit root (gamma0 = 3 from |c gamma0| = 180, and
  to |c gamma0| above 1,000), fixed starts above the unit root, and GLS detrending above it; each was a rule of
  quadrature (the ray's rule near a zero of the determinant and where its integrand falls fast, the peak above the
  unit root, the oscillating part where it dies out). A fixed start is computed up to c = 4 (3 before). Two
  corrections reach laws with a zero start: on the side on which the parabola turns with a large c0, the two parts of
  the tabulated function could disagree on where the table breaks, in windows of about 1% of the argument (no
  deterministic terms, c = 0, c0 = 15: F off by 1.5e-5 near its 1e-4 point, and not monotone there, in the version
  pushed earlier the same day); and with c0 = 2c exactly a loop did not end (any start; it predates the new route).
  Every other law with a zero or a stationary start returns the values of before bit for bit.
- **Breaking.** The keywords `engine` and `method` are removed from these six functions (an `ArgumentError` names
  them); no engine is chosen by speed any more. A fixed start (gamma0 != 0) with c > 4 is refused (the tables of some
  designs fail beyond, and the old engines are not reliable). c > 12 is refused (the transform is not resolved in double precision
  beyond; the old engines went to 16 or 20 and were unreliable there). The quantile searches start at `x0 = -1.5` and
  stop at `tol = 1e-11`.
- **`verified = true`** is a second evaluation by the old checked engines (the classical engine for a case string, the
  general engine otherwise) with a warning where the two differ by more than `vtol = 1e-9`; it raises where those
  engines refuse the case.
- **What still comes from the old engines:** a normal component with `method = :lines` or `:mixture`, `verified = true`,
  `rho = -1` or c outside the formula's range (see below), the other functions (`ltratio_mom`, `coef_*`,
  `ltratio_lincdf`, `power_envelope`, `ltratio_region` except the parabola, `adfmax_*`, `pt_*`), and the few laws whose
  table is not resolved (found only within 1e-7 of zero for a fixed start with c0 = 0 and |c gamma0| >= 750), with a
  warning that names the case. The old functions remain as `DFLimit.DFDet.dist_cdf_old`, `dist_pdf_old`,
  `dist_quantile_old` and `DFLimit.DFExact.ltratio_dist_old`, `ltratio_icdf_old`.
- Built laws are cached (eight of them; `DFLimit.DFDet.empty_caches!()`), and a vector of arguments goes over the
  threads.

### A normal component on the formula along parabolas (December 6, 2026)

- **The shift of the argument.** `dist_cdf`, `dist_pdf`, `dist_quantile` and the t-ratio functions of DFLimit with
  `rho != 1`, the law of rho tau_{c0} + sqrt(1 - rho^2) Z (the covariate-augmented t-ratio, the predictive regression),
  compute by default (`method = :auto`, or `:shift` by name) by the formula along parabolas: the parabolic transform of
  rho tau_{c0} + sqrt(1 - rho^2) Z is that of tau_{c0} at (omega + i (1 - rho^2)/2)/rho^2, up to a real constant, so that
  the value at x is the t-ratio's formula at x/rho with the transform on the horizontal line Im omega = (1 - rho^2)/
  (2 rho^2); on that line the transform is the Poisson average of its values on the real axis, which the law of tau_{c0}
  tabulates already (`src/DFPar.jl`, `DFDet.shift_both`). A first value costs the law's tables on both sides and the
  shifted tables, 8 to 47 ms on one thread for the designs DK, DU, DT, and a further value about eight microseconds,
  against 58 to 480 ms a value for the inversion on two lines (4 s at rho = 0.999) and 0.5 to 11 ms a further value for
  the normal average on the cached law. F and f agree with the inversion on two lines to 2e-12 and 1e-10 on 149 laws (the
  98 of the earlier comparison, rho from 0.05 to 0.999 of both signs, c0 from -121 to 3990, the stationary start) and
  with the normal average where only it applies (c up to 10, fixed starts up to c = 3) to 4e-10
  (`dev/companion/s8_src_check.jl`). It covers every rho, c0 and start, c from -550 to 12 and to 4 with a fixed start: above
  the unit root and with a fixed start, where the lines do not apply, it replaces the normal average on the old engines
  (1 to 11 s a value).
- `method = :lines` and `method = :mixture` (the normal average on the old engines) remain by name; `verified = true` and
  c outside the formula's range take the rule of before (the lines for 0.1 <= rho^2 <= 0.99 with a zero or stationary
  start at c <= 0, the mixture otherwise). rho = -1 is still the reflection on the old engines.
- **The parabola region.** `region_prob` with the boundary type "parabola" (x sqrt(v) + c0 v, the t-ratio), and through it
  `ltratio_region` where the rule takes the general engine, computes by the formula along parabolas (`dist_cdf`, whose
  keywords it then takes) instead of the old engines: 7 to 13 ms for a first value and about ten microseconds for a
  further one, against 7 to 34 ms each, the values 7e-13 apart.

### Regimes at a cost linear in their number

- **A second transform for volatility and persistence regimes** (`src/DFDet_step.jl`, the model `DFDet.StepModel`). The
  model of 0.5.0 carries the value of the path at every regime date as a functional, so that one evaluation of the
  transform costs the cube of the number of regimes, and its estimate of t_* takes 128 quadrature nodes per regime: a
  first value took 1 s at 18 regimes and 37 s at 55, and ran out of memory near 110. The new model has the design's own
  functionals only (three for a linear trend, six for a break in level and slope) and obtains their covariances from
  two sweeps over the regimes: the linear system of the paper's section on the joint moment generating function, solved
  backward from r = 1 and forward from r = 0 by a 2 x 2 transfer matrix per regime, with the covariance kernel as the
  Green's function of the two solutions. One evaluation is linear in the number of regimes (2.8 ms for 1000 regimes with
  a linear trend), and a first value with one regime per observation, 661 regimes, takes 0.4 to 0.9 s.
- **Chosen automatically; nothing in the interface changes.** The regime calls (`dist_cdf`, `dist_pdf`, `dist_quantile`,
  `ltratio_cdf`, `ltratio_pdf`, `ltratio_icdf`, `local_power` with the keyword `vol`) take the new model from
  `DFDet.STEP_MIN[]` = 6 regimes on, where it was the faster one in each of six cases measured
  (`dev/order_n_threshold.jl`: 1.4 to 2 times at 6 regimes, 15 to 22 times at 16, 100 to 160 times at 32), and the model
  of 0.5.0 below, with its values unchanged. Least squares detrending, the statistic that detrends first, GLS
  detrending, a zero and a stationary start, and a c that changes with the regime all take either route; the fixed
  start under regimes is refused as before; the seasonal statistics keep the model of 0.5.0. The two routes agree to
  1e-11 or better in the distribution function and the density (measured: 2e-14) and to 1e-8 in the quantiles at 18 and
  55 regimes (`test/extensions/order_n.jl`). `DFDet.STEP_MIN[] = typemax(Int)` turns the new route off.
- **`variance_profile(y, D; lags = 0, residuals = :null)`** (new, exported) estimates the variance path of a series with
  one regime per observation and returns it as a `VolPath`, so that
  `dist_cdf(D, [tau], 0.0; vol = variance_profile(y, D; lags = k))` is the p-value of the t-ratio when the innovation
  variance changes in an unknown way: the limit at the estimated profile of the paper's proposition "An estimated
  variance path". The unit root is imposed, in two steps: the differences are regressed on the differenced trend
  functions, with the jumps of the trend functions left in, and those residuals on their own `lags` lags; the squared
  residual of an observation that follows a jump is that of the next observation, and the first `lags + 1` take the
  mean of the first that exist. `residuals = :level` takes the residuals of the regression with the lagged level
  instead, which estimate the same profile but make the test reject too often (7.2% at the nominal 5% where `:null`
  has 5.5%, in the paper's simulation); it is there so that the comparison can be reproduced. A residual that is zero
  is refused. Reference values: the Treasury bill rate of the paper's illustration (`test/ref/tb3ms.txt`,
  `test/extensions/profile.jl`): p-values 0.392, 0.217, 0.021 and 0.019 for the linear trend, the break in level and
  slope, the break in the slope with the statistic that detrends first and with GLS detrending; a first p-value at its
  681 observations takes 0.4 to 0.8 s, each further one 3 to 12 ms.
- **A regime of negligible variance** does no harm by the new route (tested down to 1e-14 of the other standard
  deviations); by the model of 0.5.0, below six regimes, a ratio of standard deviations beyond about 1e7 gives wrong
  values without a warning, as before.

## 0.5.0 (2026-11-27)

### The general engine and the automatic choice

- **Two engines in one package.** The general engine of the paper on general deterministic terms (any regressors that
  are piecewise polynomial or smooth functions of r = t/n with known break dates; the inversion formula on paths around
  the singularities of the joint moment generating function) is now part of the package, as the submodule
  `DFLimit.DFDet` (the file of the repository df-deterministics), with its outer paths of the classical cases at the unit
  root (`data/paths`). New dependencies: StaticArrays, Random.
- **One interface.** The classical functions (`ltratio_cdf`, `ltratio_pdf`, `ltratio_icdf`, `ltratio_mom`, `coef_cdf`,
  `coef_icdf`, `adfmax_cdf`, `adfmax_pdf`, `adfmax_icdf`, `ltratio_lincdf`, `ltratio_region`, `power_envelope`) take a
  design in place of the case string: `trend(p)`, `perron(model, breaks)`, `fdesign(f)`, `ltrend(p)`,
  `design_from_matrix(X)`, `detrend_first(D)`, with the keywords `g0` (a fixed start), `start = :stationary` and
  `gls = cbar` (GLS detrending). The general engine's own functions (`dist_cdf`, `dist_pdf`, `dist_quantile`,
  `dist_moments`, `lin_cdf`, `v_cdf`, `region_prob`, `local_power`, ...) are exported too; its `coef_cdf`,
  `adfmax_cdf`, `adfmax_pdf` and `power_envelope` are `DFLimit.DFDet.coef_cdf` and so on.
- **The engine chosen automatically.** Every call, with a case string or a design, takes the engine of
  `DFLimit.autoengine` (`engine = :auto`), or the one forced by `engine = :classical` or `engine = :general`; the rule
  and its measurements are the table "Which engine" of the README. Where the classical engine keeps the computation its
  values are unchanged bit for bit, and its checks of the arguments (the range of c, the region of the fixed start) are
  those of 0.4.0 with the repairs below for case strings; a design beyond them goes to the general engine. Where the rule takes the general
  engine for a case string, the values move within the differences the table lists (at most 1.6e-9 relative in the
  moments far from the unit root, where neither engine is converged; 2.1e-9 in the power envelope, where the general
  engine's critical value is the more accurate: case DK at c = -7 gives 0.49940198281562 in place of
  0.49940198260314117). The linear form of the repair below stays with the classical engine in case DK (except `P(V <=
  b)`, by the general engine for every c, 33 to 4400 times faster) and goes to the general engine in case DG for `a !=
  0` with `cbar <= -2` (`cbar <= -1` above the unit root), 1.4 to 80 times faster and within 7e-12, and beyond c = 4,
  where the classical code refuses.
- **The line integral for the general designs of rank one or two.** `dist_cdf`, `dist_pdf` and `dist_quantile` take
  `method = :auto` (the default), `:line` or `:paths`: the line integral with the explicit kernel where it covers the
  design and c0 = 0, the inversion on paths around the roots otherwise. The line integral is the classical engine's
  integrator with P(t) and the two roots supplied by the general engine's transform (`src/DFDet_line.jl`). It covers the
  designs whose numerator has rank one or two: no deterministic terms, the continuous designs that do not vanish at the
  origin and whose span is closed under differentiation (polynomial trends of any order, an intercept with sines and
  cosines) and `detrend_first` of a continuous design that does not vanish at the origin, with a zero or a stationary
  start and least squares detrending; `method = :line` refuses the rest (GLS detrending, a fixed start, a design with a
  jump or a numerator of another rank) with the reason, `:auto` takes the paths there. On warm calls at c0 = 0 it is 3
  to 5 times faster than the paths below the unit root (at least 1.3 times for every covered design, start and c from
  -50 to 2) and on par with the classical engine for the intercept and the trend; with c0 != 0 it is 2 to 5 times
  slower, hence the rule. Its values are within 1.7e-11 of the paths' (trends of order 3, 4, 6 and the intercept with
  the first sine and cosine at c = 0, -13.5, -20, -50). Through the one interface `method = :line` or `:paths` forces
  the general engine's representation for a design the classical engine does not have and with `engine = :general`; for
  a design that is a classical case `:line` is the classical line integral and `:paths` the general engine's paths.
  `empty_caches!` drops the line integral's providers too. With `engine = :general` a classical case at c0 = 0 now takes
  the general engine's line integral (`method = :paths` for the paths).
- **The statistics of the second paper as functions:** the point-optimal statistic and the Gaussian power envelope for
  any design (`pt_cdf`, `pt_pdf`, `pt_quantile`, `pt_power`, `pt_envelope`; `power_envelope(c, D)`), the LM statistic
  of Schmidt and Phillips and of Amsler and Lee (`lm_cdf`, `lm_quantile`, `lm_power`) and the companions of the
  GLS-detrended t-ratio, MZ_alpha (`mza_cdf`, `mza_quantile`) and MSB (`msb_cdf`, `msb_quantile`).

### Extensions of the limit

- **Three extensions of the limit** (the general engine; pages "Extensions of the limit" of the documentation). The
  keyword `vol = volpath(breaks, omega)` of `ltratio_cdf`, `ltratio_pdf`, `ltratio_icdf`, `dist_cdf`, `dist_pdf`,
  `dist_quantile`: the innovation standard deviation, and with c a vector of one value per regime the local-to-unity
  parameter, piecewise constant between known dates (any design, c <= 0, and the variants of the next entry;
  `src/DFDet_vol.jl`). The keyword `rho` of the same functions: the limit rho tau_{c0} + sqrt(1 - rho^2) Z of the
  covariate-augmented t-ratio of Hansen (1995) and of the t-ratio of the slope in a predictive regression, with the local
  null values `cadf_c0(c, rho, R)` and `predictive_c0(c, rho, b)` (the inversion on two lines with the normal component in
  the kernel, or the normal average of the t-ratio's distribution function; `src/DFDet_cov.jl`). The functions
  `hegy_t3_cdf`, `hegy_t3_pdf`, `hegy_t3_quantile`: the first t-ratio of the regression of Hylleberg, Engle, Granger and
  Yoo at a harmonic frequency, of Dickey-Fuller shape, for any design and with a volatility path (`src/DFDet_seas.jl`;
  the second t-ratio and the F statistic of the regression are not part of this release). They reproduce the values of
  the prototypes of the repository df-deterministics and the
  companion paper's table of the predictive regression to their printed digits (`test/extensions/`); the reference
  values for the ports are `test/ref/ext_ref.txt` (`dev/ext_ref.jl`).
- **The regimes with GLS detrending, with the statistic that detrends first and with a stationary start.** The keyword
  `vol` now goes with `gls = cbar`, with `detrend_first(D)` and with `start = :stationary` (the stationary start of the
  first regime, J(0) ~ N(0, omega_1^2/(-2 c_1)); the case strings `"SU"`, `"ST"` and `"DG"` of the classical functions
  take `vol` with it), where it was the zero start with least squares detrending in the one-step regression before.
  GLS detrending and detrending first change the matrices of the numerator and the denominator alone, on the design
  refined at the regime boundaries; a normal start is one more functional, as in the engine. These variants were computed
  until now by a prototype among the replication code of the lead paper (`paper/VolDF.jl` of df-deterministics, removed
  there); its values are the fixture `test/ref/regime_ref.txt` (`dev/regime_ref.jl`), among them the numbers behind the
  paper's table of sizes under a variance break and its p-values for the Treasury bill rate, and the package reproduces
  them to rounding on the prototype's contour (the distribution function within 2e-15, the determinant, the roots and t_*
  within 1e-13; `test/extensions/regimes.jl`). The stationary start, which the prototype did not invert, is checked
  against the engine at a constant variance, against the finite-sample transform of the regression and as the average
  of the fixed start over a normal one. The parts of the transform under regimes are functions of the general engine:
  `DFDet.vol_model(D, V, c; start, g0, gls, v0)` (v0: a normal start of any variance), `vol_dval`, `vol_roots`,
  `vol_path`, and `vol_qf`, the exponent of a fixed start. The distribution with a fixed start is not computed under
  regimes (`start = :fixed` with a nonzero `gamma0` and more than one regime raises an `ArgumentError`): the engine's
  paths of a fixed start are laid for a constant variance and persistence, and under regimes they lost accuracy or
  failed for starts of moderate size.
- **The outer contour under regimes starts at 70 degrees.** Under regimes a root of the transform can come close to the
  imaginary axis far out on the engine's 45-degree hyperbola (an early regime of high variance with a break in the
  deterministic terms or a persistence that changes); its part of the outer integrand is then not damped and turns
  faster than the outer step resolves. The default rule of one evaluation lost the same amount at every x, more than
  1e-5 in 17 of 1456 cases (3.8e-4 at most), and in the far upper tail `dist_cdf` refused the value with its range
  error. The hyperbola of the volatility model now starts at 70 degrees with a thin outer step of twice its own
  (`DFDet.VOL_PHI`, `DFDet.VOL_HFAC`, `start_phi`): the largest error on those cases is 1.7e-8, on 195 nodes on average
  against 140, and one value takes 1.2 to 1.4 times as long. The values under regimes move by the error they had: up
  to 4e-10 in F and 1.2e-8 in f on the cases of the ports' reference file, which is written anew. The engine's own
  designs keep their contour, bit for bit.
- **The engine's outer contour for any transform.** The path builder of the general engine (`cpath`, `rootpath_sparse`,
  `linecpath`, `fixed_phi`) takes a transform model (`DFDet.TransformModel`: the engine's `Model` or the volatility
  model), `verify_eval` the variant contours of the model, `eigtop` a covariance kernel. The hyperbola is now steepened
  while either group of roots leaves its side of the imaginary axis (before, the positive group only): the volatility
  transform needs it, and for the engine's designs, where the negative group stays left of the origin, nothing changes.
- **The rule of the engines and the extensions together** (the merge of the branches `engine-rules` and `extensions`).
  The calls with `vol` or `rho` != 1 take the general engine whatever `autoengine` says (`engine = :classical` refuses
  them), except `rho = -1` for a classical case, the t-ratio's own law at -x, which now takes the engine of the rule.
  Inside the general engine the normal average of `rho` takes `method = :auto` of each call of the distribution
  function (the line integral at c0 = 0, also the paths above the unit root where they are the faster, the line integral
  at the points x < 0 with c0 > 0 on the vertical line). Each of the general engine's warnings of a brittle computation
  (far above the unit root; the vertical line's parts at a root; the rounding estimate; the end of the outer contour)
  now comes at most once per call (`DFDet.once_per_call`): the normal average, which evaluates the t-ratio at hundreds
  of points and once per step of its quantile search, and the quantiles of a vector of probabilities warned once per
  evaluation. The warning far above the unit root now also comes where the line integral of c0 > 0 on the vertical line
  leaves the points x >= 0 to the paths (it did not). The steepening of the outer contour while either group of roots
  leaves its side of the imaginary axis changes no path of the engine's own designs (checked on 464 configurations:
  ten designs, zero, fixed and stationary starts and GLS detrending, c from -480 to 14).

### Repairs

Four errors of the engine are repaired first (the next four entries; outside the regions they name the values are
unchanged bit for bit), then the later repairs.

- **Wrong values with a fixed start.** With a fixed start (`g0 != 0`), a negative local null value close to zero
  (`c0` of -0.01 or -0.001), `x > 0` and `c >= 0`, the line integral returned wrong values, from errors of 1e-7 and
  2e-3 that look plausible to values of 1e74 and beyond: at `c = 0`, `c0 = -0.01`, `g0 = 1`, `x = 1.5` in case DK it
  returned 5.6e74 where the value is 0.960992. Case DK was affected by default, cases DU and DT with
  `method = :single`. A piece of the path that should descend climbed and cancelled against its neighbour; such a
  piece is now cut back.
- **Unbounded memory for a negative local null value near zero.** With `c0 < 0` close to zero and `x > 0`, in every
  case and with every start, the paths of the line integral grow like `(x/c0)^2` and every node was stored: a call
  with a stationary start at `c = c0 = -1e-4` took more than 5 GB. Paths are now summed as they are built and are
  limited to two million nodes. Points beyond the limit go to the conditional integral under `method = :auto`, with a
  warning where a value is flagged; with `method = :single`, and in case DG, they raise an `ArgumentError` that names
  the arguments.
- **Unbounded memory at large `x` above the unit root.** In the bulk of the distribution at `c = 7` and beyond (`x`
  in the hundreds) every new Gauss-Legendre rule was built with its full matrix of eigenvectors: case DT at `c = 7`,
  `x = 403.7` took 3 GB. Rules above 1024 nodes are now computed by Newton's method in memory proportional to their
  size, and are limited to 4096 nodes; points beyond that go to the conditional integral as above.
- **Wrong values of the linear form for small `|a|`.** `ltratio_lincdf` inverted the characteristic function of
  `U - aV` by the formula of Gil-Pelaez on a grid that ends at `u = 4000`. At `a = 0` (the law of `U`, whose density
  is infinite at the edge `b = -1/2` of its support) the transform decays only like `u^(-1/2)`, and the values were off
  by up to 7e-2 within 1e-3 of the edge, 1e-2 within 1e-2 of it and 1e-4 in the bulk, in cases DK and DG alike; below
  the support they were as low as -1.5e-2 instead of 0, and above 1 by up to 5e-5 (2380 of 12541 values of a map over
  `a`, `b` and `c` lay outside [0, 1]). The error stays at that size for `|a|` up to about 3e-3 and falls to 1e-3 in
  case DK (4e-5 in case DG) at `|a| = 0.3` and to 3e-8 at `|a| = 1`; it is larger where `U` and `V` are concentrated
  (1.3e-3 at `c = -50` for small `|a|`; at `c = -200` and `-500` even for `|a|` of 3 to 10) and where `U - aV` is wide
  (up to 1.2e-2 in case DK at `c = 5`). `P(V <= b)` (`a = NaN`) was off by 8e-8 at `c = -50`, 4e-2 at `c = -200`, 8e-2
  at `c = -500` and 1.2e-5 at `c = 5`. Where the transform has not fallen below 5e-9 by the end of the grid, or
  `c > 0`, the value now comes from a conditional integral, in case DK that of the region `{U <= aV + b}` (as
  `ltratio_region`), in case DG the conditional integral given `U` (the law of `U + 1/2` is a gamma law of shape 1/2 under
  every tilt in `V`): to about 1e-10, within [0, 1] and 0 below the support. `P(V <= b)` uses a longer grid for
  `c <= -50` and a finer one for `c > 2`. `power_envelope` near `c = 0`, where its weight `a` is small, takes the
  conditional integral too (in case DG it fell below `alpha` there; now `alpha + O(c^2)`, 0.0500000034 at `c = -1e-3`;
  at `c = -1` 0.0531924225 for 0.0531924279).
  `ltratio_lincdf` now requires `c >= -550` (as the other functions), case DG `c` up to about 3.5 at `cbar = -13.5`
  (less for `cbar` nearer 0) and `a = NaN` `c` up to about 7, with an `ArgumentError` beyond, and gives 0 and 1 at
  `b = -Inf` and `Inf`. `ltratio_region` with `v0 > 0` changes with `P(V < v0)` at `c <= -50` and `c > 2`.
- The caches kept per point and per `c` hold at most 64 entries.
- **Repairs of the general engine** (`src/DFDet.jl`, each in a commit of its own, to be copied back to df-deterministics).
  The law of V above the unit root (`v_cdf`, `v_pdf`): from c = 4 on the path of case DK is the vertical line, on
  which M_V(t) e^{-t y} oscillates faster than its panels resolve, and P(V <= b) was off by 2e-3; the law of V now takes
  a hyperbola of its own (`v_path`, the logarithms of the roots continued along it in `vsum`), within 1e-13 at c = 4, 5
  and 4.4e-12 at c = 7 of the closed form of M_V inverted on hyperbolas of its own (where the classical inversion is off
  by 5.9e-10 to 1.8e-7; with GLS detrending at small |cbar|, also on the line, P(V <= b) was off by up to 2.6e-6 at
  F = 0.99 and 1.1e-3 further out, and three other hyperbolas and a line with panels 16 times finer now agree with it to
  4e-11), and `ltratio_lincdf` with a = NaN goes to the general engine for every c. The law of U at the
  edge of its support (`tnode_specs!`): the rays of the kernels stopped at the roots, while their factor e^{-A s} decays
  only on the scale 1/|A|; P(U <= b) was off by 4.4e-7 at b = -0.4999 (P(U - aV <= b) at a = 0.1 by 1.9e-8); the rays
  now reach 1/|A|, within 1e-14 of the closed form down to b = -1/2 + 1e-7. Filon's rule on the vertical line (above
  the unit root, and with GLS detrending at small |cbar|): the kernels at a root b of the parabola carry e^{-t b^2},
  which the panels of the line did not resolve, and the linear form was off by up to 4e-3 in case DK at c = 4 to 7 (in
  case DG at cbar = -5 to -1 by 2e-5 to 1e-4), the t-ratio with c0 < 0 by up to 8.5e-5 and its density by up to 1e-2;
  those parts now go to Filon's rule (`filon_roots`,
  `filon_roots_x`, `contour_sum_filon`), and the line is cut to the oscillation of the factor e^{-A s_k(t)} of the
  kernels as well (`line_refine`); the linear form is within 1e-13 of the classical code at c = 4 and 5, the t-ratio
  within 1.4e-12 and its density within 2e-13 at c = 4 to 7 with c0 from -0.5 to -5. ADFmax and parabolas with two
  roots (c0 > 0 with x < 0) keep the line's Gauss-Legendre rule and its warning. A design whose roots run off along the
  outer contour, as (1 + r, 1{r <= 0.4}) on the vertical line at every c, needs U-shapes of millions of nodes: it is
  refused with an error before any inner integral is evaluated (`ushape_guard`, from the roots the outer path carries,
  at the nodes where the transform is not negligible), in 0.2 s and a few MB, where the refusal came after 3 to 4 s and
  0.8 GB (`USHAPE_MAXNODES`). The outer hyperbola refuses more than 1e5 nodes (`PATH_MAXNODES`: a factor `hfac` of its
  step far below one, or not positive) and `dist_moments` a grid of more than 1e6 points (c beyond 2.5e4).
  Non-finite arguments, as in the C engine and MATLAB: every function gives at +-Inf and NaN either the limit or an
  error that names the argument. `coef_cdf_gp` did not return at y = +-Inf (now 1 and 0 without the sum, NaN at NaN);
  the searches from a start value of +-Inf (`dist_quantile`, `coef_quantile`, `lin_quantile`, `adfmax_quantile`,
  `mza_quantile`) did not return or returned +-Inf, and a tolerance of +Inf stopped them after one step (now errors);
  `lin_quantile` and `adfmax_quantile` refuse p outside (0, 1) (at p = NaN they returned 1 and -1); the point-optimal
  statistic did not return at c = +-Inf (an error, also for umax = Inf and cbar = -Inf); a non-finite c gave "matrix
  contains Infs or NaNs", a non-finite c0 or gamma0 NaN or an InexactError (now "c must be a finite real scalar" and so
  on); the linear form at a = +-Inf gave NaN (an error; a = NaN is the law of V), the region below a line needs a
  finite slope; the law of V is 0 at y <= 0 and at -Inf, where it gave NaN; the envelopes (`DFDet.power_envelope`,
  `pt_envelope`) are NaN at c = NaN, where they gave the level, and 1 at c = -Inf, and refuse a level outside (0, 1);
  `local_power` checks its level and c0. The rules far from the unit root start at c = -60 (`FAR_CMIN`; they started at
  c = -100): on -100 <= c < -60 the outer contour was the 45-degree hyperbola, on which the terms grow far from the
  unit root, and the distribution function was off by 1e-11 at c = -70 and by up to 1.4e-9 at c = -100 against the
  line integral (cases DU, DT, SK, SU at c0 = 0, case DU at c0 = 2), the linear form of the envelope by up to 9e-10;
  with the angle of `fixed_phi` for every start and the caps 20/min(A, 40/|sigma|) of the segments from c = -60 on,
  and the contour's end at the larger of 1e5 and 20 c^2 for every c, within 5e-13 there (case DK 3e-11, as below c =
  -100), at 0.2 to 0.95 times the former time in cases DU, DT and 1.3 to 1.5 times in cases DK, SU; elsewhere the
  values are unchanged bit for bit.
- **The general engine above the unit root** (`src/DFDet.jl`, `src/merged.jl`; the same repairs in the C engine and the
  MATLAB programs of dflimit-matlab). Four repairs, a guard of `coef_cdf_gp`, and the range of c made explicit.
    - The coefficient statistic far above the unit root was silently wrong. The panels of the paths around the roots
      merged every point within 1e-12 max(B - A, 1) of an end with it (`graded_panels`); far above the unit root the
      segment of the path around the positive root is shorter than that (the root lies within about 2c e^{-2c} of the
      branch point -t/c0 of the coefficient statistic, 1e-16 at c = 20) and got no panel at all. From c = 16 on the
      coefficient statistic of the general engine was off by up to 0.2 without a warning (case DK at c = 20: 0.3128 for
      the 30% point; through `DFDet.coef_cdf`, `coef_cdf(y, "DK", c; engine = :general)`, `coef_cdf(y, trend(-1), c;
      engine = :general)`, `ltratio_cdf(0, "DK", c; c0, engine = :general)` and `dist_cdf`; the default route takes the
      classical engine there and was right). The tolerance is now relative to the length of the interval. Against the
      classical engine and the single inversion of DFKan (seven levels from 0.1% to 99.9%) the distribution function and
      the density are within 2.4e-9 and 4.2e-9 relative up to c = 20 without deterministic terms, the distribution
      function within 1.5e-8 up to c = 16 for an intercept, a linear and a quadratic trend and Perron's models A and C
      (the density of cases DU, DT within 4.4e-9 relative); the quantiles (`coef_quantile`) within 1.3e-13 of the
      classical engine's.
    - The moments far above the unit root were wrong on the default route. The (1,1) entry of the matrix of the
      transform was formed as 1 plus the product term minus 2 gamma Sigma_11 plus (m011 - (1 - 2 gamma Sigma_11)), with
      an absolute rounding error of 1e-16; above the unit root the entry is of the order e^{-2c} where the moments and
      the inversion of Gil-Pelaez evaluate the transform (s != 0), and the moments of the general engine, which the rule
      takes at c0 = 0 for every c, were off by 1.5e-9 to 7e-8 relative at c = 10, 6e-4 at c = 15 and 0.95 at c = 20 in
      cases DK, DU, DT (`ltratio_mom(4, "DK", 20)` among them). The entry is now m011 plus the product term (`buildM!`,
      `buildM_s`): within 1.1e-14 relative of the classical engine at c = 2 to 20, c0 in {-2, 0, 2}.
    - The moments with a local null value c0 != 0 refused where the circle of the Cauchy integrals reaches beyond t =
      c^2/2: the logarithm continued around the circle was that of the determinant alone, whose phase at the real point
      is -Im theta there, and the check of the real start failed on every circle (`ltratio_mom(4, "DT", 0.0; c0 = -2.0)`
      threw a TaskFailedException on the default route; case DT at c = 0 with c0 < 0). The logarithm is now that of the
      entire function e^{c + theta} det(...) where the circle reaches t = c^2/2 (`dist_moments`; elsewhere unchanged bit
      for bit).
    - The density of the coefficient statistic with a fixed start above the unit root was off without a warning: the
      abscissa of the path G+ around the positive roots is chosen by an objective (`place`) that weighs the size of the
      transform and the grading toward the origin and the other group, but not the branch point -Re(t)/c0 of the
      v-kernels, the left end of its admissible interval, where the kernel of the density of the coefficient statistic
      has a double pole, (t + c0 s)^{-2}. With a fixed start (cases DK, DU, g0 in {0.5, 1, 3}) one evaluation was off by
      more than 1e-5 at 42 of 270 points of a map from c = 1 to 5 (nine levels from 1% to 99%), by up to 0.12 (case DU
      at c = 5, g0 = 0.5, at the 90% point, the density 1.29) and 5.7e-2 (case DK at c = 5, g0 = 0.5, at the 5% point),
      and by 5.9e-5 in case DU at c = 2, g0 = 1 at the 95% point; the distribution function by up to 1.1e-5. The branch
      point is now a focus of the grading cost: within 1.3e-8 of DFKan on the map, extended to case DT (405 points). At
      c <= 0 nothing changes (the map was within 3e-10 before): the change applies above the unit root with c0 > 0 only.
    - `coef_cdf_gp` refuses where its grid does not resolve the transform (`gp_edge`, `GP_EDGE`): the error of its
      trapezoidal rule is about 0.16 exp(-2 pi d/h), d the distance of the nearest singularity of the transform from the
      real line, h the step of the grid near the origin, and d shrinks like 2c e^{-c} above the unit root; it was off by
      1.1e-2 at c = 12, by 1.7 at c = 15 and by 15 at c = 20 for the 30% point of case DK. Below d/h = 3.3 it now raises
      an ArgumentError that names the N that serves (with the default N from about c = 10 in the bulk and c = 5 in the
      lower tail).
    - The range of c. Above the unit root one root of the transform is of the order 2c e^{-2c}, and the reciprocal
      roots, the eigenvalues of a small matrix, span e^{2c}: with deterministic terms the others are lost in double
      precision from c = 17 (the second reciprocal root of case DU is -0.0051 at c = 14, -0.0040 at c = 16, -0.0023 at c
      = 17 and zero at c = 19, and the paths fail with "rootpath: ... roots at the start" from c = 17 in case DU, c = 18
      in case DT; with a fixed start the coefficient statistic of case DU was off by 3e-5 at c = 12 and that of case DT
      by 1e-4 at c = 14, without a warning). Every function of the general engine now refuses above c = 20 without
      deterministic terms, above c = 16 with them and above c = 10 with them and a fixed start (`gen_cmax`, `GEN_CMAX0`,
      `GEN_CMAX`, `GEN_CMAX_FIXED`), with an ArgumentError that names the statistic, c and the bound and points to the
      classical engine; the rule `autoengine` takes the classical engine there. Without deterministic terms the
      coefficient statistic with a fixed start (g0 = 1, 3) is within 5.4e-8 of DFKan up to c = 20, with them (cases DU,
      DT) within 3.2e-6 up to c = 10.
- **The upper tail above the unit root, and the final check of a distribution function** (`src/DFExact.jl`, `src/DFDet.jl`,
  `src/DFDet_line.jl`; the same changes in the C engine and the MATLAB programs of dflimit-matlab). Above the unit root the
  t-ratio with a null value c0 != c has its upper tail at x of the order (c - c0) e^c/(2c) (V is of the order e^{2c}), and
  the default route returned values of the distribution function outside [0, 1] there without a warning: in case DK at
  c = 10, c0 = 2 0.8415 for 0.7436 at x = 1e4 and -1.3674 for 0.9993 at x = 3e4, at c = 7, c0 = 2 1.3804 for 1.0 at x = 3e3,
  at c = 10, c0 = 9 1.0479 for 0.9936 at x = 3e3 (also with `verified = true` and `engine = :classical`). The cause: beyond
  x ~ 700 the rule of the line integral's inner integrals needs more than RULEMAX nodes (the phase of their saddle factor
  grows like x^2), the point goes to the conditional integral with its checks (`route_double`), and where that flagged the
  point its one evaluation (one path) was returned, which in case DK is off by up to 14 (it was set on case DT, where the
  checked value is off by 3e-2 with the flag and one path is right). In case DK the flag is a false alarm: against an
  independent computation (the law of V given J(1) from Girsanov's theorem, inverted on a line through its saddle point
  and integrated over J(1), `scratch/fut/bridge_ref.jl`, within 1e-12 of both engines where they agree) the checked value
  is within 1.3e-8 up to c = 14. Case DK now takes the checked value whatever its flag; cases DU, DT are unchanged (one
  path where the checked value is flagged, within 1e-14 of the general engine). Far above the unit root (c > 4) the
  three cases take the conditional integral, as at the points beyond the bound, at x > 300 too, and case DK with c0 > c at
  x < -20 (`far_tail`, before the rule's representations): at large x the line integral's cost grows like x^4 (10 s at
  x = 700 and more than three minutes at x = 2350 in case DK at c = 10, c0 = -2; in cases DU, DT at c = 16, c0 = 0 some
  2 GB at x = 1.3e6 and more than 8 GB at the median, x = 4.4e6), the conditional integral's is 0.1 to 0.4 s; and in case
  DK with c0 > c at x < -20 the far root |x|/c0 of X(v) lies inside the range of sqrt(V) and the line integral was off
  by up to 9.8e-6 at c = 5, 5.5e-5 at c = 7 (a negative value at c0 = 9, x = -627), 1.5e-3 at c = 10 (c0 = 10.5,
  x = -400) and 2.9e-4 at c = 13 without a warning (the conditional integral within 3e-10 there). In cases DU, DT these
  values are within 1e-14 of the general engine up to c = 13 (x up to 3e4) and within 5e-7 of the large-c law (t ~ (c -
  c0) |J(1)| sqrt(k), k the limit of V/J(1)^2; `scratch/fut/check_asym.jl`) at c = 13 and 14. Above c = 14 these points
  are refused in the three cases with an `ArgumentError` that names the statistic, c, c0, x and the region computed
  (`FAR_CMAX`; before anything is computed, with `verified = true` too): the checked conditional integral of case DK is
  off by up to 7.7e-5 at c = 16 from the 99.7% point on, 5.5e-3 at c = 18 and by orders of magnitude at c = 20, one path
  of case DT gives values of 1e44 and more at c = 16, the line integral of cases DU, DT exhausts the memory there, and the
  general engine's line exceeds its bounds. With `verified = true` these points no longer fall back to the line
  integral. The
  general engine cut its vertical line to the oscillation of the outer integrand as if c0 were 0 (`line_refine`): with
  c0 != 0 the stationary value of the exponent, (s_k x)^2/(4 (t + c0 s_k)), oscillates faster, by 1/|1 - c0/c| in case DK,
  and the distribution function was off by 1.1e-3 at c = 10, c0 = 9, x = 1000, 3.8e-3 at x = 3000, and 1.0000000112 at
  x = 1e4 (`engine = :general`); for c0 > 0 the line is now cut to the larger of the two rates (`line_refined(CP, xs;
  c0)`), within 2e-13 of the reference (with c0 < 0 the rate is below that of c0 = 0, and the cut is unchanged). Every distribution function of the two engines (`ltratio_cdf`, `coef_cdf`, `dist_cdf`,
  `DFDet.coef_cdf`) ends with a check of its values (`cdf_range_check`): a value below -1e-8 or above 1 + 1e-8 raises an
  error that names the call, its arguments, the point and the value; where the representations hold their errors are far
  below 1e-8, so such a value is a computation that failed (the general engine in case DK with c0 > 0 at x < -sqrt(2 c0)
  above the unit root, where its line keeps the Gauss-Legendre rule and its warning: -1.7e-4 for 7.5e-6 at c = 5, c0 = 1,
  x = -4, now an error). The map of the default route in case DK with a zero start (c in {1, 2, 3, 5, 7, 10, 13, 16},
  c0 in {-2, 0, 1, 2, c - 1, c + 2}, x from about the 0.1% to the 99.994% point and into both tails, `scratch/fut/map2.jl`
  against `bridge_ref.jl` for c >= 5 and the general engine below): within 1.1e-8 of the reference at every point
  computed (5.2e-7 at c = 7, c0 = 9, x = -15.7, where the line integral keeps the point), no value outside [0, 1], and at
  c = 16 the points beyond x = 300 (and below x = -20 with c0 > c) refused; cases DU, DT (against the general engine
  where it computes, and the large-c law at c >= 13) within 8.2e-6 of the law at c = 13 and 1.3e-7 at c = 16 (its own
  error at c0 = c - 1), the two engines differing by up to 1.7e-4 only where the general engine's line keeps its
  Gauss-Legendre rule (c0 > 0 at x < -sqrt(2 c0)).
- **The upper tail of the fixed start near the unit root (general engine).** The placement of the U-shape G+ of a fixed
  start (`ufixed_place`) counted the growth e^{sigma^2 x^2/(4 Re(t + c0 s))} of the v-kernels of the upper tail to the
  left of the origin above the unit root only.  In case DK near it (c = 0, -0.5) G+ went left of the origin in the upper
  tail as well, and one evaluation was off by 3e-7 at x = 9.7 (g0 = 1, c0 = 0, where F is 1 to 1e-12), 7e-3 at x = 12
  and 1e39 at x = 20, with c0 = 2 by 55 at x = 4 and with c0 = -2 by 9e-5 at x = 20, without a warning below the range
  check; the default route takes the general engine for these arguments (`ltratio_cdf(9.732, "DK", 0; g0 = 1)` returned
  0.9999997).  The growth is now counted at every c (with the largest positive c0 in it): these points are within 1e-12 of
  the classical engine, the bulk is unchanged, and cases DU, DT (whose G+ stays right of the origin) are unchanged bit for
  bit.
- **No NaN from the line integral at a finite point.** Three causes in the classical integrator (also the general
  engine's line integral): (1) where 0.001 |x| 4^m fell a few ulps short of 1/2, the geometric partition of the fixed
  layouts left a last panel a few ulps long whose nodes lay on the support edge of the kernel, X^{-1/2} = Inf times a
  vanishing weight: NaN at the one to four ulps above x = -500/4^k (-7.8124999999999991 in case DK at c = 0, which the
  normal average of `rho` met; -1.9531249999999998, -0.48828124999999994, ... in every case at every c <= 0), now no
  panel ends within 1e-9 of the end of its partition (`DFExact.nosliver`); (2) for 0 < |x| < about 1e-154 the Gaussian
  factor e^{-|t| r^2/q^2} of the ray underflowed to 0/0 (cases DK, DU), now in (r/q)^2; (3) far in the tails the fixed
  layouts lost accuracy (case DK at c = 0: F = 1 + 1.3e-6 at x = 31.25 and 1 + 2.1e-3 at 125, refused by the range check,
  F = -2.5e-3 at x = -500; at c = -480 F = -2.9e-7 at x = -100; case DU at c = -10 F = 4.9e-7 at x = -250): they now
  serve -50 <= x <= 15, the adaptive rules beyond (`DFExact.usebatch`), within 1e-11 of 0 or 1 there. And in the general
  engine's paths at a tiny x < 0, whose parabola has its root at -1/(2x), the asymptotic series of the incomplete
  Gaussian integrals never ended beyond |z| ~ 1e102 (the call hung: case DU at c = 1, x = -1e-200, which the rule gives to
  the paths) and the density was NaN where an end's exponential underflowed (`DFDet.ctr_h`, `DFDet.ctr_rend`). Elsewhere
  the values are unchanged (the adaptive rules' ray to rounding). The absolute error floor of the line integral in the far
  lower tail of case DK (about 1.4e-13 beyond x = -7, where F is below 1e-13; the paths give F(-7.8125) = 5.66e-15)
  remains.
- **The LM statistic only for a design whose span contains the constant.** `lm_cdf`, `lm_quantile` and `lm_power`
  computed the limit -1/(2 sqrt V) for any design with a linear trend in its span; that limit holds only when the span
  also contains the constant (the LM regression estimates the level from the first observation; a referee found it false
  otherwise). They now raise an `ArgumentError` for such a design (r alone, r and e^r, a level dummy with r gave the limit
  of the linear trend; `DFDet.span_has_constant`, decided on the piecewise polynomial form of the design: exactly for
  polynomial trends, breaks and dummies, to 1e-6 for the interpolants of `fdesign` and `design_from_matrix`).
- **`verified = true` with c0 > 0 far from the unit root.** The classical engine's checked computation took the
  conditional integral for a zero start with c0 != 0 down to c = -100 inclusive; with c0 > 0 far from the unit root that
  integral with its checks was off by 2.4e-6 to 1e-5 in cases DU, DT (c0 = 3 for c from -100 to -50, c0 = 2 at c = -40,
  -30), its agreement rule flagged most such points but not all, and at c = -100, c0 = 3 the checked computation
  returned values off by 2.1e-8 (case DU) and 4.2e-8 (case DT), where the line integral is within 4e-12 of the general
  engine. Below c = -20 a zero start with c0 > 0 now takes the line integral with `verified = true` as well
  (`DFExact.autodouble`, `DOUBLE_C0POS_CMAX`; the default took it there already; `method = :double` still forces the
  conditional integral).
- **A warning far above the unit root.** For c > 5.5 the inversion on paths by one evaluation was off by more than 1e-5
  in the upper tail for designs beyond the classical cases and for a fixed start with deterministic terms (Perron's
  model C at c = 7 by 1.5e-5 in F and 3.6e-3 of the peak of the density, at c = 8 by 6.3e-5; model A at c = 6 by 1.2e-4
  of the peak; a linear trend with a fixed start at c = 7 by 8.7e-5 in F), without a warning; `dist_cdf`, `dist_pdf` and
  `dist_quantile` (and the classical functions with such a design) now warn there where the paths compute
  (`DFDet.far_above_warn`; `verified = true` checks the values).
- **The general engine's line integral far above the unit root at large x** (`DFExact.early_bound`): the outer panels
  of the line integral follow the phase of the saddle factor of its inner integrals, which grows like x^2, and their
  nodes grow in number with x (case DU at c = 10: 67680 at x = 7860); the bound of the inner rules refused such points
  only after the general engine's transform at all of those nodes. The bound is now checked on the coarse points of the
  panels first (with a margin of 2, which a scan of 2172 configurations shows never to refuse a point the check on the
  nodes accepts), and the paths compute these points without that transform. (In the C engine the same call did not
  return: the provider's memo had fewer slots than points.) The general engine's paths far above the unit root are
  themselves slow at large x (their vertical line is refined for an oscillation that grows with x: 2.5 to 6 s a value in
  case DU at c = 10 for x from 1922 to 13798); the default takes the classical engine there.
- **`dist_quantile` of designs with breaks no slower than `method = :paths`.** The default asked the line integral's
  refusal first, whose test `closed_under_derivative` ran a small solve with the default BLAS threads; OpenBLAS's spinning
  workers then slowed the inversion on paths of that call and of the next by about 1.5 times (Perron's model C with two
  breaks: 115 against 70 to 77 ms with the path built). The test now runs only where it decides and with one BLAS thread
  (as `span_has_constant`). Values unchanged.

### Rules, timings and documentation

- **The single inversion of Bao and Kan for the half-plane statistics.** The coefficient statistic (`coef_cdf`,
  `coef_icdf`), the linear form (`ltratio_lincdf`) and the power envelope (`power_envelope`) of the six classical cases are
  computed by default by one inversion of the closed-form joint characteristic function along the ray of the half-plane,
  with the tail completed by integration by parts from jets, the method of Bao and Kan ("Exact Finite-Sample Distribution
  and Moments of the Least Squares Estimator in First-Order Autoregressions: O(1) Algorithms"; the module `DFLimit.DFKan`),
  10 to 1600 times faster than before (see the README, "The devices of Bao and Kan"). New: `coef_pdf(y, cas, c)` (the density, also for designs) and `coef_mom(p, cas, c)` (the
  moments) of the coefficient statistic; the keywords `method` (`:auto`, `:inversion`, `:engine`), `tol` and `err` (the
  error estimates) of these functions. `method = :engine` reproduces the values of before. The values move by at most
  2.4e-11 to 1.8e-9 (the coefficient statistic; 4e-9 at c = 20, the rounding of y), 5.5e-11 (the linear form) and 2.7e-12
  against the general engine's envelope, except
  where the engines' one evaluation was wrong: the coefficient statistic of case DU with a fixed start far from the unit
  root (off by 1.5e-6 at c = -60, g0 = 1.5) and the linear form with a fixed start above the unit root (by up to 6e-2,
  through a design); the classical envelope's bisection to 1e-9 is replaced by a critical value to 1e-12. The linear form
  of the classical cases other than DK (through their designs) takes the single inversion too.
- **The moments of the t-ratio from jets.** `ltratio_mom` takes the derivatives of the moment generating function from
  one Taylor-mode jet per node of an adaptive quadrature (after Bao and Kan) by default in the six classical cases, for any
  c0 and fixed start up to c = 20: 16 to 290 times faster (0.3 to 1.3 ms for four moments), within 1.4e-11 relative of
  before near the unit root. Far from the unit root with c0 = c the values move by 1e-8 to 2e-7 relative, where the circles
  of before were not converged; with a fixed start above the unit root (by up to 0.65 relative) and at c = 10, 20 with c0 = c
  the one evaluation of before was wrong. New keywords `method` (`:auto`, `:jets`, `:engine`, the circles of before),
  `tol`, `err`, `verified`.
- **The point-optimal statistic and `coef_cdf_gp` by the single inversion.** `pt_cdf`, `pt_pdf`, `pt_quantile`, `pt_power`,
  `pt_envelope` (and `power_envelope` of designs beyond the classical cases) up to c = 4, and `coef_cdf_gp` (zero or
  stationary start) up to c = 5, take the single inversion of Bao and Kan with the branch of the square root of the
  determinant from the pivots of the precision matrix at each point (`DFDet.DetCF`, `src/DFKan_det.jl`) in place of the
  fixed grid of 60,000 points: 5 to 60 times faster (pt_cdf 1.2 to 65 ms against 77 to 640, quantiles and envelopes 13 to
  86 ms against 63 to 880), within 3.3e-12 of the contour integral on the statistic's quadratic form, and without the
  grid's refusals at c = 4 (an intercept, a linear trend) and for |q| > 1000. `method = :grid`, or N, umax, gives the grid
  of before (`coef_cdf_gp` with a fixed start keeps it); the grid's function of before is `DFDet.coef_cdf_grid`. The
  quantile searches keep the transform values along the ray across the search (`DFDet.MemoCF`). The values move by at
  most 1.8e-11 (the 5% point of the point-optimal statistic with an intercept, where the grid's Newton search stops)
  below the unit root and by up to 5e-10 above it (c = 3), where the grid is the less accurate one.
- **The quantile searches start from the moments from jets.** `ltratio_icdf` (the classical Newton search, and the
  general engine's search where the rule gives it the quantiles) starts at the normal approximation with the first two
  moments from jets (`DFLimit.mom_start`, after Bao and Kan, 0.2 to 1 ms) in place of the circles of the engines (10 to
  150 ms): whole calls of four quantiles take 0.27 to 1.0 times as long (median 0.85; case DK at c = 0 13.8 ms for 46).
  The quantiles are those of before to 2.4e-11 (the search tolerance is 1e-10), except in case DK with c0 = 2 far from
  the unit root (4.3e-10 at c = -20, 5.5e-9 at c = -60), where the distribution function that the search inverts is
  itself known to about 1e-9. `DFLimit.MOM_START[] = false` restores the start of before.
- **The quantile searches take F and f in one evaluation where the general engine computes.** The Newton steps of
  `ltratio_icdf` (the classical search) evaluated `ltratio_cdf` and `ltratio_pdf` separately; where the rule gives the
  point to the general engine, its paths return both from one pass (`DFLimit.route_dist2`, `DFDet.dist_both`), with the
  values of the two functions bit for bit, so that the quantiles are unchanged bit for bit. Four quantiles take 0.54 to
  0.77 times as long there (median 0.59; the zero start with c0 > 0, the stationary start with c0 != 0, case DK with a
  fixed start; c from 0 to -60), elsewhere as long as before. `DFLimit.DIST2[] = false` restores the two evaluations.
- **The branches fixed at each point.** The classical engine's P(t), M_0(t) and the labels of the roots of the line and
  contour integrals (`DFExact.tparts`) and the argument of log P(t) in the provider of the general engine's line integral
  are fixed at each point, after Bao and Kan (the factors whose arguments are known; the pivots of the precision matrix,
  one small elimination per point in the general engine), in place of their continuation along the grids, which is
  removed with the switches of the prototypes. On the engines' grids the values are those of before to 5.7e-14 relative
  (whole calls of `ltratio_cdf`, `ltratio_pdf`, `ltratio_icdf`, `dist_cdf`, `dist_pdf`, `dist_quantile` to 1.7e-14); on
  the hyperbolas of case DK at c = -480 the continuation gave non-finite values far out, the branch at the point does not.
  Warm whole calls on one thread take 0.94 to 1.01 times as long as before (the quantiles of cases DT, SK, ST 0.29 to 0.46
  times: a real point no longer builds the series of D; case DU at c = 2 1.25 times); the contour integral's stored
  value at the corner (c g0)^2/2 = 7200 of case DT moved by 5.9e-12 (to within 2e-12 of the general engine's checked
  value).
- **Case DG faster.** The transform behind the linear form and the power envelope of case DG (`cf_gls`) formed 3 x 3
  complex matrices on the heap with a matrix solve and a determinant at each of the 60001 points of its grid; written
  out, it is 6 times faster (82 to 14 ms; the classical envelope of case DG at c = -5, -10, -20 from 623 to 151 ms),
  within 2e-15 of before on the grid and 1.1e-16 in the linear form.
- **Thinner rules of one evaluation of the general engine's paths.** `dist_cdf`, `dist_pdf` and `dist_quantile` (and the
  classical functions where the rule takes the general engine) take the outer hyperbola with 1.5 times the step and the
  U-shapes with 16 nodes per panel and 32 on the tails of the rays (24 and 40 before; 32 and 48 for 48 and 64 with a
  fixed start), 0.50 times the time of one evaluation (median; 0.30 to 0.87), and near the unit root with c0 < 0 the
  present step (or a finer one) with the thin inner rule, by regions of the start, the deterministic terms, c and c0
  (`DFDet.path_region`, `DFDet.PATH_RULES`; the README, "The rules of one evaluation"), measured against a reference
  with half the step and twice the nodes to within max(1e-9, twice the present rule's own error) in F and max(1e-8,
  twice its own) of the largest density in f.  The values move by up to 7.6e-10 in F and 4e-9 of the peak in f (a dense
  grid of x, 736 configurations); beyond the range measured (c > 2 with a fixed start, c > 5, c < -60 with c0 other than
  0 and c) the rule is the present one.  With a fixed start, no deterministic terms, c0 < 0 and c > -1 the outer step is
  finer than before: the present one was off by up to 0.86 in the upper tail (c = 0.5, g0 = 1, c0 = -20), now within
  7e-12 of the classical engine, at 2 to 11 times the cost.  New keyword `rule` (:auto; :present the rule of before,
  also taken by `verified = true`; :thin, :inner, :outer, :fine, :finestep); `hfac` is `nothing` (by the rule) unless
  given.
- **Thinner rules of one evaluation of the classical contour integral** (a fixed start in cases DU, DT;
  `DFExact.ctr_rule`): 32 nodes per panel and ray of the U-shapes for 64 and 1.5 times the outer step near the unit root
  (0.42 times the time, median), 32 nodes on the present step above the unit root (0.59 times), 64 nodes on the longer
  step with c0 > 0 below c = -2.5 and below c = -10, the present rule where |c g0| > 20; within 6.2e-11 of the checked
  computation in F on a dense grid of x (129 configurations), every configuration within max(1e-9, twice the present
  rule's own error) in F and max(1e-8, twice its own) of the peak in f. `tr_contour` takes the keyword `rule` (:auto,
  :present); `verified = true` is unchanged.
- **Thinner rules of one evaluation of the classical conditional integral** (`DFExact.cond_rule`): 48 nodes on the path
  of each inner inversion and of the integral over l for 96 with a stationary start for c <= -2, with a zero start in
  cases DU, DT for c >= -5 and in case DK for c <= -13.5, and 64 with a stationary start for c > -2 (0.60 times the time
  with a stationary start, 0.81 and 0.87 in cases DU, DT with a zero start; medians); every configuration of a dense
  grid of x (150: the six cases, c from 2 to -100, c0 in {2, -2, -5, c}) within the criterion against the rule with 192
  nodes and the outer tolerance 1e-14. A fixed start keeps 96 nodes. The options Nv, Nl of `tr_limdist` override the
  rule; `verified = true` is unchanged.
- **The choice of engine re-derived** (`autoengine`, November 26, 2026): after the thinner rules of one evaluation, which
  halved the time of the general engine's paths, from interleaved timings of the two engines in each cell (two runs on
  mains power; a cell moved where the other choice was at least 1.3 times faster in both) and checks of the new choice's
  one evaluation against the other engine's checked computation from the 0.01% to the 99.99% point over the cell's
  region (within 1e-7). The t-ratio takes the general engine also with a zero start and c0 > 0 at c = -100 (2.4 to 5
  times faster) and in case DT up to c = 2 (3.6 to 7 times); with c0 < 0 in case DK for -5 < c <= 2 (5.6 to 28 times)
  and in case DT for -50 <= c <= -10 (1.3 to 2.7 times); at c0 = 0 above the unit root in case DU for 0 < c <= 1.5 and in
  case DT for 0 < c <= 2, by its paths (1.6 to 2.3 times); with a fixed start in case DK also where |g0| <= 1.5 with
  |c g0| <= 50 and c >= -100 (1.4 to 6 times; the rule now takes the absolute value of g0, which the law depends on). The
  quantiles at c0 = 0 take the general engine's search in case DT up to c = 2 and in case DU for 0 <= c <= 1.5 (2.3 to
  2.5 times) and in cases SU, ST for c <= -0.5 (1.3 to 1.7 times). The classical engine now takes the moments (`method =
  :engine`) with c0 != 0 below c = -5 with a stationary start and in case DT (1.8 to 10 times faster), the linear form of
  case DG at and below the unit root at every cbar (2 to 11.5 times) and the power envelope of case DG (4.7 to 21
  times, as the C rule). The parabola of `ltratio_region` at c0 = 0 takes the general engine at and below the unit root (2.5 to 27 times). Left
  alone, below the threshold or with gains that vary: c0 = 0 below the unit root (the general engine's line integral 1.0
  to 1.24 times faster), c0 < 0 in case DU, the quantiles in cases DK, DU below the unit root and SK. Where the rule now
  takes the other engine, values move by less than 1e-7.
- **Case DK with a fixed start and c0 < 0 near the unit root goes to the classical engine.** The rule `autoengine` took the
  general engine for the fixed start of case DK (c <= 1, (c g0)^2/2 <= 400) at every c0; with c0 < 0 near the unit root
  the outer hyperbola of the general engine does not resolve the upper tail, and its one evaluation was off by 2.7e-6 at
  the 99.99% point (c = 0.5, c0 = -5, g0 = 1), by 6.7e-6 at c = 0 with g0 = 1.5, and beyond the 99.99% point by up to
  2.9e-2 (c0 = -10), where the range check also refused values of 1.23 (`ltratio_cdf(45.11, "DK", 0.5; c0 = -10, g0 =
  1)` raised an error).  These points (c0 < 0, c > -1) now take the classical engine, whose line integral agrees with its
  checked computation and with the conditional integral to 1e-12 there.  The general engine itself takes a finer outer
  step there (see the rules of one evaluation above).
- **The fixed start of cases DU, DT far from the unit root goes to the general engine** (`autoengine`): with c0 > 0
  below c = -20 (below c = -10 where |c g0| > 20) and with any c0 below c = -20 where |c g0| > 60.  The classical
  contour integral's one evaluation was off there, in the density by up to 5e-6 of the peak (case DU, c = -30, g0 =
  0.5, c0 = 2), 4.2e-3 (c = -75, c0 = 5) and 2.2e-2 (g0 = 1.5, c = -60, c0 = 5), in the distribution function by up to
  3.9e-5 (case DU, g0 = 1.5, c = -60, c0 = -2) and 6.3e-6 (g0 = 0.9, c = -100); its checked computation by up to 8.4e-6
  of the peak in the density.  The general engine's density there is the derivative of the distribution function on
  which the two engines agree (to 1e-10 of the peak), at 0.23 to 0.9 times the time down to c = -45 and up to 5 times
  below c = -75.  The classical engine warns of the brittle one evaluation where |c g0| > 60 below c = -20 too.
- **The coefficient statistic's engine.** `coef_cdf` and `coef_icdf` evaluate the t-ratio's distribution function at
  x = 0 with the null value c0 + y, one point per call, where the rule of the t-ratio (measured with five points) took
  the general engine for c0 + y > 0. At x = 0 with a zero start (cases DK, DU, DT, -100 < c <= 1) the rule now takes the
  classical line integral for c0 + y > 0 (2 to 12 times faster there) and the general engine for c0 + y < 0 in case DK
  with c > -5 (1.4 to 2.7 times faster); elsewhere the rule of the t-ratio. The values move within the differences of
  the two engines (within 3e-11 in these cells).
- **The classical engine's line integral with a stationary start and c0 != 0 in cases SU, ST** (`DFExact.stat_line`,
  November 27, 2026): `method = :auto` of the classical engine took the conditional integral with a stationary start and
  c0 != 0 for -50 <= c < 0 (case SK for c <= -0.5), where in cases SU and ST the line integral is the faster one. From
  interleaved timings of the two representations (F and f at three points of each tail, c from -0.001 to -50, c0 of both
  signs) it now takes the line integral in cases SU and ST for c0 <= -1/2 at c >= -20 (1.45 to 10 times faster) and in
  case SU also for 1/2 <= c0 <= 10 at c >= -2 (1.5 to 9.7 times); elsewhere, and in case SK, the conditional integral, as
  before. The line integral is within 8e-12 of the general engine's checked computation there. (The default with a
  stationary start and c0 != 0 below c = -3e-3 is the general engine, whose tails below 1e-3 keep going to the
  conditional integral: `DFExact.automethod_cond`.)
- **The general engine's method `:auto` above the unit root** (`DFDet.line_auto`): the inversion on paths for 0 < c <=
  1.5 with one regressor and 0 < c <= 2 with two or more, where the outer hyperbola keeps its angle of 45 degrees and the
  paths are 1.3 to 2.3 times faster than the line integral; the line integral otherwise at c0 = 0, as before. And the line
  integral, where it covers the design, with c0 > 0 at the points x < 0 on the vertical line (`DFDet.line_vline`; the
  points x >= 0 and the quantiles keep the paths, where the line integral grows slow far out): there the paths did not
  resolve the two roots of the parabola of a point x < 0, and one evaluation was off by up to 1e-3 in the lower tail,
  below zero (refused by the range check) or NaN, with the line's warning (an intercept with a sine and a cosine at c = 5,
  c0 = 2: F(-26.7) = 1.3e-3 for 6.9e-14, the 0.01% point -35.9 for -4.76; the quadratic trend at c = 8, c0 = 2).
- **Timings re-measured for 0.5.0** (November 26, 2026, four threads, an M4 laptop on battery power): the table
  "Which engine" of the README from a new run of `dev/engine_table.jl` (`dev/engine_table.txt`; five minutes, it was
  half an hour). The general engine's paths take about half the time they took when the rule `autoengine` was set,
  so that in some cells the rule now takes the slower engine (the table says so; the rule is unchanged): the zero
  start with c0 < 0 in cases DU, DT (the general engine 1.6 to 2.2 times faster), c0 > 0 at c = -100 in case DU (4.2
  times), the fixed start of case DK at c = -20, -100 (1.35, 1.7 times), at c0 = 0 the general engine's line integral
  (1.04 to 1.23 times), and the other way round the moments with a stationary start far from the unit root, the
  moments of case DT with c0 != 0, the linear form of case DG below the unit root and the envelope of case DG at c =
  -5 to -20, where the classical engine is now 1.6 to 10 times faster. Also re-measured: the general engine's line
  integral against its paths (1.03 to 4.1 times faster below the unit root at c0 = 0, slower at c = 2 for the trends),
  the cost of `verified = true` (1 to 4.7 times the default, up to 24 where the default takes the paths), the
  duration of the tests (about five minutes). The README examples print the values of this version.
- **Documentation.** Documenter pages in `docs/` (`docs/make.jl`): the home page, installation, a guide to the case
  codes, the two engines, the choice between them, the rules of one evaluation and the devices of Bao and Kan (the
  content of the README), the statistics beyond the t-ratio, and the API reference from the docstrings; the workflow
  `.github/workflows/Documentation.yml` builds them on pushes and pull requests and deploys them from `main` and tags
  to the branch gh-pages. Docstrings that Documenter misread are repaired (text in brackets followed by parentheses
  read as a link in `Determ`, `coef_cdf`, `ltratio_bisect`), and the module docstring of `DFExact` gives the default
  number of tasks as the code sets it. The examples of the README print the values of this version (the power
  envelope at c = -7 by the single inversion, 0.4994019828155684; the others move in the last digits).
- **The two papers.** The package cites the lead paper, Bao, Broda and Kan, "Exact Limiting Distributions of Unit Root
  t-Ratios" (SSRN 7745921), the paper of the general engine and of the
  inversion formula on paths, and, for the classical engine and its representations, its companion, "Low-Rank
  Representations of the Classical Dickey-Fuller Limits, with an Extension to Predictive Regressions" (SSRN 7725619,
  the posting that carried the former title "... and Some Related Statistics"): README, docstrings, `CITATION.cff`,
  `CITATION.bib` (both entries) and `.zenodo.json`.

## 0.4.0

- The documentation and the comments refer to the representations by name (the line integral, the contour integral
  and the conditional integral representation) instead of by the paper's theorem and equation numbers. The results are
  unchanged.
- The package is now the home of the Julia engine: `src/DFExact.jl` and `src/df_series.jl` are no longer copied from the
  paper's repository (`tools/sync-engine.sh` and `UPSTREAM` are gone). The engine's checks moved here with it:
  `test/engine/quickcheck.jl` and `test/engine/test_dfexact.jl` run with `Pkg.test()` (JSON and Random are test
  dependencies), the longer checks and the writers of stored values are in `dev/`. The engine and the results are
  unchanged.
- IntelVectorMath is a weak dependency (`[weakdeps]`, compat 0.5): its use, on x86-64 Linux and Windows, is in the
  package extension `DFLimitIntelVectorMathExt`, which Julia loads when IntelVectorMath is loaded in the session; the
  engine no longer loads it from the active environment itself. Without it the values are unchanged, bit for bit.
- The tests run on GitHub Actions on every push to `main`, on tags and on pull requests (Julia 1.10 and the current
  release on Linux, the current release on macOS and Windows, and one job with IntelVectorMath), with coverage on
  Codecov; CompatHelper keeps the compatibility bounds current.

## 0.2.0

- Every value is now one evaluation by one method by default: no second evaluation, no refinement driven by an error
  estimate, no fallback to another representation and no recomputation of the tails. `:auto` takes at each point the
  fastest representation that one evaluation gives to well below 1e-5 (`DFExact.automethod`). The new keyword
  `verified = true` of `ltratio_cdf`, `ltratio_pdf`, `ltratio_icdf`, `coef_cdf` and `coef_icdf` gives the checked
  computation of before (error estimates, the agreement of two evaluations, the fallbacks and the recomputation of the
  tails), and reproduces the values of before. Where the parameters lie in a regime in which one evaluation is known to
  be brittle (with the conditional integral: a zero start with `c0 > 0` below the unit root, case DK with `c0 != 0` for
  `c > -5`, case SK for `c > -0.5`, `c < -100` with a zero start and `c < -50` with a stationary one, a fixed start below
  `c = -20` in case DK and `c = -30` in cases DU, DT; with the contour integral: `c0 > 0` for `c < -15`, `c0 < 0` for
  `c > 1`, and in case DU `c0 > 3` for `c > 1.5`) a warning names the regime, once per call (`DFExact.brittle_msg`). Away
  from these regimes the default values agree with the verified ones to well below 1e-5 (to 5e-9 at the reference
  points of the contour integral).
- A third representation, the contour integral (`method = :contour`, `DFExact.tr_contour`), for a fixed start `g0 != 0`
  in cases DU and DT: a double integral from the inversion formula of the paper on paths around the singularities of
  the moment generating function, with the integral over v in closed form, the paths in s around the roots of the determinant and a hyperbola in t, an explicit integrand
  where the line integral needs the noncentral kernel, itself an integral. `:auto` takes it there (one evaluation takes 7 to 15 ms a value on ten threads, against 26 to 360 ms for the line integral with its noncentral kernel and 0.24 to 0.80 s for the conditional integral), except for `c > 1` with `c0 < 0` and, in
  case DU, for `c > 1.5` with `c0 > 3`, where it fails and the conditional integral serves. Where the line integral was
  accurate the values change by at most 4e-13 (3.5e-10 at the corner `(c g0)^2/2 = 7200` of case DT, where the line
  integral is the less accurate); with `c0 > 0` at `c` below about -60 the line integral, which `:auto` took before, is
  wrong (`ltratio_cdf` gave values up to 1e83 there), and the values are now right.
- The moments of case DK with a fixed start (`ltratio_mom`) were NaN below `c` of about -280 (a factor of the moment
  generating function overflowed); it is now computed in a form that stays finite.
- The engine re-synced from DF-Limit (November 2026). The power envelope of the trend case,
  `power_envelope(c, "DG")`, uses the weight `a = c^2/(2 (c - 1))` of the point-optimal invariant test of Elliott,
  Rothenberg and Stock (it used `c/2`, the weight of case DK; the curve rises by at most 3e-5). With a stationary
  start the functions throw an `ArgumentError` for `c > -1e-4`, where the variance `-1/(2c)` of the start is too
  large for the quadrature. Two errors near the unit root are fixed: in case SK the distribution function by the line
  integral took fixed node layouts whose constant part is wrong for `c > -1.2` (off by 2e-8 at `c = -0.5`, 1e-4 at
  `-0.1`, the same at every `x`; the density was right), and the conditional integral cut off the mass of `V` near
  zero (the coefficient statistic of case SK was off by up to 1e-3 for `c` between -0.01 and 0).
