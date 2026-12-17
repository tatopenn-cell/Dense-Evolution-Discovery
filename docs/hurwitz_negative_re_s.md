# Fast evaluation of the Hurwitz zeta function for Re(s) < 0 in plain double precision

**Abstract.** Boost.Math's `hurwitz_zeta` (boostorg/math#1722) falls back to double-double arithmetic for Re(s) < 0, where the direct series does not converge and cancellation is severe; double-double is accurate but 20 to 40 times slower than a plain `double` evaluation. This note collects, checks, and measures six methods from the literature and from a Boost.Math pull-request discussion - a Fourier series (Hurwitz's formula), a Taylor expansion about a = 1, an asymptotic expansion in a with the error bound of Nemes, Hermite's integral (on the real axis and, found here, on a rotated contour for complex a), and the Riemann functional equation - routed by region of (s, a). Against arb at up to 300 bits of precision, the routed plain-double methods match the double-double envelope for real s and a outside a small region (a < 1, s < 0), for a = 1 with complex s, and, newly, for complex a at Re(s) < 0 outside a shrinking band past abs(Im s) = 40; they remain worse than the double-double, though substantially faster, for real s and a in that small region, and the double-double remains the only method measured to hold for complex a where the rotated integral does not reach. Nothing here is in the pull request; the code is a prototype kept in this repository.

## 1. Introduction

Boost.Math's checkout read for this work has `hurwitz_zeta(s, a)` for complex s and a with Re(a) > 0, computed by the Euler-Maclaurin formula in double-double arithmetic (`boostorg/math#1722`). Double-double gives about twice the mantissa of `double` at a cost of 20 to 40 times the time per call, and is needed because at Re(s) < 0 the Euler-Maclaurin remainder does not shrink with a plain `double` accumulator the way it does for Re(s) > 0: a direct plain-double port of the same algorithm fails the accuracy envelope on 21 % of a representative grid (Section 4). Nick Thompson, reviewing the pull request, asked on 16 December 2026 whether a plain-double method exists for Re(s) < 0 and proposed three such methods in two further comments the same day; this note checks those three against `mpmath` and against arb, measures them on the same grids used for the pull request, proposes and measures two more (an accelerated Fourier series and a rotated-contour Hermite integral), and reports where plain double now matches the double-double envelope and where it does not. Section 5 records the provenance of each proposal and what in an earlier draft of this note had to be corrected.

## 2. Methods

### 2.1. Fourier series (Hurwitz's formula)

For 0 < a <= 1 and Re w > 1 (DLMF 25.11.9, the Hurwitz formula; checked against the page, erratum of 23 August 2021 by Nemes: the condition for 0 < a < 1 is the wider Re w > 0, Re w > 1 stays required only at a = 1):

```latex
\zeta(1 - w, a) = 2\,\Gamma(w)\,(2\pi)^{-w} \sum_{n \ge 1} n^{-w} \cos\!\left(\frac{\pi w}{2} - 2\pi n a\right)
```

With w = 1 - s it is a series for Re s < 0. The prototype (`hzp::fourier`) evaluates it in log form and a in (1, 32] by a recurrence shift, gated at Re s <= -1 for accuracy reasons measured in this note, well inside even the old, stricter condition above.

- Cancellation index kappa = 1 for a real (all the terms are of the order of the first one); prototype: error at most 1.2e-13 on 1,600 points per seed, 7 us per call (median 7.0 to 7.2 us in the two runs; a figure of 5.2 us suggested elsewhere for this method was not itself measured here).
- Terms needed for a relative tail bound of 1e-14 (a = 0.3, Im s = 0, bound n^(1 - Re w) / (Re w - 1) times the prefactor): Re s = -8: 47; -6: 180; -5: 674; -4: 2,510; -3: 58,536; -2: 8.6 million; -1 and -0.5: more than 10 million. So the series is useful for Re s <= -4, and the prototype uses it for Re s <= -6 (a guard on the phase, 1e3 rad, refuses part of the rest).
- N. Thompson measured the same series for s < 0 independently: as accurate (at most 4 eps kappa) but 65 terms at s about -9, 47,000 at s about -4 and millions above -3. His counts are larger at s = -4 than the ones above (47 terms at s = -8, 2,510 at s = -4, 58,536 at s = -3, for a bound of 1e-14 at a = 0.3); the difference is probably the stopping rule (his: the term below eps times the sum; here: a bound of the tail), not checked. Both agree that the series is useful only below about Re s = -4, and that the Taylor series is the better choice above.
- For Im a != 0 it diverges: the terms grow as exp(2 pi n abs(Im a)). At s = -3 + 2i, a = 0.3 + 0.2i the size of the terms n = 1, 5, 10, 20 is 4e1, 1e1, 3e2, 6e6; at Im a = 0.05 it falls to a minimum of 2.7e-2 at n = 10 and then grows (usable only as an asymptotic series cut at the smallest term, for abs(Im a) << 1).

A plain summation of the series costs O(N) raw terms and, separately, an O(N) incremental binomial-weight pairwise acceleration (an Euler/van Wijngaarden-type transform, computed in the log domain to avoid underflow at N up to 2,400) that extends the usable range of Re s from -6 down to -1; this is the method that closes the gap between the Fourier series and the Taylor expansion of Section 2.2 for -6 <= Re s < -1.

### 2.2. Taylor expansion about a = 1, with a recurrence shift

```latex
\zeta(s, 1 + x) = \sum_{k \ge 0} \frac{(s)_k}{k!}\,(-x)^k\,\zeta(s + k), \qquad |x| \le \tfrac{1}{2}
```

With a = m + 1 + x, then zeta(s, a) = zeta(s, 1 + x) - sum_{j<m} (1 + x + j)^(-s) (or + a^(-s) for m = -1); the factor (s + k - 1) of (s)_k is paired with zeta(s + k) near the pole. It needs a complex Riemann zeta for complex s, abs(x) < 1 (so it does not cover abs(Im a) >= 1), and the shift costs one term per unit of a.

N. Thompson's own measurement (arm64, `-O2`, real s and a in (0.05, 5), 3,150 points, against the double-word result): error over (eps kappa) with a maximum of 4.4 for s in [0, 1), 10 for [-1, 0), 62 for [-5, -1), 14 for [-10, -5); 0.78 us per call against 10.8 us for the double-word `hurwitz_zeta(double, double)`. These numbers are his and were **not reproduced** here (no plain-double implementation of the function was run in Discovery).

Checked here (mpmath, `literature_check.py`):

- The formula is correct (relative difference 5e-20 at s = -0.5 + 2i, x = 0.5; 3e-26 at s = -8 + 3i).
- Real s, x = 0.5, terms for a relative 1e-16: 7 at s = -5, 12 at s = -10, 38 at s = -2.5, 48 at s = 0.5, 65 at s = 3, so "2^(-k)" is right for real s (about 53 terms for double). For complex s with abs(s) = 20 it is not: at s = -5 + 20i, x = 0.5, 30 terms give 4e-4, 60 terms 2e-13, 120 terms 6e-31, because the factor (s)_k / k! grows first.
- The cancellation index of the series itself (the sum of the absolute values of the terms over the sum, x = 0.5): 2.5 at s = -5, 145 at s = -10, 1.1 at s = -2.5 and 0.5, 20 at s = 3, and for complex s 3.5 (s = -0.5 + 2i), 22 (-8 + 3i), 60 (-5 + 20i), 1.9 (-5 + 20i with x = 0.1). This is not the condition number of the problem used in the error over (eps kappa) of N. Thompson's measurement above, so the two do not contradict each other: at s = -10 the series itself loses 2 digits, his table says 14 times the limit set by the problem.
- For s = -n the sum ends at k = n + 1: (s)_k vanishes for k > n but zeta(s + k) has the pole at k = n + 1, so that term is the finite limit of 0 times infinity (s = -3: the terms k = 0..6 are 8.3e-3, 4e-22, 4e-2, 3.2e-2, 6.4e-3, 8e-24, 8e-25; the sum to k = 4 equals zeta(-3, 1.4) to 1e-20). His loop does this (`f == 0 ? 1.0 : ...`).
- Complex a: x = a - m - 1 has abs(x) >= abs(Im a), so the series needs abs(Im a) < 1 and converges slowly near 1; the formula was checked here only for real a.

### 2.3. Asymptotic expansion for large a, with the bound of Nemes

```latex
\zeta(s, a) = a^{1-s}\left(\frac{1}{s-1} + \frac{1}{2a} + \sum_{n=1}^{N-1} \frac{B_{2n}}{(2n)!}\,(s)_{2n-1}\,a^{-2n} + R_N\right)
```

The error bound is due to G. Nemes, "Error bounds for the asymptotic expansion of the Hurwitz zeta function", [arXiv:1702.05316](https://arxiv.org/abs/1702.05316) (Proc. R. Soc. A, 2017), read in full after it was indexed for reference. Theorem 1.1/1.2 requires Re(s) > 1 - 2N for RN to be defined at all (N > (1 - s)/2); Theorem 1.3 proves that for real s and a > 0 with that condition, RN has the sign of the first neglected term and is smaller than it in absolute value - which is exactly the stopping rule used here and by N. Thompson, so it is the bound Nemes proves optimal for that case, not an untested heuristic.

N. Thompson's measurements (arm64, `-O2`, a log-uniform in (2, 1e4), 3,000 points per row, against the double-word): error over (eps kappa) with a maximum of 0.51 for s in [-12, -6), 0.82 for [-6, -1), 3.5 for [-1, 0.95), 0.32 for [1.05, 5), 0.19 for [5, 30); about 45 ns per call; not reproduced here. The bound covers the truncation, not the cancellation, so he adds the guard sum abs(terms) <= 4 abs(sum), which gives a > 0.73 abs(s) + 1 for s < 0 and a > 5 + 0.3 s for s > 0.

For real s with a large abs(s) (not tried by either side at first; the cases tried at first had abs(Re s) <= 10), the expansion cancels too, not only truncates. The loop of this function, run in mpmath, gives the smallest accepted a for s = -100.5, -40, -20.5, -12.5, -8.5, -4.5, -0.5, 2, 10, 40, 100: 73.8, 30.0, 15.8, 10.0, 7.0, 4.25, 5.25, 6.5, 10.25, 19.0, 33.5, which matches the table of N. Thompson's comment (74, 30, 16, 9.9, 7.0, 4.1, 5.0, 6.5, 10, 19, 33) and the rule 0.73 abs(s) + 1 for s < 0. The cancellation index at s = -40 is 2e31 at a = 0.5, 6e4 at a = 5, 80 at a = 10, 8 at a = 20, 4.0 at a = 30, 2.8 at a = 40. At a complex s with a small abs(Re s) (s = -3 + 40i, s = 2 + 20i, s = -5 + 20i) the index is 1 to 4 and the limit is the truncation: smallest term relative to the sum 1e-4 (a = 5) and 1e-18 (a = 10) for s = -5 + 20i; 0.5 (a = 5), 2e-7 (a = 10), 1e-32 (a = 20) for s = -3 + 40i. So the cancellation limit grows with -Re s, and for complex s the effect of a large abs(Im s) at small abs(Re s) is the truncation. It leaves uncovered a < about 0.73 abs(s) + 1 for s < 0, which is what the Taylor series of Section 2.2 has to cover (with a shift of at most that many terms).

In the Boost fork, the structural limit of the loop (capped at n <= 40 terms, matching the plain-double prototype) means Re(s) <= -79 never satisfies Nemes' own validity condition regardless of a - not a bug, the router falls through to the Taylor series there, which answers correctly (0 error against arb at s = -100, a = 50).

### 2.4. Hermite's integral (real axis), by exp-sinh quadrature

DLMF 25.11.29 (found on the page), for Re a > 0:

```latex
\zeta(s, a) = \frac{a^{-s}}{2} + \frac{a^{1-s}}{s-1} + 2\int_0^\infty \frac{\sin\!\big(s\arctan(t/a)\big)}{(a^2+t^2)^{s/2}\,\big(e^{2\pi t}-1\big)}\,dt
```

The formula is right (3e-30 against zeta at s = -5 + 28i, a = 1).

- Valid for complex a with Re a > 0. The integrand is not positive: for s = -5 + 28i the integral of the absolute value of the integrand is 8.9e9 for abs(zeta) = 3.9e3 (cancellation index of the order 2e6), and the growth is exp(pi abs(Im s) / 2) at the side of a - it, a + it. At s = 0.5 + 10i it is 5.5 for 1.5.
- For Re a -> 0+ with Im a != 0 the integrand has a branch point near the path (a - it = 0 at t = Im a): the quadrature loses its convergence. Not measured.
- Cost in the prototype: 126 to 131 us per call (median of the two runs; a figure of 172 us suggested elsewhere for this method is not a median of this implementation), 700 evaluations; at theta = 1e-12 it is used for 30 to 50 % of the points of the complex-a set, with an estimate that holds (error over estimate at most 0.04 median) but a maximum error of 1e13 where the estimate is large (they are refused).

### 2.5. Hermite's integral, on a rotated ray (complex a)

The integral of Section 2.4 cancels along the real axis like exp(pi abs(Im s) / 2). Tilting its contour to t = r exp(i phi), r >= 0, with the sign of phi opposite to the sign of Im(s), keeps the same value (Cauchy's theorem, no singularity crossed) but reduces the cancellation by 2 to 4 orders of magnitude on the points tried (checked against mpmath at 40 digits, not in the checked-in script). phi has to stay clear of the branch cuts of log(a -+ i t), which run from the branch points t = -+ i a straight away from the origin: capped at 0.9 of the angle to them (atan2(abs(Re a), abs(Im a))), the method answers correctly; without the cap, some nodes of the exp-sinh quadrature cross a cut and the function returns a confidently wrong value (kappa near 1, not a NaN). This method, and the gain it measures over Section 2.4 for complex a, were found in the course of this note, prompted by a further proposal of N. Thompson (Section 5).

On N. Thompson's own domain (Re s in [-13, 3], abs(Im s) <= 40, Re a in (0.05, 8), abs(Im a) <= 8, seed 31415, 150 points), against arb: **149 of 150 within 1e-9, 0 confidently wrong**. The one point left is at abs(Im s) near 40, the edge of what was tried, with an honestly reported kappa of 9.1e3 (no rotation angle answered better there). Code and the check: `scripts/hurwitz_zeta_plain/hermite_rotated_complex_a.py`, `hermite_rotated_complex_a_check.py`.

**In C++ (`hermite_rotated`, `hermite_best`), wired into the router's fourier_only regime.** Through the full router (`hzp::zeta`), on the same domain: 142 of 150 answered, 0 wrong, worst error 1.4e-12 (`hermite_rot_test.cpp`, `hermite_rot_domain_points.txt`). Past abs(Im s) = 40, which N. Thompson had not tried, the same domain extended to abs(Im s) in [40, 150] (seed 9001, 150 points): 79 of 150 answered, 0 wrong, worst error 4.4e-12 - degrading gradually, not failing outright or confidently wrong anywhere:

| abs(Im s) | answered |
| :--- | ---: |
| [40, 60) | 11 of 12 (92 %) |
| [60, 80) | 29 of 40 (73 %) |
| [80, 100) | 14 of 26 (54 %) |
| [100, 120) | 8 of 26 (31 %) |
| [120, 140) | 10 of 30 (33 %) |
| [140, 160) | 7 of 16 (44 %) |

`hermite_rot_beyond40_points.txt`, `hermite_rot_beyond40_result.txt`.

![The branch hzp::zeta chooses for zeta(s, a), a = 1.5 + 0.3i fixed, on a grid of Re s in [-15, 5], Im s in [-150, 150] (121 x 121), and the relative error against arb](assets/hurwitz_negative_re_s/map10_hermite_rotated.png)

*Figure 1. Left: the branch, for a = 1.5 + 0.3i fixed (euler_maclaurin covers Re s >= 0 entirely; for Re s < 0, the real-axis Hermite integral (orange) answers a diamond-shaped core around abs(Im s) <= 20 to 35, and the rotated integral (olive) extends a band on both sides of it, thinning out as abs(Im s) grows past 100, past which it is NaN (grey) again). Right: log10 of the relative error against arb where answered; no point above 2.53e-12 on this grid. Made by `hurwitz_map.cpp` (grid) and `hurwitz_map_plot.py` (the figure).*

A second candidate method for complex a, Euler-Maclaurin summation with the smallest forward sum the rule of Nemes accepts, was tried and abandoned; Section 5 reports why.

### 2.6. Riemann zeta via the functional equation (a = 1, Re s <= -1)

```latex
\zeta(s) = 2^s\,\pi^{s-1}\,\sin\!\left(\frac{\pi s}{2}\right)\,\Gamma(1-s)\,\zeta(1-s)
```

With zeta(1 - s) by the Euler-Maclaurin sum of the prototype at Re(1 - s) >= 2 (no cancellation) and the prefactor in log form (`hurwitz_zeta_riemann_fe.hpp`, `riemann_fe_port.py` for the check of the logic, `riemann_test.cpp` and `run_riemann_check.py` for the measure). It is the Fourier series of Section 2.1 for a = 1, which is why it needs no new method. Re s > -1 is left to the other branches.

Random points s = x + iy, x in [-10, -1], y in [-30, 30], 3,000 per seed (seeds 1217 and 1218), against arb at 300 bits, kappa = (abs(x) + abs(y)) abs(zeta'/zeta); full output in `results_riemann_fe.txt`:

| | functional equation (plain double) | double-word (the pull request) |
|---|---|---|
| inside 4 eps kappa | **95.6 % / 96.3 %** | 100 % |
| inside eps kappa | 48.9 % / 48.9 % | 100 % |
| error over (eps kappa): median, 99 %, max | 1.02, 7.3, 27.5 / 1.02, 6.7, 16.8 | 0.00, 0.0, 0.4 |
| largest relative error | 3.0e-14 / 2.7e-14 | 5.6e-16 / 2.0e-15 |
| time per call | **2.5 us** | 55.8 us |

By region (inside 4 eps kappa, seed 1217 / 1218): Re s in [-10, -6): 99.8 % / 99.7 %; [-6, -3): 98.2 % / 97.4 %; [-3, -1]: 84.0 % / 87.9 %; abs(Im s) > 20: 100 % / 100 %; abs(Im s) <= 5: 89.4 % / 89.6 %. The weak part is small abs(Im s) and Re s near -1, where kappa is small and the error of the log of the Gamma function and of the exponent (a few eps times the size of the exponent, 10 to 40) is a few times the limit. It is 22 times faster than the double-word, but it is not at the level of the double-word, which is within 0.4 eps kappa on these points. Plain Euler-Maclaurin was not measured on this set of points with the same metric, so no ratio between the two is given. The map of the pull request with this branch for Re s <= -1 (and the hybrid for the rest) has 43 % of the pixels above the strict envelope (kappa / 2 ulp), up to 32 times it in the left half; with the strict envelope the three methods are compared with a criterion 8 times tighter than 4 eps kappa.

![map 2, functional equation for Re s <= -1](assets/hurwitz_negative_re_s/map2_functional_equation.png)

*Figure 2. The second half of the figure (Re s > -1) is the hybrid of Section 3: the errors at Re s in [-1, 2] and abs(Im s) <= 20 are plain Euler-Maclaurin accepted by its own estimate (worst 299 times the envelope at s = -0.84 - 14.0i).*

### 2.7. The three pieces joined (real s and a)

`scripts/hurwitz_zeta_plain/hurwitz_zeta_real_pieces.hpp` joins the Taylor series of Section 2.2 and the asymptotic expansion of Section 2.3 (the functions are N. Thompson's, the routing is written here: the expansion if it answers; else the Taylor series for s < 0; else the forward sum for s >= 0; the forward sum starts at a + N = 5 + 0.3 s and grows until the expansion answers, because that threshold alone is too small: 10.25 is needed at s = 10), with the real Riemann zeta of Boost.Math. A port to Python (`real_pieces_port.py`, 600 points, truth by arb at 300 bits) gave no refused point and an error of at most 30 eps kappa (the median 0.13 for the Taylor series); the C++ was run on the ulps map of the pull request (`-DREAL_PIECES`).

| Map 1 | refused | outside the envelope (kappa / 2 ulp) | worst error |
|---|---|---|---|
| double-word (the pull request) | not recorded | 119 pixels (0.1 %) | 800 ulp |
| plain Euler-Maclaurin, three branches | 17 | 21 % | 2.5e4 ulp |
| the three pieces | 0 | **9.9 %** (11,904 of 120,000) | 3.4e4 ulp at a = 0.041, s = -2.2 (275 times the envelope at a = 0.495, s = -2.87) |

The map shows where: for s > 0 and for a above 1 every pixel is inside the envelope; the pixels outside are all at s < 0 and a below about 1, in a noisy region (a below 0.5, s from -3 to -1) and along bands that follow the curves where zeta(s, a) = 0 (for a real the Hurwitz function has real zeros in a for s < 0; the relative error grows there). This agrees with N. Thompson's own table (error over (eps kappa): median 0.17, 99 % 7.3, maximum 62 for s in [-5, -1)): a median below the limit but a tail of several times the limit, and the strict envelope of the map counts the tail. By this measure the three pieces are two times better than plain Euler-Maclaurin and about a hundred times worse than the double-word on this map.

**With 4 eps kappa and the times** (`real_test.cpp`, `run_real_check.py`, 6,000 random points of map 1 per seed, seeds 1217 and 1218, truth by arb at 300 bits, kappa as in `ulps_heatmap.hpp`; Kaggle, x86-64, g++ 13.3 `-O2 -mfma`; the double-word is `hurwitz_zeta(double, double)` of the pull request). Share of the points inside 4 eps kappa (seed 1217 / 1218) and the worst error over (eps kappa):

| Points | three pieces | plain Euler-Maclaurin (`hzp::zeta`) | double-word |
|---|---|---|---|
| all | 99.4 % / 99.2 %, worst 21.4 / 27.7 | 98.0 % / 98.4 %, worst 91.7 / 84.0 | 100 % / 100 %, worst 3.1 / 4.8 |
| s > 0 | 99.9 % / 99.7 %, worst 7.2 / 17.0 | 99.9 % / 99.8 % | 100 % |
| s < 0, a >= 1 | 100 % / 100 %, worst 2.7 / 2.0 | 93.4 % / 95.3 % | 100 % |
| s < 0, a < 1 | 95.9 % / 95.4 %, worst 21.4 / 27.7 | 90.9 % / 92.9 % | 100 % / 99.9 % |

Inside 1 eps kappa: three pieces 96.0 % / 95.6 %, plain Euler-Maclaurin 92.2 % / 92.6 %, double-word 100 %; by region the three pieces are at 99 % for s > 0, 99.6 % for s < 0 and a >= 1, 71 to 73 % for s < 0 and a < 1. The worst absolute error of the three pieces is 9.5e-12 (seed 1217) and 9.6e-13 (seed 1218), both at s < 0, a < 1. Time per call (best of 5 passes over the same points): three pieces 631 ns and 628 ns (s < 0: 850 and 816 ns; s >= 0: 564 and 563 ns); plain Euler-Maclaurin 9.4 and 10.0 us (s < 0: 35 us); double-word 21.0 and 23.6 us (s < 0: 24 us; s >= 0: 20 us), so the three pieces are about 33 to 37 times faster than the double-word on this sample (a log-uniform in [0.01, 100], s uniform in [-10, 30]; 75 % of the points have s > 0). N. Thompson's 0.78 us (arm64) is of the same order as the 0.63 us here (x86-64) on another set of points. Not measured: map 7 for the real part.

## 3. Results

| Region | Method | Result |
|---|---|---|
| s and a real, s > 0 | plain Euler-Maclaurin | at the conditioning limit (N. Thompson's data); here: Re s in [0, 2): 5.4e-14 at most (1,800 points); agrees |
| s and a real, s < 0, a above 0.73 abs(s) + 1 | asymptotic expansion, Section 2.3 | his data, and the threshold reproduced here; agrees |
| s and a real, s < 0, a below it | Taylor series, Section 2.2 | 14 to 62 times the double-word limit in his table, series cancellation 145 at s = -10; his data only |
| a real, Re s <= -6 (complex s too), a <= 32 | Fourier series, Section 2.1 | kappa 1, 7 us, 1.2e-13 here; measured here |
| a = 1, Re s <= -1, complex s (map 2) | functional equation, Section 2.6 | 96 % of 3,000 points inside 4 eps kappa, 2.5 us against 56 us for the double-word; measured: much better than the other plain methods, not equal to the double-word |
| a complex (map 3), Re s > 0 | plain Euler-Maclaurin / Hermite, Section 2.4 | Euler-Maclaurin fails (6e-3, Re s in [2, 8)); Hermite 126 to 131 us with a cancellation of exp(pi abs(Im s) / 2); measured here |
| a complex, Re s < 0 | Hermite on a rotated ray, Section 2.5 | 142 of 150 answered on N. Thompson's own domain, 0 wrong; thins out past abs(Im s) = 40; where it does not reach, the double-word is the best measured |
| map 1 (s and a real) | the three pieces joined, Section 2.7 | 9.9 % of the pixels (11,904 of 120,000) outside the envelope, worst 3.4e4 ulp (275 times the envelope); plain Euler-Maclaurin alone 21 % and 2.5e4 ulp; the double-word 0.1 % (119 pixels) and 800 ulp; not equal to the double-word |

Four maps of the pull request, drawn with the same program (`plain_ulps_heatmap.cpp` for the right-hand images; the left-hand images are those of the pull request), strict envelope (error in ulps over max(1/2, kappa/2), 1 or less is dark, the colour scale of each image is its own; read the colour bar before comparing two images):

| Map | double-word: refused / outside the envelope / worst | plain double: refused / outside / worst | hybrid (plain double where the estimate is 1e-10 or less, double-word elsewhere, guard at abs(Im s) > 20): refused / outside / worst |
|---|---|---|---|
| 1 (real) | not recorded / 119 pixels (0.1 %) / 800 ulp | 17 / 21 % / 2.5e4 ulp | 0 / 21 % / 2.5e4 ulp |
| 2 (abs zeta(s, 1)) | 0 / 18 % / 13 ulp | 888 / 42 % / 4.9e4 ulp | 0 / 36 % / 1.0e4 ulp |
| 3 (a complex) | not recorded / 755 pixels (0.6 %) / 15 ulp | 5,791 / 35 % / 7.3e4 ulp | 0 / 32 % / 3.7e4 ulp |
| 7 (large abs(s)) | not measured | 62 / 23 % / 5e178 ulp | 0 / 17 % / 8.2e3 ulp |

- The hybrid of the maps uses the default tolerance of the function (1e-10), not the threshold of 1e-12 of the routing on the 4,200 points; the share outside the envelope is probably this tolerance (the cause was **not tested**; the run with 1e-12 has not been made).
- On the 4,200 points with a threshold of 1e-12 the hybrid answers 99.6 to 99.8 % with a maximum error of 1.1e-12, against 93 to 94 % and 7.5e-12 of the double-word: the two comparisons measure two things (the tolerance of the answer and the envelope of the conditioning) and do not contradict each other.
- The error of the plain double for a complex and Re s > 0 (6e-3 at most, Re s in [2, 8), 1,800 points, Im s up to 30) is the one of plain Euler-Maclaurin alone, a complex; for a real the same test has a maximum of 5.4e-14 there. For Re s > 0 and a real the data agree with the function being well inside the conditioning limit without double-word; for a complex they do not.
- The double-word is not inaccurate for Re s < 0 on these maps (map 2, left): the double-word pixels above the envelope are at Re s > 3 and at most 1.8 times it, that is, rounding noise a little above the floor of half an ulp of the envelope; for Re s < 3 the double-word map is dark (inside the envelope) except near the trivial zero s = -10. The errors of the plain double and of the hybrid are at Re s < 2 (up to 127 times the envelope, for Re s in [-8, 1] and abs(Im s) <= 20).

**Map 1** (zeta(s, a), real s and a). Left: double-word. Right: the three pieces of Section 2.7.

| double-word | three pieces (N. Thompson) |
|---|---|
| ![map 1, double-word](assets/hurwitz_negative_re_s/map1_double_word.png) | ![map 1, three pieces](assets/hurwitz_negative_re_s/map1_three_pieces.png) |

Plain Euler-Maclaurin on the same map (21 % outside):

![map 1, plain double](assets/hurwitz_negative_re_s/map1_plain.png)

**Map 2** (abs zeta(s, 1), complex s). Left: double-word, almost everything inside the envelope; the pixels above it are at Re s > 3 and at most 1.77 times the envelope. Right: the hybrid (plain double where the estimate is at most 1e-10, guard at abs(Im s) > 20, the double-word elsewhere): the errors are at Re s in [-8, 1], abs(Im s) <= 20, where the guard does not apply.

| double-word | hybrid, guard at 20 |
|---|---|
| ![map 2, double-word](assets/hurwitz_negative_re_s/map2_double_word.png) | ![map 2, hybrid](assets/hurwitz_negative_re_s/map2_hybrid.png) |

Plain double alone: ![map 2, plain double](assets/hurwitz_negative_re_s/map2_plain.png)

**Map 3** (abs zeta(s, a) with a = 0.3125 + 0.8125i, over the same rectangle of s as map 2).

| double-word | hybrid, guard at 20 |
|---|---|
| ![map 3, double-word](assets/hurwitz_negative_re_s/map3_double_word.png) | ![map 3, hybrid](assets/hurwitz_negative_re_s/map3_hybrid.png) |

Plain double alone: ![map 3, plain double](assets/hurwitz_negative_re_s/map3_plain.png)

**Map 7** (abs zeta(s, 1), Re s in [-20, 100], Im s in [-300, 300]).

| double-word | hybrid, guard at 20 |
|---|---|
| ![map 7, double-word](assets/hurwitz_negative_re_s/map7_double_word.png) | ![map 7, hybrid](assets/hurwitz_negative_re_s/map7_hybrid.png) |

Plain double alone (5e178 ulp at the worst pixel, before the guard): ![map 7, plain double](assets/hurwitz_negative_re_s/map7_plain.png)

**Map 10** is Figure 1, in Section 2.5. Regenerated after unifying the Hermite quadrature and the O(n) Fourier acceleration in `hurwitz_zeta_plain.hpp`: the branch counts are unchanged (6,467 of 14,641 answered, same split by branch).

## 4. Discussion and limitations

For s and a real, the methods of Section 2.7 are good for s > 0 and for a above 1 (inside the envelope); for s < 0 and a below 1 they leave 10 % of map 1 outside it, so on this measure they do not remove the double-word there, though at 33 to 37 times its speed. For complex s with a = 1, the functional equation of Section 2.6 is about 96 % inside 4 eps kappa at 22 times the double-word's speed, weakest near Re s = -1 with small abs(Im s), where the rounding of the Gamma-function exponent dominates. For complex a, the rotated-ray integral of Section 2.5 answers correctly wherever it was tested but thins out past abs(Im s) = 40 and at the largest abs(Re s); where it does not reach, the double-word remains the only method measured to hold. No plain-double method was found or is proposed here for complex s together with complex a; the Taylor series of Section 2.2 needs a complex Riemann zeta and does not reach abs(Im a) >= 1, which would be the natural next gap to close.

## 5. Related work and provenance

Nick Thompson, reviewing boostorg/math#1722 on 16 December 2026, remarked that for Re(s) < 0 the function is quite inaccurate even with the double-double arithmetic and asked for a literature review; this note is that review, continued past its original scope once two further methods were found.

His first two proposals came in two comments the same day: the Taylor expansion about a = 1 with a recurrence shift ([03:30 UTC](https://github.com/boostorg/math/pull/1722#issuecomment-7758163674)), then the asymptotic expansion with the bound of Nemes, together with a third piece (a forward sum for s >= 0) and his own Fourier-series measurements ([03:54 UTC](https://github.com/boostorg/math/pull/1722#issuecomment-7758600820)). Checking those two against mpmath and against the maps is most of Sections 2.1 to 2.3 and 2.7.

Two things written in an earlier draft of this note turned out to be wrong, found and fixed the same day:

- The asymptotic expansion was first written up as not cancelling, only truncating - true for the abs(Re s) <= 10 cases tried at first, false for real s with a large abs(s) (Section 2.3 now states the cancelling case directly).
- The maps were first read as showing the double-word itself inaccurate for Re s < 0, which would have confirmed N. Thompson's original remark literally. Drawing the maps (`plain_ulps_heatmap.cpp`) showed the double-word pixels above the envelope are instead at Re s > 3, and are rounding noise just above the floor of half an ulp - not what the first reading said (Section 3 now states this directly).

With those fixed, the state of the question was: the three pieces are good for real s and a outside a region near a < 1, s < 0; for complex s they do not apply; and for complex a every plain-double method tried or analysed - the Fourier series (diverges for Im a != 0), the Taylor series (needs abs(Im a) < 1), Hermite's integral on the real axis (cancels like exp(pi abs(Im s) / 2)) - failed the envelope on the maps, leaving the double-word as the best measured there.

A further comment from N. Thompson ([14:58 UTC](https://github.com/boostorg/math/pull/1722#issuecomment-7775059004)) proposed two more ideas for complex a. The first, tilting the contour of Hermite's integral to a rotated ray, is the one that resolved most of the complex-a gap (Section 2.5); it was ported to C++ the same day and wired into the router. The second, Euler-Maclaurin with the smallest forward sum the rule of Nemes accepts at a + N, was tried on the same 150 points and abandoned: the rule is proved for real a, and extended to complex a it can accept (report a small kappa) while the true remainder stays large, because kappa measures cancellation, not the truncation that Nemes' theorem bounds only for real a. Combining the two methods by the smaller reported kappa made things worse than the rotated ray alone, for the same reason.

The Nemes paper the bound of Section 2.3 is named after, arXiv:1702.05316, was later read here in full; Section 2.3 records what that added - a precise citation for the validity condition already in use, and confirmation that the stopping rule already used is the one the paper proves optimal for real s and a, not merely an untested heuristic.

## 6. After the merge of #1722: the Taylor series on `develop`, and issue #1732 (18 December 2026)

[boostorg/math#1722](https://github.com/boostorg/math/pull/1722) was merged on 17 December at 18:09 UTC (`e0fff2644`) without double-word arithmetic. The branch of Section 2.7 had been written to go in front of the double-word path, so most of it is moot: the Euler-Maclaurin sum of the merged function is native, and its functional equation at a = 1 and a = 1/2 is there already. What is left is the Taylor series of Section 2.2, for real s < 0 and real a. It was ported to the merged header as a new branch from `develop` (`taylor_on_develop.patch`, 135 lines changed in `hurwitz_zeta.hpp` and a test of 14 values of arb): `hzg_taylor<T>` is tried first where the Euler-Maclaurin sum has a cancellation index above 4, and Hermite's integral is tried after it, and kept if it cancels less, where the Taylor series still has an index above 4. It lives inside `if constexpr (std::is_floating_point<T>::value)`, so it is only for `float`, `double` and `long double`; the multiprecision types do not enter it. Nothing was posted on GitHub and no pull request was opened.

Everything below was measured with one compiler (clang with libc++, `-O2`, x86-64 Windows with the x87 `long double`, Boost.Math of `develop` and the other headers of Boost 1.86.0), with the unmodified `develop` header and the branch compiled the same way; the files are in `scripts/hurwitz_taylor_develop/` (the points, the generators with their seeds, the drivers, the two patches and `results.txt`, which has every output quoted here).

### 6.1. Real s < 0 and real a, against arb

Two sets of 3,000 points, with references of arb at 300 bits (40 digits): s in [-13, 0) and a log-uniform in [0.05, 8] (seed 9501), and s in [-60, 0) and a log-uniform in [0.01, 300] (seed 9502).

| Type, points | Version | Answered | Median error | Worst error | Time per call, mean / median |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `double`, first set | `develop` | 2,999 | 3.3e-16 | 9.4e-13 | 45.6 / 50.4 µs |
| `double`, first set | Taylor | **3,000** | 2.2e-16 | **2.5e-13** | **20.1 / 2.8 µs** |
| `double`, second set | `develop` | 3,000 | 1.7e-15 | 1.7e-12 | 44.1 / 41.1 µs |
| `double`, second set | Taylor | 3,000 | 8.2e-16 | 1.7e-12 | **13.3 / 3.3 µs** |
| `long double`, first set | `develop` | **1,385** | 8.2e-16 | 7.9e-12 | 307.5 / 340.3 µs |
| `long double`, first set | Taylor | **3,000** | 2.1e-16 | 2.6e-13 | **129.5 / 11.7 µs** |
| `long double`, second set | `develop` | **1,499** | 1.5e-15 | 3.3e-12 | 272.2 / 305.3 µs |
| `long double`, second set | Taylor | **3,000** | 8.6e-16 | 7.6e-12 | **84.2 / 13.8 µs** |

No point is above 1e-10 in any row. The mean time of `double` is 2.3 times lower on the first set and 3.3 times lower on the second, the median 18 and 12 times, because some of the points still pay for Hermite's integral as well (a mean of 20 µs against a median of 2.8 µs says so; the share was not counted): it is tried whenever the Taylor series has an index above 4, in order not to lose accuracy where Hermite's integral is the better one. A first version without that second step had a mean of 2.5 µs and lost one point of the table of the official test in `float` (s = -0.5, a = 0.07, where Hermite's integral cancels less than the series); the version above answers the same 371 points as `develop`.

For `long double`, `develop` refuses 54 % of the first set (1,615 of 3,000), and the Taylor series answers all of it; why `develop` refuses them was not looked at, a likely reason is that the quadrature of Hermite's integral does not reach the tolerance of that type. In neither version does the type reach its 19 digits: at s = -4.988, a = 0.3071 the value is 0.00148133799889196024524 and arb has 0.00148133799889196025088, a relative error of 3.8e-18, and the median error above is 2e-16 to 8e-16, as for `double`. That was not investigated.

### 6.2. The other types, and the official tests

- **`cpp_bin_float_50`:** the 150 values of the first set are identical, digit for digit, in the two versions, and the time of the `real` domain in the performance program is within the noise (667 against 716 µs; the Taylor branch is not instantiated for that type).
- **`float`:** the table of the official test against 50 digits (`test_against_50_digits<float>`, 420 points) answers 371 points in both versions, with no point changing its state.
- **`test_hurwitz_zeta.cpp`:** the same counts and the same "Error count: 9" for `develop` and the branch, with or without the new test. The nine failures are of `develop` as well, in `test_range_cases:229` (a `long double` below the range of a `double`); they are on this platform and were not investigated.

### 6.3. The performance program of the repository

`reporting/performance/hurwitz_zeta_performance.cpp`, with a stand-in of the interface of the benchmark library written for this (`benchmark_standin/benchmark.h`: every benchmark runs for 0.2 s with no repetition, so the numbers are indicative; the file of the repository is not changed). Time per call in µs for the domain `real` (real s in [-10, 30], a log-uniform in [1e-3, 1e3]):

| Type | `develop` | Taylor | Answered |
| :--- | ---: | ---: | :--- |
| `float` | 5.57 | **3.71** | 92.2 % to 92.3 % |
| `double` | 13.7 | **6.03** | 100 % in both |
| `long double` | 87.9 | **40.4** | **91.3 % to 100 %** |
| `cpp_bin_float_50` | 667 | 716 | 100 % in both |
| `cpp_bin_float_100` | 3,471 | 3,433 | 100 % in both |

The other domains of the program (complex s or complex a, near the pole, large s and a) are within the noise of one another in the two versions: for example `double/moderate` 82.9 and 84.3 µs, `double/large_s` 128 and 131 µs; they do not use the new branch (it needs a real s and a real a).

### 6.4. The ulps heatmap, real s and a

`reporting/accuracy/hurwitz_zeta_ulps_heatmap.cpp`, mode `hurwitz_real` (`double`, 400 by 300 pixels, a in [0.01, 100] on a logarithmic axis and s in [-10, 30], the reference of 50 digits by the program):

| | `develop` | Taylor |
| :--- | ---: | ---: |
| pixels answered | 119,690 | 119,691 |
| NaN or domain error | 1 | 0 |
| worst error in ulps | 38,390 (a = 0.684, s = -6.73) | **7,929** (a = 1.496, s = -9.93) |
| worst error over the envelope | 282.5 | **55.5** |
| pixels over half an ulp | 109,869 | 108,215 |
| pixels over the envelope | 18,738 | **20,313** |

![Error in ulps, real s and a, double: develop](assets/hurwitz_taylor/hurwitz_real_ulps_develop.svg)

![Error in ulps, real s and a, double: with the Taylor series](assets/hurwitz_taylor/hurwitz_real_ulps_taylor.svg)

The worst case is 4.8 times smaller in ulps and 5.1 times smaller over the envelope, and the one pixel that `develop` refuses is answered. But 1,575 more pixels (8 %) are over the envelope of the program. A possible reason is that the Taylor series has a smaller cancellation index than Hermite's integral where it is used, and so a smaller envelope for errors of the same size; this was not checked. The count was read from the summary of the program and not looked at pixel by pixel (the envelope maps are `hurwitz_real_ulps_envelope_develop.svg` and `hurwitz_real_ulps_envelope_taylor.svg` in `docs/assets/hurwitz_taylor/`).

### 6.5. Issue #1732: the function of a real multiprecision type needs a complex header

[boostorg/math#1732](https://github.com/boostorg/math/issues/1732) (C. Kormanyos, 17 December): `boost::math::hurwitz_zeta` of a real `cpp_bin_float<110>` does not compile unless `<boost/multiprecision/complex_adaptor.hpp>` or `cpp_complex.hpp` is included. It does not compile here either, with the same error (`issue1732_reproduction.cpp`). For a type that is not `float`, `double` or `long double`, `complex_from_real_t<T>` is `boost::multiprecision::complex_result_from_scalar<T>::type`, and that trait is declared in `complex_from_real.hpp` and defined only by the complex headers of Multiprecision.

A change local to `hurwitz_zeta.hpp` (`fix_1732_on_develop.patch`; `complex_from_real.hpp` is also used by fft, padua and others, and is left alone): the complex type of the working arithmetic is chosen by substitution, as the type of that trait where it is complete (an incomplete trait is a substitution failure) and otherwise a small struct `hzg_plain_complex<T>` of the header, with the operations the function uses; it is the `hzg_complex` that was in the commit `d71f18e` of the merged branch, nine minutes before it was replaced by `complex_from_real_t`.

- the code of the issue compiles, and its value agrees with arb to the 29 digits that it prints; a compile test with only `hurwitz_zeta.hpp` and `cpp_bin_float.hpp` included fails on `develop` (5 errors) and passes (`test_sf_hurwitz_zeta_real_mp_incl.cpp`, with its line in the Jamfile);
- with `cpp_complex.hpp` included the values at 50 digits are identical to those of `develop` on 60 points (the same type is chosen as before); without it they agree with the 40-digit references of arb to 8e-31 and with the other path to 2.5e-33, inside the default tolerance of the function (half the digits);
- the official test gives the same counts and the same nine failures as `develop`.

Not tried: MSVC, where the error was reported (the detection of an incomplete type by substitution is expected to work there, and was not checked); and which type is chosen depends on whether the trait is complete where the function is instantiated, so a translation unit that includes a complex header after `hurwitz_zeta.hpp` could use the other type for an internal type. Both patches are against `e0fff2644`, were not posted, and wait for the answer of N. Thompson, who introduced `complex_from_real.hpp`.

## References

- NIST Digital Library of Mathematical Functions, §25.11 (Hurwitz zeta function). [dlmf.nist.gov/25.11](https://dlmf.nist.gov/25.11)
- G. Nemes, "Error bounds for the asymptotic expansion of the Hurwitz zeta function", Proc. R. Soc. A 473 (2017), 20170363. [arXiv:1702.05316](https://arxiv.org/abs/1702.05316)
- N. Thompson, review comments on [boostorg/math#1722](https://github.com/boostorg/math/pull/1722) (16 December 2026).
