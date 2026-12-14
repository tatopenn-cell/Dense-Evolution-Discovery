# Draft of the pull request to Boost.Math (not opened; to be opened from the fork after the issue boostorg/math#1716)

**Title:** Add the Hurwitz zeta function for complex arguments, and the double-word functions it needs

**Body:**

Follow-up of #1716 (the zeta item of #303). The branch has two commits, in this order:

1. `boost/math/tools/double_word_functions.hpp`: `exp`, `log`, `sincos` and `atan2` of a double-word number, and the complex log and exp, on top of `double_word_arithmetic` and `two_product` of `compensated_arithmetic.hpp` (nothing is implemented twice). The types carry no checks; the functions handle zeros, NaN, infinities, overflow, underflow and subnormal numbers, and `test_double_word_functions.cpp` has a case for each, with tables at 60 digits. Measured: `exp` 7e-30 relative, `log` 2.2e-30 relative (also near 1), `sin`/`cos` 1.6e-29 absolute for abs(x) <= 1000, `atan2` 1e-31 absolute.
2. `boost/math/special_functions/hurwitz_zeta.hpp`: `hurwitz_zeta(s, a)` for complex `s` and `a` with `Re a > 0` and abs(s) <= 400 (`float`/`double`, a real overload), and `hurwitz_zeta_near_one(eps, a)`; the Euler-Maclaurin formula, the regular part near `s = 1`, and an estimate of the relative error from the cancellation index (2e-29 kappa + 1.2e-16). A point whose estimate is above 1e-10 raises an evaluation error (NaN with a policy that does not throw); the other errors are a domain error (`Re a <= 0`, abs(s) > 400) and a pole error (`s = 1`). Test against 244 values at 800 bits and the identities, a page, and the ulps heatmaps (`reporting/accuracy/hurwitz_zeta_ulps_heatmap.cpp`).

Why exp and log in double-word: the sums use only `double_word_arithmetic` (2sum and 2product), but the terms (a + k)^(-s) = exp(-s log(a + k)) have in plain double a relative error of about abs(s log(a + k)) * 1e-16, which the cancellation of the terms amplifies. A Python prototype of the same algorithm with plain double terms and compensated sums gave, on 300 points of the moderate domain, a median error of 6e-15 and a maximum of 8e-4 against arb at 800 bits (`plain_double_prototype.py` in the Discovery repository); the double-word version gives the double nearest to the value on those points. If the double-word functions should not be a shared header, they can be detail functions in `hurwitz_zeta.hpp`.

Measured, against arb at 800 bits, on 3,000 points that no constant was fitted to: no answered value with an error above 1e-10 and none above its own estimate; Moderate 598 of 600 answered (largest error 1.1e-15), Large s (abs of Re s and Im s up to 100) 410 of 600 (3.9e-12; the others are NaN, nearly all with Re s < -20), the three other domains all answered, with error 0. The ulps heatmaps: on the real function 99 % of 120,000 pixels are within half an ulp; the worst error is next to a zero. The test passes with gcc and clang (`-O0` to `-O3`, with and without the contraction of a * b + c, sanitizers, C++17 and C++20).

The region that the function refuses (nearly all of Re s < -20, where the cancellation index of the sum reaches 1e30) is where the integral representation of DLMF §25.11 (the Hermite-type formula) has a small cancellation index: on the 299 refused points of the Large s sample, its index has a median of 452 and is low enough for the same rule (2e-29 kappa + 1.2e-16 <= 1e-10) at 264 of them (mpmath quadrature at 40 digits; `hermite_coverage.py`). An integral branch with exp-sinh quadrature is the planned follow-up; it is not in this pull request, and its cost in time against the sum is not measured.

Not in this pull request: the Lerch transcendent and the polylogarithm (written, with a coverage of 40 % to 93 %, see the issue).

The numbers, the ulps heatmaps, the paper and the code: https://tatopenn-cell.github.io/Dense-Evolution-Discovery/hurwitz_zeta/ and https://tatopenn-cell.github.io/Dense-Evolution-Discovery/papers/hurwitz_lerch/
