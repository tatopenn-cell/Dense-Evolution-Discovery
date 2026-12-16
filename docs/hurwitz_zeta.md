# Complex Hurwitz zeta ζ(s, a) in double-double C++17

The Hurwitz zeta function ζ(s, a) = Σ (a + k)^(-s), the sum over k ≥ 0, is the Riemann zeta function for a = 1, and it is the building block of the Lerch transcendent and of the polylogarithm (the [Lerch page](lerch_transcendent.md) takes its coefficients from it, and from arb). The checkout of Boost.Math read for this page has `zeta` for a real argument only, and the wish list of Boost.Math ([boostorg/math#303](https://github.com/boostorg/math/issues/303)) has the item "make further progress on zeta, phi and friends". This page shows `hurwitz_zeta(s, a)` for complex s and a with Re a > 0, written first in Python and then as a C++17 header with no dependency but the standard library: the Euler–Maclaurin formula in double-double arithmetic, the regular limit at the pole s = 1, and a cancellation index that turns a bad answer into NaN. Nothing was sent to Boost.Math; the files are here.

On 3,000 new points against arb at 800 bits (seeds 5801 to 5803, never used to set a constant) the C++ header gave **no wrong answer** and no answer above its own estimate: the largest relative error is 3.5e-12, at large abs(s), and 0 in three of the five domains (equal to the double rounding of the reference). The test of the header passes with 8 compiler configurations, among them `-ffp-contract=fast` and the address and undefined-behaviour sanitizers.

## Step 1: the formula

For Re a > 0 the series converges only for Re s > 1. The Euler–Maclaurin formula continues it to every s ≠ 1: with N terms summed and w = a + N,

```latex
\zeta(s, a) = \sum_{k<N} (a+k)^{-s} + \frac{w^{1-s}}{s-1} + \frac{w^{-s}}{2} + \sum_{j=1}^{M} \frac{B_{2j}}{(2j)!}\,(s)_{2j-1}\, w^{-s-2j+1} + R ,
```

where (s)_n is the rising factorial and B_2j are the Bernoulli numbers. The code takes N from abs(s) (at least 10), adds terms until the next one is below 1e-33 of the sum (at most 60), and if it does not get there it makes N larger (up to 6000). Every power is exp(-s ln(a + k)) in double-double, so `exp`, `log`, `sin` and `cos` are written for that arithmetic.

```python
from flint import acb, ctx
from hurwitz_zeta_dd import hurwitz_zeta

s, a = 0.5 + 14j, 1 + 0j
ctx.prec = 800
ref = complex(acb(s.real, s.imag).zeta(acb(a.real, a.imag)))
v, kappa, est, terms = hurwitz_zeta(s, a)
print(v, abs(v - ref) / abs(ref), kappa, est, terms)
```

```
(0.02224114260999359-0.10325812326645006j) 0.0e+00 78.3 1.2e-16 44
```

The value is the nearest double to the arb value (relative error 0). The line also gives the cancellation index `kappa` = 78.3 (the sum of the absolute values of the terms over the absolute value of the result: here the terms are almost two orders of magnitude larger than the result), the estimated relative error 1.2e-16, and the 44 terms (N plus the terms of the Bernoulli series). Because the arithmetic has about 32 digits, a `kappa` of 78 costs nothing visible in the double that is returned.

## Step 2: the pole at s = 1

Near s = 1 the term w^(1-s)/(s-1) and the rest of the sum are both large and nearly opposite, and s itself may not be representable: 1 + 1e-20 is 1 in a double. The code does two things. It takes the offset `eps` = s - 1 as an argument, so that s = 1 + eps is held exactly in double-double, and for abs(s - 1) < 0.5 it computes the regular part ζ(s, a) - 1/(s - 1), in which (w^(1-s) - 1)/(s - 1) is the Taylor series (exp(x) - 1)/x with x = -(s - 1) ln w, and adds 1/(s - 1) at the end. At s = 1 the regular part is -ψ(a), minus the digamma function. For abs(s - 1) ≥ 0.5 the pole term is kept whole: splitting it there makes the cancellation worse, not better (35 % of the points of the first domain were NaN with an always-split version).

```python
from hurwitz_zeta_dd import hurwitz_zeta, digamma

v, kappa, est, terms = hurwitz_zeta(None, 1.5 + 0j, eps=1e-20 + 0j)
print(v, kappa, terms)
print(1 + 1e-20 == 1, digamma(1.5 + 0j)[0])
```

```
(1e+20+0j) 1.0 37
True 0.03648997397857652
```

The value is 1/eps = 1e+20 to the last digit of a double (the regular part, -ψ(3/2) = -0.0364899739785765, is far below it), and equal to the arb value at 800 bits; `1 + 1e-20 == 1` is true, so s alone could not have carried it. `digamma(1.5)` is ψ(3/2), the value of -(ζ(s, a) - 1/(s - 1)) at s = 1.

## Step 3: when the answer is NaN

The function gives up in three ways. The estimated relative error is 2e-29 `kappa` + 1.2e-16: the first term is the double-double (the constant was set on the seeds 5601 to 5603, where the error over `kappa` was at most 6.1e-30) and the second the rounding of the result to a double. If the estimate is above 1e-10, or `kappa` is above 2^106 (every bit of the double-double is lost), or the series does not converge, or a value leaves the range of a double, the result is NaN.

```python
from hurwitz_zeta_dd import hurwitz_zeta

v, kappa, est, terms = hurwitz_zeta(-30 + 25j, 2 + 1j)
print(v, kappa, est)
```

```
(nan+nanj) 1.58e+19 3.2e-10
```

Here the terms are 1.6e19 times larger than the result, the estimate 3.2e-10 is above 1e-10 and the function answers nothing. This is the rule that makes the blind tables below possible: all the points that would be wrong are in the NaN column.

## Step 4: the C++17 header

`hurwitz_zeta.hpp` is the same algorithm. A double-double number is a pair of doubles `hi` and `lo` with `hi + lo` exact. The header does not carry its own copy of that arithmetic: it uses the one that Boost.Math has in `boost/math/tools/compensated_arithmetic.hpp` (the branch `develop`): `double_word<double>`, `double_word_arithmetic` for the sum, the product and the quotient, and `two_product`, which uses the `fma` where the platform has a correct one and the splitting of Veltkamp where it has not. `exp`, `log`, `sin`, `cos` and `atan2` of a double-double number, which the library does not have, are in one header of their own, `boost/math/tools/double_word_functions.hpp`, next to `compensated_arithmetic.hpp`, with the complex logarithm and exponential and a test of their own (`test_double_word_functions.cpp`); `hurwitz_zeta.hpp` includes it, so that the double-word functions exist once and any other algorithm can use them. The types carry no checks: the checks are in these functions, for zeros, NaN, infinities, overflow, underflow and subnormal numbers, and the test has a case for each. Their accuracy against 60 digits, at the points of that test, with the 8 configurations of the table below: `exp` 7e-30 relative, `log` 2.2e-30 relative (also near 1, where a first version had 2e-19), `sin` and `cos` 1.6e-29 absolute for abs(x) up to 1000, `atan2` 1.0e-31 absolute. The arithmetic is the "sloppy" one of Dekker, whose error is about u² times the operands, which is the error that the cancellation index of Step 3 counts. The 60 coefficients B_2j/(2j)! are hexadecimal double-double constants generated by `gen_cpp_tables.py` with exact fractions. The errors follow the policies of Boost.Math: a domain error for Re a ≤ 0 and abs(s) > 400, a pole error for s = 1, and an evaluation error (NaN with a policy that does not throw) for the three cases of Step 3.

```cpp
#include <complex>
#include <boost/math/special_functions/hurwitz_zeta.hpp>

using boost::math::hurwitz_zeta;
using boost::math::hurwitz_zeta_near_one;
using cd = std::complex<double>;

cd z = hurwitz_zeta(cd(0.5, 14.0), cd(1.0, 0.0));
cd p = hurwitz_zeta_near_one(cd(1e-20, 0.0), cd(1.5, 0.0));
double x = hurwitz_zeta(2.0, 1.0);
```

The first line is the point of Step 1, the second the point of Step 2 (`hurwitz_zeta_near_one` takes `eps`), and the third the real function, π²/6. The error-free transformations of the double-double arithmetic (`two_sum`, and `two_product` with the `fma`) need the IEEE 754 rounding of every operation: **the header must not be compiled with `-ffast-math` or `/fp:fast`**. A contraction of a * b + c by the compiler (`-ffp-contract=fast`) is harmless because the products already use `two_product`; the table below shows it.

## Step 5: the ulps heatmaps

Boost.Math draws the error of a function in ulps over a region with `boost/math/tools/ulps_heatmap.hpp`. `hurwitz_zeta_ulps_heatmap.cpp` makes three maps of the Hurwitz zeta function in `double`, 400 by 300 pixels, each pixel the worst of its samples (a sample at the centre and random probes between them, 120,000 pixels and 30,000 probes). The reference is the Euler–Maclaurin formula in 50 decimal digits with 70 terms summed, written in the file with Boost.Multiprecision, so that it shares the formula with the header and no arithmetic and no code; against the values of arb at 800 bits, at 25 random points with complex s and complex a, its largest relative difference is 3.3e-43. The first map is the function itself, the other two are the modulus of the complex function (the heatmap takes a real function of two variables):

- zeta(s, a) for real s in [-10, 30] and real a in [0.01, 100] (a on a logarithmic axis);
- |zeta(s, 1)| for s = x + i y, x in [-10, 30], y in [-30, 30];
- |zeta(s, a)| with a = 0.3125 + 0.8125 i, over the same rectangle of s (the real and imaginary parts of a are exact binary fractions: a reference at a decimal value, such as 0.3 and 0.8, is not the number that the double carries, and gave an error of up to 157 ulps that was the reference's).

| Map | Pixels above 1/2 ulp | Pixels above the conditioning envelope | Pixels with NaN | Worst error |
| :--- | ---: | ---: | ---: | :--- |
| zeta(s, a), real | 1,233 of 120,000 (1.0 %) | 64 | 1 | 351.7 ulps at a = 0.484, s = -9.93 |
| \|zeta(s, 1)\| | 31,111 (25.9 %) | 21,947 | 0 | 7.3 ulps at s = -9.85 + 0.1 i |
| \|zeta(s, 0.3125 + 0.8125 i)\| | 31,327 (26.1 %) | 752 | 0 | 8.2 ulps at s = -9.95 - 3.5 i |

![zeta(s, a) for real s and a: the error in ulps](assets/hurwitz_zeta/hurwitz_real_ulps.svg)

![|zeta(s, 1)|, s = x + i y: the error in ulps](assets/hurwitz_zeta/hurwitz_a1_ulps.svg)

![|zeta(s, 0.3125 + 0.8125 i)|, s = x + i y: the error in ulps](assets/hurwitz_zeta/hurwitz_a_cplx_ulps.svg)

The envelope versions of the three maps are in `assets/hurwitz_zeta/` (`*_ulps_envelope.svg`). What the maps say:

- **On the real function 99 % of the pixels are within half an ulp,** that is, the value is the double nearest to the true one. The exceptions are near the zeros of the function: the worst pixel is at s = -9.93, where zeta(-10, a) = -B₁₁(a)/11, a polynomial in a with a zero at a = 1/2, and the pixel is at a = 0.484. The error in ulps is unbounded at a zero, so the value there is a property of the map and not of the function; the conditioning envelope says the same, with only 64 pixels above it.
- **The error of the modulus is not the error of the function.** A quarter of the pixels of the two modulus maps are above half an ulp, because the modulus is taken in `double` from the two rounded parts of the result, which has an error of its own of up to about an ulp, whatever the function does. The envelope counts for a = 1 are therefore not a measure of the function either (21,947 pixels above it, with a conditioning of the modulus that is small); with a complex, where the conditioning is larger, 752 pixels are above it. The worst errors of both maps, 7.3 and 8.2 ulps, are at Re s ≈ -10, next to the trivial zero s = -10 of the Riemann zeta function, where the same remark about the zeros applies.
- **The refusals.** In the real map one pixel is NaN (the function refused it, a = 1.496, s = -9.93, where the estimated error is above 1e-10); in the two modulus maps none. As Re s goes below about -10 the function refuses more points (Step 3), and the maps stop there.
- **What the maps do not show.** They do not cover Re s below -10 or above 30, abs(Im s) above 30, a above 100, and the near-pole neighbourhood of s = 1 where the reference loses digits; the volume of the arguments (Re s, Im s, a together) is not drawn.

## Results

C++ header against arb at 800 bits, 200 points for every domain and seed, seeds 5801, 5802 and 5803 (3,000 points, none dropped). A point is wrong when the value is not NaN and the relative error is above 1e-10. The domains are those of `benchmark_hurwitz.py`:

- Moderate: Re s in [-10, 30], Im s in [-30, 30], Re a in [0.05, 20], Im a in [-10, 10].
- Large s: Re s and Im s in [-100, 100], Re a log-uniform in [0.05, 50], Im a in [-10, 10].
- Large a: abs(a) log-uniform in [20, 1e5], Im a in [-100, 100], s as in Moderate.
- Near the pole: s = 1 + eps, abs(eps) log-uniform in [1e-30, 1e-2], any phase.
- Real a: a real log-uniform in [1e-3, 1e3], s in Re [-5, 15], Im [-20, 20].

| Domain | Points | Answered | NaN | Wrong | Largest error | Median error | Above 1e-15 | Time per point |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Moderate | 600 | 598 | 2 | **0** | 1.1e-15 | 0 | 1 | 0.1 ms or less |
| Large s | 600 | 410 | 190 | **0** | 3.9e-12 | 0 | 15 | 0.3 ms |
| Large a | 600 | 600 | 0 | **0** | 0 | 0 | 0 | 0.1 ms or less |
| Near the pole | 600 | 600 | 0 | **0** | 0 | 0 | 0 | 0.1 ms or less |
| Real a | 600 | 600 | 0 | **0** | 0 | 0 | 0 | 0.1 ms or less |

The table is the run with `-O2`; the run with `-O3 -march=native -ffp-contract=fast` has the same counts and the largest errors 1.3e-15 (Moderate) and 3.9e-12 (Large s). Both runs are with the header on the arithmetic of `compensated_arithmetic.hpp`; the first version of the header, with its own copy of the arithmetic, had the same counts and the largest errors 1.2e-15 and 3.4e-12 at `-O2`. An error of 0 is the double that is nearest to the value of arb. The time is on the cloud machine, one thread, and includes the call only; the times of the runs were 0.1 ms or less, and 0.3 to 0.8 ms at large abs(s).

The Python version, 900 points per domain and seeds 5701, 5702 and 5703 (the calibration seeds were 5601 to 5603), gave the same picture:

| Domain | Points | Answered | NaN | Wrong | Above the estimate | Largest error | Largest kappa | Time per point |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Moderate | 900 | 899 | 1 | **0** | **0** | 0 | 6.3e+13 | 10 ms |
| Large s | 900 | 601 | 299 | **0** | **0** | 4.2e-12 | 4.7e+18 | 115 ms |
| Large a | 900 | 900 | 0 | **0** | **0** | 0 | 8.7e+02 | 9 ms |
| Near the pole | 900 | 900 | 0 | **0** | **0** | 0 | 1.1 | 11 ms |
| Real a | 900 | 900 | 0 | **0** | **0** | 0 | 3.1e+08 | 10 ms |

The test of the header (`test_hurwitz_zeta.cpp`: 220 points of arb, 24 points near the pole, the identities ζ(s, 1) = ζ(s), ζ(s, 1/2) = (2^s - 1) ζ(s), ζ(0, a) = 1/2 - a, ζ(-1, a) = -B_2(a)/2, ζ(2, a) - ζ(2, a + 1) = 1/a², the `float` type, and the error cases) was compiled and run with 8 configurations on the cloud machine, every one with `-Wall -Wextra -Werror`, and every one printed "No errors detected":

| Compiler | Standard | Flags | Result |
| :--- | :--- | :--- | :--- |
| g++ | C++17 | `-O0` | No errors detected |
| g++ | C++17 | `-O2` | No errors detected |
| g++ | C++20 | `-O3 -march=native` | No errors detected |
| g++ | C++17 | `-O2 -ffp-contract=off` | No errors detected |
| g++ | C++17 | `-O2 -ffp-contract=fast` | No errors detected |
| g++ | gnu++17 | `-O2 -fsanitize=undefined,address` | No errors detected |
| clang++ | C++17 | `-O2` | No errors detected |
| clang++ | C++20 | `-O1 -ffp-contract=off` | No errors detected |

The header alone (`compile_test`) compiles with C++17, and with C++14 it stops at the `#error` that asks for C++17.

## Details

### Why the powers need exp and log in double-word

The sums of the formula need only the 2sum and the 2product. The powers (a + k)^(-s) = exp(-s log(a + k)) are another matter: in plain double their relative error is about abs(s log(a + k)) times 1e-16, and the cancellation of the terms amplifies it. `plain_double_prototype.py` runs the same algorithm in Python with plain double terms (the standard `exp` and `log`) and Neumaier-compensated sums, against arb at 800 bits, on 300 points of the Moderate domain (seed 5701): the median error is 6.1e-15, the 90th percentile 1.1e-11, the maximum 8.1e-4, and 117 points are above 1e-14; the double-double version of `hurwitz_zeta_dd.py` gives the double nearest to the value on the same points (median 0, maximum 0). It is a Python prototype, not a measurement of the C++ header.

### An integral representation for the refused region

The sum of the formula is not the only way to the function: for Re a > 0 and s ≠ 1 there is a formula of Hermite type in DLMF §25.11, ζ(s, a) = a^(-s)/2 + a^(1-s)/(s-1) + 2 ∫₀^∞ sin(s arctan(t/a)) / ((a² + t²)^(s/2) (e^(2πt) - 1)) dt, with no sum of terms of alternating sign. `hermite_coverage.py` evaluates it with the quadrature of mpmath at 40 digits (a stand-in for the exp-sinh quadrature that a C++ version would use) on the 299 points of the Large s domain that the Euler–Maclaurin sum refuses in the Python blind test (seeds 5701 to 5703), and on 100 points that it answers, with the cancellation index κ_H = (|a^(-s)/2| + |a^(1-s)/(s-1)| + ∫|integrand|)/|ζ| and the value against arb at 400 bits:

| Over the 299 refused points | Value |
| :--- | ---: |
| κ_H, 10th percentile | 2.7 |
| κ_H, 25th percentile | 15 |
| κ_H, median | 452 |
| κ_H, 75th percentile | 9.2e+08 |
| κ_H, 90th percentile | 6.2e+17 |
| points with 2e-29 κ_H + 1.2e-16 ≤ 1e-10 (the rule of the sum) | 264 (88 %) |
| of these, points where the mpmath quadrature agrees with arb to 1e-10 | 254 (85 % of the refused points) |
| points where the quadrature failed | 7 |

On these points a double-double evaluation of the integral could answer up to 254 of the 299 refused points, which would take the share of answered points of the Large s domain from 601 of 900 (66.8 %) to 855 of 900 (95 %). This is a bound on what could be gained, not a result: the quadrature error is not part of the rule above (it is reported apart, at 40 digits and with a general quadrature, and the integrand oscillates for large abs(Im s)), the nodes and the number of evaluations of an exp-sinh quadrature in double-double were not written, and the cost, in time, of an integral against a sum is not measured; the points are those of the Python blind test only. The per-point table is `hermite_coverage_points.csv`.

### The integral built, in plain double, and tilted for complex a

The exp-sinh quadrature above was written, in plain `double` (not double-double, and not this pull request): `hzp::hermite` in `scripts/hurwitz_zeta_plain/hurwitz_zeta_plain.hpp`. Along the real axis the integrand cancels like exp(π abs(Im s) / 2) once a is complex, exactly the case this section's bound left open; `hzp::hermite_best` tilts the contour to t = r exp(iφ), φ opposite in sign to Im(s) and capped at 0.9 of the angle to the branch points t = ∓ia, which keeps the same integral (Cauchy's theorem) but cuts the cancellation by 2 to 4 orders of magnitude. The router (`hzp::zeta`) tries it where Re s < 0 and abs(Im s) > 20:

```cpp
#include "hurwitz_zeta_plain.hpp"
using cd = std::complex<double>;

hzp::result r = hzp::zeta(cd(-5.0, 90.0), cd(1.5, 0.3));
// r.value; r.branch is 1 euler_maclaurin, 2 fourier, 3 hermite, 4 hermite_rotated, or 0 (NaN);
// r.kappa, r.status (0 ok)
```

On N. Thompson's own domain for complex a (boostorg/math#1722, comment of 16 December 14:58 UTC: Re s in [-13, 3], abs(Im s) ≤ 40, Re a in (0.05, 8), abs(Im a) ≤ 8, 150 points), against arb: 142 answered, 0 wrong, worst error 1.4e-12. Past abs(Im s) = 40, which he had not tried, up to 150: still 79 of 150 answered, 0 wrong, degrading gradually rather than failing outright. The formula, the branch-cut cap on φ, the full tables and the branch/error map are in the note [The Hurwitz zeta function for Re s < 0](hurwitz_negative_re_s.md), section 10.

### Limits

- **Large abs(s) is NaN for about a third of the points.** In the Large s domain (abs of Re s and Im s up to 100) 190 of 600 points are NaN in C++ and 299 of 900 in Python. In the calibration run every point with Re s from -100 to -81 and abs(ζ) of 1e90 to 1e149 was a failure of the series (52 points), and the other NaN points had an estimated error that was right to reject (179 of the 247 points of that kind that the reference could evaluate had an error above 1). The function is built for the values that the double-double can hold: if the result is about 1e90, it is NaN.
- **The error at large abs(s) is not at machine precision.** 16 of the 410 answered points of Large s have an error above 1e-15, and the largest is 3.5e-12: the estimate 2e-29 `kappa` + 1.2e-16 allows that (the largest error over the estimate was 0.18 in the Python run), and a user who needs 1e-15 there has to ask for a smaller `tol`; the C++ header has `tol` = 1e-10 fixed.
- **The estimate is not a bound.** It held on all 7,008 answered points of the blind tests (Python and C++), and the constant 2e-29 was set on the calibration seeds after a first constant (1e-27) turned out to be too cautious (the largest error over `kappa` was 6.1e-30).
- **Re a > 0 and abs(s) ≤ 400 only.** For Re a ≤ 0 the formula of reflection or the shift a → a + n is not implemented, and for abs(s) > 400 the function does not try.
- **Only `float` and `double`.** The result is the double-double rounded to the type; `long double` and the multiprecision types are not supported, and the header has a `static_assert`.
- **No proof.** The formula was checked against arb on the points above and against the identities of the test; the paper of the Euler–Maclaurin formula with a remainder bound was read for [the paper](papers/hurwitz_lerch.md), and the papers of the double-double arithmetic were not read for this page. The test data (244 points) come from arb at 800 bits rounded to double.
- **The local machine has no compiler.** All C++ runs are on the cloud machine (Kaggle, g++ and clang++ of its image); a Windows build with MSVC was not tried, and `/fp:fast` would break the arithmetic.
- **In review at Boost.Math.** The header and the test follow the layout of Boost.Math (`test_hurwitz_zeta.cpp` with `math_unit_test.hpp`, a `qbk` page, a `compile_test`). The issue [boostorg/math#1716](https://github.com/boostorg/math/issues/1716) asks whether it would be taken; the maintainer asked for the library's own two-sum and two-product and for ulps heatmaps, which are now used and drawn on this page, and a pull request, [boostorg/math#1722](https://github.com/boostorg/math/pull/1722), has been opened (15 December 2026) with the type-agnostic version of the header, the heatmaps of every branch and a google/benchmark program.
- **Defects of the older header, found by a review of the pull request and fixed there.** The header of this page (`scripts/hurwitz_zeta/hurwitz_zeta.hpp`) was written before them; the corrected, type-agnostic one is `scripts/hurwitz_zeta_generic/hurwitz_zeta_generic.hpp`. In regimes that none of the samples of this page reaches it returned a wrong value with an estimate of 1e-16: `hurwitz_zeta_near_one(1e-161, 1)` was 1.2 % off (NaN below 1e-162, the square of the divisor of the complex division is subnormal), and `hurwitz_zeta(3, a)` for a = 1e105, 1e106 and 1e107 had errors of 1.5e-9, 1.3e-6 and 2e-3 (the term w^(-s) is subnormal and was multiplied by w; the function refused a above 1e108). For `long double` a below 1e-300 was a domain error and the estimate for a sum beyond the range of a double was a NaN that passed the tolerance; the estimate did not cover the logarithm of a small a; zeta(0, a) and the trivial zeros zeta(-2k, 1) were refused; three `float` points whose value is in the range of a float were returned as an overflow (9 overflow, 26 underflow and 3 evaluation errors are the right counts, and not 12 and 26). All of it is reproduced by `scripts/hurwitz_zeta_generic/review_check.cpp` and tested in the pull request (`test_hurwitz_zeta.cpp`).
- **Time.** 0.1 ms per point or less in C++ (0.3 to 0.8 ms at large abs(s)) against 10 ms in Python (115 ms at large abs(s)).

### Files

All the files are in [scripts/hurwitz_zeta](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/tree/main/scripts/hurwitz_zeta):

- `hurwitz_zeta_dd.py`: the Python version of Steps 1 to 3 (it imports the double-double functions of `scripts/lerch_transcendent/lerch_phi.py`).
- `hurwitz_zeta.hpp`: the C++17 header of Step 4 (it needs `boost/math/tools/compensated_arithmetic.hpp`, which is in the branch `develop` of Boost.Math); `double_word_functions.hpp`, `test_double_word_functions.cpp`, `double_word_functions_data.ipp` and `gen_double_word_functions_data.py` (the table, from mpmath at 60 digits), `test_double_word_functions_incl.cpp`: the double-word functions of Step 4 and their test; `hurwitz_zeta_ulps_heatmap.cpp` and `check_reference.py`: the heatmaps of Step 5 and the check of their reference against arb; `test_hurwitz_zeta.cpp` and `hurwitz_zeta_data.ipp`: the test and its table of arb values.
- `benchmark_hurwitz.py` and `python_blind_points_5701-5703.csv`: the Python blind test and its 4,500 points (one row per point: domain, error, estimate, `kappa`, terms, s, a, eps).
- `gen_cpp_blind.py`, `cpp_blind.cpp` and `cpp_blind_points_5801-5803.csv`: the 3,000 points of the C++ blind test (s, offset, a, relative error; `nan` where the function answers NaN).
- `hermite_coverage.py` and `hermite_coverage_points.csv`: the integral representation on the refused points;
- `plain_double_prototype.py`: the comparison above; `hurwitz_zeta.qbk` and `boost_pr_draft.md`: the Boost-style page of the function and the draft of the pull request (not opened).
- `gen_cpp_tables.py`: writes the hexadecimal coefficients B_2j/(2j)! and the reference table of the test from exact fractions and arb.

The Python blind test is `python benchmark_hurwitz.py --seeds 5701,5702,5703` (it needs `python-flint`); the C++ test is `g++ -std=c++17 -O2 -I<boost> test_hurwitz_zeta.cpp`.
