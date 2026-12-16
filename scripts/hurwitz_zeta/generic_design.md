# Design: a type-agnostic `hurwitz_zeta` (the first version is written and tested: see section 6)

Status: design, 14 December 2026. Origin: John Maddock on boostorg/math#1716, "it would be good if we can maintain type-agnostic algorithms
(ie not tied to double or double-double)". The pull request of 15 December is the `float`/`double` code as it is, opened as a draft; this note is the
plan for the next step. No number in it is a result: the figures that follow from measurements are marked, and the constants that a new working
arithmetic needs are to be measured again, not carried over.

## 1. What depends on the type today

`hurwitz_zeta.hpp` (378 lines) uses the double-word arithmetic through about a dozen operations, all on complex numbers: `dw_cadd`, `dw_csub`,
`dw_cneg`, `dw_cmul`, `dw_cdiv`, `dw_creal` (a complex number times a real one), `dw_cabs`, `dw_cfrom` (from `std::complex<double>`),
`dw_cfinite`, `dw_clog`, `dw_cexp`, and `dw_two_sum` once. Besides those, six things are tied to the double-word precision:

| What | Where | Value now |
| :--- | :--- | :--- |
| the coefficients B_2j/(2j)! | table `hz_coef[61][2]` in hexadecimal double-word | j = 1 to 60 |
| the number of terms of the series | `jmax` | 60 |
| the stopping threshold of the series | `m <= 1e-33 |total|`, `1e-34` in `hz_phi` | about 10 u^2 |
| the estimate of the error | `2e-29 kappa + 1.2e-16` | 1,600 u_dd kappa + 0.55 eps_double |
| the refusal of a lost result | `kappa > 2^106` | every bit of the double-word lost |
| the domain | `abs(s) <= 400`, N at most 6,000, tolerance 1e-10 | chosen for double |

Everything else (the formula, the choice of N from abs(s), the split of the pole for abs(s - 1) < 0.5, the error policies) does not depend on the
type.

## 2. The layer: one algorithm, a working arithmetic

The algorithm is written once as a template on a class `Ops` that says what a working number is and how it is added, multiplied, divided,
exponentiated and logarithmed:

```cpp
// the contract of Ops (a sketch; every function is static)
struct Ops {
   using real = ...;                       // the working real number: double, double_word<double>, T
   using complex = ...;                    // a pair {real re, im}; not std::complex, so that any type with exp, log, sin, cos, atan2 works
   static constexpr int digits;            // the number of bits of the working precision (53, 106, digits of T)
   static complex from(std::complex<double> z);          // an input, exactly
   static complex add(complex, complex);   static complex sub(complex, complex);   static complex neg(complex);
   static complex mul(complex, complex);   static complex div(complex, complex);   static complex scale(complex, real);
   static complex exp(complex);            static complex log(complex);
   static double abs(complex);             // a double, the modulus (for the tests and the index kappa)
   static bool finite(complex);
   static real bernoulli_coefficient(int j);              // B_2j / (2j)!
};
```

The three working arithmetics, chosen from the result type `T` by a trait (`hurwitz_work<T>`):

| Result type | Working arithmetic | Why |
| :--- | :--- | :--- |
| `float` | `native<double>` | a double has 29 bits more than a float, and those bits pay for the cancellation |
| `double` | `double_word_ops` (the present code) | the only way to 32 digits with the hardware type |
| `long double`, `cpp_bin_float_N`, and the other types with `digits > 53` | `native<T>` | the type is already as wide as it can be; no double-word of it exists |

For the double-word arithmetic nothing changes: `double_word_ops` is the present code, with the functions of `double_word_functions.hpp`, and the existing tests
must pass on it unchanged. `native<T>` writes the same operations with `T`: the complex numbers are a pair of `T` with the formulas `exp(re)(cos im + i sin im)` and
`log(abs) + i atan2`, which need only `exp`, `log`, `sin`, `cos`, `atan2` and `hypot` of `T` (found by argument-dependent lookup, as the library does), and not
`std::complex<T>`, which does not work for every multiprecision type.

### Constants that follow the working precision

With u the unit roundoff of the working arithmetic (2^-53 for `native<double>`, about 2^-106 for the double-word, 2^-digits for `native<T>`):

- **The Bernoulli coefficients**: `native<T>` computes `bernoulli_b2n<T>(j) / factorial` (the library has them for any type, and a table that grows with the type);
  the double-word table stays, because `bernoulli_b2n<double>` is not accurate to 32 digits. A test compares the table with the library values at higher precision.
- **The number of terms** M: the first omitted term must be below `u |sum|`; the code already stops on that test, so `jmax` becomes a function of the digits
  (the terms of the series decrease like `(s + 2j)^2 / (2 pi w)^2`, which fixes the N needed for a type with many digits). The cap on N (6,000 now) grows with the digits.
- **The stopping threshold**: `10 u`, instead of the two literals.
- **The estimate**: `c u kappa + 0.55 eps_T`, with the constant c *measured again on every working arithmetic*: it is 1,600 for the double-word (the largest ratio of
  error to kappa measured on the calibration seeds was 6.1e-30, about 500 u, and the constant is about 3 times that), and nothing is known for `native<double>` or `native<T>` until they are run
  against reference values. Until then the estimate for them is a guess and must be marked as such.
- **The refusal**: `kappa > 1/u`.
- **The default tolerance**: 1e-10 for `float` and `double` (as now); for the other types `eps_T^0.6` is proposed (4e-10 for double, so it matches), to be discussed.
- **The domain**: `abs(s) <= 400` is a limit of the double range (terms up to `1e308`); for the other types the range of `T` decides, and the code tests the
  finite-ness of the terms as it does now.

### The errors and the policies

Unchanged: domain error (`Re a <= 0`, `abs(s)` beyond the domain), pole error (`s = 1`), evaluation error for the refusals, through the policies of the library. `native<T>` of a type with
no NaN (`has_quiet_NaN` false) must raise the evaluation error and return what the policy says; this has to be tested with a type of that kind.

## 3. What has to be tested, in this order

1. **The double-word path does not change**: the existing tests and the blind test (3,000 points) give the same counts and the same largest errors.
2. **`native<double>`** against the double-word results on the blind points: the error is of the order of `kappa 1e-16`, and the estimate with a calibrated c holds; the region where it
   answers is much smaller (at the tolerance 1e-10 and a constant c between 1 and 1,600, the largest kappa that is answered is between 10^3 and 10^6, to be measured), and that is the expected price.
3. **`float`** (through `native<double>`): ulps heatmap and blind points against arb.
4. **`long double`**, **`cpp_bin_float_50`** and **`cpp_bin_float_100`** against arb at 800 bits, on fewer points (the multiprecision evaluation is slow): the coefficient c calibrated on one set of seeds
   and tested on another, as for the double-word.
5. **The ulps heatmaps** for `float` and `double`, and one for `cpp_bin_float_50` at its own ulp.
6. **A type with no NaN** and a type without `fma` or `hypot` of its own, to see that the layer asks for nothing more than what the contract says.

## 4. What is not decided, or not known

- **Speed**: `native<T>` for a multiprecision type is slower than the double-word by the cost of the type; not measured. The cost of the generic layer for the double-word path (a template
  with no virtual call should cost nothing) has to be shown, not assumed.
- **Accuracy of `exp` and `log` of a multiprecision type** at the points where they matter here (exp of a large argument, log near 1): the library's functions are
  accurate to a few ulps of the type, which is the `u kappa` of the estimate, but the index kappa of the terms is computed with them; it is a measurement to make, not a given.
- **Whether `native<double>` is worth having** next to the double-word (it answers fewer points, and the result is not better than the double-word's): it exists for `float`, and might be refused
  for `double` by a policy.
- **The place of the layer**: `hurwitz_zeta.hpp` (as detail) or a header of its own; the double-word functions are already one header in `tools/`.
- **The Lerch transcendent and the polylogarithm** are not part of this: their selector uses double constants and a double-word Hasse series, and would need the same treatment after this one.

## 5. Prior art noted from the issue

Vepštas (arXiv:math/0702243) compares the Euler–Maclaurin series with a Borwein-type acceleration for the Hurwitz zeta function and finds the first "a clear performance winner",
and his Borwein-type algorithm for the polylogarithm (region abs(z^2/(z-1)) < 4) is a candidate for the polylogarithm follow-up. Coffey (J. Comput. Appl. Math. 225, 2009, doi 10.1016/j.cam.2008.07.040) was
not read (no access).

## 6. What was done (14 December 2026, evening)

The layer of section 2 is written: `scripts/hurwitz_zeta_generic/hurwitz_zeta_generic.hpp` (the algorithm once, on `hzg_double_word` and `hzg_native<T>`, with the
choice of section 2), `test_hurwitz_zeta_generic.cpp`, and two sets of reference values (`hurwitz_zeta_mp_data.ipp`, seeds 6001 and 6002, 136 points, used to
set the constant; `hurwitz_zeta_mp_data2.ipp`, seeds 6101 and 6102, 136 points, to validate it), 120 digits from arb at 800 bits, from `gen_mp_data.py`.

Measured on Kaggle, `g++ -O2` and `clang++ -O2`, C++17, both with the same figures and "No errors detected":

| Type | Working arithmetic | Set | Answered | Largest error over its estimate | Largest error over eps kappa (1 + abs(s) ln(abs(a) + terms + 1)) |
| :--- | :--- | :--- | ---: | ---: | ---: |
| `double` | double-word | the 220 + 24 points of the `double` test | all that the old test answered | within 4 eps, as before | |
| `float` | `double` | the 220 points, as float | 182 of 220 (the others are refused: results out of the range of a float, or too much cancellation) | the largest error is 0.48 eps_float | |
| `long double` | `long double` | calibration | 132 of 136 | 0.089 | 1.34 |
| `long double` | `long double` | validation | 128 of 136 | 0.110 | 1.65 |
| `cpp_bin_float_50` | itself | calibration | 132 of 136 | 0.287 | 4.31 |
| `cpp_bin_float_50` | itself | validation | 132 of 136 | 0.339 | 5.09 |
| `cpp_bin_float_100` | itself | calibration | 123 of 136 | 0.291 | 4.37 |
| `cpp_bin_float_100` | itself | validation | 115 of 136 | 0.236 | 3.54 |

The estimate of the native arithmetics, `15 eps_W kappa (1 + abs(s) ln(abs(a) + terms + 1)) + 0.55 eps_T`, held on all the answered points of both sets of every type (no error above
its estimate). The constant 15 is about 3 times the largest ratio of the calibration (4.4), and the validation, on other points, reached 5.1 at most, so the margin there is 3 and not more.
The first version of the estimate, a constant 1000 eps kappa, failed at 100 digits (error 1.26 of the estimate): the error of `exp(-s log(a + k))` grows with abs(s) ln(abs(a)), and the factor
in the estimate is what accounts for it. A result outside the range of the type (overflow, or a modulus below the smallest normal number) is refused; before that, `float` returned infinities and zeros.

What this does not show: the 3,000 points of the blind test of the double-word path were not rerun on the generic header (the table of 244 points was); there is no ulps heatmap of the generic
header; the speed of `native<T>` and the cost of the template for the double-word path are not measured; the domains are those of `gen_mp_data.py` (Moderate, Large a, Near the pole, Real a,
and Large s with Re s from -12), 136 points per set, so the refusal at large negative Re s for the multiprecision types is not covered; the Lerch and polylogarithm headers are not on the layer.

## 7. The blind test of the double-word path on the generic header, and the time per point (14 December 2026, night)

**The 3,000 points** of the blind test of the Hurwitz function (seeds 5801 to 5803, 200 points per domain and seed, arb at 800 bits), with the old header (the one of the pull request) and the generic one, compiled with
`g++ -std=c++17 -O2` and run three times each on the same machine: the same counts and the same largest errors, in every run, as the old header gave before.

| Domain | Points | Answered | NaN | Wrong | Largest error | Above 1e-15 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Moderate | 600 | 598 | 2 | **0** | 1.1e-15 | 1 |
| Large s | 600 | 410 | 190 | **0** | 3.9e-12 | 15 |
| Large a | 600 | 600 | 0 | **0** | 0 | 0 |
| Near the pole | 600 | 600 | 0 | **0** | 0 | 0 |
| Real a | 600 | 600 | 0 | **0** | 0 | 0 |

The point of each of the 3,000 evaluations is in `cpp_blind_generic_points_5801-5803.csv`. The double-word path of the generic header is the old code, and the blind test says that it behaves in the same way.

**The time per point** of the generic header, in microseconds, on the first 100 points of every domain of that test (one thread, the cloud machine; `time_generic.cpp`; the points that a type refuses are timed too, and the number of refusals is in the
second column of each cell). `float` and `long double` and `double` are repeated 20 times and averaged; the multiprecision types are run once:

| Type (working arithmetic) | Moderate | Large s | Large a | Near the pole | Real a |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `float` (`double`) | 2.6 (4 refused) | 5.7 (76) | 1.9 (39) | 2.3 (0) | 1.8 (2) |
| `double` (double-word) | 66 (1) | 657 (33) | 55 (0) | 69 (0) | 48 (0) |
| `long double` (itself) | 9.0 (7) | 23 (42) | 9.4 (0) | 4.4 (0) | 7.0 (1) |
| `cpp_bin_float_50` | 23,000 (3) | 211,000 (41) | 4,700 (0) | 8,700 (0) | 6,800 (0) |
| `cpp_bin_float_100` | 655,000 (27) | 747,000 (45) | 565,000 (4) | 605,000 (0) | 486,000 (11) |

What these numbers say and do not say: the double-word costs 5 to 15 times the native `long double` on the same points (it gives 32 digits and the `long double` 19), and more than 20 times the `float` path; the multiprecision types are
thousands of times slower (50 digits: 5 to 23 milliseconds a point; 100 digits: about half a second), which is the cost of the type and not of the algorithm. The refusals change the time: a type that refuses a point may have run the series
to the cap before refusing. The comparison of the generic header with the old one on the same points for `double` is in section 8 (it is a separate run, on 300 points per domain).

## 8. The generic header against the old one, for `double`, on the same points (14 December 2026, night)

`time_double.cpp`, compiled twice (`-DOLD_HEADER` for the header of the pull request, and without it for the generic one), `g++ -std=c++17 -O2`, the first 300 points of every domain (the draws of seeds 5801 to 5803, 100 per seed, without the
reference values), one thread, every point evaluated 10 times, the two programs run alternately 5 times on the same cloud machine; the median of the 5 runs, in microseconds per point:

| Domain | Old header | Generic header | Generic over old | Points refused (the same in both) |
| :--- | ---: | ---: | ---: | ---: |
| Moderate | 62.7 | 61.3 | 0.98 | 2 |
| Large s | 466 | 460 | 0.99 | 90 |
| Large a | 54.5 | 53.1 | 0.97 | 0 |
| Near the pole | 61.8 | 61.4 | 0.99 | 0 |
| Real a | 43.7 | 44.0 | 1.01 | 0 |

The generic header takes the same time as the old one for `double` (within 3 %, which is the spread of the runs: the maximum of the runs of the old header is up to 26 % above its median in one domain), and refuses the same points. The template layer costs nothing that this measurement can see.
This is one machine and one compiler (`g++ -O2`); clang and the optimisation levels `-O0` and `-O3` were not timed.

## 9. Overflow and underflow of the result, and the ulps heatmaps of the generic header (14 December 2026, night)

**A defect found by the heatmap of `float`.** The first heatmap of `float` (`hurwitz_real_float`) had 6,682 pixels of "mishandled out-of-range result": for a small and s between 19 and 30 the true value (about a^(-s), up to 1e60)
is beyond the range of a `float`, and the function returned NaN with an evaluation error. The convention of Boost.Math is the overflow error (an infinity with a policy that ignores it, an exception by default), and the underflow error
for a modulus below the smallest normal number (0 with a policy that ignores it). The header now does that (`status` 4 and 5 of `hzg_result`). With it, the same map has 3,298 pixels of overflow handled, 3,376 of underflow handled and none mishandled.

The heatmaps of the generic header, 120,000 pixels each, same regions and same reference as before:

| Map | Pixels above 1/2 ulp | Above the conditioning envelope | NaN where the value is finite | Mishandled | Worst error |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `double`, zeta(s, a) real | 1,233 | 64 | 1 | 0 | 351.7 ulps at a = 0.484, s = -9.93 |
| `double`, \|zeta(s, 1)\| | 31,111 | 21,947 | 0 | 0 | 7.3 ulps |
| `double`, \|zeta(s, 0.3125 + 0.8125 i)\| | 31,327 | 752 | 0 | 0 | 8.2 ulps |
| `float`, zeta(s, a) real | 1,852 | 370 | 7,309 (6.1 %) | 0 | 12.5 ulps at a = 2.43, s = -9 |

The three maps of `double` have the same numbers as those of the header of the pull request: the double-word path is unchanged. The map of `float` shows what `float` refuses: 7,309 pixels where the value is a finite `float`
and the function answers NaN, all with a between 0.01 and 2.85 and s between -9.9 and -3.7 (a strip of small a and negative s, where the cancellation index is large for the arithmetic of the `float` path). The files are in `maps/`.

Test of the five types, after the correction: "No errors detected" with `g++` and `clang++` (`-O2`); `float`: 12 points of the table overflow, 26 underflow (a policy that ignores the error gives 0), and 182 of 220 are answered with an error of at most 0.48 eps.

## 10. 200 digits, and a defect of the cap on the Bernoulli terms (15 December 2026)

Christopher Kormanyos asked on the issue that the new functions work with multiprecision types, tested up to about 30 to 200 digits. The first run at 200 digits (`cpp_bin_float<200>`, 136 new points of the seeds 6201 and 6202, arb at 1365 bits and 230 digits, `test_hurwitz_zeta_200.cpp`) answered 8 points and refused 128, every refusal a status 3 (evaluation failed) with 0 terms. The cause was in the header: the number of Euler-Maclaurin terms was `min(max_bernoulli_b2n<T>::value, 40 + digits / 2)`, and `max_bernoulli_b2n<T>::value` is the size of the table of Bernoulli numbers that Boost has precomputed (17 for this type), not a limit of `bernoulli_b2n<T>(k)`, which goes on beyond the table. The cap is now `40 + digits / 2`.

| Type | Points | Answered before | Answered now | Above the estimate | Largest error over the estimate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `cpp_bin_float_50`, calibration (seeds 6001, 6002) | 136 | 132 | 135 | 0 | 0.29 |
| `cpp_bin_float_50`, validation (6101, 6102) | 136 | 132 | 135 | 0 | 0.35 |
| `cpp_bin_float_100`, calibration | 136 | 123 | 136 | 0 | 0.29 |
| `cpp_bin_float_100`, validation | 136 | 115 | 136 | 0 | 0.34 |
| `cpp_bin_float_200`, new seeds (6201, 6202) | 136 | 8 | 136 | 0 | 0.32 |

`long double` (132 and 128 answered) and `float` are unchanged, and the whole test passes with `g++` and `clang++` (`-O2`). At 200 digits one point takes 107 ms (the time of the whole call, with the Bernoulli numbers computed on the first call). Not tested: `mpfr_float` and `gmp_float`; more than 200 digits; the points with Re s below -20 (the Large s domain was added only above -12, as for the other types).

## 11. The review of the pull request, and the corrections (15 December 2026)

A review of the code of the pull request at commit 31f664e, from the ChatGPT conversation that Nick Thompson linked in the thread of the pull request (the author of the code opened it in a browser and gave us the text; the tool that we use cannot read that page), listed five defects. The same comment asks for ulps maps of every branch, for the timings of google/benchmark and for methods that are well conditioned without double-word arithmetic. Each was reproduced on the code of the pull request, with `review_check.cpp`, before it was changed:

| Defect | Before | After |
| :--- | :--- | :--- |
| `hurwitz_zeta_near_one(eps, 1)`, eps below 1e-155 | 1.2 % off at 1e-161 with an estimate of 1.2e-16; NaN below 1e-162 | correct to eps = 1e-300 |
| `hurwitz_zeta(3, a)`, a above 1e104 | error 1.5e-9 at 1e105, 1.3e-6 at 1e106, 2e-3 at 1e107, estimate 1.2e-16; refused above 1e108 | error 0 up to a = 1e150 |
| `long double` below 1e-300, and a sum beyond the range of a double | domain error at 1e-400; NaN estimate that passed the tolerance | `zeta(2, 1e-400)` = 1e800, finite estimates; a NaN is refused |
| zeta(0, a), zeta(-2k, 1) | evaluation error | exact: 1/2 - a, and 0 (also for a = 1/2) |
| tests | at least 40 of 136 points answered | at least 126, 133 and 134; errors counted by class |

The causes, in the code: the complex division computed x^2 + y^2 of the divisor, which is subnormal for a divisor below 1e-162 (it now scales the divisor by a power of two); the integral term was `w * w^(-s)`, and w^(-s) is subnormal for a = 1e107 (it is `exp(-eps log w)/eps` now); the moduli of the native arithmetic were doubles (they are of the type T now, and the cancellation index is formed in that type); `est > tol` is false for a NaN (it is `!(est <= tol)` now).

Two defects that the review did not list were found while checking it. The estimate had ln(abs(a) + terms + 1) and not the logarithm of a small a: the error of exp(-s log a) is abs(s log a) eps, which for a = 1e-1000 is 5e-16 and the estimate did not cover it (the test of `long double` failed on it). And three of the 12 points of overflow that the `float` table showed had a value in the range of a float (4.7e31, 4e9, 6e-35): the function returned an infinity for them because of the NaN estimate; the right counts are 9 overflow, 26 underflow and 3 evaluation errors. The text of the pull request and its documentation said 12 and were corrected.

Timing after the corrections (google/benchmark, `-O3 -mfma`, the same machine type; the machine is shared and one run is up to 1.6 times faster than another, so the figures are compared through `float`): `double` is 0.89 of what it was, that is, not slower; `-mfma` gains 15 % on `double`.

Not done: the question of the review about methods that are well conditioned without double-word arithmetic. Two candidates are written in the pull request thread: the Fourier series of Hurwitz (checked with mpmath: at Re s = 12 it gives 3.5e-31 with 400 terms, and its terms are bounded by n^(-s), so it does not cancel, but it converges slowly near Re s = 0) and the integral of Hermite with a quadrature, whose integrand is not positive for complex s and has the same phase error abs(s) eps; neither was measured in double.

## 12. A method without double-word arithmetic: a prototype in plain double (15 December 2026, night)

The pull request was asked (by Nick Thompson, and Christopher Kormanyos agreed) to look for methods that are well conditioned and converge quickly instead of the double-word arithmetic. A suggestion, from an assistant, was to combine the Fourier series of Hurwitz for a real with the Hermite integral for a complex; it was checked before it was used, and part of it did not hold (see below). Everything here is in `scripts/hurwitz_zeta_plain/` and nothing of it is in the pull request.

**Checks that came first.** `fourier_check.py` (mpmath): for a real in (0, 1] the series zeta(s, a) = 2 Gamma(1 - s) (2 pi)^(s - 1) sum_n cos(pi (1 - s)/2 - 2 pi n a) / n^(1 - s) has a cancellation index of 1; 10 terms give 2e-17 at s = -15 + 3i, and 10 terms give 1.4e-15 at s = -13.4 - 1.36i, the worst pixel of the map of large abs(s), where Euler-Maclaurin has kappa = 3.8e18; at s = -5 it needs about 200 terms for 2.4e-14, and at s = -2 more than 1,000 for 4e-10. For complex a the series diverges for every Im a != 0 (it can be cut at its smallest term: 3e-21 for Im a = 0.05 at s = -15, 3.5e-12 for 0.2, 1e-6 for 0.5). The shift of a > 1 to (0, 1] has a cancellation index of 1 and costs m terms. `plain_double_by_re_s.py`: Euler-Maclaurin in plain double (compensated sums) has a maximum error of 5.4e-14 for Re s in [0, 2) and a real, but for a complex it is 1.2e-5 there, and 6e-3 for Re s in [2, 8) (5 % of the points above 1e-10), because for large Im s the terms (a + k)^(-s) grow as exp(Im s arg(a + k)) and cancel.

**The prototype** (`hurwitz_zeta_plain.hpp`, C++17, plain double, no Boost): Euler-Maclaurin with the sums of Neumaier and `w^(1-s)` computed directly (the correction of the pull request); the Fourier series for a real and Re s <= -6 (log Gamma by the recurrence and the series of Stirling, each term as exp(log Gamma(w) - w log(2 pi n) +- i z_n), a up to 32 by the recurrence); the Hermite integral in the form zeta(s, a) = a^(-s)/2 + a^(1-s)/(s-1) + (1/i) int [(a - it)^(-s) - (a + it)^(-s)] / (exp(2 pi t) - 1) dt, by an exp-sinh quadrature written in the file. The estimate of each branch is c eps kappa with c fitted on the first set of points (150 for Euler-Maclaurin, 4 (1 + log scale) for Fourier, 10 (1 + abs(s)) for Hermite) and validated on a second one. The branch is the first whose estimate is at most theta (1e-12), or else the one with the smallest estimate; refused above 1e-10.

**Results**, two sets of 4,200 points (seeds 4242 and 9001): 1,800 with a real and Re s in [-14, 8), 1,800 with a complex (Im a up to 10), 600 with a real and Re s in [-60, -5]; against arb at 800 bits; full output in `results_seed*.txt`. On their own: Euler-Maclaurin 3 us, Fourier 7 us (answered 87 % of the points where it applies: it does not converge for Re s in [-6, -2)), Hermite 126 to 131 us, the double-word `hurwitz_zeta` 37 to 39 us (the machine is shared and one run is up to 1.5 times slower than another, so only the ratios inside a run are used). No point with an estimate of 1e-8 or less has an error above 1e-9 in any branch, in both sets: the estimate held on the second set (error over estimate at most 0.53 for Fourier).

| | answered | maximum error | mean time |
| :--- | :--- | :--- | :--- |
| plain double, three branches, theta = 1e-12 (both seeds): a real | 99.9 %, 100 % | 1.3e-12, 1.2e-12 | 34.9 and 32.2 us (double-word 37.3 and 34.3) |
| a complex | 97.7 %, 97.6 % | 4.5e-12, 2.0e-12 | 95.4 and 88.6 us (double-word 48.4 and 45.9) |
| abs(s) large, Re s in [-60, -5] | 99.8 %, 99.8 % | 1.1e-13, 1.2e-13 | 17.9 and 15.2 us (double-word 77.9 and 73.1; it answers 59 % and 56 %) |
| **hybrid** (Euler-Maclaurin or Fourier when the estimate is at most 1e-12, else the double-word), all 4,200 | **99.8 %, 99.6 %** (double-word 94.0 %, 93.3 %) | **8.7e-13, 1.1e-12** (double-word 4.5e-12, 7.5e-12) | **28.4 and 23.5 us** (double-word 59.0 and 46.7) |

The hybrid uses the double-word for 34 % and 33 % of the points (22 % for a real, 53 % for a complex, almost none for abs(s) large). With theta = 1e-13 it gains nothing (63 and 53 us against 59 and 47) and for abs(s) large it answers only 64 %, so theta is a real parameter of the accuracy.

**What does not hold, and why.** (1) Plain double cannot replace the double-word where Re s is in [-10, -2] and abs(Im s) is large: the Fourier series does not converge for Re s > -6 (the terms go as n^(Re s - 1)), the Hermite integral cancels as exp(pi abs(Im s)/2) (its two parts are of the order 1e19 at Im s = 28 for a result of the order 1), and Euler-Maclaurin has a huge kappa. The ulps heatmaps of the plain function show it: map of the pull request 2 (abs zeta(s, 1)) has 888 refused pixels, 42 % above the conditioning envelope and a worst error of 4.9e4 ulps (the double-word: 0 refused, 22,000 pixels (18 %) above the envelope and 13 ulps); map 3 (complex a) 5,791 refused, 35 % above the envelope, 7.3e4 ulps (the double-word 755 pixels above the envelope, 15 ulps); map 1 (real) 17 refused, 21 % above the envelope, 2.5e4 ulps (the double-word 119 pixels, 800 ulps). (2) The result of plain double is not correctly rounded: it is 3 to 12 eps kappa, which is a few ulps where kappa is 1 and hundreds where it is large; against the envelope of `ulps_heatmap.hpp` (kappa/2 ulps), which is 8 to 16 times stricter than the 4 eps kappa used in the tables above, a large share of the pixels is out. The hybrid, whose plain branches are used where the estimate is at most 1e-12, was not drawn as a map. (3) Of the suggestion: the second control that it asked for (the internal cancellation of the quadrature) was already in the estimate; the first (a minimum step against aliasing) was not added, because no point accepted by the estimate is wrong; "a negligible Im a" does not make the Fourier series converge; and the integrand of Hermite is not positive and cancels for large Im s.

Map 7 (abs(s) large, Re s in [-20, 100], abs(Im s) up to 300) for the plain function: 62 refused pixels, 23 % above the conditioning envelope (13,616 of 59,938), and a worst error of 5e178 ulps at s = -2.82 - 299.2i, so the plain function is wrong by many orders of magnitude on some pixels that it does answer (its estimate does not catch them: the points of the test sets reach abs(Im s) = 100 only). Before any use the routing needs a rule that refuses Re s in [-6, 0] when abs(Im s) is large, and the estimate must be checked on this map.

**The guard and the hybrid on map 7** (15-16 December 2026). A priori guard in `hzp::zeta`: for Re s < 0 and abs(Im s) > 50 only the Fourier series is tried (a real, Re s <= -6) and the rest is refused; the Fourier series refuses a phase above 1e3 radians (the share of the points where it answers falls from 86 % to 77 %, the hybrid is unchanged at 99.6 % and 23 us). Map 7 with the plain function answering and the double-word `hurwitz_zeta` for what it refuses (`-DHYBRID`): no refused pixel, 17 % of the pixels (10,298 of 60,000) above the conditioning envelope, worst error 5.4e4 ulps at s = -5.33 + 48.1i (before the guard: 62 refused, 23 % above, 5e178 ulps). The error is now at most 1e-11 relative, inside the tolerance of 1e-10 but above the envelope: the points with abs(Im s) <= 50 and Re s < 0 are still accepted from the estimate of the plain branches. The test of the routing in `run_branch_check.py` simulates the choice from the per-branch results and does not call `hzp::zeta`, so it does not test this guard; map 7 does.

**Not done:** the ulps maps of the hybrid for maps 1, 2, 3 (only map 7 was drawn); a faster Hermite (126 us per point, about 700 evaluations); an acceleration of the Fourier series for Re s in [-6, -2); the C++ in the style of Boost.Math (policies, types, tests); the multiprecision types, where none of this is needed.

