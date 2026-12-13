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

`hurwitz_zeta.hpp` is the same algorithm. A double-double number is a pair of doubles `hi` and `lo` with `hi + lo` exact; the sum is the error-free `two_sum` and the product uses `std::fma` for the error of the product. The 60 coefficients B_2j/(2j)! are hexadecimal double-double constants generated by `gen_cpp_tables.py` with exact fractions. The errors follow the policies of Boost.Math: a domain error for Re a ≤ 0 and abs(s) > 400, a pole error for s = 1, and an evaluation error (NaN with a policy that does not throw) for the three cases of Step 3.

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

The first line is the point of Step 1, the second the point of Step 2 (`hurwitz_zeta_near_one` takes `eps`), and the third the real function, π²/6. The header uses `std::fma` and the error-free transformations of the double-double arithmetic, which need the IEEE 754 rounding of every operation: **it must not be compiled with `-ffast-math` or `/fp:fast`**. A contraction of a * b + c by the compiler (`-ffp-contract=fast`) is harmless because the products already use `fma`; the table below shows it.

## Results

C++ header against arb at 800 bits, 200 points for every domain and seed, seeds 5801, 5802 and 5803 (3,000 points, none dropped). A point is wrong when the value is not NaN and the relative error is above 1e-10. The domains are those of `benchmark_hurwitz.py`:

- Moderate: Re s in [-10, 30], Im s in [-30, 30], Re a in [0.05, 20], Im a in [-10, 10].
- Large s: Re s and Im s in [-100, 100], Re a log-uniform in [0.05, 50], Im a in [-10, 10].
- Large a: abs(a) log-uniform in [20, 1e5], Im a in [-100, 100], s as in Moderate.
- Near the pole: s = 1 + eps, abs(eps) log-uniform in [1e-30, 1e-2], any phase.
- Real a: a real log-uniform in [1e-3, 1e3], s in Re [-5, 15], Im [-20, 20].

| Domain | Points | Answered | NaN | Wrong | Largest error | Median error | Above 1e-15 | Time per point |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Moderate | 600 | 598 | 2 | **0** | 1.2e-15 | 0 | 1 | 0.1 ms |
| Large s | 600 | 410 | 190 | **0** | 3.4e-12 | 0 | 16 | 0.8 ms |
| Large a | 600 | 600 | 0 | **0** | 0 | 0 | 0 | 0.1 ms |
| Near the pole | 600 | 600 | 0 | **0** | 0 | 0 | 0 | 0.1 ms |
| Real a | 600 | 600 | 0 | **0** | 0 | 0 | 0 | 0.1 ms |

The table is the run with `-O2`; the run with `-O3 -march=native -ffp-contract=fast` has the same counts and the largest errors 1.4e-15 (Moderate) and 3.5e-12 (Large s). An error of 0 is the double that is nearest to the value of arb. The time is on the cloud machine, one thread, and includes the call only; the times of the two runs were 0.1 to 0.8 ms.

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

### Limits

- **Large abs(s) is NaN for about a third of the points.** In the Large s domain (abs of Re s and Im s up to 100) 190 of 600 points are NaN in C++ and 299 of 900 in Python. In the calibration run every point with Re s from -100 to -81 and abs(ζ) of 1e90 to 1e149 was a failure of the series (52 points), and the other NaN points had an estimated error that was right to reject (179 of the 247 points of that kind that the reference could evaluate had an error above 1). The function is built for the values that the double-double can hold: if the result is about 1e90, it is NaN.
- **The error at large abs(s) is not at machine precision.** 16 of the 410 answered points of Large s have an error above 1e-15, and the largest is 3.5e-12: the estimate 2e-29 `kappa` + 1.2e-16 allows that (the largest error over the estimate was 0.18 in the Python run), and a user who needs 1e-15 there has to ask for a smaller `tol`; the C++ header has `tol` = 1e-10 fixed.
- **The estimate is not a bound.** It held on all 7,008 answered points of the blind tests (Python and C++), and the constant 2e-29 was set on the calibration seeds after a first constant (1e-27) turned out to be too cautious (the largest error over `kappa` was 6.1e-30).
- **Re a > 0 and abs(s) ≤ 400 only.** For Re a ≤ 0 the formula of reflection or the shift a → a + n is not implemented, and for abs(s) > 400 the function does not try.
- **Only `float` and `double`.** The result is the double-double rounded to the type; `long double` and the multiprecision types are not supported, and the header has a `static_assert`.
- **No proof.** The formula was checked against arb on the points above and against the identities of the test; the papers of the Euler–Maclaurin formula and of the double-double arithmetic were not read for this page. The test data (244 points) come from arb at 800 bits rounded to double.
- **The local machine has no compiler.** All C++ runs are on the cloud machine (Kaggle, g++ and clang++ of its image); a Windows build with MSVC was not tried, and `/fp:fast` would break the arithmetic.
- **No pull request.** The header and the test follow the layout of Boost.Math (`test_hurwitz_zeta.cpp` with `math_unit_test.hpp`, a `qbk` page, a `compile_test`), and a local branch exists; nothing was proposed to boostorg, and the issue is not opened.
- **Time.** 0.1 ms per point in C++ (0.8 ms at large abs(s)) against 10 ms in Python (115 ms at large abs(s)).

### Files

All the files are in [scripts/hurwitz_zeta](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/tree/main/scripts/hurwitz_zeta):

- `hurwitz_zeta_dd.py`: the Python version of Steps 1 to 3 (it imports the double-double functions of `scripts/lerch_transcendent/lerch_phi.py`).
- `hurwitz_zeta.hpp`: the C++17 header of Step 4; `test_hurwitz_zeta.cpp` and `hurwitz_zeta_data.ipp`: the test and its table of arb values.
- `benchmark_hurwitz.py` and `python_blind_points_5701-5703.csv`: the Python blind test and its 4,500 points (one row per point: domain, error, estimate, `kappa`, terms, s, a, eps).
- `gen_cpp_blind.py`, `cpp_blind.cpp` and `cpp_blind_points_5801-5803.csv`: the 3,000 points of the C++ blind test (s, offset, a, relative error; `nan` where the function answers NaN).
- `gen_cpp_tables.py`: writes the hexadecimal coefficients B_2j/(2j)! and the reference table of the test from exact fractions and arb.

The Python blind test is `python benchmark_hurwitz.py --seeds 5701,5702,5703` (it needs `python-flint`); the C++ test is `g++ -std=c++17 -O2 -I<boost> test_hurwitz_zeta.cpp`.
