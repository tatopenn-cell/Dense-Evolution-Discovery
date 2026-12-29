# hyp2f1 for abs(z) >= 1.1: the 1/z transformation

For abs(z) >= 1.1 the Gauss function 2F1(a, b; c; z) of SciPy and `xsf` is computed with the 1/z transformation, and it loses every digit when a + b - c is large. This page shows why and a fix that picks between two forms of the same sum. It follows [hyp2f1 for Re(z) < 0](hyp2f1_ariadne.md), which defines the stopping rule and the double-double arithmetic used here.

![Four maps outside the circle of radius 1.1: the cancellation index of the direct and of the Euler form, the error of SciPy and the error of the method](assets/hyp2f1_ariadne_387/maps.png)

In the figure, each pixel is a value of z with abs(z) >= 1.1 for the parameters of the second example of the issue, 143,120 points in all. **Above,** the cancellation index of the two forms of Step 2: the direct one throws away up to 18 digits near the circle, the Euler one almost none. **Below,** the relative error: SciPy 1.18.1 is above 1e-10 on 28,523 points, the C++ header of Step 5 on none (at most 6.9e-13). The figure and `maps.csv` come from `python maps.py` in `scripts/hyp2f1_ariadne_387/`, with Arb as reference.

## Step 1: see the problem

Compare SciPy with a 50-digit reference at the second example of [scipy/xsf#387](https://github.com/scipy/xsf/issues/387).

```python
import mpmath as mp
from scipy.special import hyp2f1

mp.mp.dps = 50
a, b, c = 4.3, 4.4, -4.2
z = -0.9 + 0.8j
print(hyp2f1(a, b, c, z))
print(complex(mp.hyp2f1(a, b, c, z)))
```

SciPy 1.15.3 returns `-13.576531463013028-28.04831697202153j`; the true value is `-13.468832852470712-27.983525735799486j`. The relative error is 4e-3.

## Step 2: the same value from two forms

For abs(z) > 1 the 1/z transformation (DLMF 15.8.2) writes 2F1 as the sum of two series in 1/z, one started from a and one from b, each with a ratio of gamma functions in front. The Euler transformation (DLMF 15.8.1) gives the same value as (1 - z)^(c-a-b) times 2F1(c - a, c - b; c; z), and that function can be evaluated with the same 1/z transformation. The cancellation index `kappa` is the sum of the magnitudes of every term (series and prefactors) divided by the magnitude of the total.

```python
import cmath
import mpmath as mp

mp.mp.dps = 50

def inv_z(a, b, c, z, n=400):
    g1 = mp.gamma(c) * mp.gamma(b - a) / (mp.gamma(b) * mp.gamma(c - a))
    g2 = mp.gamma(c) * mp.gamma(a - b) / (mp.gamma(a) * mp.gamma(c - b))
    out = 0j
    sa = 0.0
    for g, p, q in ((g1, a, b), (g2, b, a)):
        t = s = 1 + 0j
        st = 1.0
        for k in range(n):
            t *= (p + k) * (p - c + 1 + k) / ((p - q + 1 + k) * (k + 1)) / z
            s += t
            st += abs(t)
        pre = complex(g) * cmath.exp(-p * cmath.log(-z))
        out += pre * s
        sa += abs(pre) * st
    return out, sa / abs(out)

a, b, c = 4.3, 4.4, -4.2
z = -0.9 + 0.8j
v1, k1 = inv_z(a, b, c, z)
v2, k2 = inv_z(c - a, c - b, c, z)
v2 *= cmath.exp((c - a - b) * cmath.log(1 - z))
print(v1, f"{k1:.1e}")
print(v2, f"{k2:.1e}")
```

The direct form gives `-13.498819765426504-27.997807332604104j` with `kappa` 3.5e14. The Euler form gives `-13.468832852470664-27.983525735799464j` with `kappa` 39. As noted in the issue, the terms of the direct series grow like k^(a+b-c-1) abs(z)^(-k) before they converge, so they cancel, and those of the Euler form grow much less when c - a < a and c - b < b. Here the measured `kappa` shows it. The rule: evaluate the direct form first; if `kappa` is at most 100, keep it; otherwise evaluate the Euler form and keep the one with the smaller `kappa`.

## Step 3: when both forms cancel

For `c = a + b` the factor (1 - z)^(c-a-b) is 1, so the Euler form is the same sum with a and b swapped and has the same `kappa`. For `hyp2f1(-37.25, -29.125, -66.375, 1.2 - 0.05j)`, `kappa` is 1.9e22 in both. If the chosen `kappa` is above 1e6, both forms are evaluated again entirely in double-double arithmetic: the gamma ratios, the powers of -z, the series and, for the Euler form, the parameters c - a and c - b and the factor (1 - z)^(c-a-b). The one with the smaller `kappa` is kept. Double-double has about 32 digits, so the error of a sum is about 1e-32 times its `kappa`.

## Step 4: when a - b is an integer

The two gamma ratios of Step 2 are not defined when a - b is an integer. DLMF 15.8.8 replaces the sum by a finite part plus a series with logarithms and digamma functions. The program below handles this case in both forms, with the same stopping rule and the same double-double fallback: the finite part, the series with `log(-z)`, the gamma ratios and the digamma terms are all computed in double-double. The first example of scipy/xsf#387 (a = 8.5, b = 6.5) and the three rows below go through it. In double precision only (gamma and digamma at high precision, the sums in float64) these cases lose every digit; with the sums in about 106 bits they do not.

## Step 5: the same in C++11

The same method is a header-only C++11 file with no dependency: `hyp2f1_ariadne_387.hpp`, a test `main.cpp` and the random points `points_387.csv` are in [scripts/hyp2f1_ariadne_387](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/tree/main/scripts/hyp2f1_ariadne_387). It computes the gamma ratios with `std::lgamma` and has its own digamma, so it does not need mpmath.

```bash
g++ -O2 -std=c++11 -Wall -Wextra main.cpp -o test_387
./test_387 points_387.csv
```

The test checks 6 reference cases (mpmath at 60 digits) and the NaN return for abs(z) < 1.1. The 3 cases of scipy/xsf#387 and 3 more (a - b = 1, a - b = 3, generic parameters with abs(z) = 3) pass with a relative error of 3.5e-15, 9.3e-15, 3.2e-11, 2.0e-15, 2.2e-15 and 1.9e-16. Do not use `-ffast-math`: the double-double sums need strict IEEE-754 arithmetic.

## Step 6: in the precision of the caller, without double-double

`hyp2f1_boost.hpp` uses Boost.Math and takes the precision from the type of z: `float`, `double`, `long double` or a Boost.Multiprecision complex number. Where the header of Step 5 turns to double-double, this one reports an error through the Boost policy, and the caller can ask again with more digits.

```cpp
using ariadne387::generic::hyp2f1;
std::cout << hyp2f1(4.3, 4.4, -4.2, std::complex<double>(-0.9, 0.8)) << '\n';
try { hyp2f1(-37.25, -29.125, -66.375, std::complex<double>(1.2, -0.05)); }
catch (const boost::math::evaluation_error&) { std::cout << "rejected\n"; }
using C = boost::multiprecision::cpp_complex_50;
std::cout << hyp2f1(-37.25, -29.125, -66.375, C("1.2", "-0.05")).real() << '\n';
```

With `std::cout.precision(17)` it prints `(-13.468832852470651,-27.983525735799493)`, then `rejected`, then `5.8984056227298229e-17`.

What changes with respect to Step 5:

- **Special functions** are those of Boost.Math: `lgamma` with its sign, `digamma`, and `policies::raise_evaluation_error`.
- **Thresholds** follow the epsilon of the type. A value is returned only if kappa times epsilon is at most sqrt(epsilon)/64, about 2e-10 in `double`.
- **Inside abs(z) < 1.1** it takes the series in z, in z/(z - 1) (Pfaff) or in 1 - z (DLMF 15.8.4), the one that converges fastest. Near exp(±i pi/3) none of them does: there the hypergeometric equation is stepped with Taylor series, along two different paths, and the difference of the two results enters kappa.
- **On the cut** z > 1 the value is the limit from below, the principal branch of DLMF.

Against Arb. "outer" has 1.1 <= abs(z) <= 4, "ring" 0.9 <= abs(z) <= 1.1, "cut" real z in [1.05, 4], "inner" abs(z) < 0.9, all with a, b, c in [-10, 10] (seed 2026); the last two sets are those of this page, with parameters up to 80. A value is wrong when its relative error is above 1e-3 in `float`, 1e-9 in `double`, 1e-11 in `long double` and 1e-30 with 50 digits. Each cell is wrong / rejected:

| Set | points | `float` | `double` | `long double` | 50 digits |
|---|---:|---:|---:|---:|---:|
| outer | 1000 | 0 / 101 | 0 / 0 | 0 / 0 | 0 / 0 |
| ring | 1000 | 0 / 166 | 0 / 0 | 0 / 0 | 0 / 0 |
| cut | 300 | 0 / 26 | 0 / 0 | 0 / 0 | 0 / 0 |
| inner | 300 | 0 / 38 | 0 / 0 | 0 / 0 | 0 / 0 |
| this page, abs(z) >= 1.1 | 1200 | 0 / 233 | 0 / 64 | 0 / 47 | 0 / 0 |
| this page, near the cut | 500 | 0 / 172 (and 2 errors) | 0 / 79 | 0 / 66 | 0 / 0 |

With 50 digits only the first 150 points of each set were run. In `double` no value is wrong and the points that needed double-double in Step 5 are in part rejected. The table is written by `python check_boost.py` to `check_boost.csv`; it needs `CXX` and `BOOST_ROOT`.

## Results

Cases of scipy/xsf#387 and three rows near the cut z > 1 (from a report on a different implementation, where `a - b` is an integer in all three), against mpmath at 80 digits, SciPy 1.15.3:

| Case | Arguments `(a, b, c, z)` | SciPy relative error | Method relative error | `kappa` of the chosen form | Terms | Double-double |
|---|---|---:|---:|---:|---:|:---:|
| 1 | `(8.5, 6.5, -4.25, -1+0.5j)` | 4.8e+08 | 1.1e-15 | 4.1e+01 | 1133 | no |
| 2 | `(4.3, 4.4, -4.2, -0.9+0.8j)` | 4.0e-03 | 5.8e-16 | 3.9e+01 | 1122 | no |
| 3 (`c = a + b`) | `(-37.25, -29.125, -66.375, 1.2-0.05j)` | 1.2e+06 | 2.4e-11 | 1.9e+22 | 1298 | yes |
| cut, row 1 (`a - b = 6`) | `(-24.2, -30.2, -58.3, 1.25-0.05j)` | 7.5e+00 | 1.9e-14 | 2.6e+17 | 551 | yes |
| cut, row 2 (`a - b = 1`) | `(-28.1, -29.1, -53.7, 1.9-0.09j)` | 9.4e-01 | 0 | 2.4e+14 | 280 | yes |
| cut, row 3 (`a - b = 3`) | `(-27.1, -30.1, -66.9, 1.85+0.04j)` | 1.1e+00 | 3.4e-17 | 7.8e+16 | 310 | yes |

Random points against mpmath at 80 digits (the 40-digit and 80-digit values agree to 1e-12 on every point). A point is wrong when the relative error is above 1e-10.

- Set A: 1000 points with a, b, c in [-10, 10] and 1.1 <= abs(z) <= 4 (seed 387), the family of scipy/xsf#387.
- Set C: 200 points with a, b in [-60, -5], c = a + b and 1.1 <= abs(z) <= 2 (seed 3870).
- Set R: 300 points near the cut with a, b in [-40, 10], c in [-70, 20], z = r e^(+-it), r in [1.1, 2], t in [0.001, 0.1], a - b not an integer (seed 3225, threshold 1e-6).
- Set D: 200 points of the same region with a - b an integer from -6 to 6, not 0 (seed 32250, threshold 1e-6).

| Method | Set A wrong | Set C wrong | Mean terms per point | Double-double used |
| :--- | :---: | :---: | :---: | :---: |
| Direct 1/z form with the usual stop (Python emulation) | 38 of 1000 | 56 of 200 | - | - |
| Direct or Euler form by `kappa`, window stop, double-double | **0** of 1000 | **3** of 200 | 145.0 (A), 308.3 (C) | 0 (A), 64 (C) |

Near the cut (Python):

| Method | Set R wrong | Set D wrong | Mean terms per point | Double-double used |
| :--- | :---: | :---: | :---: | :---: |
| Direct 1/z form with the usual stop (Python emulation) | 41 of 300 | 42 of 200 | - | - |
| Direct or Euler form by `kappa`, window stop, double-double | **0** of 300 | **0** of 200 | 448.9 (R), 237.7 (D) | 40 (R), 39 (D) |

The C++ version gives the same on the same points (compiled with `zig c++`, `-std=c++11 -O2`):

| | Python | C++ |
| :--- | :---: | :---: |
| Set A, usual stop wrong / method wrong | 38 / 0 | 40 / 0 |
| Set C, usual stop wrong / method wrong | 56 / 3 | 57 / 3 |
| Set R, usual stop wrong / method wrong | 41 / 0 | 41 / 0 |
| Set D, usual stop wrong / method wrong | 42 / 0 | 46 / 0 |
| Mean terms A, C, R, D | 145.0, 308.3, 448.9, 237.7 | 145.0, 308.3, 448.9, 236.7 |
| Double-double points A, C, R, D | 0, 64, 40, 39 | 0, 64, 40, 39 |
| Cut rows 1, 2, 3, relative error | 1.9e-14, 0, 3.4e-17 | 1.9e-14, 0, 3.1e-16 |

The usual stop differs by a few points, which sit near the thresholds; `std::lgamma` and the digamma of the header are not identical to those of mpmath. The header has its own double-double exponential, logarithm, sine and cosine, log Gamma (Stirling after a shift to 40, reflection for negative arguments) and digamma; each was compared with mpmath at 60 digits, with a largest relative error between 4e-30 and 1e-27.

The 3 wrong points of Set C have `kappa` between 8.9e+23 and 4.0e+28 and relative errors between 1.2e-09 and 1.6e-04, about 1e-32 times `kappa`: double-double does not have enough digits for them. Case 3 has an error of 2.4e-11 for the same reason: `kappa` is 1.9e22.

## Details

### Limits

- Step 6 takes real a, b, c and complex z. It is not a patch for Boost.Math: it was compiled only with `zig c++` on Windows against Boost 1.86, with `-std=c++11` (Boost warns that it wants C++14), no ULP plots and no timing were made.
- The index kappa of Step 6 does not see the rounding of the Gamma prefactors or of parameters such as c - a; the sets above show no wrong value, which is not a proof.
- Only abs(z) >= 1.1, where `xsf` uses the 1/z transformation. The cases abs(z) < 1.1 are not touched.
- In the double-precision path the Python program takes the gamma ratios, the logarithm of -z and the digamma functions from mpmath; the double-double path does not use mpmath. The C++ header uses `std::lgamma` and its own digamma in double precision.
- Neither version is a patch for `xsf`: inside `xsf` the gamma and digamma of the library would be used.
- The prefactors (gamma ratios, powers of -z) are computed in double precision after the mpmath value is converted. For `kappa` above 1e22 this may limit the accuracy as much as the double-double sums do; it has not been separated.
- The cases with a - b an integer (DLMF 15.8.8) are in Set D and in the three rows near the cut; only for a - b from -6 to 6.
- The sets are random: they show that the method works on these points, not on every input.
- "Direct 1/z form with the usual stop" is a Python emulation of the 1/z branch of `xsf/hyp2f1.h` (stop at the first term below 1e-15 times the sum, 3000 terms at most), not the compiled library. I have not compared it with the compiled code point by point.

### The Python program

Save as `benchmark_387.py` (needs `mpmath` and `scipy`) and run `python benchmark_387.py`. It prints the six cases of the Results section and the four sets.

```python
import cmath
import math
import random
from fractions import Fraction

import mpmath as mp
from scipy.special import hyp2f1

EPS = 1e-15
MAXIT = 3000
WINDOW = 5
TAU = 100.0
KAPPA_DD = 1e6

def two_sum(a, b):
    s = a + b
    v = s - a
    return (s, (a - (s - v)) + (b - v))

def veltkamp(a):
    c = 134217729.0 * a
    hi = c - (c - a)
    return hi, a - hi

def two_prod(a, b):
    p = a * b
    ah, al = veltkamp(a)
    bh, bl = veltkamp(b)
    return (p, ((ah * bh - p) + ah * bl + al * bh) + al * bl)

def add(x, y):
    s, e = two_sum(x[0], y[0])
    return two_sum(s, e + x[1] + y[1])

def neg(x):
    return (-x[0], -x[1])

def mul(x, y):
    p, e = two_prod(x[0], y[0])
    return two_sum(p, e + x[0] * y[1] + x[1] * y[0])

def div(x, y):
    q1 = x[0] / y[0]
    r = add(x, neg(mul((q1, 0.0), y)))
    q2 = r[0] / y[0]
    r = add(r, neg(mul((q2, 0.0), y)))
    q3 = r[0] / y[0]
    return add(two_sum(q1, q2), (q3, 0.0))

def cmul(a, b):
    return (add(mul(a[0], b[0]), neg(mul(a[1], b[1]))), add(mul(a[0], b[1]), mul(a[1], b[0])))

def cadd(a, b):
    return (add(a[0], b[0]), add(a[1], b[1]))

def cabs(a):
    return math.hypot(a[0][0], a[1][0])

LN2 = (0.6931471805599453, 2.3190468138462996e-17)
EULER_DD = (0.5772156649015329, -4.942915152430649e-18)
PI_DD = (3.141592653589793, 1.2246467991473532e-16)
HALF_PI_DD = (1.5707963267948966, 6.123233995736766e-17)
LN_PI_DD = (1.1447298858494002, 1.0265951162707826e-17)
HALF_LN_2PI_DD = (0.9189385332046728, -3.8782941580672414e-17)
ONE = (1.0, 0.0)

def exp_dd(x):
    k = round(x[0] / LN2[0])
    r = add(x, neg(mul((float(k), 0.0), LN2)))
    r = (r[0] / 64.0, r[1] / 64.0)
    term, s = (1.0, 0.0), (1.0, 0.0)
    for i in range(1, 18):
        term = div(mul(term, r), (float(i), 0.0))
        s = add(s, term)
    for _ in range(6):
        s = mul(s, s)
    return (math.ldexp(s[0], k), math.ldexp(s[1], k))

def log_dd(a):
    y = math.log(a[0])
    return add((y, 0.0), add(mul(a, exp_dd((-y, 0.0))), (-1.0, 0.0)))

def sincos_small(t):
    t2 = mul(t, t)
    s, c = t, ONE
    st, ct = t, ONE
    for i in range(1, 15):
        st = neg(div(mul(st, t2), (float(2 * i * (2 * i + 1)), 0.0)))
        ct = neg(div(mul(ct, t2), (float((2 * i - 1) * 2 * i), 0.0)))
        s, c = add(s, st), add(c, ct)
    return s, c

def sincos_arg(t):
    k = round(t[0] / HALF_PI_DD[0])
    r = add(t, neg(mul((float(k), 0.0), HALF_PI_DD)))
    s, c = sincos_small(r)
    q = k % 4
    if q == 0:
        return s, c
    if q == 1:
        return c, neg(s)
    if q == 2:
        return neg(s), neg(c)
    return neg(c), s

def arg_dd(x, y):
    t = math.atan2(y, x)
    s, c = sincos_arg((t, 0.0))
    num = add(mul((y, 0.0), c), neg(mul((x, 0.0), s)))
    den = add(mul((x, 0.0), c), mul((y, 0.0), s))
    return add((t, 0.0), div(num, den))

def log_neg_z(z):
    x, y = -z.real, -z.imag
    r2 = add(two_prod(x, x), two_prod(y, y))
    lg = log_dd(r2)
    return (lg[0] / 2.0, lg[1] / 2.0), arg_dd(x, y)

def bernoulli(nmax):
    B = [Fraction(0)] * (nmax + 1)
    B[0] = Fraction(1)
    for m in range(1, nmax + 1):
        B[m] = -sum(math.comb(m + 1, k) * B[k] for k in range(m)) / (m + 1)
    return B

def frac_dd(fr):
    hi = float(fr)
    return (hi, float(fr - Fraction(hi)))

_B = bernoulli(26)
LG_COEF = [frac_dd(_B[2 * k] / (2 * k * (2 * k - 1))) for k in range(1, 13)]
PSI_COEF = [frac_dd(_B[2 * k] / (2 * k)) for k in range(1, 13)]
SHIFT = 40.0

def is_pole(x):
    return x[0] <= 0.0 and x[1] == 0.0 and x[0] == math.floor(x[0])

def lgamma_pos(x):
    prod = ONE
    while x[0] < SHIFT:
        prod = mul(prod, x)
        x = add(x, ONE)
    xi = div(ONE, x)
    x2 = mul(xi, xi)
    lg = add(mul(add(x, (-0.5, 0.0)), log_dd(x)), neg(x))
    lg = add(lg, HALF_LN_2PI_DD)
    term = xi
    for c in LG_COEF:
        lg = add(lg, mul(c, term))
        term = mul(term, x2)
    return add(lg, neg(log_dd(prod)))

def sin_pi(x):
    fl = math.floor(x[0] / 2.0) * 2.0
    r = add(x, (-fl, 0.0))
    return sincos_arg(mul(PI_DD, r))[0]

def lgamma_signed(x):
    if x[0] > 0.0:
        return lgamma_pos(x), 1.0
    sn = sin_pi(x)
    lg = add(add(LN_PI_DD, neg(log_dd(sn if sn[0] > 0 else neg(sn)))), neg(lgamma_pos(add(ONE, neg(x)))))
    return lg, (1.0 if sn[0] > 0.0 else -1.0)

def gamma_ratio(nums, dens):
    lg = (0.0, 0.0)
    sg = 1.0
    for x in nums:
        if is_pole(x):
            return None
        l, s = lgamma_signed(x)
        lg = add(lg, l)
        sg *= s
    for x in dens:
        if is_pole(x):
            return ((0.0, 0.0), 1.0)
        l, s = lgamma_signed(x)
        lg = add(lg, neg(l))
        sg *= s
    return exp_dd(lg), sg

def digamma(x):
    if x[0] <= 0.0:
        sn, cs = sincos_arg(mul(PI_DD, add(x, (-math.floor(x[0] / 2.0) * 2.0, 0.0))))
        cot = div(cs, sn)
        return add(digamma(add(ONE, neg(x))), neg(mul(PI_DD, cot)))
    acc = (0.0, 0.0)
    while x[0] < SHIFT:
        acc = add(acc, neg(div(ONE, x)))
        x = add(x, ONE)
    xi = div(ONE, x)
    x2 = mul(xi, xi)
    ps = add(log_dd(x), neg(mul((0.5, 0.0), xi)))
    term = x2
    for c in PSI_COEF:
        ps = add(ps, neg(mul(c, term)))
        term = mul(term, x2)
    return add(ps, acc)

def ddf(v):
    return (float(v), 0.0)

def cexp_scaled(scale, L):
    sre = mul(scale, L[0])
    sim = mul(scale, L[1])
    mag = exp_dd(sre)
    s, c = sincos_arg(sim)
    return (mul(mag, c), mul(mag, s))


def log_cplx(x, y):
    t = math.atan2(y[0], x[0])
    sn, cs = sincos_arg((t, 0.0))
    num = add(mul(y, cs), neg(mul(x, sn)))
    den = add(mul(x, cs), mul(y, sn))
    r2 = add(mul(x, x), mul(y, y))
    lg = log_dd(r2)
    return (lg[0] / 2.0, lg[1] / 2.0), add((t, 0.0), div(num, den))

def limiting_dd(Bd, Cd, m, inv, L, window, eps, maxit):
    Bm = add(Bd, ddf(m))
    CmB = add(Cd, neg(Bd))
    CmBm = add(CmB, neg(ddf(m)))
    fin = ((0.0, 0.0), (0.0, 0.0))
    sa_fin = 0.0
    if m >= 1:
        gr = gamma_ratio([Cd, ddf(m)], [Bm, CmB])
        if gr is None:
            return None
        mag, sg = gr
        pref = cexp_scaled(neg(Bd), L)
        sc = mul(mag, (sg, 0.0))
        pref = (mul(sc, pref[0]), mul(sc, pref[1]))
        t = (ONE, (0.0, 0.0))
        s = t
        sa = 1.0
        for k in range(m - 1):
            f = div(mul(add(Bd, ddf(k)), add(add(Bd, neg(Cd)), ddf(1 + k))), mul(ddf(1 - m + k), ddf(k + 1)))
            t = cmul(cmul(t, (f, (0.0, 0.0))), inv)
            s = cadd(s, t)
            sa += cabs(t)
        fin = cmul(pref, s)
        sa_fin = cabs(pref) * sa
    gr = gamma_ratio([Cd], [Bd, CmBm, ddf(m + 1)])
    if gr is None:
        return None
    mag, sg = gr
    if m % 2:
        sg = -sg
    pref_inf = cexp_scaled(neg(Bm), L)
    sc = mul(mag, (sg, 0.0))
    pref_inf = (mul(sc, pref_inf[0]), mul(sc, pref_inf[1]))
    p1 = digamma(ddf(m + 1))
    p2 = digamma(ONE)
    p3 = digamma(Bm)
    p4 = digamma(CmBm)
    h0 = add(add(add(p1, p2), neg(p3)), neg(p4))
    s = (add(h0, L[0]), L[1])
    sa = cabs(s)
    t = (ONE, (0.0, 0.0))
    kmin = math.ceil(max(abs(Bm[0]), abs(Bd[0] - Cd[0] + m + 1), m + 1)) + 1
    streak = 0
    prev = None
    for k in range(maxit):
        f = div(mul(add(Bm, ddf(k)), add(add(Bd, neg(Cd)), ddf(m + 1 + k))), mul(ddf(m + 1 + k), ddf(k + 1)))
        t = cmul(cmul(t, (f, (0.0, 0.0))), inv)
        p1 = add(p1, div(ONE, ddf(m + k + 1)))
        p2 = add(p2, div(ONE, ddf(k + 1)))
        p3 = add(p3, div(ONE, add(Bm, ddf(k))))
        p4 = add(p4, neg(div(ONE, add(CmBm, ddf(-k - 1)))))
        dk = add(add(add(p1, p2), neg(p3)), neg(p4))
        term = cmul(t, (add(dk, L[0]), L[1]))
        s = cadd(s, term)
        ta = cabs(term)
        sa += ta
        if k >= kmin and ta <= eps * cabs(s) and ta <= eps * sa and (prev is None or ta < prev):
            streak += 1
            if streak >= window:
                break
        else:
            streak = 0
        prev = ta
    val = cadd(fin, cmul(pref_inf, s))
    return val, sa_fin + cabs(pref_inf) * sa, m + k + 1

def series_dd_full(p1, p2, q1, w, window, eps, maxit):
    t = (ONE, (0.0, 0.0))
    s = t
    sa = 1.0
    kmin = math.ceil(max(abs(p1[0]), abs(p2[0]), abs(q1[0]))) + 1
    streak = 0
    prev = None
    for n in range(maxit):
        fn = ddf(n)
        den = mul(add(q1, fn), ddf(n + 1))
        if den[0] == 0:
            break
        f = div(mul(add(p1, fn), add(p2, fn)), den)
        t = cmul(cmul(t, (f, (0.0, 0.0))), w)
        s = cadd(s, t)
        ta = cabs(t)
        sa += ta
        if n >= kmin and ta <= eps * cabs(s) and ta <= eps * sa and (prev is None or ta < prev):
            streak += 1
            if streak >= window:
                break
        else:
            streak = 0
        prev = ta
    return s, sa, n + 1

def form_dd_true(a, b, c, z, euler, window=5, eps=1e-15, maxit=3000):
    Cd = ddf(c)
    if euler:
        Ad = add(Cd, neg(ddf(a)))
        Bd = add(Cd, neg(ddf(b)))
    else:
        Ad, Bd = ddf(a), ddf(b)
    x, y = (z.real, 0.0), (z.imag, 0.0)
    d = add(mul(x, x), mul(y, y))
    inv = (div(x, d), div(neg(y), d))
    L = log_neg_z(z)
    diff = Ad[0] - Bd[0]
    if abs(diff - round(diff)) < 1e-12:
        if Bd[0] > Ad[0]:
            Ad, Bd = Bd, Ad
        res = limiting_dd(Bd, Cd, int(round(Ad[0] - Bd[0])), inv, L, window, eps, maxit)
        if res is None:
            return complex("nan"), float("inf"), 0
        val, tot, n = res
    else:
        g1 = gamma_ratio([Cd, add(Bd, neg(Ad))], [Bd, add(Cd, neg(Ad))])
        g2 = gamma_ratio([Cd, add(Ad, neg(Bd))], [Ad, add(Cd, neg(Bd))])
        if g1 is None or g2 is None:
            return complex("nan"), float("inf"), 0
        P1 = cexp_scaled(neg(Ad), L)
        P2 = cexp_scaled(neg(Bd), L)
        s1c = mul(g1[0], (g1[1], 0.0))
        s2c = mul(g2[0], (g2[1], 0.0))
        P1 = (mul(s1c, P1[0]), mul(s1c, P1[1]))
        P2 = (mul(s2c, P2[0]), mul(s2c, P2[1]))
        S1, sa1, n1 = series_dd_full(Ad, add(add(Ad, neg(Cd)), ONE), add(add(Ad, neg(Bd)), ONE), inv, window, eps, maxit)
        S2, sa2, n2 = series_dd_full(Bd, add(add(Bd, neg(Cd)), ONE), add(add(Bd, neg(Ad)), ONE), inv, window, eps, maxit)
        val = cadd(cmul(P1, S1), cmul(P2, S2))
        tot = cabs(P1) * sa1 + cabs(P2) * sa2
        n = n1 + n2
    vh = math.hypot(val[0][0], val[1][0])
    kappa = tot / vh if vh > 0 else float("inf")
    if euler:
        e = add(add(Cd, neg(ddf(a))), neg(ddf(b)))
        l1 = log_cplx(add(ONE, neg(x)), neg(y))
        pe = cexp_scaled(e, l1)
        val = cmul(pe, val)
    return complex(val[0][0], val[1][0]), kappa, n

def ser(p1, p2, q1, w, mode):
    t = s = 1 + 0j
    sa = 1.0
    kmin = math.ceil(max(abs(p1), abs(p2), abs(q1))) + 1
    streak = 0
    prev = None
    for n in range(MAXIT):
        t = t * (p1 + n) * (p2 + n) / ((q1 + n) * (n + 1)) * w
        s += t
        sa += abs(t)
        if mode == "xsf" and abs(t) <= EPS * abs(s):
            break
        if mode == "ariadne":
            if n >= kmin and abs(t) <= EPS * abs(s) and abs(t) <= EPS * sa and (prev is None or abs(t) < prev):
                streak += 1
                if streak >= WINDOW:
                    break
            else:
                streak = 0
            prev = abs(t)
    return s, (sa / abs(s) if abs(s) > 0 else float("inf")), n + 1

def dlmf_15_8_2(a, b, c, z, mode):
    mp.mp.dps = 50
    diff = a - b
    if abs(diff - round(diff)) < 1e-12:
        if b > a:
            a, b = b, a
        m = int(round(a - b))
        finite_sum = 0 + 0j
        sa_fin = 0.0
        if m >= 1:
            pref_fin = complex(mp.gamma(c) * mp.gamma(m) / (mp.gamma(b + m) * mp.gamma(c - b))) * cmath.exp(-b * cmath.log(-z))
            t = 1 + 0j
            s = 1 + 0j
            sa = 1.0
            for k in range(m - 1):
                t = t * (b + k) * (b - c + 1 + k) / ((1 - m + k) * (k + 1)) * (1.0 / z)
                s += t
                sa += abs(t)
            finite_sum = pref_fin * s
            sa_fin = abs(pref_fin) * sa
        pref_inf = complex((-1)**m * mp.gamma(c) / (mp.gamma(b) * mp.gamma(c - b - m) * mp.factorial(m))) * cmath.exp(-(b + m) * cmath.log(-z))
        ln_mz = cmath.log(-z)
        h0 = complex(mp.psi(0, m + 1) + mp.psi(0, 1) - mp.psi(0, b + m) - mp.psi(0, c - b - m)) + ln_mz
        t = 1 + 0j
        s = h0
        sa = abs(h0)
        kmin = math.ceil(max(abs(b + m), abs(b - c + m + 1), m + 1)) + 1
        streak = 0
        prev = None
        for k in range(MAXIT):
            t = t * (b + m + k) * (b - c + m + 1 + k) / ((m + 1 + k) * (k + 1)) * (1.0 / z)
            hk = complex(mp.psi(0, m + k + 2) + mp.psi(0, k + 2) - mp.psi(0, b + m + k + 1) - mp.psi(0, c - b - m - k - 1)) + ln_mz
            term = t * hk
            s += term
            sa += abs(term)
            if mode == "xsf" and abs(term) <= EPS * abs(s):
                break
            if mode == "ariadne":
                if k >= kmin and abs(term) <= EPS * abs(s) and abs(term) <= EPS * sa and (prev is None or abs(term) < prev):
                    streak += 1
                    if streak >= WINDOW:
                        break
                else:
                    streak = 0
                prev = abs(term)
        inf_sum = pref_inf * s
        val = finite_sum + inf_sum
        tot_abs = sa_fin + abs(pref_inf) * sa
        kappa = tot_abs / abs(val) if abs(val) > 0 else float("inf")
        return val, kappa, m + k + 1

    g1 = complex(mp.gamma(c) * mp.gamma(b - a) / (mp.gamma(b) * mp.gamma(c - a)))
    g2 = complex(mp.gamma(c) * mp.gamma(a - b) / (mp.gamma(a) * mp.gamma(c - b)))
    p1 = g1 * cmath.exp(-a * cmath.log(-z))
    p2 = g2 * cmath.exp(-b * cmath.log(-z))

    w = 1.0 / z
    s1, k1, n1 = ser(a, a - c + 1.0, a - b + 1.0, w, mode)
    s2, k2, n2 = ser(b, b - c + 1.0, b - a + 1.0, w, mode)

    t1, t2 = p1 * s1, p2 * s2
    val = t1 + t2
    tot_abs = abs(p1) * abs(s1) * k1 + abs(p2) * abs(s2) * k2
    kappa = tot_abs / abs(val) if abs(val) > 0 else float("inf")
    return val, kappa, n1 + n2

def order_direct(a, b, c, z, mode):
    return dlmf_15_8_2(a, b, c, z, mode)

def order_euler(a, b, c, z, mode):
    pref = cmath.exp((c - a - b) * cmath.log(1.0 - z))
    val, k, n = dlmf_15_8_2(c - a, c - b, c, z, mode)
    return pref * val, k, n

def current(a, b, c, z):
    return order_direct(a, b, c, z, "xsf")[0]


def ariadne_387(a, b, c, z):
    r1, k1, n1 = order_direct(a, b, c, z, "ariadne")
    if k1 <= TAU and math.isfinite(k1):
        return r1, k1, n1, False
    r2, k2, n2 = order_euler(a, b, c, z, "ariadne")
    r, k = (r1, k1) if k1 <= k2 else (r2, k2)
    if k > KAPPA_DD or not math.isfinite(k):
        d1 = form_dd_true(a, b, c, z, False)
        d2 = form_dd_true(a, b, c, z, True)
        d = d1 if (math.isfinite(d1[1]) and d1[1] <= d2[1]) or not math.isfinite(d2[1]) else d2
        return d[0], d[1], n1 + n2 + d1[2] + d2[2], True
    return r, k, n1 + n2, False

def refval(a, b, c, z):
    v = []
    for d in (40, 80):
        mp.mp.dps = d
        v.append(complex(mp.hyp2f1(a, b, c, z)))
    return v[1], abs(v[0] - v[1]) <= 1e-12 * abs(v[1])

def set_a(rnd):
    pts = []
    for _ in range(1000):
        a, b, c = (rnd.uniform(-10, 10) for _ in range(3))
        if abs(a - b - round(a - b)) < 1e-8:
            continue
        r_abs = rnd.uniform(1.1, 4.0)
        th = rnd.uniform(-math.pi, math.pi)
        pts.append((a, b, c, complex(r_abs * math.cos(th), r_abs * math.sin(th))))
    return pts

def set_c(rnd):
    pts = []
    for _ in range(200):
        a = rnd.uniform(-60, -5)
        b = rnd.uniform(-60, -5)
        if abs(a - b - round(a - b)) < 1e-6:
            continue
        r_abs = rnd.uniform(1.1, 2.0)
        th = rnd.uniform(-math.pi, math.pi)
        pts.append((a, b, a + b, complex(r_abs * math.cos(th), r_abs * math.sin(th))))
    return pts

def set_r(rnd):
    pts = []
    for _ in range(300):
        a, b, c = rnd.uniform(-40, 10), rnd.uniform(-40, 10), rnd.uniform(-70, 20)
        if abs(a - b - round(a - b)) < 1e-6:
            continue
        z = rnd.uniform(1.1, 2.0) * cmath.exp(1j * rnd.uniform(0.001, 0.1) * rnd.choice([-1, 1]))
        pts.append((a, b, c, z))
    return pts

def set_d(rnd):
    pts = []
    for _ in range(200):
        a = rnd.uniform(-40, 10)
        k = rnd.choice([-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6])
        c = rnd.uniform(-70, 20)
        if abs(c - round(c)) < 1e-6:
            continue
        z = rnd.uniform(1.1, 2.0) * cmath.exp(1j * rnd.uniform(0.001, 0.1) * rnd.choice([-1, 1]))
        pts.append((a, a - k, c, z))
    return pts

if __name__ == "__main__":
    cases = [
        ("scipy/xsf#387 case 1", 8.5, 6.5, -4.25, -1 + 0.5j),
        ("scipy/xsf#387 case 2", 4.3, 4.4, -4.2, -0.9 + 0.8j),
        ("scipy/xsf#387 case 3 (c = a + b)", -37.25, -29.125, -66.375, 1.2 - 0.05j),
        ("near the cut, row 1 (a - b = 6)", -24.2, -30.2, -58.3, 1.25 - 0.05j),
        ("near the cut, row 2 (a - b = 1)", -28.1, -29.1, -53.7, 1.9 - 0.09j),
        ("near the cut, row 3 (a - b = 3)", -27.1, -30.1, -66.9, 1.85 + 0.04j),
    ]
    for label, a, b, c, z in cases:
        ref, _ = refval(a, b, c, z)
        sc = hyp2f1(a, b, c, z)
        ar, k, n, dd = ariadne_387(a, b, c, z)
        print(f"{label}: SciPy error {abs(sc - ref) / abs(ref):.1e} | method error {abs(ar - ref) / abs(ref):.1e} "
              f"(kappa {k:.1e}, terms {n}, double-double {dd})")
    sets = [("A", set_a, random.Random(387), 1e-10), ("C", set_c, random.Random(3870), 1e-10),
            ("R", set_r, random.Random(3225), 1e-6), ("D", set_d, random.Random(32250), 1e-6)]
    for name, gen, rnd, thr in sets:
        bad = dict(usual_stop=0, method=0)
        terms = used_dd = valid = 0
        for a, b, c, z in gen(rnd):
            ref, ok = refval(a, b, c, z)
            if not ok or abs(ref) == 0:
                continue
            valid += 1
            err = lambda val: abs(val - ref) / abs(ref)
            bad["usual_stop"] += not err(current(a, b, c, z)) <= thr
            ar, _, n, dd = ariadne_387(a, b, c, z)
            bad["method"] += not err(ar) <= thr
            terms += n
            used_dd += dd
        print(f"Set {name} ({valid} points, threshold {thr:g}): wrong {bad} | mean terms {terms / valid:.1f} | double-double {used_dd}")
```
