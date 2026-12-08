# hyp2f1 with large parameters and abs(z) > 1

The Gauss function 2F1(a, b; c; z) of SciPy is wrong by many orders of magnitude for some large parameters. This page measures it, and tests one way to compute two families: a = b with integers c > a and abs(z) > 1, and positive integers a, b with a large negative c. It is a diagnostic: it is not part of SciPy and it does not fix the general function.

## Step 1: see the problem

Compare SciPy with a 50-digit reference.

```python
import mpmath as mp
import scipy.special as sc

mp.mp.dps = 50
r = complex(mp.hyp2f1(30, 30, 70, 3 + 4j))
print(abs(sc.hyp2f1(30, 30, 70, 3 + 4j) - r) / abs(r))
```

The relative error is about 5e2: not one digit of the result is right.

## Step 2: what still fails in SciPy 1.18.1

The cases of [scipy#1561](https://github.com/scipy/scipy/issues/1561), arguments `(a, b, c, z)`, relative error against mpmath at 300 digits.

| Case | Arguments | Relative error |
|---|---|---:|
| the original report | `(1, 1, 4, 3+4j)` | 4.9e-16 |
| b - a = 1 | `(1, 2, 4, 3+4j)` | 4.3e-16 |
| a = 2, b = 5, c = 7 | `(2, 5, 7, -2+3j)` | 6.3e-16 |
| real z close to 1 | `(0.5, -269.5, 1.5, 0.998001)` | 3.8e-13 |
| large negative c, real z | `(10, 5, -300.5, 0.5)` | 1.7e+124 |
| large negative c, complex z | `(10, 5, -300.5, 0.5+0.3j)` | 1.5e+88 |
| large parameters, abs(z) > 1 | `(30, 30, 70, 3+4j)` | 5.3e+02 |

The original report is accurate today. Large negative c and large parameters with abs(z) > 1 are not.

## Step 3: a formula with two sums

For b = a and an integer m = c - a > 0, [DLMF 15.8.8](https://dlmf.nist.gov/15.8#E8) gives, for abs(z) > 1,

$$
F(a,a;c;z)=\frac{\Gamma(c)}{\Gamma(a)\,\Gamma(m)}(-z)^{-a}\Big[\sum_{k=0}^{m-1}\frac{(a)_k(1-m)_k}{k!^2}z^{-k}\big(\ln(-z)+2\psi(k+1)-\psi(a+k)-\psi(m-k)\big)
$$

$$
+\,(-1)^m (m-1)!\sum_{n=0}^{\infty}\frac{(a)_{m+n}\,n!}{(m+n)!^2}z^{-m-n}\Big]
$$

The second sum is easy to lose. For k of m or more the Pochhammer symbol (1-m)_k is zero, but the digamma has a pole at the same k, and the limit of their product is not zero.

## Step 4: both sums, in double-double

The terms of the first sum can be far larger than the result: 4e18 times for a = 30, c = 70, z = 3 + 4j. Double precision cannot hold the cancellation. The program at the end sums both parts in double-double, about 32 digits, and compares four variants.

## Results

SciPy 1.18.1, NumPy 2.5.5, Python 3.13, relative error against mpmath at 100 digits. The columns drop or keep the second sum, in double or double-double.

z = 3 + 4j

| (a, c) | SciPy | double, first sum | double, both sums | double-double, first sum | double-double, both sums |
|---|---:|---:|---:|---:|---:|
| (1, 4) | 4.9e-16 | 2.1e-03 | 1.1e-15 | 2.1e-03 | 8.0e-16 |
| (2, 5) | 4.9e-16 | 1.4e-02 | 1.4e-16 | 1.4e-02 | 5.5e-16 |
| (5, 10) | 3.2e-15 | 4.6e-02 | 1.2e-14 | 4.6e-02 | 1.5e-15 |
| (1, 70) | 1.4e-10 | 4.7e-11 | 4.7e-11 | 2.4e-14 | 2.4e-14 |
| (10, 70) | 5.3e-01 | 4.4e-01 | 4.4e-01 | 1.5e-14 | 1.5e-14 |
| (15, 70) | 1.5e+01 | 3.1e+01 | 3.1e+01 | 5.5e-14 | 5.5e-14 |
| (20, 70) | 3.5e+02 | 4.8e+02 | 4.8e+02 | 7.3e-14 | 1.7e-14 |
| (25, 70) | 9.7e+02 | 1.0e+03 | 1.0e+03 | 1.6e-08 | 5.6e-14 |
| (30, 70) | 5.3e+02 | 1.5e+03 | 1.5e+03 | 5.9e-04 | 3.8e-14 |

z = 1.3 + 2.7j

| (a, c) | SciPy | double, first sum | double, both sums | double-double, first sum | double-double, both sums |
|---|---:|---:|---:|---:|---:|
| (1, 4) | 5.7e-16 | 1.5e-02 | 6.3e-16 | 1.5e-02 | 7.9e-16 |
| (2, 5) | 1.0e-15 | 1.2e-01 | 4.4e-16 | 1.2e-01 | 2.3e-16 |
| (5, 10) | 4.8e-14 | 2.1e+00 | 1.7e-13 | 2.1e+00 | 1.4e-15 |
| (1, 70) | 3.2e-07 | 3.8e-07 | 3.8e-07 | 2.3e-14 | 2.3e-14 |
| (10, 70) | 4.9e+05 | 2.8e+05 | 2.8e+05 | 4.9e-11 | 4.9e-11 |
| (15, 70) | 8.0e+07 | 7.1e+07 | 7.1e+07 | 2.2e-05 | 7.8e-09 |
| (20, 70) | 4.7e+09 | 4.7e+09 | 4.7e+09 | 1.3e+01 | 5.6e-08 |
| (25, 70) | 1.9e+10 | 9.6e+09 | 9.6e+09 | 5.5e+05 | 4.0e-07 |
| (30, 70) | 1.2e+10 | 4.4e+10 | 4.6e+10 | 2.4e+09 | 2.2e-06 |

Both parts are needed. Without the second sum the error is large when m is small: from 2e-3 up to more than 1. In double precision the large parameters fail as SciPy does. With both, the error is at most 6e-14 at z = 3 + 4j, and grows to 2e-6 at z = 1.3 + 2.7j.

## Step 5: large negative c

For positive integers a, b and a large negative c the defining series is misleading. Its terms fall at first, and grow again near n = -c. A sum that stops when the terms become small returns a plausible number that can be wrong in every digit: for `(10, 5, -300.5, 0.5)` it returns 0.92, while the value is about -3.85e32.

The transformation z to 1 - z, [DLMF 15.8.4](https://dlmf.nist.gov/15.8#E4), splits the function into two branches:

$$
F(a,b;c;z)=\frac{\Gamma(c)\,\Gamma(c-a-b)}{\Gamma(c-a)\,\Gamma(c-b)}F(a,b;a+b-c+1;1-z)
$$

$$
+\,(1-z)^{c-a-b}z^{1-c}\,\frac{\Gamma(c)\,\Gamma(a+b-c)}{\Gamma(a)\,\Gamma(b)}F(1-a,1-b;c-a-b+1;1-z)
$$

The second series is a polynomial of min(a, b) terms. For real z, Step 7 shows that summing the defining series far enough is already sufficient. In double precision, with the Gamma functions taken through their logarithms:

SciPy 1.18.1, mpmath 1.4.1. The reference is the defining series summed term by term with no early stop, with the precision raised until two results agree to 100 digits. Relative errors:

| `(a, b, c, z)` | size of F | SciPy | series stopped early | first branch | second branch | both | mpmath at 100 digits |
|---|---:|---:|---:|---:|---:|---:|---:|
| `(10, 5, -300.5, 0.1)` | 9.8e-01 | 2.0e+35 | 8.7e-17 | 2.0e-13 | 1.0e+00 | 2.0e-13 | 3.0e-102 |
| `(10, 5, -300.5, 0.3)` | 9.5e-01 | 7.5e+91 | 4.2e-17 | 2.0e-13 | 1.0e+00 | 2.0e-13 | 4.0e-81 |
| `(10, 5, -300.5, 0.5)` | 3.9e+32 | 1.7e+124 | 1.0e+00 | 1.0e+00 | 3.5e-13 | 3.5e-13 | 1.0e+00 |
| `(10, 5, -300.5, 0.5+0.3j)` | 4.5e+31 | 1.5e+88 | 1.0e+00 | 1.0e+00 | 3.8e-13 | 3.8e-13 | 3.2e-10 |
| `(10, 5, -300.5, 0.7+0.2j)` | 3.9e+126 | 1.4e+71 | 1.0e+00 | 1.0e+00 | 4.3e-13 | 4.3e-13 | 2.6e-27 |
| `(8, 4, -500.25, 0.5+0.4j)` | 1.1e+28 | 9.8e+163 | 1.0e+00 | 1.0e+00 | 2.3e-13 | 2.3e-13 | 1.0e+00 |

Each branch alone is right only where it dominates: the first for small z, the second elsewhere. With both, the error is between 2e-13 and 4e-13 on all these points. The last column matters for anyone who checks a result: at 100 digits mpmath also stops too early on some of these points.

## Step 6: without an arbitrary precision library

The double-double variant above takes `log(-z)` and the digammas from mpmath. The same two-sum and two-product give them directly.

- The digamma of a positive integer is minus the Euler constant, kept as two floats, plus 1 + 1/2 + ... + 1/(n-1) summed in double-double.
- `log(-z)` starts from the float64 logarithm and angle and takes one Newton step in double-double, with the exponential, sine and cosine summed as series.
- The ratio of Gamma functions in the prefactor is an integer, computed exactly, and `(-z)**(-a)` is a product of `a` factors `-1/z`.

Against mpmath at 60 digits, the largest relative error is 5.7e-32 for the digammas of 1 to 200 and 6.6e-31 for `log(-z)` on 2,000 random points.

Relative error of the final result, Python 3.12, with mpmath used only as the reference:

z = 3 + 4j

| (a, c) | prefactor in float64 | prefactor in double-double |
|---|---:|---:|
| (1, 4) | 8.0e-16 | 7.2e-17 |
| (2, 5) | 5.5e-16 | 2.1e-17 |
| (5, 10) | 1.5e-15 | 5.8e-17 |
| (1, 70) | 2.4e-14 | 8.0e-17 |
| (10, 70) | 1.5e-14 | 7.1e-17 |
| (15, 70) | 5.5e-14 | 3.0e-15 |
| (20, 70) | 6.1e-14 | 6.0e-14 |
| (25, 70) | 1.0e-13 | 1.0e-13 |
| (30, 70) | 5.3e-14 | 5.1e-14 |

z = 1.3 + 2.7j

| (a, c) | prefactor in float64 | prefactor in double-double |
|---|---:|---:|
| (1, 4) | 7.9e-16 | 2.1e-17 |
| (2, 5) | 2.3e-16 | 3.0e-17 |
| (5, 10) | 1.4e-15 | 1.9e-17 |
| (1, 70) | 2.3e-14 | 9.8e-17 |
| (10, 70) | 3.6e-11 | 3.6e-11 |
| (15, 70) | 1.1e-08 | 1.1e-08 |
| (20, 70) | 1.0e-06 | 1.0e-06 |
| (25, 70) | 9.8e-07 | 9.8e-07 |
| (30, 70) | 2.2e-06 | 2.2e-06 |

With the prefactor in double-double the easy cases reach the rounding of a float64, about 1e-17 to 1e-16. The hard cases do not change: their error comes from the cancellation in the sum. At (20, 70), z = 1.3 + 2.7j, the version with mpmath constants gave 5.6e-8 and this one gives 1.0e-6: where the cancellation is that strong, the last bits of the constants count. The program is in Details.

## Step 7: a map for large negative c

For `abs(z) < 0.9` and `Re z >= 0` the complex function of SciPy's special function library sums the defining series. On this region two methods are compared on 245 points: five pairs `(a, b)`, three of them not integers, c from -20.5 to -500.25, and ten values of z, five real and five complex. Five more points are left out because the value is outside the double range.

- **Full series:** the defining series in double, not stopped before `n = -c / (1 - abs(z))`, where its terms stop rising for the second time.
- **Two branches:** the transformation of Step 5.

Points with a relative error below 1e-10, SciPy 1.18.1:

| Case | Points | SciPy | Full series | Two branches | At least one of the two |
|---|---:|---:|---:|---:|---:|
| real z, all a, b | 120 | 18 | 120 | 77 | 120 |
| complex z, integer a, b | 50 | 11 | 12 | 50 | 50 |
| complex z, other a, b | 75 | 13 | 22 | 14 | 30 |

- **Real z needs no new formula.** The full series is right on all 120 points, with a largest error of 6.6e-14, also at the threshold 1e-12.
- **Complex z with integer a, b** is covered by the two branches.
- **Complex z with other a, b is not solved.** On 6 of these points SciPy is right and both methods are not, so neither may replace SciPy without a condition.

For real arguments SciPy uses a different kernel, the Cephes one, which for `c - a - b <= -1` applies Euler's transformation and turns c = -300.5 into parameters near -310. The whole path that produces its wrong value was not traced here.

The number of terms of the full series grows as `-c / (1 - abs(z))`: at most about 3,300 on these points. For much larger `abs(c)` a limit on the iterations would be reached.

The reference is the series summed in high precision, raised until two results agree to 30 digits. On a sample of 50 points it agrees with `mpmath.hyp2f1` at 1,200 digits to 1e-127. The program is in Details.

## Details

### Limits

- Only a = b, integers c > a >= 1, abs(z) > 1.
- The accuracy falls as the cancellation grows: 2e-6 for a = 30, c = 70, z = 1.3 + 2.7j.
- In the program of Step 4, log(-z) and the digammas come from mpmath at 45 digits and the prefactor is in double precision. The program of Step 6 needs none of this.
- Close to abs(z) = 1 the second sum converges slowly; it is not measured there.
- The large negative c method of Step 5 needs positive integers a, b, a non-integer c - a - b and abs(1 - z) < 1.
- For `(10, 5, -300.5, 0.9)` the value is above the largest double, so it is left out of the table.

### The program

It installs the current SciPy, NumPy and mpmath before running.

```python
"""Ablation of DLMF 15.8.8 for hyp2f1(a, a; c; z), integers c > a >= 1 and |z| > 1 (scipy/scipy#1561)."""
import cmath
import json
import math
import platform
import subprocess
import sys

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "scipy", "numpy", "mpmath"])

import mpmath as mp
import numpy as np
import scipy
import scipy.special as sc

EULER = 0.57721566490153286060651209008240243104215933593992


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
    return (add(mul(a[0], b[0]), neg(mul(a[1], b[1]))),
            add(mul(a[0], b[1]), mul(a[1], b[0])))


def cscale(t, num, den):
    return (div(mul(t[0], (num, 0.0)), (den, 0.0)),
            div(mul(t[1], (num, 0.0)), (den, 0.0)))


def split(v):
    hi = float(v)
    return (hi, float(v - mp.mpf(hi)))


def prefactor(a, c, z):
    return math.exp(math.lgamma(c) - math.lgamma(a) - math.lgamma(c - a)) * (-z) ** (-a)


def digamma_int(n):
    return -EULER + math.fsum(1.0 / k for k in range(1, n))


def eval_f64(a, c, z, tail, max_tail=2000):
    """Both sums of DLMF 15.8.8 in double precision; ``tail=False`` drops the second one."""
    m = c - a
    inv = 1.0 / z
    lg = cmath.log(-z)
    s = 0j
    t = 1.0 + 0j
    for k in range(m):
        if k > 0:
            t *= (a + k - 1.0) * (k - m) / (k * k) * inv
        s += t * (2.0 * digamma_int(k + 1) - digamma_int(a + k) - digamma_int(m - k) + lg)
    if tail:
        u = t * -(a + m - 1.0) / (m * m) * inv
        for n in range(max_tail):
            s += u
            if abs(u) <= 1e-17 * abs(s):
                break
            k = m + n
            u *= (a + k) * (n + 1.0) / ((k + 1.0) * (k + 1.0)) * inv
        else:
            return complex("nan")
    return prefactor(a, c, z) * s


def eval_dd(a, c, z, tail, max_tail=2000):
    """The same sums in double-double.

    log(-z) and the digammas come from mpmath at 45 digits; the prefactor is
    computed in double precision.
    """
    m = c - a
    x, y = (z.real, 0.0), (z.imag, 0.0)
    d = add(mul(x, x), mul(y, y))
    inv = (div(x, d), div(neg(y), d))
    with mp.workdps(45):
        lg = mp.log(mp.mpc(-z))
        log_re, log_im = split(lg.real), split(lg.imag)
        psi = {n: split(mp.digamma(n)) for n in range(1, c + 1)}
    s_re, s_im = (0.0, 0.0), (0.0, 0.0)
    t = ((1.0, 0.0), (0.0, 0.0))
    for k in range(m):
        if k > 0:
            t = cmul(cscale(t, float((a + k - 1) * (k - m)), float(k * k)), inv)
        br = add(add(add(psi[k + 1], psi[k + 1]), neg(psi[a + k])), add(neg(psi[m - k]), log_re))
        u = cmul(t, (br, log_im))
        s_re, s_im = add(s_re, u[0]), add(s_im, u[1])
    if tail:
        u = cmul(cscale(t, float(-(a + m - 1)), float(m * m)), inv)
        for n in range(max_tail):
            s_re, s_im = add(s_re, u[0]), add(s_im, u[1])
            if abs(u[0][0]) + abs(u[1][0]) <= 1e-32 * (abs(s_re[0]) + abs(s_im[0])):
                break
            k = m + n
            u = cmul(cscale(u, float((a + k) * (n + 1)), float((k + 1) * (k + 1))), inv)
        else:
            return complex("nan")
    return prefactor(a, c, z) * complex(s_re[0] + s_re[1], s_im[0] + s_im[1])


def rel_err(v, a, b, c, z):
    with mp.workdps(300):
        r = mp.hyp2f1(a, b, c, mp.mpmathify(z))
        if not np.isfinite(v):
            return float("inf")
        return float(abs(mp.mpmathify(complex(v)) - r) / abs(r))


report = {"scipy": scipy.__version__, "numpy": np.__version__, "python": platform.python_version(),
          "issue_cases": [], "ablation": []}
print(report["scipy"], report["numpy"], report["python"])

cases = [("original report", 1, 1, 4, 3 + 4j), ("b - a = 1", 1, 2, 4, 3 + 4j),
         ("a=2, b=5, c=7", 2, 5, 7, -2 + 3j), ("real z close to 1", 0.5, -269.5, 1.5, 0.999**2),
         ("large negative c, real z", 10, 5, -300.5, 0.5),
         ("large negative c, complex z", 10, 5, -300.5, 0.5 + 0.3j),
         ("large parameters, |z| > 1", 30, 30, 70, 3 + 4j)]
for label, a, b, c, z in cases:
    e = rel_err(sc.hyp2f1(a, b, c, z), a, b, c, z)
    report["issue_cases"].append([label, a, b, c, str(z), e])
    print("%-30s %.1e" % (label, e))

for z in (3 + 4j, 1.3 + 2.7j):
    for a, c in [(1, 4), (2, 5), (5, 10), (1, 70), (10, 70), (15, 70), (20, 70), (25, 70), (30, 70)]:
        row = [a, c, str(z), rel_err(sc.hyp2f1(a, a, c, z), a, a, c, z),
               rel_err(eval_f64(a, c, z, False), a, a, c, z), rel_err(eval_f64(a, c, z, True), a, a, c, z),
               rel_err(eval_dd(a, c, z, False), a, a, c, z), rel_err(eval_dd(a, c, z, True), a, a, c, z)]
        report["ablation"].append(row)
        print("a=%2d c=%2d z=%-10s scipy %.1e f64 %.1e f64+tail %.1e dd %.1e dd+tail %.1e" % tuple(row))

out = "/kaggle/working/result.json" if sys.platform.startswith("linux") else "result.json"
json.dump(report, open(out, "w"), indent=1)
```

### The program of Step 5

```python
"""hyp2f1(a, b; c; z) with positive integers a, b and a large negative non-integer c (scipy/scipy#1561)."""
import json
import platform
import subprocess
import sys

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "scipy", "numpy", "mpmath"])

import mpmath as mp
import numpy as np
import scipy
import scipy.special as sc


def series_reference(a, b, c, z):
    """The defining series, term by term, with no early stop.

    The precision and the number of terms grow until two results agree to
    100 digits.
    """
    def run(dps, n_terms):
        with mp.workdps(dps):
            w, cm = mp.mpmathify(z), mp.mpf(c)
            s = t = mp.mpf(1)
            for n in range(1, n_terms):
                t *= mp.mpf((a + n - 1) * (b + n - 1)) / ((cm + n - 1) * n) * w
                s += t
            return s
    previous = run(300, 6000)
    for dps, n_terms in [(500, 12000), (800, 24000), (1200, 48000)]:
        current = run(dps, n_terms)
        with mp.workdps(300):
            if abs(previous - current) <= mp.mpf("1e-100") * abs(current):
                return current
        previous = current
    raise RuntimeError("the reference did not converge for %r" % ((a, b, c, z),))


def direct_series(a, b, c, z):
    """The same series in double precision, stopped before the terms near n = -c."""
    s = t = 1.0 + 0j
    for n in range(1, max(1, int(abs(c) * 0.45))):
        t *= (a + n - 1.0) * (b + n - 1.0) / ((c + n - 1.0) * n) * z
        s += t
        if abs(t) <= 1e-17 * abs(s):
            break
    return s


def two_branches(a, b, c, z, max_terms=20000):
    """DLMF 15.8.4 (z to 1 - z) in double precision; returns the two branches.

    The second branch is a polynomial of min(a, b) terms by the Euler
    transformation. The first series needs abs(1 - z) < 1.
    """
    w = 1.0 - z
    s1 = t = 1.0 + 0j
    for n in range(1, max_terms):
        t *= (a + n - 1.0) * (b + n - 1.0) / ((a + b - c + n) * n) * w
        s1 += t
        if abs(t) <= 1e-17 * abs(s1):
            break
    else:
        s1 = complex("nan")
    s2 = t = 1.0 + 0j
    for k in range(1, min(a, b)):
        t *= (k - a) * (k - b) / ((c - a - b + k) * k) * w
        s2 += t
    lg, sg = sc.gammaln, sc.gammasgn
    p1 = sg(c) * sg(c - a - b) * sg(c - a) * sg(c - b) * np.exp(lg(c) + lg(c - a - b) - lg(c - a) - lg(c - b))
    with np.errstate(all="ignore"):
        e2 = lg(c) + lg(a + b - c) - lg(a) - lg(b) + (c - a - b) * np.log(w + 0j) + (1 - c) * np.log(z + 0j)
        return complex(p1 * s1), complex(sg(c) * np.exp(e2) * s2)


def rel(v, ref):
    with mp.workdps(300):
        if not np.isfinite(v):
            return float("inf")
        return float(abs(mp.mpmathify(complex(v)) - ref) / abs(ref))


report = {"scipy": scipy.__version__, "numpy": np.__version__, "mpmath": mp.__version__,
          "python": platform.python_version(), "negative_c": [], "reference_check": []}
print(report["scipy"], report["numpy"], report["mpmath"], report["python"])

grid = [(10, 5, -300.5, 0.1), (10, 5, -300.5, 0.3), (10, 5, -300.5, 0.5), (10, 5, -300.5, 0.5 + 0.3j),
        (10, 5, -300.5, 0.7 + 0.2j), (10, 5, -300.5, 0.9), (8, 4, -500.25, 0.5 + 0.4j)]
for a, b, c, z in grid:
    ref = series_reference(a, b, c, z)
    b1, b2 = two_branches(a, b, c, complex(z))
    with mp.workdps(100):
        m100 = mp.hyp2f1(a, b, c, mp.mpmathify(z))
    with mp.workdps(300):
        e_mp = float(abs(m100 - ref) / abs(ref))
        size = float(abs(ref))
    row = [a, b, c, str(z), size, rel(sc.hyp2f1(a, b, c, z), ref), rel(direct_series(a, b, c, complex(z)), ref),
           rel(b1, ref), rel(b2, ref), rel(b1 + b2, ref), e_mp]
    report["negative_c"].append(row)
    print("(%d,%d,%s,%s) size %.1e scipy %.1e direct %.1e b1 %.1e b2 %.1e both %.1e mpmath100 %.1e" % tuple(row))

checks = [(1, 1, 4), (1, 2, 4), (2, 5, 7), (30, 30, 70), (1, 1, 70), (10, 10, 70), (15, 15, 70), (20, 20, 70),
          (25, 25, 70), (2, 2, 5), (5, 5, 10)]
points = [(a, b, c, z) for a, b, c in checks for z in (3 + 4j, 1.3 + 2.7j)]
points += [(2, 5, 7, -2 + 3j), (0.5, -269.5, 1.5, 0.999**2)]
for a, b, c, z in points:
    with mp.workdps(100):
        lo = mp.hyp2f1(a, b, c, mp.mpmathify(z))
    with mp.workdps(500):
        hi = mp.hyp2f1(a, b, c, mp.mpmathify(z))
        d = float(abs(lo - hi) / abs(hi))
    report["reference_check"].append([a, b, c, str(z), d])
print("worst |mp@100 - mp@500| on the other cases: %.1e" % max(r[-1] for r in report["reference_check"]))

out = "/kaggle/working/result.json" if sys.platform.startswith("linux") else "result.json"
json.dump(report, open(out, "w"), indent=1)
```

### The program of Step 6

```python
"""DLMF 15.8.8 for hyp2f1(a, a; c; z) in double-double, with no arbitrary precision library.

mpmath is used only to judge the results.
"""
import math

import mpmath as mp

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
    return (add(mul(a[0], b[0]), neg(mul(a[1], b[1]))),
            add(mul(a[0], b[1]), mul(a[1], b[0])))


def cscale(t, num, den):
    return (div(mul(t[0], (num, 0.0)), (den, 0.0)),
            div(mul(t[1], (num, 0.0)), (den, 0.0)))


EULER_DD = (0.5772156649015329, -4.942915152430649e-18)
LN2 = (0.6931471805599453, 2.3190468138462996e-17)


def digamma_table(n):
    out = {1: neg(EULER_DD)}
    for k in range(1, n):
        out[k + 1] = add(out[k], div((1.0, 0.0), (float(k), 0.0)))
    return out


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


def sincos_dd(t):
    h = t / 32.0
    h2 = mul((h, 0.0), (h, 0.0))
    st, s, ct, c = (h, 0.0), (h, 0.0), (1.0, 0.0), (1.0, 0.0)
    for i in range(1, 10):
        st = neg(div(mul(st, h2), (float(2 * i * (2 * i + 1)), 0.0)))
        ct = neg(div(mul(ct, h2), (float((2 * i - 1) * 2 * i), 0.0)))
        s, c = add(s, st), add(c, ct)
    for _ in range(5):
        s, c = mul((2.0, 0.0), mul(s, c)), add((1.0, 0.0), neg(mul((2.0, 0.0), mul(s, s))))
    return s, c


def arg_dd(x, y):
    t = math.atan2(y, x)
    s, c = sincos_dd(t)
    num = add(mul((y, 0.0), c), neg(mul((x, 0.0), s)))
    den = add(mul((x, 0.0), c), mul((y, 0.0), s))
    return add((t, 0.0), div(num, den))


def log_neg_z(z):
    """``log(-z)`` as two double-doubles, real and imaginary part."""
    x, y = -z.real, -z.imag
    r2 = add(two_prod(x, x), two_prod(y, y))
    lg = log_dd(r2)
    return (lg[0] / 2.0, lg[1] / 2.0), arg_dd(x, y)


def prefactor_dd(a, c, minus_inv):
    """``Gamma(c) / (Gamma(a) Gamma(c-a)) * (-z)**(-a)`` as a complex double-double.

    The Gamma ratio is an integer, computed exactly; the power is a product of
    ``a`` factors ``-1/z``.
    """
    n = math.factorial(c - 1) // (math.factorial(a - 1) * math.factorial(c - a - 1))
    hi = float(n)
    p = ((hi, float(n - int(hi))), (0.0, 0.0))
    for _ in range(a):
        p = cmul(p, minus_inv)
    return p


def hyp2f1_dd(a, c, z, dd_prefactor=True, max_tail=2000):
    """Integers ``c > a >= 1`` and ``abs(z) > 1``."""
    z = complex(z)
    m = c - a
    x, y = (z.real, 0.0), (z.imag, 0.0)
    d = add(mul(x, x), mul(y, y))
    inv = (div(x, d), div(neg(y), d))
    log_re, log_im = log_neg_z(z)
    psi = digamma_table(c)
    s_re, s_im = (0.0, 0.0), (0.0, 0.0)
    t = ((1.0, 0.0), (0.0, 0.0))
    for k in range(m):
        if k > 0:
            t = cmul(cscale(t, float((a + k - 1) * (k - m)), float(k * k)), inv)
        br = add(add(add(psi[k + 1], psi[k + 1]), neg(psi[a + k])), add(neg(psi[m - k]), log_re))
        u = cmul(t, (br, log_im))
        s_re, s_im = add(s_re, u[0]), add(s_im, u[1])
    u = cmul(cscale(t, float(-(a + m - 1)), float(m * m)), inv)
    for n in range(max_tail):
        s_re, s_im = add(s_re, u[0]), add(s_im, u[1])
        if abs(u[0][0]) + abs(u[1][0]) <= 1e-32 * (abs(s_re[0]) + abs(s_im[0])):
            break
        k = m + n
        u = cmul(cscale(u, float((a + k) * (n + 1)), float((k + 1) * (k + 1))), inv)
    else:
        return complex("nan")
    if dd_prefactor:
        re, im = cmul(prefactor_dd(a, c, (neg(inv[0]), neg(inv[1]))), (s_re, s_im))
        return complex(re[0] + re[1], im[0] + im[1])
    pref = math.exp(math.lgamma(c) - math.lgamma(a) - math.lgamma(m)) * (-z) ** (-a)
    return pref * complex(s_re[0] + s_re[1], s_im[0] + s_im[1])


def rel_err(v, a, c, z):
    with mp.workdps(100):
        r = mp.hyp2f1(a, a, c, mp.mpmathify(z))
        return float(abs(mp.mpmathify(complex(v)) - r) / abs(r))


for z in (3 + 4j, 1.3 + 2.7j):
    for a, c in [(1, 4), (2, 5), (5, 10), (1, 70), (10, 70), (15, 70), (20, 70), (25, 70), (30, 70)]:
        print("(%d, %d) %s float64 prefactor %.1e | double-double prefactor %.1e"
              % (a, c, z, rel_err(hyp2f1_dd(a, c, z, False), a, c, z), rel_err(hyp2f1_dd(a, c, z), a, c, z)))
```

### The program of Step 7

```python
"""Map for large negative c, in the region where xsf uses the direct series (abs(z) < 0.9, Re z >= 0)."""
import json
import platform
import subprocess
import sys

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "scipy", "numpy", "mpmath"])

import mpmath as mp
import numpy as np
import scipy
import scipy.special as sc


def full_series(a, b, c, z, max_terms=400000):
    """The defining series in double, not stopped before the second rise of its terms."""
    s = t = 1.0 + 0j
    start = -c / (1.0 - abs(z)) + 20.0
    for n in range(1, max_terms):
        t *= (a + n - 1.0) * (b + n - 1.0) / ((c + n - 1.0) * n) * z
        s += t
        if t == 0 or (n > start and abs(t) <= 1e-17 * abs(s)):
            return s
    return complex("nan")


def two_branches(a, b, c, z):
    """DLMF 15.8.4 in double, with Euler's transformation on the second series; abs(1-z) < 1."""
    w = 1.0 - z
    if abs(w) >= 1.0:
        return complex("nan")
    s1 = t = 1.0 + 0j
    for n in range(1, 100000):
        t *= (a + n - 1.0) * (b + n - 1.0) / ((a + b - c + n) * n) * w
        s1 += t
        if abs(t) <= 1e-17 * abs(s1):
            break
    s2 = full_series(1.0 - a, 1.0 - b, c - a - b + 1.0, w)
    lg, sg = sc.gammaln, sc.gammasgn
    with np.errstate(all="ignore"):
        p1 = sg(c) * sg(c - a - b) * sg(c - a) * sg(c - b) * np.exp(lg(c) + lg(c - a - b) - lg(c - a) - lg(c - b))
        e2 = lg(c) + lg(a + b - c) - lg(a) - lg(b) + (c - a - b) * np.log(w + 0j) + (1 - c) * np.log(z + 0j)
        p2 = sg(c) * sg(a + b - c) * sg(a) * sg(b) * np.exp(e2)
        return complex(p1 * s1 + p2 * s2)


def reference(a, b, c, z):
    """The series term by term in high precision, raised until two results agree."""
    def run(dps):
        with mp.workdps(dps):
            am, bm, cm, zm = mp.mpf(a), mp.mpf(b), mp.mpf(c), mp.mpmathify(z)
            s = t = mp.mpf(1)
            start = -c / (1.0 - abs(z)) + 20.0
            tiny = mp.mpf(10) ** (-dps + 20)
            n = 1
            while True:
                t *= (am + n - 1) * (bm + n - 1) / ((cm + n - 1) * n) * zm
                s += t
                if n > start and abs(t) <= tiny * abs(s):
                    return s
                n += 1
    first = run(120)
    for dps in (200, 350, 600, 1000, 1600, 2400):
        second = run(dps)
        with mp.workdps(dps):
            if abs(first - second) <= mp.mpf("1e-30") * abs(second):
                return second
        first = second
    return None


def rel(v, ref):
    with mp.workdps(60):
        if not np.isfinite(v):
            return float("inf")
        return float(abs(mp.mpmathify(complex(v)) - ref) / abs(ref))


params = [(10, 5), (8, 4), (2.5, 3.7), (0.01, 0.3), (20.5, 1.5)]
cs = [-20.5, -60.5, -150.5, -300.5, -500.25]
zs = [0.1, 0.3, 0.5, 0.7, 0.85, 0.5 + 0.1j, 0.5 + 0.3j, 0.7 + 0.2j, 0.3 + 0.5j, 0.6 + 0.6j]
report = {"scipy": scipy.__version__, "mpmath": mp.__version__, "python": platform.python_version(), "rows": []}
for a, b in params:
    for c in cs:
        for z in zs:
            ref = reference(a, b, c, z)
            if ref is None:
                report.setdefault("no_reference", []).append([a, b, c, str(z)])
                continue
            with mp.workdps(60):
                size = float(mp.log10(abs(ref)))
            if size > 300 or size < -300:
                report.setdefault("outside_double", []).append([a, b, c, str(z)])
                continue
            real = not isinstance(z, complex)
            v_sc = sc.hyp2f1(a, b, c, z)
            row = [a, b, c, str(z), real, size, rel(v_sc, ref), rel(full_series(a, b, c, complex(z)), ref),
                   rel(two_branches(a, b, c, complex(z)), ref)]
            report["rows"].append(row)
        print(a, b, c, len(report["rows"]), flush=True)
        json.dump(report, open("/kaggle/working/result.json", "w"))
```

### References

- SciPy issue 1561, "Errors in complex hyp2f1 values": <https://github.com/scipy/scipy/issues/1561>
- NIST Digital Library of Mathematical Functions, equations 15.8.4 and 15.8.8: <https://dlmf.nist.gov/15.8>
