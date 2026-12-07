# hyp2f1 with large parameters and abs(z) > 1

The Gauss function 2F1(a, b; c; z) of SciPy is wrong by many orders of magnitude for some large parameters. This page measures it, and tests one way to compute the case a = b with integers c > a. It is a diagnostic: it is not part of SciPy and it does not fix the general function.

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

The cases of [scipy#1561](https://github.com/scipy/scipy/issues/1561), arguments `(a, b, c, z)`, relative error against mpmath at 100 digits.

| Case | Arguments | Relative error |
|---|---|---:|
| the original report | `(1, 1, 4, 3+4j)` | 4.9e-16 |
| b - a = 1 | `(1, 2, 4, 3+4j)` | 4.3e-16 |
| a = 2, b = 5, c = 7 | `(2, 5, 7, -2+3j)` | 6.3e-16 |
| real z close to 1 | `(0.5, -269.5, 1.5, 0.998001)` | 3.8e-13 |
| large negative c, real z | `(10, 5, -300.5, 0.5)` | 7.1e+156 |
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

## Details

### Limits

- Only a = b, integers c > a >= 1, abs(z) > 1.
- The accuracy falls as the cancellation grows: 2e-6 for a = 30, c = 70, z = 1.3 + 2.7j.
- log(-z) and the digammas of the double-double variant come from mpmath at 45 digits, and the prefactor is computed in double precision. It is not a self-contained implementation.
- Close to abs(z) = 1 the second sum converges slowly; it is not measured there.
- It does nothing for the large negative c cases of Step 2.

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
    with mp.workdps(100):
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

### References

- SciPy issue 1561, "Errors in complex hyp2f1 values": <https://github.com/scipy/scipy/issues/1561>
- NIST Digital Library of Mathematical Functions, equation 15.8.8: <https://dlmf.nist.gov/15.8#E8>
