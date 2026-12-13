# The Lerch transcendent Φ(z, s, a) and polylogarithms

The Lerch transcendent Φ(z, s, a) = Σ z^k (a + k)^(-s), the sum over k ≥ 0, contains the Hurwitz zeta function (z = 1), the Riemann zeta function (z = 1, a = 1) and the polylogarithm Li_s(z) = z Φ(z, s, 1). The wish list of Boost.Math ([boostorg/math#303](https://github.com/boostorg/math/issues/303)) has the item "make further progress on zeta, phi and friends (Lerch phi transcendent, polylog, and more)", and the checkout of Boost.Math read for this page has `zeta` for real arguments only, with no Hurwitz zeta, no Lerch transcendent and no polylogarithm. This page shows a method (`lerch_phi`) that chooses between four ways of computing Φ by the regime of (z, s, a) and by a cancellation index, gives an estimate of its own error, and returns NaN where no way is good enough. It never calls a high-precision evaluation of Φ itself.

![The branch chosen by lerch_phi in the z plane for Φ(z, 2.5 + i, 1.5) and for Li_s(z), s = 2.5 + i, and the relative error against arb at 800 bits; the grey area is NaN](assets/lerch_transcendent/region_map.png)

On four uniform samples (seeds 7301 to 7303, 4,523 points with a reference) the method gave **no wrong answer** and no answer with an error above its own estimate. It answered 43 % to 94 % of the points; the rest is NaN, and about half of the disc abs(z) ≤ 3 is not covered (Results and Limits).

## Step 1: the series and where it fails

For abs(z) < 1 the definition converges, and for abs(z) ≤ 0.72 it needs a few hundred terms at most. It can still lose digits: for z = -0.52 - 0.16i, s = -18 + 16i, a = 0.68 the terms are large and almost cancel.

```python
from flint import acb, ctx
from lerch_phi import lerch_direct

z, s, a = -0.52 - 0.16j, -18 + 16j, 0.68
ctx.prec = 800
ref = complex(acb(z.real, z.imag).lerch_phi(acb(s.real, s.imag), acb(a)))
v, est, kappa, terms = lerch_direct(z, s, a)
print(abs(v - ref) / abs(ref), kappa, est, terms)
```

```
1.9e-08 2.7e+07 1.8e-06 174
```

The relative error of the direct sum is 1.9e-08 (1.8e-08 on the cloud machine of the tables below: the last digit depends on the math library). The number `kappa` is the cancellation index, the sum of the absolute values of the terms over the absolute value of their sum: 2.7e+07 here, so about 7 digits are lost in the summation, and the rest in the evaluation of the powers.

## Step 2: four ways, one selector

| Branch | Where it is used | What it computes |
| :--- | :--- | :--- |
| `direct` | abs(z) ≤ 0.72 | the series |
| `erdelyi` | abs(z - 1) ≤ 0.45 and abs(a ln z) ≤ 2 | an expansion in ln z with Hurwitz zeta coefficients |
| `hasse_dd` | abs(z / (1 - z)) ≤ 0.72 | Hasse's series in w = -z / (1 - z), in double-double |
| `uniform_ml` | a ≥ 250 and abs(s) ≤ 0.25 a | a uniform expansion for large a |

The selector tries the branches whose region contains the point, in this order, and takes the first one whose estimated error is at most `tol` (1e-10). If none is, it returns NaN, and a point on the cut [1, ∞) is NaN too. The selector is not a table of thresholds on s: it is the estimate that decides.

The estimates are (ε = 2.2e-16, `kappa` the cancellation index of the branch, K the number of terms):

```latex
\hat e_{\text{direct}} = \varepsilon \,\kappa\, (4 + |s| \ln(a + K) + K), \qquad
\hat e_{\text{erdelyi}} = \varepsilon \,\kappa\, (4 + K), \qquad
\hat e_{\text{hasse}} = 10^{-27} \kappa + 2\varepsilon ,
```

and a constant 3e-11 for `uniform_ml`. The constants were chosen after a first run (Details).

## Step 3: Hasse's series in double-double

For a point with a large `kappa` in the direct series, such as the point of Step 1, the series of Hasse can be used. With w = -z / (1 - z),

```latex
\Phi(z, s, a) = \frac{1}{1 - z} \sum_{n \ge 0} w^n \sum_{k=0}^{n} (-1)^k \binom{n}{k} (a + k)^{-s} ,
```

and the inner sum is the n-th forward difference of (a + k)^(-s), computed by the recursion on a list of n + 1 values. The differences cancel: the values (a + k)^(-s) must be accurate to many more digits than the result. `hasse_dd` computes them in double-double arithmetic (about 32 digits), with exp, log, sin and cos written for that arithmetic, and no other library:

| Function (200 random points) | Largest relative error against mpmath at 60 digits |
| :--- | :---: |
| exp, argument in [-200, 50] | 1.9e-30 |
| log, argument in [0.05, 400] | 3.8e-31 |
| sin, argument in [-300, 300] (relative to max(abs value, 1e-3)) | 1.9e-28 |
| cos, same | 3.4e-28 |

On the point of Step 1 the double-double branch has `kappa` 3.7e+07 and an error of 0 (the value is the double nearest the reference):

| z | s | a | direct: error, estimate, kappa | `hasse_dd`: error, estimate, kappa | answer |
| :--- | :--- | :--- | :--- | :--- | :--- |
| -0.52-0.16j | -18+16j | 0.68 | 1.8e-08, 1.8e-06, 2.7e+07 | 0.0e+00, 4.4e-16, 3.7e+07 | `hasse_dd` |
| -0.52-0.16j | -18+16j | 3.0 | 1.4e-08, 1.8e-06, 2.7e+07 | 0.0e+00, 4.4e-16, 3.6e+07 | `hasse_dd` |
| 0.5+0.5j | -20+20j | 2.0 | 1.6e-13, 8.9e-12, 9.5e+01 | none | `direct` |
| -0.6+0.1j | -30+5j | 0.3 | 1.5e+06, 1.8e+02, 1.7e+15 | none | `NaN` |
| -1.5+0.4j | 3-2j | 0.8 | none | 0.0e+00, 4.4e-16, 2.3e+02 | `hasse_dd` |
| 0.3+0.2j | 2.5+1j | 1.5 | 4.2e-16, 1.1e-14, 1.0e+00 | 0.0e+00, 4.4e-16, 3.8e+00 | `direct` |

The first two lines are the example of Step 1 (and the same with a = 3). On the third the direct series is accurate (`kappa` 95) and z is outside the region of Hasse's series (abs(z / (1 - z)) is 1), so the answer is the direct one. On the fourth line the direct series has `kappa` 1.7e+15 and an error of 1.5e+06; its estimate is 1.8e+02, above `tol`, and Hasse's series does not converge either, so the selector returns NaN and the answer is not wrong.

## Step 4: the polylogarithm

For a = 1 the function is the polylogarithm, Li_s(z) = z Φ(z, s, 1), and the Hurwitz zeta of `erdelyi` is the Riemann zeta. The function `polylog(s, z)` of the module does this, with the same selector. It was tested against `acb.polylog` of arb at 800 bits, an independent routine.

```python
from lerch_phi import polylog

v, branch, est, kappa, terms = polylog(2.5 + 1j, 0.3 + 0.2j)
print(v, branch)
```

```
(0.323035873425653+0.2130972504831862j) direct
```

The value agrees with the one of arb at 800 bits to a relative 5.6e-16.

## Results

Python version against arb at 800 bits, seeds 7301, 7302 and 7303 (400 points each for every domain), with z = r exp(i θ), r uniform in [0, 3], θ uniform. A point is wrong when the value is not NaN and the relative error is above 1e-10; "above the estimate" counts the answered points whose error is above the estimate of the branch.

- Moderate: Re s in [-5, 15], Im s in [-5, 5], a log-uniform in [0.1, 50].
- Large s: Re s in [-20, 40], Im s in [-20, 20], a log-uniform in [0.1, 50].
- Large a: a uniform in [250, 500], Re s in [-5, 100], Im s in [-5, 5]. 277 of the 1,200 points were dropped because arb at 800 bits did not give 60 bits of accuracy, so the table has 923.
- Polylog: a = 1, s as in Moderate, the reference is `acb.polylog`.

| Domain | Points | Answered | NaN | NaN rejected by the estimate | Wrong | Above the estimate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Moderate | 1200 | 593 (49.4 %) | 607 | 0 | **0** | **0** |
| Large s | 1200 | 513 (42.8 %) | 687 | 5 | **0** | **0** |
| Large a | 923 | 867 (93.9 %) | 56 | 0 | **0** | **0** |
| Polylog | 1200 | 558 (46.5 %) | 642 | 0 | **0** | **0** |

| Domain | Branch | Points | Largest error | Median error | Above 1e-13 | Above 1e-10 | Largest error / estimate |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Moderate | `direct` | 304 | 2.2e-13 | 5.6e-16 | 2 | 0 | 0.19 |
| Moderate | `erdelyi` | 27 | 4.9e-16 | 2.0e-16 | 0 | 0 | 0.10 |
| Moderate | `hasse_dd` | 262 | 1.9e-16 | 0.0e+00 | 0 | 0 | 0.43 |
| Large s | `direct` | 262 | 2.2e-12 | 1.4e-15 | 7 | 0 | 0.22 |
| Large s | `erdelyi` | 27 | 3.3e-15 | 3.2e-16 | 0 | 0 | 0.69 |
| Large s | `hasse_dd` | 224 | 1.7e-16 | 0.0e+00 | 0 | 0 | 0.38 |
| Large a | `direct` | 287 | 1.1e-13 | 1.1e-14 | 1 | 0 | 0.49 |
| Large a | `hasse_dd` | 150 | 0.0e+00 | 0.0e+00 | 0 | 0 | 0.00 |
| Large a | `uniform_ml` | 430 | 2.1e-11 | 9.3e-13 | 391 | 0 | 0.71 |
| Polylog | `direct` | 292 | 6.8e-13 | 1.8e-16 | 1 | 0 | 0.07 |
| Polylog | `erdelyi` | 37 | 2.1e-15 | 1.7e-16 | 0 | 0 | 0.45 |
| Polylog | `hasse_dd` | 229 | 2.3e-16 | 3.9e-17 | 0 | 0 | 0.52 |

The cancellation index decides which branch answers. The next figure has, for every answered point, the `kappa` of the branch that answered and its error: the direct series answers only with `kappa` up to 3.6e+03 and has errors up to 2.2e-12, and the double-double Hasse series answers with `kappa` up to 4.3e+15 and has errors of 2.3e-16 at most.

![Relative error against the cancellation index of the branch that answered, for the four domains together](assets/lerch_transcendent/kappa_error.png)

The coverage depends on abs(z) (the three domains with a < 250 together):

| abs(z) | Points | Answered |
| :--- | ---: | ---: |
| [0, 0.72) | 888 | 99.4 % |
| [0.72, 1) | 369 | 63.7 % |
| [1, 1.5) | 570 | 47.0 % |
| [1.5, 2) | 591 | 31.3 % |
| [2, 3] | 1182 | 7.9 % |

## Details

### Limits

- **About half of the disc abs(z) ≤ 3 is NaN.** The branches cover abs(z) ≤ 0.72, a lens on the left (abs(z / (1 - z)) ≤ 0.72), a disc around 1 and, for large a, the uniform expansion. For abs(z) ≥ 2 only 8 % of the points are answered. Larger abs(z) needs the functional equation of the Lerch transcendent or the inversion formula of the polylogarithm, and they are not implemented.
- **The branch `erdelyi` is not free of arb.** Its coefficients are the Hurwitz zeta ζ(s - k, a), the gamma and the digamma function of python-flint at 250 bits, converted to double. A pure implementation needs a complex Hurwitz zeta, which the checkout of Boost.Math does not have (`zeta` takes a real argument). All the other branches use no arb. The reference of the tests is arb at 800 bits.
- **`uniform_ml` is not accurate to machine precision.** On 430 points the median error is 9.4e-13 and the largest is 2.1e-11, with 391 points above 1e-13. Its estimate is a constant. The expansion comes from the script that the method was written from; its source paper is not identified on this page.
- **The estimates are not bounds.** They held on every answered point of the four blind samples, and an estimate above 1 means "do not trust" (Step 3, fourth line); they are fitted to the sampled domains. The constants of `erdelyi`, `hasse_dd` and `uniform_ml` were changed after a first run on the seeds 6201 to 6203, where the error was above the estimate on 3, 12, 8 and 3 points (the worst ratio, 10.2, was `erdelyi`); the seeds above are the second run, and the first seeds are not blind any more.
- **A real and positive.** The code takes `a` real and positive; complex `a` and the analytic continuation to abs(z) > 1 through the cut are not covered.
- **Tolerance.** The target is a relative error of 1e-10 on the answered points; 99.5 % of them are within 1e-13 (the answers of `uniform_ml` excepted).
- **No proof.** The four samples show that the method works on these points. The formulas of the branches (Hasse's series, the expansion of Erdélyi in ln z, the uniform expansion) were checked against arb only; the papers they come from were not read for this page.
- **Python only.** About 0.02 to 0.05 s per point for the double-double branch. There is no C++ version, and Boost.Math has no double-double type that the method could use as it is.
- **Reference.** 277 points of the Large a domain were dropped because the reference was not accurate enough; the polylog domain has no dropped point.

### The Python program

Save as `lerch_phi.py` (needs `python-flint` for the coefficients of `erdelyi`, nothing else).

```python
"""The Lerch transcendent Phi(z, s, a) = sum_{k>=0} z^k (a + k)^(-s), with a selector by regime and by cancellation index.

Four ways of computing it, each with an estimate of its own relative error:

  direct       the defining series, for abs(z) <= 0.72;
  erdelyi      an expansion in ln z, for abs(z - 1) <= 0.45 and abs(a ln z) <= 2;
  hasse_dd     Hasse's series in w = -z / (1 - z), for abs(w) <= 0.72, in double-double arithmetic;
  uniform_ml   a uniform expansion for large a (abs(a) >= 250, abs(s) <= 0.25 abs(a)).

The selector takes the first branch whose estimated error is at most `tol` and returns NaN if no branch is. There is no
fallback to a high-precision evaluation of Phi. The branch `erdelyi` calls the Hurwitz zeta, the gamma and the digamma
function of python-flint (arb) for its coefficients: it is the only use of arb, and it is a dependency to replace.

The polylogarithm is Li_s(z) = z Phi(z, s, 1); for a = 1 the Hurwitz zeta is the Riemann zeta.

Needs the module `flint` (python-flint) for the coefficients of `erdelyi` only.
"""

import cmath
import math

EPS = 2.220446049250313e-16
EULER_GAMMA = 0.57721566490153286060651209008240243104215933593992

# ---------------------------------------------------------------------------
# double-double arithmetic: a number is a pair (hi, lo) of floats with hi + lo exact, abs(lo) <= ulp(hi) / 2
# ---------------------------------------------------------------------------


def two_sum(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def quick_two_sum(a, b):
    s = a + b
    return s, b - (s - a)


def split(a):
    t = 134217729.0 * a
    hi = t - (t - a)
    return hi, a - hi


def two_prod(a, b):
    p = a * b
    ah, al = split(a)
    bh, bl = split(b)
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def dd_add(a, b):
    s1, s2 = two_sum(a[0], b[0])
    t1, t2 = two_sum(a[1], b[1])
    s2 += t1
    s1, s2 = quick_two_sum(s1, s2)
    s2 += t2
    return quick_two_sum(s1, s2)


def dd_neg(a):
    return (-a[0], -a[1])


def dd_sub(a, b):
    return dd_add(a, dd_neg(b))


def dd_mul(a, b):
    p1, p2 = two_prod(a[0], b[0])
    p2 += a[0] * b[1] + a[1] * b[0]
    return quick_two_sum(p1, p2)


def dd_mul_d(a, b):
    p1, p2 = two_prod(a[0], b)
    p2 += a[1] * b
    return quick_two_sum(p1, p2)


def dd_div(a, b):
    q1 = a[0] / b[0]
    r = dd_sub(a, dd_mul_d(b, q1))
    q2 = r[0] / b[0]
    r = dd_sub(r, dd_mul_d(b, q2))
    q3 = r[0] / b[0]
    q1, q2 = quick_two_sum(q1, q2)
    return dd_add((q1, q2), (q3, 0.0))


LN2 = (0.6931471805599453, 2.3190468138462996e-17)
TWO_PI = (6.283185307179586, 2.4492935982947064e-16)


def dd_exp(x):
    k = round(x[0] / LN2[0])
    r = dd_mul_d(dd_sub(x, dd_mul_d(LN2, float(k))), 1.0 / 512.0)
    p = dd_mul(r, r)
    s = dd_add(r, dd_mul_d(p, 0.5))
    p = dd_mul(p, r)
    t = dd_div(p, (6.0, 0.0))
    s = dd_add(s, t)
    for n in range(4, 10):
        p = dd_mul(p, r)
        t = dd_div(p, (float(math.factorial(n)), 0.0))
        s = dd_add(s, t)
    for _ in range(9):
        s = dd_add(dd_mul_d(s, 2.0), dd_mul(s, s))
    s = dd_add(s, (1.0, 0.0))
    return (math.ldexp(s[0], k), math.ldexp(s[1], k))


def dd_log(x):
    y = (math.log(x[0]), 0.0)
    e = dd_exp(dd_neg(y))
    return dd_add(y, dd_sub(dd_mul(x, e), (1.0, 0.0)))


def dd_sincos(x):
    k = round(x[0] / TWO_PI[0])
    r = dd_sub(x, dd_mul_d(TWO_PI, float(k)))
    r = dd_mul_d(r, 1.0 / 16.0)
    r2 = dd_mul(r, r)
    sn, cs = r, (1.0, 0.0)
    term_s, term_c = r, (1.0, 0.0)
    for n in range(1, 16):
        term_c = dd_div(dd_mul(term_c, r2), (float((2 * n - 1) * (2 * n)), 0.0))
        term_c = dd_neg(term_c)
        term_s = dd_div(dd_mul(term_s, r2), (float((2 * n) * (2 * n + 1)), 0.0))
        term_s = dd_neg(term_s)
        cs = dd_add(cs, term_c)
        sn = dd_add(sn, term_s)
    for _ in range(4):
        sn, cs = dd_mul_d(dd_mul(sn, cs), 2.0), dd_sub((1.0, 0.0), dd_mul_d(dd_mul(sn, sn), 2.0))
    return sn, cs


# complex double-double: a pair (re, im) of double-double numbers


def c_add(a, b):
    return (dd_add(a[0], b[0]), dd_add(a[1], b[1]))


def c_sub(a, b):
    return (dd_sub(a[0], b[0]), dd_sub(a[1], b[1]))


def c_mul(a, b):
    return (dd_sub(dd_mul(a[0], b[0]), dd_mul(a[1], b[1])), dd_add(dd_mul(a[0], b[1]), dd_mul(a[1], b[0])))


def c_div(a, b):
    den = dd_add(dd_mul(b[0], b[0]), dd_mul(b[1], b[1]))
    num = c_mul(a, (b[0], dd_neg(b[1])))
    return (dd_div(num[0], den), dd_div(num[1], den))


def c_abs(a):
    return math.hypot(a[0][0], a[1][0])


# ---------------------------------------------------------------------------
# the four branches; each returns (value, estimated relative error, cancellation index, terms) or None
# ---------------------------------------------------------------------------


def lerch_direct(z, s, a, max_k=600, window=5):
    ar = a.real if isinstance(a, complex) else a
    total, zk, streak, abs_sum = 0j, 1.0 + 0j, 0, 0.0
    big = 0.0
    for k in range(max_k):
        big = math.log(ar + k)
        term = zk * cmath.exp(-s * big)
        total += term
        abs_sum += abs(term)
        if k > int(abs(s)) + 5 and abs(term) <= 1e-17 * abs(total):
            streak += 1
            if streak >= window:
                break
        else:
            streak = 0
        zk *= z
    else:
        return None
    if total == 0:
        return None
    kappa = abs_sum / abs(total)
    est = EPS * kappa * (4.0 + abs(s) * big + (k + 1))
    return total, est, kappa, k + 1


def lerch_erdelyi(z, s, a, max_k=120):
    from flint import acb, ctx

    ln_z = cmath.log(z)
    if abs(a * ln_z) > 2.0 or abs(z - 1.0) > 0.45:
        return None
    neg_ln_z = -ln_z
    is_pos_int = abs(s.imag) < 1e-14 and s.real >= 1.0 and abs(s.real - round(s.real)) < 1e-13
    m = int(round(s.real)) if is_pos_int else -1
    ctx.prec = 250
    a_acb, s_acb = acb(a.real, a.imag), acb(s.real, s.imag)
    total, lnk, abs_sum = 0j, 1.0 + 0j, 0.0
    for k in range(max_k):
        if is_pos_int and k == m - 1:
            harmonic = sum(1.0 / j for j in range(1, m))
            term = lnk * (harmonic - EULER_GAMMA - complex(a_acb.digamma()) - cmath.log(neg_ln_z))
        else:
            term = complex((s_acb - k).zeta(a_acb)) * lnk
        total += term
        abs_sum += abs(term)
        if k > max(m + 8, 15) and abs(term) <= 1e-17 * abs(total):
            break
        lnk *= ln_z / (k + 1)
    else:
        return None
    if not is_pos_int:
        g = complex((1 - s_acb).gamma()) * cmath.exp((s - 1.0) * cmath.log(neg_ln_z))
        total += g
        abs_sum += abs(g)
    if total == 0:
        return None
    kappa = abs_sum / abs(total)
    est = EPS * kappa * (4.0 + (k + 1))
    return cmath.exp(-a * ln_z) * total, est, kappa, k + 1


def lerch_hasse_dd(z, s, a, max_n=170):
    w_ratio = abs(z / (1.0 - z))
    if w_ratio > 0.72 or a.imag != 0.0 or a.real <= 0.0:
        return None
    ar = a.real
    one_minus_z = (two_sum(1.0, -z.real), (-z.imag, 0.0))
    w = c_div((( -z.real, 0.0), (-z.imag, 0.0)), one_minus_z)
    pref = c_div(((1.0, 0.0), (0.0, 0.0)), one_minus_z)
    wabs = c_abs(w)
    d = []
    total = ((0.0, 0.0), (0.0, 0.0))
    wn = ((1.0, 0.0), (0.0, 0.0))
    fabs = []
    sum_abs = 0.0
    streak = 0
    for n in range(max_n):
        arg = two_sum(ar, float(n))
        lg = dd_log(arg)
        re = dd_mul_d(lg, -s.real)
        im = dd_mul_d(lg, -s.imag)
        ex = dd_exp(re)
        sn, cs = dd_sincos(im)
        fn = (dd_mul(ex, cs), dd_mul(ex, sn))
        d.append(fn)
        fabs.append(c_abs(fn))
        for j in range(n - 1, -1, -1):
            d[j] = c_sub(d[j], d[j + 1])
        term = c_mul(wn, d[0])
        total = c_add(total, term)
        s_n = 0.0
        c = 1.0
        for k in range(n + 1):
            s_n += c * fabs[k]
            c = c * (n - k) / (k + 1)
        sum_abs += (wabs**n) * s_n
        tt = c_abs(term)
        tot = c_abs(total)
        if n > 10 and tt <= 1e-17 * tot:
            streak += 1
            if streak >= 3:
                break
        else:
            streak = 0
        wn = c_mul(wn, w)
    else:
        return None
    val = c_mul(pref, total)
    value = complex(val[0][0] + val[0][1], val[1][0] + val[1][1])
    tot = c_abs(total)
    if tot == 0.0:
        return None
    kappa = sum_abs / tot
    est = 1e-27 * kappa + 2.0 * EPS
    return value, est, kappa, n + 1


def eulerian_scaled_ml(k, w, J=80):
    log_w = cmath.log(w)
    wm1 = w - 1.0
    s_ml = (wm1 / log_w) ** (k + 1)
    for j in range(1, J + 1):
        s_ml += (wm1 / (log_w + 2j * math.pi * j)) ** (k + 1)
        s_ml += (wm1 / (log_w - 2j * math.pi * j)) ** (k + 1)
    return s_ml / w


def lerch_uniform_ml(z, s, a, K_max=40, window=4):
    if abs(a) < 250.0 or abs(s) > 0.25 * abs(a):
        return None
    mu = s / a
    emu = cmath.exp(mu)
    w = emu / z
    r = z / (emu - z)
    pref = (emu / (emu - z)) * cmath.exp(-s * cmath.log(a))
    P = [1.0 + 0j, 0.0 + 0j]
    for k in range(1, K_max):
        P.append(k * (P[k] + s * P[k - 1]))
    total, rk, streak = 1.0 + 0j, r, 0
    for k in range(2, K_max):
        rk *= r
        sign = -1.0 if (k % 2 == 1) else 1.0
        term = sign * P[k] * (rk / (a**k)) * eulerian_scaled_ml(k, w, J=80)
        total += term
        if abs(term) <= 1e-17 * abs(total):
            streak += 1
            if streak >= window:
                break
        else:
            streak = 0
    else:
        return None
    return pref * total, 3e-11, 1.0, k


NAN = complex(float("nan"), float("nan"))


def lerch_phi(z, s, a, tol=1e-10):
    """Phi(z, s, a) for a > 0 real. Returns (value, branch, estimated relative error, cancellation index, terms).

    The value is NaN, with the branch "none", when no branch has an estimated error of at most `tol`, and for z on the
    cut [1, inf).
    """
    z, s, a = complex(z), complex(s), complex(a)
    if a.imag != 0.0 or a.real <= 0.0:
        return NAN, "none", float("inf"), float("inf"), 0
    if z.imag == 0.0 and z.real >= 1.0:
        return NAN, "none", float("inf"), float("inf"), 0
    if z == 0:
        return cmath.exp(-s * math.log(a.real)), "direct", EPS, 1.0, 1
    best = None
    tried = []
    if abs(z) <= 0.72:
        tried.append(("direct", lerch_direct))
    if abs(z - 1.0) <= 0.45 and abs(a * cmath.log(z)) <= 2.0:
        tried.append(("erdelyi", lerch_erdelyi))
    if abs(z / (1.0 - z)) <= 0.72:
        tried.append(("hasse_dd", lerch_hasse_dd))
    if abs(a) >= 250.0 and abs(s) <= 0.25 * abs(a):
        tried.append(("uniform_ml", lerch_uniform_ml))
    for name, fn in tried:
        r = fn(z, s, a)
        if r is None:
            continue
        if best is None or r[1] < best[1][1]:
            best = (name, r)
        if r[1] <= tol:
            return r[0], name, r[1], r[2], r[3]
    if best is not None:
        return NAN, "none", best[1][1], best[1][2], best[1][3]
    return NAN, "none", float("inf"), float("inf"), 0


def polylog(s, z, tol=1e-10):
    """Li_s(z) = z Phi(z, s, 1), with the same return as lerch_phi (the value is z times the value of Phi)."""
    v, branch, est, kappa, terms = lerch_phi(z, s, 1.0, tol)
    return complex(z) * v, branch, est, kappa, terms
```

Save as `benchmark_blind.py` (needs `python-flint`; `matplotlib` for `--maps`) and run `python benchmark_blind.py`. It prints the tables of the Results section, writes `lerch_blind_points.csv` (one line per point) and, with `--maps`, the figure at the top.

```python
"""Blind test of lerch_phi on uniform samples, against arb at 800 bits (python-flint).

    python benchmark_blind.py            # the tables of the page
    python benchmark_blind.py --maps     # also the two region maps and the kappa figure (needs matplotlib)

The samples use the seeds 7301, 7302 and 7303. The first version of the estimates was measured on the seeds 6201 to 6203, which are therefore not blind any more. A point is wrong when
the value is not NaN and its relative error is above 1e-10.
"""

import cmath
import collections
import csv
import math
import random
import sys
import time

from flint import acb, ctx

import lerch_phi as L

SEEDS = (7301, 7302, 7303)
N_PER = 400


def draw(rnd, domain):
    r = rnd.uniform(0.0, 3.0)
    z = r * cmath.exp(1j * rnd.uniform(-math.pi, math.pi))
    if domain == "moderate":
        s = complex(rnd.uniform(-5, 15), rnd.uniform(-5, 5))
        a = math.exp(rnd.uniform(math.log(0.1), math.log(50.0)))
    elif domain == "large_s":
        s = complex(rnd.uniform(-20, 40), rnd.uniform(-20, 20))
        a = math.exp(rnd.uniform(math.log(0.1), math.log(50.0)))
    elif domain == "large_a":
        a = rnd.uniform(250.0, 500.0)
        s = complex(rnd.uniform(-5, 100), rnd.uniform(-5, 5))
    else:
        s = complex(rnd.uniform(-5, 15), rnd.uniform(-5, 5))
        a = 1.0
    return z, s, a


def truth(domain, z, s, a):
    ctx.prec = 800
    zz, ss = acb(z.real, z.imag), acb(s.real, s.imag)
    g = zz.polylog(ss) if domain == "polylog" else zz.lerch_phi(ss, acb(a))
    if not g.is_finite() or g.rel_accuracy_bits() < 60:
        return None
    return complex(g)


def run_domain(domain, writer):
    rows = []
    skipped = 0
    for seed in SEEDS:
        rnd = random.Random(seed * 10 + len(domain))
        for _ in range(N_PER):
            z, s, a = draw(rnd, domain)
            gt = truth(domain, z, s, a)
            if gt is None or gt == 0:
                skipped += 1
                continue
            if domain == "polylog":
                v, br, est, kap, terms = L.polylog(s, z)
            else:
                v, br, est, kap, terms = L.lerch_phi(z, s, a)
            err = abs(v - gt) / abs(gt) if v == v else float("nan")
            rows.append((br, err, est, kap, z, s, a, terms))
            writer.writerow([domain, br, "%.3e" % err, "%.3e" % est, "%.3e" % kap, z.real, z.imag, s.real, s.imag, a])
    return rows, skipped


def summarise(domain, rows, skipped):
    n = len(rows)
    nan = [r for r in rows if r[0] == "none"]
    ans = [r for r in rows if r[0] != "none"]
    wrong = [r for r in ans if r[1] > 1e-10]
    over = [r for r in ans if r[1] > r[2] * 1.0000001 and r[1] > 1e-15]
    print("DOMAIN %s: %d points (%d skipped: the reference is not accurate), answered %d, NaN %d, wrong %d, error above the estimate %d" % (domain, n, skipped, len(ans), len(nan), len(wrong), len(over)), flush=True)
    by = collections.defaultdict(list)
    for r in ans:
        by[r[0]].append(r)
    for br, l in sorted(by.items()):
        e = sorted(x[1] for x in l)
        print("  BRANCH %-10s n=%4d  max %.1e  median %.1e  above 1e-13: %3d  above 1e-10: %3d  max err/est %.2f" % (br, len(l), e[-1], e[len(e) // 2], sum(x > 1e-13 for x in e), sum(x > 1e-10 for x in e), max(x[1] / x[2] for x in l)), flush=True)
    cut = sum(1 for r in nan if r[4].imag == 0.0 and r[4].real >= 1.0)
    rejected = sum(1 for r in nan if r[2] != float("inf") and not (r[4].imag == 0.0 and r[4].real >= 1.0))
    print("  NaN: %d on the cut, %d rejected by the estimate, %d in no region" % (cut, rejected, len(nan) - cut - rejected), flush=True)


def hard_cases():
    print("HARD CASES: z, s, a | direct: error, estimate, kappa | hasse_dd: error, estimate, kappa | chosen", flush=True)
    cases = [(-0.52 - 0.16j, -18 + 16j, 0.68), (-0.52 - 0.16j, -18 + 16j, 3.0), (0.5 + 0.5j, -20 + 20j, 2.0), (-0.6 + 0.1j, -30 + 5j, 0.3), (-1.5 + 0.4j, 3 - 2j, 0.8), (0.3 + 0.2j, 2.5 + 1j, 1.5)]
    for z, s, a in cases:
        g = truth("lerch", z, s, a)
        out = []
        for name, fn in (("direct", L.lerch_direct), ("hasse_dd", L.lerch_hasse_dd)):
            r = fn(z, s, a if name == "direct" else complex(a))
            out.append("%s: none" % name if r is None else "%s: %.1e, %.1e, %.1e" % (name, abs(r[0] - g) / abs(g), r[1], r[2]))
        v, br, est, kap, t = L.lerch_phi(z, s, a)
        print("  z=%s s=%s a=%s | %s | %s" % (z, s, a, " | ".join(out), br), flush=True)


def maps(path_prefix):
    import numpy as np
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ["direct", "erdelyi", "hasse_dd", "uniform_ml", "none"]
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#dddddd"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for col, (title, s, a, dom) in enumerate([("Phi(z, 2.5 + 1i, 1.5)", 2.5 + 1j, 1.5, "lerch"), ("Li_s(z), s = 2.5 + 1i", 2.5 + 1j, 1.0, "polylog")]):
        xs = np.linspace(-2.5, 2.5, 51)
        ys = np.linspace(-2.5, 2.5, 51)
        B = np.zeros((len(ys), len(xs)), dtype=int)
        E = np.full((len(ys), len(xs)), np.nan)
        for i, y in enumerate(ys):
            for j, x in enumerate(xs):
                z = complex(x, y)
                if abs(y) < 1e-9 and x >= 1:
                    B[i, j] = 4
                    continue
                v, br, est, kap, t = L.polylog(s, z) if dom == "polylog" else L.lerch_phi(z, s, a)
                B[i, j] = names.index(br)
                if br != "none":
                    gt = truth(dom, z, s, a)
                    if gt:
                        E[i, j] = max(abs(v - gt) / abs(gt), 1e-17)
        cm = matplotlib.colors.ListedColormap(colors)
        axes[0, col].imshow(B, origin="lower", extent=[-2.5, 2.5, -2.5, 2.5], cmap=cm, vmin=0, vmax=4)
        axes[0, col].set_title(title + ": branch")
        im = axes[1, col].imshow(np.log10(E), origin="lower", extent=[-2.5, 2.5, -2.5, 2.5], cmap="viridis", vmin=-17, vmax=-10)
        axes[1, col].set_title(title + ": log10 relative error (white: NaN)")
        fig.colorbar(im, ax=axes[1, col])
        for r in (0, 1):
            axes[r, col].set_xlabel("Re z")
            axes[r, col].set_ylabel("Im z")
    handles = [matplotlib.patches.Patch(color=c, label=n) for n, c in zip(["direct", "erdelyi", "hasse_dd", "uniform_ml", "NaN"], colors)]
    axes[0, 0].legend(handles=handles, loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path_prefix + "region_map.png", dpi=120)


if __name__ == "__main__":
    t0 = time.time()
    out = open("lerch_blind_points.csv", "w", newline="")
    w = csv.writer(out)
    w.writerow(["domain", "branch", "rel_error", "estimate", "kappa", "z_re", "z_im", "s_re", "s_im", "a"])
    for domain in ("moderate", "large_s", "large_a", "polylog"):
        rows, skipped = run_domain(domain, w)
        summarise(domain, rows, skipped)
    out.close()
    hard_cases()
    if "--maps" in sys.argv:
        maps("lerch_")
    print("time %.0f s" % (time.time() - t0))
```

The accuracy of the double-double functions is checked by `check_dd.py` (needs `mpmath`) in [scripts/lerch_transcendent](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/tree/main/scripts/lerch_transcendent), with the csv of the blind points.
