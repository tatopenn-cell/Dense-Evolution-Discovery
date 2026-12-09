# hyp2f1 for abs(z) >= 1.1: the 1/z transformation

For abs(z) >= 1.1 the Gauss function 2F1(a, b; c; z) of SciPy and `xsf` is computed with the 1/z transformation, and it loses every digit when a + b - c is large. This page shows why and a fix that picks between two forms of the same sum. It follows [hyp2f1 for Re(z) < 0](hyp2f1_ariadne.md), which defines the stopping rule and the double-double arithmetic used here.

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

For `c = a + b` the factor (1 - z)^(c-a-b) is 1, so the Euler form is the same sum with a and b swapped and has the same `kappa`. For `hyp2f1(-37.25, -29.125, -66.375, 1.2 - 0.05j)`, `kappa` is 1.9e22 in both. If the chosen `kappa` is above 1e6, both forms are summed again in double-double arithmetic, with the parameters of the series computed exactly, and the one with the smaller `kappa` is kept. Double-double has about 32 digits, so the error of a sum is about 1e-32 times its `kappa`.

## Step 4: when a - b is an integer

The two gamma ratios of Step 2 are not defined when a - b is an integer. DLMF 15.8.8 replaces the sum by a finite part plus a series with logarithms and digamma functions. The program below handles this case in both forms and stops with the same rule. The first example of scipy/xsf#387 (a = 8.5, b = 6.5) goes through it.

## Step 5: the same in C++11

The same method is a header-only C++11 file with no dependency: `hyp2f1_ariadne_387.hpp`, a test `main.cpp` and the random points `points_387.csv` are in [scripts/hyp2f1_ariadne_387](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/tree/main/scripts/hyp2f1_ariadne_387). It computes the gamma ratios with `std::lgamma` and has its own digamma, so it does not need mpmath.

```bash
g++ -O2 -std=c++11 -Wall -Wextra main.cpp -o test_387
./test_387 points_387.csv
```

The test checks 6 reference cases (mpmath at 60 digits) and the NaN return for abs(z) < 1.1. The 3 cases of scipy/xsf#387 and 3 more (a - b = 1, a - b = 3, generic parameters with abs(z) = 3) pass with a relative error of 3.5e-15, 9.3e-15, 3.2e-11, 2.0e-15, 2.2e-15 and 1.9e-16. Do not use `-ffast-math`: the double-double sums need strict IEEE-754 arithmetic.

## Results

Cases of scipy/xsf#387 against mpmath at 80 digits, SciPy 1.15.3:

| Case | Arguments `(a, b, c, z)` | SciPy relative error | Method relative error | `kappa` of the chosen form | Terms | Double-double |
|---|---|---:|---:|---:|---:|:---:|
| 1 | `(8.5, 6.5, -4.25, -1+0.5j)` | 4.8e+08 | 1.1e-15 | 4.1e+01 | 1133 | no |
| 2 | `(4.3, 4.4, -4.2, -0.9+0.8j)` | 4.0e-03 | 5.8e-16 | 3.9e+01 | 1122 | no |
| 3 (`c = a + b`) | `(-37.25, -29.125, -66.375, 1.2-0.05j)` | 1.2e+06 | 2.3e-11 | 1.9e+22 | 1298 | yes |

Random points against mpmath at 80 digits (the 40-digit and 80-digit values agree to 1e-12 on every point). A point is wrong when the relative error is above 1e-10.

- Set A: 1000 points with a, b, c in [-10, 10] and 1.1 <= abs(z) <= 4 (seed 387), the family of scipy/xsf#387.
- Set C: 200 points with a, b in [-60, -5], c = a + b and 1.1 <= abs(z) <= 2 (seed 3870).

| Method | Set A wrong | Set C wrong | Mean terms per point | Double-double used |
| :--- | :---: | :---: | :---: | :---: |
| Direct 1/z form with the usual stop (Python emulation) | 38 of 1000 | 56 of 200 | - | - |
| Direct or Euler form by `kappa`, window stop, double-double | **0** of 1000 | **3** of 200 | 145.0 (A), 308.3 (C) | 0 (A), 64 (C) |

The C++ version gives the same on the same points (compiled with `zig c++`, `-std=c++11 -O2`):

| | Python | C++ |
| :--- | :---: | :---: |
| Set A, usual stop wrong | 38 | 40 |
| Set A, method wrong | 0 | 0 |
| Set A, mean terms | 145.0 | 145.0 |
| Set C, usual stop wrong | 56 | 57 |
| Set C, method wrong | 3 | 3 |
| Set C, mean terms / double-double points | 308.3 / 64 | 308.3 / 64 |

The usual stop differs by 2 and 1 points, which sit near the 1e-10 threshold; `std::lgamma` and the digamma of the header are not identical to those of mpmath.

The 3 wrong points of Set C have `kappa` between 8.9e+23 and 4.0e+28 and relative errors between 6.4e-10 and 1.6e-04, about 1e-32 times `kappa`: double-double does not have enough digits for them.

## Details

### Limits

- Only abs(z) >= 1.1, where `xsf` uses the 1/z transformation. The cases abs(z) < 1.1 are not touched.
- The Python program uses mpmath for the gamma ratios, the logarithm of -z and the digamma functions. The C++ header uses `std::lgamma` and its own digamma; with `kappa` far above 1e22 their accuracy has not been checked.
- Neither version is a patch for `xsf`: inside `xsf` the gamma and digamma of the library would be used.
- The prefactors (gamma ratios, powers of -z) are computed in double precision after the mpmath value is converted. For `kappa` above 1e22 this may limit the accuracy as much as the double-double sums do; it has not been separated.
- The cases with a - b an integer (DLMF 15.8.8) are checked on single cases (case 1 and the two limiting cases of the C++ test); they are not in Set A or Set C.
- The sets are random: they show that the method works on these points, not on every input.
- "Direct 1/z form with the usual stop" is a Python emulation of the 1/z branch of `xsf/hyp2f1.h` (stop at the first term below 1e-15 times the sum, 3000 terms at most), not the compiled library. I have not compared it with the compiled code point by point.

### The Python program

Save as `benchmark_387.py` (needs `mpmath` and `scipy`) and run `python benchmark_387.py`. It prints the three cases and the two sets.

```python
import cmath, math, random
import mpmath as mp
from scipy.special import hyp2f1

EPS = 1e-15
MAXIT = 3000
WINDOW = 5
TAU = 100.0
KAPPA_DD = 1e6

def ts(a, b):
    s = a + b; bb = s - a; return s, (a - (s - bb)) + (b - bb)
def qts(a, b):
    s = a + b; return s, b - (s - a)
def sp(a):
    c = 134217729.0 * a; h = c - (c - a); return h, a - h
def tp(a, b):
    p = a * b; ah, al = sp(a); bh, bl = sp(b)
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl
def add(x, y):
    s, e = ts(x[0], y[0]); t, f = ts(x[1], y[1]); e += t; s, e = qts(s, e); e += f; return qts(s, e)
def neg(x): return (-x[0], -x[1])
def mul(x, y):
    p, e = tp(x[0], y[0]); e += x[0] * y[1] + x[1] * y[0]; return qts(p, e)
def div(x, y):
    q1 = x[0] / y[0]; r = add(x, neg(mul((q1, 0.0), y)))
    q2 = r[0] / y[0]; r = add(r, neg(mul((q2, 0.0), y)))
    q3 = r[0] / y[0]; s = qts(q1, q2); return add(s, (q3, 0.0))
def cmul(x, y):
    return (add(mul(x[0], y[0]), neg(mul(x[1], y[1]))), add(mul(x[0], y[1]), mul(x[1], y[0])))
def cadd(x, y): return (add(x[0], y[0]), add(x[1], y[1]))
def cabs(x): return math.hypot(x[0][0], x[1][0])

def inv_z_dd(z):
    zr, zi = (z.real, 0.0), (z.imag, 0.0)
    den = add(mul(zr, zr), mul(zi, zi))
    return (div(zr, den), div(neg(zi), den))

def ser_dd(p1, p2, q1, w_dd, M=WINDOW, MAXIT=MAXIT, EPS=EPS):
    one = ((1.0, 0.0), (0.0, 0.0))
    t = one; s = one; sa = 1.0
    kmin = math.ceil(max(abs(p1[0]), abs(p2[0]), abs(q1[0]))) + 1
    streak = 0; prevabs = None
    for n in range(MAXIT):
        fn = (float(n), 0.0)
        an = add(p1, fn); bn = add(p2, fn); cn = add(q1, fn)
        den = mul(cn, (float(n + 1), 0.0))
        if den[0] == 0:
            break
        f = div(mul(an, bn), den)
        t = cmul(cmul(t, (f, (0.0, 0.0))), w_dd)
        s = cadd(s, t); sa += cabs(t)
        if n >= kmin and cabs(t) <= EPS * cabs(s) and cabs(t) <= EPS * sa and (prevabs is None or cabs(t) < prevabs):
            streak += 1
            if streak >= M:
                break
        else:
            streak = 0
        prevabs = cabs(t)
    sv = complex(s[0][0], s[1][0])
    k = sa / abs(sv) if abs(sv) > 0 else float('inf')
    return sv, k, n + 1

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

def dlmf_15_8_2(a, b, c, z, mode, use_dd=False):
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

    if not use_dd:
        w = 1.0 / z
        s1, k1, n1 = ser(a, a - c + 1.0, a - b + 1.0, w, mode)
        s2, k2, n2 = ser(b, b - c + 1.0, b - a + 1.0, w, mode)
    else:
        w = inv_z_dd(z)
        a_dd, b_dd, c_dd = (a, 0.0), (b, 0.0), (c, 0.0)
        one = (1.0, 0.0)
        s1, k1, n1 = ser_dd(a_dd, add(add(a_dd, neg(c_dd)), one), add(add(a_dd, neg(b_dd)), one), w)
        s2, k2, n2 = ser_dd(b_dd, add(add(b_dd, neg(c_dd)), one), add(add(b_dd, neg(a_dd)), one), w)

    t1, t2 = p1 * s1, p2 * s2
    val = t1 + t2
    tot_abs = abs(p1) * abs(s1) * k1 + abs(p2) * abs(s2) * k2
    kappa = tot_abs / abs(val) if abs(val) > 0 else float("inf")
    return val, kappa, n1 + n2

def order_direct(a, b, c, z, mode, use_dd=False):
    return dlmf_15_8_2(a, b, c, z, mode, use_dd)

def order_euler(a, b, c, z, mode, use_dd=False):
    pref = cmath.exp((c - a - b) * cmath.log(1.0 - z))
    val, k, n = dlmf_15_8_2(c - a, c - b, c, z, mode, use_dd)
    return pref * val, k, n

def current(a, b, c, z):
    return order_direct(a, b, c, z, "xsf")[0]

def ariadne_387(a, b, c, z):
    r1, k1, n1 = order_direct(a, b, c, z, "ariadne", False)
    if k1 <= TAU and math.isfinite(k1):
        return r1, k1, n1, False
    r2, k2, n2 = order_euler(a, b, c, z, "ariadne", False)
    r, k = (r1, k1) if k1 <= k2 else (r2, k2)
    if k > KAPPA_DD or not math.isfinite(k):
        d1 = order_direct(a, b, c, z, "ariadne", True)
        d2 = order_euler(a, b, c, z, "ariadne", True)
        d = d1 if d1[1] <= d2[1] else d2
        return d[0], d[1], n1 + n2 + d1[2] + d2[2], True
    return r, k, n1 + n2, False

def refval(a, b, c, z):
    v = []
    for d in (40, 80):
        mp.mp.dps = d
        v.append(complex(mp.hyp2f1(a, b, c, z)))
    return v[1], abs(v[0] - v[1]) <= 1e-12 * abs(v[1])

if __name__ == "__main__":
    cases = [
        ("issue #387 case 1", 8.5, 6.5, -4.25, -1 + 0.5j),
        ("issue #387 case 2", 4.3, 4.4, -4.2, -0.9 + 0.8j),
        ("issue #387 case 3 (c = a + b)", -37.25, -29.125, -66.375, 1.2 - 0.05j),
    ]
    for label, a, b, c, z in cases:
        ref, _ = refval(a, b, c, z)
        sc = hyp2f1(a, b, c, z)
        ar, k, n, dd = ariadne_387(a, b, c, z)
        print(f"{label}:")
        print(f"  scipy   : {sc} (err {abs(sc - ref)/abs(ref):.1e})")
        print(f"  mpmath  : {ref}")
        print(f"  ariadne : {ar} (err {abs(ar - ref)/abs(ref):.1e} | kappa={k:.1e}, terms={n}, dd={dd})\n")
    rnd = random.Random(387)
    bad = dict(current=0, ariadne=0)
    terms = 0
    used_dd = 0
    valid = 0
    for _ in range(1000):
        a, b, c = (rnd.uniform(-10, 10) for _ in range(3))
        if abs(a - b - round(a - b)) < 1e-8:
            continue
        r_abs = rnd.uniform(1.1, 4.0)
        th = rnd.uniform(-math.pi, math.pi)
        z = complex(r_abs * math.cos(th), r_abs * math.sin(th))
        ref, ok = refval(a, b, c, z)
        if not ok or abs(ref) == 0:
            continue
        valid += 1
        err = lambda val: abs(val - ref) / abs(ref)
        bad["current"] += not err(current(a, b, c, z)) <= 1e-10
        ar, _, n, dd = ariadne_387(a, b, c, z)
        bad["ariadne"] += not err(ar) <= 1e-10
        terms += n
        used_dd += dd
    print(f"Set A ({valid} points) | wrong (>1e-10): {bad} | mean terms: {terms/valid:.1f} | double-double: {used_dd}")

    rnd = random.Random(3870)
    bad = dict(current=0, ariadne=0)
    terms = 0
    used_dd = 0
    valid = 0
    for _ in range(200):
        a = rnd.uniform(-60, -5)
        b = rnd.uniform(-60, -5)
        if abs(a - b - round(a - b)) < 1e-6:
            continue
        c = a + b
        r_abs = rnd.uniform(1.1, 2.0)
        th = rnd.uniform(-math.pi, math.pi)
        z = complex(r_abs * math.cos(th), r_abs * math.sin(th))
        ref, ok = refval(a, b, c, z)
        if not ok or abs(ref) == 0:
            continue
        valid += 1
        err = lambda val: abs(val - ref) / abs(ref)
        bad["current"] += not err(current(a, b, c, z)) <= 1e-10
        ar, _, n, dd = ariadne_387(a, b, c, z)
        bad["ariadne"] += not err(ar) <= 1e-10
        terms += n
        used_dd += dd
    print(f"Set C ({valid} points) | wrong (>1e-10): {bad} | mean terms: {terms/valid:.1f} | double-double: {used_dd}")
```
