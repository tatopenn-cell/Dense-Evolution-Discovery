# hyp2f1 for Re(z) < 0: cancellation and early stop

The Gauss function 2F1(a, b; c; z) of SciPy and `xsf` loses every digit for some parameters when Re(z) < 0 and abs(z) < 1.1. This page shows why, and a method (`hyp2f1_ariadne`) that fixes the two causes with about 100 terms per point.

![Four maps on the left half-disc: the cancellation index of the two orders, the error of SciPy and the error of hyp2f1_ariadne](assets/hyp2f1_ariadne/maps.png)

In the figure, each pixel is a value of z with Re z < 0 and abs(z) < 1.1, for one set of parameters, 106,188 points in all. **The two maps on the left** show how many digits each order of a and b throws away: order (a, b) loses all of them except near z = 0, order (b, a) almost none. **The third map** is the error of SciPy 1.18.1, above 1e-10 on 102,826 points. **The last one** is the error of `hyp2f1_ariadne` (Python): at most 7.5e-13, median 1.1e-16. The small disc next to z = 0 is where the first order is good enough and is kept.

The figure and `maps.csv` come from `python maps.py` in `scripts/hyp2f1_ariadne/`, with Arb as reference; `ariadne_python.py` there is the method of the program in Details.

## Step 1: see the problem

Compare SciPy with a 50-digit reference at the first example of [scipy/xsf#689](https://github.com/scipy/xsf/issues/689).

```python
import mpmath as mp
from scipy.special import hyp2f1

mp.mp.dps = 50
a, b, c = -57.25, 3.2e-8, -60.249999968
print(hyp2f1(a, b, c, -1 + 0j))
print(complex(mp.hyp2f1(a, b, c, -1)))
```

SciPy 1.15.3 returns `-626713319.8425177`; the true value is `0.9999999786227325`. The first printed value is not close to the second, not even in sign.

## Step 2: the same function in two orders

2F1(a, b; c; z) is symmetric in a and b. For Re(z) < 0 the Pfaff transformation (DLMF 15.8.1) writes it as a series in w = z / (z - 1), and the series can be started from a or from b.

```python
import cmath

a, b, c = -57.25, 3.2e-8, -60.249999968
z = -1 + 0j

def pf(p, q, c, z, n=300):
    w, t, s = z / (z - 1), 1 + 0j, 1 + 0j
    for k in range(n):
        t *= (p + k) * (c - q + k) / ((c + k) * (k + 1)) * w
        s += t
    return cmath.exp(-p * cmath.log(1 - z)) * s

print(pf(a, b, c, z))
print(pf(b, a, c, z))
```

The first order gives `-19104374759.776268`, the second gives `0.9999999786227325`. The series in w always converges here, because abs(z - 1)^2 >= abs(z)^2 + 1 for Re(z) < 0, which gives abs(w) < 0.74. The two orders are the same function: the difference is only the size of the prefactor. For order `(a, b)` the prefactor is 2^57.25, so the series has to cancel down to about 2^-57 and double precision has nothing left.

## Step 3: measure the cancellation

The index `kappa` is the sum of the magnitudes of the terms divided by the magnitude of their sum. It says how many digits the sum throws away.

```python
a, b, c = -57.25, 3.2e-8, -60.249999968
z = -1 + 0j

def kappa(p, q, c, z, n=300):
    w, t, s, sa = z / (z - 1), 1 + 0j, 1 + 0j, 1.0
    for k in range(n):
        t *= (p + k) * (c - q + k) / ((c + k) * (k + 1)) * w
        s += t
        sa += abs(t)
    return sa / abs(s)

print(f"{kappa(a, b, c, z):.1e}")
print(f"{kappa(b, a, c, z):.1e}")
```

Order `(a, b)` gives `1.1e+17` and order `(b, a)` gives `1.0e+00`. A `kappa` of 1e17 means that more than 16 digits are lost. The rule of the method: sum `(a, b)` first; if `kappa` is at most 100, keep it; otherwise sum `(b, a)` too and keep the order with the smaller `kappa`. A fixed rule on a and b is not enough: swapping when `abs(b) < abs(a)` leaves 45 wrong points on Set A and 131 on Set B (see Results).

## Step 4: the second cause, the series stops too early

The usual stop is the first term that is smaller than 1e-15 times the sum. With large parameters the terms can be small at the start and grow later.

```python
import cmath
import mpmath as mp

mp.mp.dps = 50
a, b, c = 0.007, -41.4, -43.96
z = -0.216 + 0.996j

def pf(p, q, c, z, stop):
    w, t, s = z / (z - 1), 1 + 0j, 1 + 0j
    for k in range(3000):
        t *= (p + k) * (c - q + k) / ((c + k) * (k + 1)) * w
        s += t
        if stop and abs(t) <= 1e-15 * abs(s):
            break
    return cmath.exp(-p * cmath.log(1 - z)) * s, k + 1

ref = complex(mp.hyp2f1(a, b, c, z))
for stop in (True, False):
    r, n = pf(a, b, c, z, stop)
    print(n, abs(r - ref) / abs(ref))
```

The first line printed is `8 1.4247603680924991e-07`: the series stops after 8 terms with a relative error of 1.4e-7. The second line is `3000 1.1740840489133529e-13`: summing without stopping gives 1e-13. The method does not stop before `n = ceil(max(abs(a), abs(b), abs(c))) + 1`, and then only after 5 consecutive terms that are small against the sum, small against the sum of all magnitudes so far, and strictly smaller than the term before. This is the problem of [scipy/xsf#470](https://github.com/scipy/xsf/issues/470).

## Step 5: when both orders cancel, double-double

For some parameters both orders have a large `kappa`. If the chosen `kappa` is above 1e6, both orders are summed again in double-double arithmetic (about 32 digits), with `c - q` computed exactly: a rounded `c - q` is enough to destroy a sum whose `kappa` is 1e17. The order with the smaller `kappa` is kept.

## Results

Python version against mpmath at 80 digits (the 40-digit and 80-digit values agree to 1e-12 on every point), seed 689. A point is wrong when the relative error is above 1e-10.

- Set A: 1000 points of the family of scipy/xsf#689 (c in [-80, -2], a - c in [0.5, 5], abs(b) in [1e-12, 0.1], either order, Re(z) < 0, abs(z) <= 1.1).
- Set B: 1000 generic points (a, b, c in [-30, 30], Re(z) < 0, abs(z) <= 1.1).

| Method | Set A wrong | Set B wrong | Mean terms per point |
| :--- | :---: | :---: | :---: |
| Current xsf rule on this branch (Python emulation) | 336 | 152 | - |
| Full 3000-term sum in both orders, order chosen by `kappa` | 7 | 57 | 6000 |
| Full 3000-term sum in both orders, best order chosen with the reference (lower bound, not usable) | 7 | 56 | 6000 |
| `hyp2f1_ariadne` | **0** | **0** | **123.0** (A), **95.6** (B) |

Double-double was needed on 9 points of Set A and 71 points of Set B.

![Relative error of 2F1(-57.25, 3.2e-8; -60.249999968; z) over the left half-disc: current rule in red, hyp2f1_ariadne in blue](assets/hyp2f1_ariadne/error_surface.png)

Red is the current rule, blue is `hyp2f1_ariadne`, both against mpmath at 80 digits on 964 points of one parameter set. The current rule is wrong (relative error above 1e-10) on 932 of them, with a maximum error of 1.2e12. `hyp2f1_ariadne` has a maximum error of 1.8e-14 and no wrong point.

## Step 6: the same in C99

The C version has no dependencies and no external library: `hyp2f1_ariadne.h`, `hyp2f1_ariadne.c` and a test `main.c` are in [scripts/hyp2f1_ariadne](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/tree/main/scripts/hyp2f1_ariadne).

```bash
gcc -O2 -std=c99 -Wall -Wextra main.c hyp2f1_ariadne.c -lm -o test_ariadne
./test_ariadne
```

The test checks 6 reference points computed with mpmath at 60 digits and the NaN return outside the region. The relative error is below 8e-16 on all 6, and both orders of the first example of scipy/xsf#689 give `0.9999999786227325`. Do not use `-ffast-math`: the double-double sums need strict IEEE-754 arithmetic.

## Details

### Limits

- Only the branch Re(z) < 0, abs(z) < 1.1. Real `x`, the other transformations and the other regions of `z` are not touched.
- The sets are random (seed 689): they show that the method works on these points, not on every input.
- The 2000-point benchmark was run only in Python. The C version was checked on 6 points.
- "Current xsf rule" is a Python emulation of the branch in `xsf/hyp2f1.h` (same stopping rule, 3000 terms at most), not the compiled library. On Set A it reproduces the 336 wrong points reported in scipy/xsf#689.
- The prefactor (1 - z)^(-p) is computed in double. It gave no error on the points above and it has not been checked with a much larger `kappa`.
- Outside the region, or with c a non-positive integer, the C function returns NaN in both parts.

### The Python program

Save as `benchmark_python.py` (needs `mpmath`) and run `python benchmark_python.py`. It prints the table of the Results section.

```python
import cmath, math, random
import mpmath as mp

EPS = 1e-15
MAXIT = 3000
WINDOW = 5
TAU = 100.0
KAPPA_DD = 1e6

def ts(a,b):
    s=a+b; bb=s-a; return s,(a-(s-bb))+(b-bb)
def qts(a,b):
    s=a+b; return s,b-(s-a)
def sp(a):
    c=134217729.0*a; h=c-(c-a); return h,a-h
def tp(a,b):
    p=a*b; ah,al=sp(a); bh,bl=sp(b)
    return p,((ah*bh-p)+ah*bl+al*bh)+al*bl
def add(x,y):
    s,e=ts(x[0],y[0]); t,f=ts(x[1],y[1]); e+=t; s,e=qts(s,e); e+=f; return qts(s,e)
def neg(x): return (-x[0],-x[1])
def mul(x,y):
    p,e=tp(x[0],y[0]); e+=x[0]*y[1]+x[1]*y[0]; return qts(p,e)
def div(x,y):
    q1=x[0]/y[0]; r=add(x,neg(mul((q1,0.0),y)))
    q2=r[0]/y[0]; r=add(r,neg(mul((q2,0.0),y)))
    q3=r[0]/y[0]; s=qts(q1,q2); return add(s,(q3,0.0))
def cmul(x,y):
    return (add(mul(x[0],y[0]),neg(mul(x[1],y[1]))),add(mul(x[0],y[1]),mul(x[1],y[0])))
def cadd(x,y): return (add(x[0],y[0]),add(x[1],y[1]))
def cabs(x): return math.hypot(x[0][0],x[1][0])
def wdd(z):
    dr=ts(z.real,-1.0); di=(z.imag,0.0)
    nr=add(mul((z.real,0.0),dr),mul(di,di)); ni=add(mul(di,dr),neg(mul((z.real,0.0),di)))
    den=add(mul(dr,dr),mul(di,di)); return (div(nr,den),div(ni,den))
def ser_dd(p,q,c,z,M=5,MAXIT=3000,EPS=1e-15):
    a=p; b=ts(c,-q)
    w=wdd(z); one=((1.0,0.0),(0.0,0.0)); t=one; s=one; sa=1.0
    kmin=math.ceil(max(abs(a),abs(b[0]),abs(c)))+1; streak=0; prevabs=None
    for n in range(MAXIT):
        an=ts(a,float(n)); bn=add(b,(float(n),0.0)); cn=ts(c,float(n))
        den=mul(cn,(float(n+1),0.0))
        if den[0]==0: break
        f=div(mul(an,bn),den)
        t=cmul(cmul(t,((f),(0.0,0.0))),w); s=cadd(s,t); sa+=cabs(t)
        if n>=kmin and cabs(t)<=EPS*cabs(s) and cabs(t)<=EPS*sa and (prevabs is None or cabs(t)<prevabs):
            streak+=1
            if streak>=M: break
        else: streak=0
        prevabs=cabs(t)
    sv=complex(s[0][0],s[1][0]); k=sa/abs(sv) if abs(sv)>0 else float('inf')
    return sv,k,n+1
def cand_dd(p,q,c,z,**kw):
    s,k,st=ser_dd(p,q,c,z,**kw)
    return cmath.exp(-p*cmath.log(1-z))*s,k,st

def ser(p, q, c, w, mode):
    a, b = p, c - q
    t = s = 1 + 0j
    sa = 1.0
    kmin = math.ceil(max(abs(a), abs(b), abs(c))) + 1
    streak = 0
    prev = None
    for n in range(MAXIT):
        t = t * (a + n) * (b + n) / ((c + n) * (n + 1)) * w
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

def order(p, q, c, z, mode):
    s, k, n = ser(p, q, c, z / (z - 1), mode)
    return cmath.exp(-p * cmath.log(1 - z)) * s, k, n

def current(a, b, c, z):
    if 0 < b < a < c:
        a, b = b, a
    return order(a, b, c, z, "xsf")[0]

def full_sum_kappa(a, b, c, z):
    r1, k1, n1 = order(a, b, c, z, "full")
    r2, k2, n2 = order(b, a, c, z, "full")
    return (r1 if k1 <= k2 else r2), n1 + n2

def full_sum_best(a, b, c, z, ref):
    r1 = order(a, b, c, z, "full")[0]
    r2 = order(b, a, c, z, "full")[0]
    return min(r1, r2, key=lambda r: abs(r - ref))

def ariadne(a, b, c, z):
    r1, k1, n1 = order(a, b, c, z, "ariadne")
    if k1 <= TAU and math.isfinite(k1):
        return r1, n1, False
    r2, k2, n2 = order(b, a, c, z, "ariadne")
    r, k = (r1, k1) if k1 <= k2 else (r2, k2)
    if k > KAPPA_DD or not math.isfinite(k):
        d1 = cand_dd(a, b, c, z)
        d2 = cand_dd(b, a, c, z)
        d = d1 if d1[1] <= d2[1] else d2
        return d[0], n1 + n2 + d1[2] + d2[2], True
    return r, n1 + n2, False

def refval(a, b, c, z):
    v = []
    for d in (40, 80):
        mp.mp.dps = d
        v.append(complex(mp.hyp2f1(a, b, c, z)))
    return v[1], abs(v[0] - v[1]) <= 1e-12 * abs(v[1])

def rz(rnd):
    r = rnd.uniform(0.01, 1.1)
    th = rnd.uniform(math.pi / 2, 3 * math.pi / 2)
    return complex(r * math.cos(th), r * math.sin(th))

def set_a(n, rnd):
    pts = []
    while len(pts) < n:
        c = rnd.uniform(-80, -2)
        a = c + rnd.uniform(0.5, 5)
        b = 10 ** rnd.uniform(-12, -1) * rnd.choice([-1, 1])
        if rnd.random() < .5:
            a, b = b, a
        z = rz(rnd)
        if z.real < 0:
            pts.append((a, b, c, z))
    return pts

def set_b(n, rnd):
    return [(*(rnd.uniform(-30, 30) for _ in range(3)), rz(rnd)) for _ in range(n)]

if __name__ == "__main__":
    rnd = random.Random(689)
    for name, gen in (("A", set_a), ("B", set_b)):
        pts = gen(1000, rnd)
        bad = dict(current=0, full_sum_kappa=0, full_sum_best=0, ariadne=0)
        terms = dict(full_sum_kappa=0, ariadne=0)
        used_dd = 0
        for a, b, c, z in pts:
            ref, ok = refval(a, b, c, z)
            assert ok
            err = lambda r: abs(r - ref) / abs(ref)
            bad["current"] += not err(current(a, b, c, z)) <= 1e-10
            r, n = full_sum_kappa(a, b, c, z)
            bad["full_sum_kappa"] += not err(r) <= 1e-10
            terms["full_sum_kappa"] += n
            bad["full_sum_best"] += not err(full_sum_best(a, b, c, z, ref)) <= 1e-10
            r, n, dd_used = ariadne(a, b, c, z)
            bad["ariadne"] += not err(r) <= 1e-10
            terms["ariadne"] += n
            used_dd += dd_used
        print(f"Set {name}: wrong points out of {len(pts)}:", bad)
        print(f"  mean terms per point: full_sum_kappa {terms['full_sum_kappa'] / len(pts):.1f}, "
              f"ariadne {terms['ariadne'] / len(pts):.1f}; double-double fallbacks: {used_dd}")
```
