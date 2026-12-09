# Ariadne's thread: `hyp2f1_ariadne`

Complex Gauss hypergeometric function 2F1(a, b; c; z) for Re(z) < 0 and |z| < 1.1, in pure C99 with no dependencies.

![Relative error of 2F1(-57.25, 3.2e-8; -60.249999968; z) over the left half-disc: current xsf rule in red, hyp2f1_ariadne in blue](error_surface.png)

The red surface is the current rule on this branch; the blue one is `hyp2f1_ariadne`. Both are measured against mpmath at 80 digits on 964 points of one parameter set, the first example of scipy/xsf#689. The current rule is wrong (relative error above 1e-10) on 932 of them, with a maximum error of 1.2e12. `hyp2f1_ariadne` has a maximum error of 1.8e-14 and no wrong point.

## What it fixes

2F1(a, b; c; z) with Re(z) < 0 is computed through the Pfaff transformation

    2F1(a, b; c; z) = (1 - z)^(-p) * 2F1(p, c - q; c; w),   w = z / (z - 1),   (p, q) = (a, b) or (b, a)

(DLMF 15.8.1). For Re(z) < 0 and |z| < 1.1 the series in `w` always converges, because |z - 1|^2 >= |z|^2 + 1 there, which gives |w| < 0.74. Two problems remain, both open in scipy/xsf:

1. Cancellation (scipy/xsf#689). One of the two orders can have a huge prefactor, so its series must cancel down to almost nothing and loses every digit. A fixed rule for which order to use is wrong for part of the parameter space.
2. Early stop (scipy/xsf#470). The series stops at the first term that is small against the running sum. When the parameters are large, or one of them is tiny, the terms can stay small and then grow again, so the sum is cut before the real tail.

## How it works

The function keeps the history of the sum instead of looking at one term.

1. Horizon. The series cannot stop before `n = kmin`, with `kmin = ceil(max(|a|, |b|, |c|)) + 1`.
2. Window. After `kmin`, it stops only after 5 consecutive terms that are all smaller than `1e-15 * |S|`, smaller than `1e-15 * L` (`L` is the sum of the magnitudes of all terms so far), and strictly smaller than the term before.
3. Order. The cancellation index is `kappa = sum |t| / |sum t|`. The order `(a, b)` is summed first. If `kappa <= 100`, that is the answer. Otherwise `(b, a)` is also summed and the order with the smaller `kappa` is kept.
4. Double-double. If the chosen `kappa` is above `1e6`, both orders are summed again in double-double arithmetic (about 32 digits), with `c - q` computed exactly. The order with the smaller `kappa` is kept.

Outside the region (Re(z) >= 0 or |z| >= 1.1), or when `c` is a non-positive integer, the function returns NaN in both parts.

## Measurements

Python version of the same algorithm against mpmath at 80 digits (the 40-digit and 80-digit values agree to 1e-12 on every point). Seed 689. A point is wrong when the relative error is above 1e-10.

- Set A: 1000 points of the family of scipy/xsf#689 (`c` in [-80, -2], `a - c` in [0.5, 5], `|b|` in [1e-12, 0.1], either order, Re(z) < 0, |z| <= 1.1).
- Set B: 1000 generic points (`a`, `b`, `c` in [-30, 30], Re(z) < 0, |z| <= 1.1).

| Method | Set A wrong | Set B wrong | Mean terms per point |
| :--- | :---: | :---: | :---: |
| Current xsf rule on this branch (Python emulation) | 336 | 152 | - |
| Full 3000-term sum in both orders, order chosen by `kappa` | 7 | 57 | 6000 |
| Full 3000-term sum in both orders, best order chosen with the reference (lower bound, not usable) | 7 | 56 | 6000 |
| `hyp2f1_ariadne` | **0** | **0** | **123.0** (A), **95.6** (B) |

Double-double was needed on 9 points of Set A and 71 points of Set B. "Current xsf rule" is a Python emulation of the branch in `xsf/hyp2f1.h` (same stopping rule, 3000 terms at most), not the compiled library; on Set A it reproduces the 336 wrong points reported in scipy/xsf#689.

The C code in this folder passes 6 reference points (relative error below 8e-16 on every one, including both orders of the first example of scipy/xsf#689, which gives `0.9999999786227325`) and the NaN check outside the region. The 2000-point benchmark above was run only in Python.

## Limits

- Only the branch Re(z) < 0, |z| < 1.1. Real `x`, the other transformations and the other regions of `z` are not touched.
- Reference values come from mpmath at 80 digits; the sets are random (seed 689), so they show that the method works on these points, not on every possible input.
- The prefactor `(1 - z)^(-p)` is computed in double. It gave no error on the points above, and it has not been checked with a much larger `kappa`.

## Build and run

    gcc -O2 -std=c99 -Wall -Wextra main.c hyp2f1_ariadne.c -lm -o test_ariadne
    ./test_ariadne

Do not use `-ffast-math`: the double-double sums need strict IEEE-754 arithmetic. `fma()` from C99 is used for the exact product.

Files: `hyp2f1_ariadne.h`, `hyp2f1_ariadne.c`, `main.c`, `error_surface.png`.

## Reproduce the Python measurements

Save as `benchmark_python.py` (needs `mpmath`) and run `python benchmark_python.py`:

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

Save as `plot_error_surface.py` in the same folder (needs `numpy` and `matplotlib`) to draw the figure at the top:

```python
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from benchmark_python import current, ariadne, refval

a, b, c = -57.25, 3.2e-8, -60.249999968
xs = np.linspace(-1.08, -0.02, 30)
ys = np.linspace(-1.08, 1.08, 41)
X, Y = np.meshgrid(xs, ys)
Ecur = np.full(X.shape, np.nan)
Eari = np.full(X.shape, np.nan)
for i in range(X.shape[0]):
    for j in range(X.shape[1]):
        z = complex(X[i, j], Y[i, j])
        if abs(z) >= 1.1:
            continue
        ref = refval(a, b, c, z)[0]
        Ecur[i, j] = abs(current(a, b, c, z) - ref) / abs(ref)
        Eari[i, j] = abs(ariadne(a, b, c, z)[0] - ref) / abs(ref)
floor = 1e-17
L = lambda E: np.log10(np.maximum(E, floor))
fig = plt.figure(figsize=(9, 6.5))
ax = fig.add_subplot(111, projection="3d")
ax.plot_surface(X, Y, L(Ecur), color="#c0392b", alpha=0.85, linewidth=0, antialiased=True)
ax.plot_surface(X, Y, L(Eari), color="#1f77b4", alpha=0.95, linewidth=0, antialiased=True)
ax.set_xlabel("Re z")
ax.set_ylabel("Im z")
ax.set_zlabel("log10 relative error")
ax.set_title("2F1(-57.25, 3.2e-8; -60.249999968; z), Re z < 0, |z| < 1.1")
ax.view_init(elev=24, azim=-58)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([0], [0], color="#c0392b", lw=6, label="current xsf rule"),
                   Line2D([0], [0], color="#1f77b4", lw=6, label="Ariadne (hyp2f1_ariadne)")], loc="upper left")
fig.tight_layout()
fig.savefig("error_surface.png", dpi=140)
fin = ~np.isnan(Ecur)
print("points:", fin.sum(), "current max err %.1e, median %.1e" % (np.nanmax(Ecur), np.nanmedian(Ecur)),
      "| ariadne max err %.1e, median %.1e" % (np.nanmax(Eari), np.nanmedian(Eari)),
      "| current wrong >1e-10:", int((Ecur[fin] > 1e-10).sum()), "ariadne wrong:", int((Eari[fin] > 1e-10).sum()))
```
