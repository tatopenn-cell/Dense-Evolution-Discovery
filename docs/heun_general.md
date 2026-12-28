# The general Heun function by analytic continuation

The general Heun function Hl(a, q; α, β, γ, δ; z) is the solution with value 1 at z = 0 of

$$y'' + \left(\frac{\gamma}{z} + \frac{\delta}{z-1} + \frac{\varepsilon}{z-a}\right) y' + \frac{\alpha\beta z - q}{z(z-1)(z-a)}\, y = 0, \qquad \varepsilon = \alpha + \beta - \gamma - \delta + 1 .$$

The equation has singular points at 0, 1 and a. Its power series at 0 converges only up to the nearest of the other two. This page evaluates the function beyond that disc, in double precision Python without libraries, and checks it against ball arithmetic.

The files are in `scripts/heun/`; run the examples from that folder.

## Step 1: a value near zero

```python
from heun_general import heun_general

v = heun_general(2.3 + 0.6j, 1.7 - 0.8j, 1.2, 1.9, 2.5, 0.8, 0.3 + 0.2j)
print(f"{v:.12f}")
```

This prints `1.137960912564-0.016548383696j`. Here |z| is small and the series at 0 is summed directly.

## Step 2: a value far from zero

The same call works outside the disc.

```python
from heun_general import heun_general

v = heun_general(2.3 + 0.6j, 1.7 - 0.8j, 1.2, 1.9, 2.5, 0.8, 5 + 1j)
print(f"{v:.12f}")
```

This prints `-3.146860041674-3.094061036795j`. The function starts from the series near 0 and walks along the straight segment to z. At each point it expands the solution in a Taylor series of order 48, and it moves by at most 0.22 times the distance to the nearest singular point, so the steps become shorter near a singularity.

## Step 3: a case with a known answer

For a = 1, q = αβ and δ = α + β − γ + 1, the Heun function is the hypergeometric function ₂F₁(α, β; γ; z), which Arb computes.

```python
from flint import acb
from heun_general import heun_general

al, be, ga, z = 1.5, 2.25, 2.75, 1.8 + 0.9j
v = heun_general(1, al * be, al, be, ga, al + be - ga + 1, z)
r = complex(acb(z.real, z.imag).hypgeom_2f1(al, be, ga))
print(f"{abs(v - r) / abs(r):.1e}")
```

This prints `1.2e-15`, the relative error.

## Step 4: which branch, and when there is no value

Beyond 1 and a the function has more than one value. The one returned is that of the straight segment from 0 to z, so the two sides of a cut differ.

```python
from heun_general import heun_general

p = (2.3 + 0.6j, 1.7 - 0.8j, 1.2, 1.9, 2.5, 0.8)
for z in (2 + 0.001j, 2 - 0.001j, 2):
    print(f"{heun_general(*p, z):.6f}")
```

This prints:

```
3.220879-2.493324j
1.504322-0.192184j
nan+nanj
```

The last line is NaN: the segment to z = 2 passes through the singular point 1. The function also returns NaN when z is 1 or a, when a = 0, when γ is zero or a negative integer, when a series does not converge and when the walk needs more than 5000 steps.

## Step 5: the check against ball arithmetic

`heun_arb.py` solves the same equation with `python-flint` in 300 bits, with its own stepping, and repeats each value with two step sizes and two orders.

```bash
pip install python-flint matplotlib
python heun_arb.py
```

The cases are 23 chosen by hand and 40 random ones (seed 7: |a| between 0.3 and 3.2, |z| between 0.1 and 10, any argument, the segment at least 0.02 away from 1 and a).

| 63 cases | relative error |
|---|---:|
| median | 4.9e-16 |
| largest | 5.9e-13 |
| cases above 1e-14 | 3 |

In the 6 cases with a = 1 the reference itself agrees with Arb's ₂F₁ to better than 1e-14.

![Relative error against |z| for the 63 cases](assets/heun_general/errors.png)

## Limits

1. **Measured cases only.** The errors are those of the 63 cases, not a bound.
2. **Reference.** It uses the same mathematics (series at 0, then Taylor steps) with separate code; only the cases with a = 1 are compared with an independent function. Its radii are dropped at each step, so it is high precision and not a proof.
3. **Double precision** and no estimate of the error is returned. Large parameters, |z| above 50 and segments closer than 0.02 to a singular point (apart from the cases listed) were not measured.
4. **One branch.** The values on the other sheets are not offered; for real z beyond a singular point, pass z with a small imaginary part.

## Details

The series at 0 has a three-term recurrence and the Taylor expansion at another point a recurrence in which each coefficient follows from the three before it. A path that goes around a singular point on a side chosen from the sign of Im z can cross to another branch: with the parameters of Step 2 this gave a relative error of 1.0 at z = 5 + i, which is why the path is the straight segment. No new method is claimed, and the literature was not reviewed. The errors of all cases are in `scripts/heun/heun_errors.csv`.
