# The general Heun function by analytic continuation

![Four phase portraits of the general Heun function; colour shows the argument of the value and the bands follow its modulus](assets/heun_general/phase.png)

The general Heun function Hl(a, q; α, β, γ, δ; z) is the solution with value 1 at z = 0 of

$$y'' + \left(\frac{\gamma}{z} + \frac{\delta}{z-1} + \frac{\varepsilon}{z-a}\right) y' + \frac{\alpha\beta z - q}{z(z-1)(z-a)}\, y = 0, \qquad \varepsilon = \alpha + \beta - \gamma - \delta + 1 .$$

The equation has singular points at 0, 1 and a. Its power series at 0 converges only up to the nearest of the other two. This page evaluates the function beyond that disc, in double precision, in Python without libraries and in a C++17 header without dynamic memory, and checks it against ball arithmetic.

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

This prints `-3.146860041674-3.094061036795j`. The function starts from the series near 0 and walks along the straight segment to z. At each point it expands the solution in a Taylor series of order 48, and it moves by at most 0.22 times the distance to the nearest singular point, so the steps become shorter near a singularity. When the segment passes very close to 1 or a, the walk goes around that point at a larger distance, on the same side as the segment, so the value stays on the same branch.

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

## The function in the complex plane

In the figure at the top of the page: the **colour** is the argument of the value and the **bands** follow its modulus, doubling from one band to the next. Where all colours meet in a point there is a zero. The sharp lines that leave the points 1 and a are the cuts of Step 4: the two sides belong to different branches.

| panel | a | q | α | β | γ | δ | largest error on 30 points |
|---|---|---|---|---|---|---|---:|
| top left | 2 | 25 | 1.5 | 2 | 1.5 | 0.5 | 1.7e-10 |
| top right | −1 | 0 | 6 | 5 | 1.5 | 2 | 1.3e-10 |
| bottom left | −2 | 30i | 2 | 2 | 1 | 1 | 1.8e-14 |
| bottom right | 2 | 0.5 | 8.5 | −5.5 | 1.5 | 0.5 | 1.0e-04 |

The errors are relative, against the Arb reference of Step 5, at points drawn at random (seed 7). The last panel has a real loss of digits: at z = 2.945 + 0.055i the value is wrong by 1.0e-04, the worst of its 30 points and the only one above 1e-08, and `heun_general_checked` of Step 8 reports an estimate of 4.6e-04 there. The figure is drawn by `python heun_figure.py`, which compiles `heun_grid.cpp` and writes `heun_figure.csv`.

## Step 5: the check against ball arithmetic

`heun_arb.py` solves the same equation with `python-flint` in 300 bits, with its own stepping, and repeats each value with two step sizes and two orders.

```bash
pip install python-flint matplotlib
python heun_arb.py
```

The cases are 23 chosen by hand and 40 random ones (seed 7: |a| between 0.3 and 3.2, |z| between 0.1 and 10, any argument, the segment at least 0.02 away from 1 and a).

| 63 cases | relative error |
|---|---:|
| median | 4.8e-16 |
| largest | 5.9e-13 |
| cases above 1e-14 | 3 |

In the 6 cases with a = 1 the reference itself agrees with Arb's ₂F₁ to better than 1e-14.

![Relative error against |z| for the 63 cases](assets/heun_general/errors.png)

## Step 6: the same function in C++17

`heun_general.hpp` is the same method as a header. The Taylor coefficients are in a `std::array<std::complex<double>, 49>` on the stack, and nothing is allocated on the heap.

```cpp
#include <cstdio>
#include "heun_general.hpp"
int main() {
  const heun::params p{{2.3, 0.6}, {1.7, -0.8}, 1.2, 1.9, 2.5, 0.8};
  const auto v = heun::heun_general(p, {5.0, 1.0});
  std::printf("%.12f %.12f\n", v.real(), v.imag());
}
```

This prints `-3.146860041674 -3.094061036795`, the value of Step 2. NaN is returned in the same cases as in Python.

`python heun_cpp.py` runs the header on the same 63 cases and compares it with Arb:

| 63 cases | C++17 | Python |
|---|---:|---:|
| median relative error | 4.8e-16 | 4.8e-16 |
| largest relative error | 3.9e-13 | 5.9e-13 |
| cases above 1e-14 | 3 | 3 |
| median time of one value | 24 µs | 838 µs |
| slowest case | 91 µs | 3.3 ms |

The fastest case takes 1.1 µs in C++. The two versions differ from each other by at most 6.3e-13 relative. The program counts the calls to `operator new` while it evaluates: there are none. The times are of one run on an Intel i5-8250U, with clang (through zig 0.17.1) at `-O2` on Windows and CPython; they vary from run to run. The table is `scripts/heun/heun_cpp.csv`. GCC and embedded processors were not tried.

## Step 7: stricter tests

`python heun_stress.py` uses checks that do not share the mathematics of the header, and harder inputs. For δ = α + β − γ + 1 and q = aαβ the Heun function equals ₂F₁(α, β; γ; z) for every a, so Arb gives the exact value. Two transformations of the Heun function give a second check with general parameters:

$$Hl(a, q; \alpha, \beta, \gamma, \delta; z) = (1-z)^{1-\delta}\, Hl(a, q + a\gamma(1-\delta); \alpha-\delta+1, \beta-\delta+1, \gamma, 2-\delta; z),$$

$$Hl(a, q; \alpha, \beta, \gamma, \delta; z) = (1-z/a)^{1-\varepsilon}\, Hl(a, q + \gamma(1-\varepsilon); \alpha-\varepsilon+1, \beta-\varepsilon+1, \gamma, \delta; z).$$

| C++ header, seeds 11 to 17 | cases | median error | largest | above 1e-12 | above 1e-8 |
|---|---:|---:|---:|---:|---:|
| ₂F₁, complex a, abs(z) ≤ 10 | 400 | 2.5e-16 | 4.0e-12 | 1 | 0 |
| ₂F₁, parameters up to 8 in each part | 200 | 1.0e-15 | 1.1e-04 | 10 | 1 |
| ₂F₁, abs(z) ≤ 50 | 200 | 3.4e-16 | 1.6e-12 | 1 | 0 |
| ₂F₁, 0.01 rad from a singular point | 60 | 9.6e-16 | 1.5e-10 | 2 | 0 |
| ₂F₁, 0.0001 rad from a singular point | 60 | 1.1e-15 | 6.4e-11 | 2 | 0 |
| ₂F₁, 0.000001 rad from a singular point | 60 | 1.0e-15 | 1.4e-10 | 2 | 0 |
| first transformation | 300 | 5.7e-16 | 2.1e-11 | 3 | 0 |
| second transformation | 300 | 9.3e-16 | 3.8e-12 | 3 | 0 |
| Arb stepping, parameters up to 10, abs(z) ≤ 50, abs(a) 0.05 to 20 | 150 | 5.5e-16 | 8.2e-08 | 4 | 1 |

No case inside these groups returned NaN. On 300 of them the Python module and the header differ by at most 2.9e-11. The table is `scripts/heun/heun_stress.csv`.

## Step 8: an estimate of the error

`heun_general_checked` returns the value and an estimate of its relative error.

```python
from heun_general import heun_general_checked

v, e = heun_general_checked(2.3 + 0.6j, 1.7 - 0.8j, 1.2, 1.9, 2.5, 0.8, 5 + 1j)
print(f"{v:.12f} {e:.1e}")
```

This prints `-3.146860041674-3.094061036795j 1.5e-14`. The value is computed twice, the second time with a shorter step (0.17 against 0.22), a lower order (40 against 48) and another starting point; the estimate is 10 times the relative difference, plus 1e-15. The header has the same function, `heun::heun_general_checked`, also without heap allocation. It costs a second evaluation; its time was not measured.

`python heun_estimate.py` compares the estimate of the header with the true error from Arb, on two sets of 1400 new cases (seeds 201 and 301). The factor 10 was fixed before the measurement.

| | first set | second set |
|---|---:|---:|
| true error above the estimate | 3 (at most 1.1 times) | 1 (1.2 times) |
| cases with true error above 1e-12 | 61 | 55 |
| above 1e-8 | 15 | 18 |
| above 1e-4 | 4 | 2 |
| of these, estimate below the same level | 0 | 0 |
| false alarms | 0 | 0 |

A false alarm is a case with a true error at least 100 times below a level and an estimate above it. In each set 1300 cases are reductions to ₂F₁ and 100 have general parameters. The table is `scripts/heun/heun_estimate.csv`.

## Limits

1. **Measured cases only.** The errors are those of the cases listed, not a bound.
2. **Reference.** It uses the same mathematics (series at 0, then Taylor steps) with separate code; only the cases with a = 1 are compared with an independent function. Its radii are dropped at each step, so it is high precision and not a proof. The checks of Step 7 with ₂F₁ and with the transformations do not depend on it.
3. **The error estimate is not a bound.** Digits are lost when the parameters are large: the worst case of Step 7 has a relative error of 1.1e-4, and `heun_general` returns it without warning. Use `heun_general_checked` and reject a large estimate. An error common to the two computations would not be seen.
4. **One branch.** The values on the other sheets are not offered; for real z beyond a singular point, pass z with a small imaginary part.

## Details

The series at 0 has a three-term recurrence and the Taylor expansion at another point a recurrence in which each coefficient follows from the three before it. A path that goes around a singular point on a side chosen from the sign of Im z can cross to another branch: with the parameters of Step 2 this gave a relative error of 1.0 at z = 5 + i, which is why the side is the one of the straight segment. Walking the segment itself close to a singular point gave relative errors up to 9e10 in the tests of Step 7, which is why the walk goes around. No new method is claimed, and the literature was not reviewed. The errors of all cases are in `scripts/heun/heun_errors.csv`.
