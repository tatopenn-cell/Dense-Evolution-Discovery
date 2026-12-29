# Painlevé II: the Hastings-McLeod solution in double precision

![Phase portrait of the Hastings-McLeod solution for z in a square of side 20: two fields of poles above and below the real axis](assets/painleve2/phase.png)

The second Painlevé equation is y'' = 2y³ + zy. Among its solutions, the one of **Hastings and McLeod** decreases like the Airy function Ai(z) on the right and grows like √(−z/2) on the left, without oscillating. It appears, for example, in the Tracy-Widom distributions of random matrix theory.

This page computes it, with its derivative, for z from −10 to 10. The difficulty is that a tiny error in the starting values is amplified along the way. The files are in `scripts/painleve/`; run the examples from that folder. NumPy is needed, and for the checks also SciPy, mpmath and Matplotlib.

## Step 1: one value

```python
from painleve2 import hastings_mcleod
y, dy = hastings_mcleod(-4.0)
print(y, dy)
```

This prints `1.411176929362394 -0.17890232996761865`. Outside [−10, 10] both values are NaN.

## Step 2: what the solution looks like

![The Hastings-McLeod solution from z = -10 to 6, with sqrt(-z/2) on the left and Ai(z) on the right](assets/painleve2/solution.png)

## The solution in the complex plane

In the figure at the top of the page: the **colour** is the argument of y and the **bands** follow its modulus, doubling from one band to the next. Each small wheel of colours is a zero or a **pole**, a point where y becomes infinite. Above and below the real axis there are two fields of poles; to the left and right of the origin there are none in the square.

`painleve2_plane.py` computes the picture. It starts from the tabulated values on the real axis and advances in the complex plane with Padé approximants, ratios of two polynomials of degree 12, which can pass close to a pole where a Taylor series cannot. At each step it chooses, among five directions, the one where the solution is smallest.

```bash
python painleve2_plane.py
```

The values of the picture were compared, at 24 points drawn at random (seed 3), with a second computation in 40 digits along a different path. The relative difference goes from 3.4e-16 to 1.3e-05, and is at most 1.2e-07 at 22 of the 24 points. The figure is less accurate than the values on the real axis of Step 5; its points are in `painleve2_plane.csv`.

## Step 3: why integrating from z = 0 is not enough

The obvious program starts at z = 0 from y(0) and y'(0) and advances with Taylor steps. The table gives the relative error of y in double precision.

| z | from 0, correct start | from 0, start wrong in the 11th digit of y'(0) | from the nearest tabulated value |
|---:|---:|---:|---:|
| −1.5 | 4.7e-16 | 5.5e-11 | 7.3e-17 |
| −3.5 | 1.4e-14 | 2.2e-09 | 4.5e-17 |
| −5.5 | 3.9e-12 | 6.0e-07 | 2.6e-16 |
| −7.5 | 4.1e-09 | 6.3e-04 | 1.1e-17 |
| −9.5 | 1.3e-05 | 9.9e-01 | 1.5e-17 |

Even with the correct starting values the rounding of double precision is amplified, and at z = −9.5 only a few digits remain. An error of 1.8e-11 in y'(0) destroys the solution before z = −10.

A comparison with a high-precision integration **from the same starting values** does not see this: both follow the same wrong solution.

## Step 4: tabulated values every unit

`painleve2_anchors.py` integrates in 60 digits from z = 20, where the solution equals Ai(z) to far more than the digits used, down to z = −10. It writes y and y' at the 21 integers to `painleve2_anchors.csv`.

`hastings_mcleod` takes the nearest integer and makes one Taylor step of order 24, at most half a unit long, so the error has no room to grow.

```bash
python painleve2_anchors.py
python painleve2_check.py
```

It gives:

```text
y(0)  = 0.367061551548078427747792113176
y'(0) = -0.29537210544755005455700704731
```

A second integration, started at z = 22 with shorter steps, changes the tabulated values by at most 5.4e-44 in relative terms.

## Step 5: the errors

422 points: 400 random ones (seed 7), the two ends and the 20 midpoints between integers, where the step is longest. The reference is the 60-digit integration.

| z from | to | points | largest relative error of y | of y' |
|---:|---:|---:|---:|---:|
| −10 | −5 | 118 | 2.6e-16 | 1.2e-14 |
| −5 | 0 | 104 | 1.5e-16 | 6.8e-16 |
| 0 | 5 | 93 | 5.3e-16 | 4.2e-16 |
| 5 | 10 | 107 | 1.8e-15 | 1.9e-15 |

## Step 6: a check that does not use y(0) and y'(0)

The same solution can be found from its behaviour at the two ends: y = Ai(z) at z = 10 and the asymptotic series

√(−z/2) · (1 + 1/(8z³) − 73/(128z⁶) + 10657/(1024z⁹))

at z = −14. `painleve2_check.py` solves this boundary value problem with 240 Chebyshev points and Newton's method, in double precision. It does not use any starting value or any step along z.

On the same 422 points it differs from the reference by at most 1.8e-14.

## Step 7: the same function in C++17

`painleve2.hpp` is the same method as a header without dynamic memory.

```cpp
#include <cstdio>
#include "painleve2.hpp"

int main() {
  constexpr auto v = painleve2::hastings_mcleod(-4.0);
  std::printf("%.15g %.15g\n", v.y, v.dy);
}
```

It prints `1.41117692936239 -0.17890232996762`. The function is `constexpr`, so here the value is computed by the compiler. The table of the 21 values is inside the header, written by `python painleve2_header.py` from `painleve2_anchors.csv`.

`python painleve2_cpp.py` compiles the header and runs it on the 422 points of Step 5:

| points | largest relative error of y | of y' | largest difference of y from Python | time per call | allocations |
|---:|---:|---:|---:|---:|---:|
| 422 | 8.4e-16 | 1.1e-14 | 1.8e-15 | 394 ns | 0 |

The time is the median of 7 runs of 200 000 calls on an Intel i5-8250U, compiled with `zig c++ -O2` on Windows.

## Limits

1. **Only the Hastings-McLeod solution,** and only for real z from −10 to 10.
2. **The table is needed:** another solution of Painlevé II needs its own tabulated values.
3. **The reference and the tabulated values come from the same method** in high precision; the boundary value problem of Step 6 is the independent check, with the accuracy of double precision.
4. The asymptotic series used in Step 6 was not taken from a source read for this page; its agreement with the integration is what supports it.

## References

- S. P. Hastings and J. B. McLeod, *A boundary value problem associated with the second Painlevé transcendent and the Korteweg-de Vries equation*, Arch. Rational Mech. Anal. 73, 31 (1980). The solution is named after this work; the article was not read for this page.

The errors of every point are in `scripts/painleve/painleve2_errors.csv`, the table of Step 3 in `painleve2_drift.csv`, the row of Step 7 in `painleve2_cpp.csv`.
