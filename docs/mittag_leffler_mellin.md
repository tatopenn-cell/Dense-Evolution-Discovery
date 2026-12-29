# The Mittag-Leffler and Fox H functions on a Mellin-Barnes contour

![Four phase portraits of the Mittag-Leffler function with negative second parameter; colour shows the argument of the value and the rings show its modulus](assets/mittag_leffler/phase.png)

The two-parameter Mittag-Leffler function is the series

$$E_{\alpha,\beta}(-z) = \sum_{k=0}^{\infty} \frac{(-z)^k}{\Gamma(\alpha k + \beta)} .$$

For α = β = 1 it is the exponential e^(-z). Adding the terms one by one in double precision fails when z is large: the terms become much bigger than the result and cancel. This page computes the same function as an integral along a vertical line, in C++17 headers without external libraries, and checks it against ball arithmetic.

The files are in `scripts/mittag_leffler/`; run the examples from that folder.

## Step 1: one value

`mittag_leffler_neg(z, alpha, beta)` returns E_{α,β}(−z) for complex z and β and real α.

```cpp
#include <cstdio>
#include "mittag_leffler_mellin.hpp"
int main() {
  const auto v = mittag::mittag_leffler_neg({3.5, 1.2}, 0.7, {18.0, 14.0});
  std::printf("%.6e %.6e\n", v.real(), v.imag());
}
```

This prints `-2.968083e-13 1.474221e-13`. The line of integration is Re u = −1/2, and the integral is

$$E_{\alpha,\beta}(-z) = \frac{1}{2\pi} \int_{-\infty}^{\infty} \frac{\pi}{\cosh \pi y}\, \frac{z^{-1/2 + i y}}{\Gamma(\beta + \alpha(-1/2 + i y))}\, dy ,$$

computed with the trapezoidal rule.

## Step 2: how accurate it is, and where it is not

For α = β = 1 the exact value is known, so the error can be seen directly.

```cpp
#include <cstdio>
#include "mittag_leffler_mellin.hpp"
int main() {
  for (double x : {1.0, 10.0, 20.0, 30.0}) {
    const auto v = mittag::mittag_leffler_neg(x, 1.0, 1.0);
    std::printf("%g %.1e\n", x, std::abs(v - std::exp(-x)) / std::exp(-x));
  }
}
```

This prints:

| z | relative error |
|---:|---:|
| 1 | 1.8e-17 |
| 10 | 3.3e-13 |
| 20 | 3.0e-08 |
| 30 | 6.7e-04 |

The result e^(-z) becomes very small while the values along the line do not, so digits are lost in the sum. **Do not use this header when the result is many orders of magnitude below the size of the integrand.**

## Step 3: outside the sector

The integral converges only for |arg z| < π(1 − α/2). The function returns NaN when the distance from that edge is less than 0.15 radians, and outside it.

```cpp
#include <cstdio>
#include "mittag_leffler_mellin.hpp"
int main() {
  const auto v = mittag::mittag_leffler_neg(-5.0, 1.0, 1.0);
  std::printf("%d\n", std::isnan(v.real()));
}
```

This prints `1`. A negative real z, that is E_{α,β} of a positive argument, is never covered.

## Step 4: moving the line to the right

The line can be moved to Re u = n − 1/2. The first n terms of the series are then added outside the integral. The fourth argument is n; the default is 0.

```cpp
#include <cstdio>
#include "mittag_leffler_mellin.hpp"
int main() {
  for (int n : {0, 22}) {
    const auto v = mittag::mittag_leffler_neg({5.0, 0.5}, 0.4, {30.0, -15.0}, n);
    std::printf("%d %.15e %.15e\n", n, v.real(), v.imag());
  }
}
```

This prints `1.169374508421805e-30 1.610955107636159e-30` for n = 0 and `1.169374508414129e-30 1.610955107632394e-30` for n = 22. Against the reference the first is wrong by 1.4e-14 and the second by 4.3e-12. Moving the line was meant to help for large |β|, with n = min(60, round(2|β|/3)); the measurement below shows that in general it does not.

## Step 5: the check against ball arithmetic

`mittag_leffler_arb.py` sums the series with Arb (through `python-flint`), raising the precision until at least 80 bits are certain, and compares the header with it.

```bash
pip install python-flint matplotlib
python mittag_leffler_arb.py
```

The cases are 12 chosen by hand, 60 random ones (seed 7: α in [0.2, 1.8], |z| in [0.1, 10], Re β in [0.5, 30], Im β in [−20, 20], arg z inside the sector), 6 next to the edge of the sector and 4 outside it.

| 78 cases inside the sector | n = 0 | shifted line |
|---|---:|---:|
| median relative error | 6.7e-15 | 9.2e-15 |
| largest relative error | 3.0e-08 | 1.1e-06 |
| cases above 1e-12 | 1 | 6 |

The shifted line is better in 27 cases and worse in 45. With n = 0 the only case above 1e-12 is α = β = 1, z = 20. The 4 cases outside the sector return NaN.

![Relative error with the shifted line against the error with n = 0, one point per case; points above the dashed line are worse with the shift](assets/mittag_leffler/shift.png)

## The function in the complex plane

In the figure at the top of the page: each panel shows E_{α,β}(−z) for z in a square. The **colour** is the argument of the value and the **bands** follow its modulus, doubling from one band to the next. Where all colours meet in a point there is a zero of the function. The dark part is outside the sector of Step 3, where the header returns NaN.

The panels have a negative β, and here moving the line of Step 4 reduces the error, in one case by eight orders of magnitude. Largest relative error on 40 points per case with |z| up to 6 (seed 7), against Arb:

| α | β | n = 0 | best n measured |
|---:|---:|---:|---|
| 0.5 | −4.5 | 4.2e-11 | 1.2e-11 with n = 5 |
| 0.7 | −5.5 | 9.6e-10 | 1.9e-13 with n = 4 |
| 1.0 | −6.5 | 1.1e-05 | 4.7e-14 with n = 7 |
| 0.6 | −7.5 | 6.0e-09 | 1.7e-11 with n = 6 |

These numbers are written by `python mittag_leffler_negative_beta.py` into `mittag_leffler_negative_beta.csv`. Points of the panels with |z| above 6 were not compared. Moving the line too far loses accuracy again: with n = 22 the first case is wrong by 1.2e-01. No rule for choosing n is given here; the values above were found by trying a few. The figure is drawn by `python mittag_leffler_figure.py`.

## Step 6: the general Fox H-function

The exponential, the Bessel functions and the Mittag-Leffler function are all cases of one integral, the Fox H-function,

$$H^{m,n}_{p,q}(z) = \frac{1}{2\pi i} \int_{c - i\infty}^{c + i\infty} \frac{\prod_{j \le m} \Gamma(b_j + B_j u) \prod_{i \le n} \Gamma(1 - a_i - A_i u)}{\prod_{j > m} \Gamma(1 - b_j - B_j u) \prod_{i > n} \Gamma(a_i + A_i u)} \, z^{-u} \, du .$$

`fox_h(z, m, n, a, b)` in `fox_h_general.hpp` takes the two lists of pairs (parameter, weight). With all weights equal to 1 it is the Meijer G-function, `meijer_g`.

```cpp
#include <cstdio>
#include "fox_h_general.hpp"
int main() {
  const auto v = special_mellin::meijer_g(4.0, 2, 0, {}, {0.7, 0.2});
  std::printf("%.12e\n", v.real());
}
```

This prints `4.283600957780e-02`, which is 2 z^((b1+b2)/2) K(2√z) with the Bessel function K of order b1 − b2 = 0.5.

The range of integration is not fixed: the header looks for the values of y where the integrand has fallen by a factor e^40 from its largest value, then halves the step until two sums agree. It returns NaN when the range would pass |y| = 4000, when a pole of one family coincides with a pole of the other, and outside the sector |arg z| < πΔ/2, where Δ is the sum of the weights of the first m and n parameters minus the sum of the others.

`python fox_h_arb.py` compares it with Arb:

| case | relative error |
|---|---:|
| e^(−z), z = 0.1, 1, 5 | 1.8e-15 or less |
| e^(−z), z = 20 and 30 | 1.4e-10 and 2.0e-06 |
| e^(−z), \|z\| = 1, arg z = 0.5 to 1.5 | 2.2e-14 or less |
| e^(−z), \|z\| = 1, arg z = 1.55 and 1.57 | NaN |
| power (1+z)^(a−b−1), 2 values | 8.4e-16 or less |
| Bessel K, real and imaginary orders up to ±60i | 7.7e-13 or less |
| imaginary shift b = 40i, 80i, 300i | 1.2e-16 |
| Mittag-Leffler with complex β, 2 cases | 1.3e-14 or less |
| one weight B = 6 | 6.1e-14 |

## Step 7: poles that a straight line cannot separate

The integral must pass with the poles of Γ(b_j + B_j u) on its left and those of Γ(1 − a_i − A_i u) on its right. For some parameters the two families overlap, and no vertical line does that.

```cpp
#include <cstdio>
#include "fox_h_general.hpp"
int main() {
  const auto v = special_mellin::meijer_g(1.5, 1, 1, {2.7}, {0.2});
  std::printf("%.12e\n", v.real());
}
```

This prints `1.013075791999e+01`, which is Γ(1 − a + b) z^b (1 + z)^(a−b−1) with a = 2.7 and b = 0.2. Here the left poles are −0.2, −1.2, ... and the right poles −1.7, −0.7, 0.3, ...

The header does not bend the line. By Cauchy's theorem a path that goes round the poles gives the same value as a straight line plus the residues of the poles left on the wrong side, and these are finitely many:

$$H = \frac{1}{2\pi i} \int_{c - i\infty}^{c + i\infty} f(u)\, du \;+ \sum_{\text{left poles with } \mathrm{Re}\, u > c} \mathrm{Res}\, f \;- \sum_{\text{right poles with } \mathrm{Re}\, u < c} \mathrm{Res}\, f .$$

The line c is placed away from the poles, with as few of them as possible on the wrong side. Each residue is an integral on a small circle, computed with the trapezoidal rule, so a double pole needs no formula of its own. When the families do not overlap the computation is the one of Step 6.

`python fox_h_poles_arb.py` compares 550 random points (seed 20261229) with Arb, all with overlapping families. The reference is the power of the example, also with weight 0.5 or 2, or the Tricomi function U for G^{2,1}_{1,2}.

| family | points | answered | median error | largest error |
|---|---:|---:|---:|---:|
| power, real parameters | 100 | 100 | 1.4e-15 | 5.3e-14 |
| power, complex parameters | 100 | 100 | 3.1e-15 | 5.6e-11 |
| power, weight 0.5 or 2 | 100 | 100 | 1.5e-15 | 5.0e-15 |
| Tricomi U, real parameters | 100 | 100 | 2.6e-15 | 1.7e-14 |
| Tricomi U, complex parameters | 100 | 100 | 4.6e-15 | 4.1e-12 |
| Tricomi U, double poles | 50 | 50 | 2.4e-15 | 1.8e-14 |

The table is `fox_h_poles_errors.csv`.

## Limits

1. **Measured cases only.** The errors are those of the cases in the two tables, not a bound.
2. **Cancellation** for results much smaller than the integrand, as in Step 2.
3. **Sector.** `mittag_leffler_neg` computes nothing for |arg z| ≥ π(1 − α/2) − 0.15; `fox_h` returns NaN very close to the edge of its sector.
4. **Overlapping poles.** Measured with real parts of a up to 6 and of b in [−1.5, 1.5], so with a few poles on the wrong side. With many of them the residues can cancel: `fox_h` returns NaN when the result is below 1e-6 of the sum of their sizes, a threshold that is not an error estimate. It also returns NaN when two poles are closer than 0.001 / max(1, largest weight) without belonging to the same group.
5. **Reference tail.** The series is cut when its terms keep at least halving; the remainder is bounded on that assumption, which is not proved here.
6. **Range.** For the Mittag-Leffler function, α below 0.2 or above 1.8, |z| above 40 and |β| above about 40 were not measured.

## Details

The integral representation of the Mittag-Leffler function is classical; this page claims no new formula, and the literature was not reviewed for it. The gamma function, in `mellin_lgamma.hpp`, is a Lanczos approximation with g = 7 and nine coefficients; the logarithm of the sine in its reflection formula is written so that it does not overflow for large imaginary parts. The table of all cases is `scripts/mittag_leffler/mittag_leffler_errors.csv`. The script compiles `mittag_leffler_cli.cpp` with the compiler in the `CXX` variable, `g++` by default. The values of this page were obtained with clang on Windows.
