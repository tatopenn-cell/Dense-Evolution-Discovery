# A Caputo fractional differential equation in C++17: predictor-corrector on a graded grid

![Three plots: the error along the time for the uniform and two graded grids, the largest error against the number of steps, and a case where few steps on a graded grid give a very large error](assets/fractional_ode/errors.png)

An ordinary differential equation says how fast y changes from its present value. A **fractional** one, `D^α y(t) = f(y, t)` with `0 < α < 1` and the derivative in the sense of Caputo, makes the change depend on the whole past of y. It is used for materials with memory and for anomalous diffusion. For α = 1 it is the ordinary equation.

This page is a small header, `scripts/fractional_ode/caputo_pc.hpp`, with the predictor-corrector scheme of Diethelm, Ford and Freed, measured on the linear equation, whose solution is known.

## Step 1: one equation

`D^0.5 y = -y`, `y(0) = 1`, from t = 0 to 1. Run it from `scripts/fractional_ode/`.

```cpp
#include <cstdio>

#include "caputo_pc.hpp"

int main()
{
   const auto f = [](double y, double) { return -y; };
   const auto t = fractional::graded_mesh(1.0, 320, 2.0);
   const auto y = fractional::caputo_pc(f, 0.5, 1.0, t);
   std::printf("%.10f\n", y.back());
}
```

It prints `0.4276041652`. The exact value is the Mittag-Leffler function E₀.₅(−1) = e · erfc(1) = 0.4275835762, so the error is 2.1e-5.

`graded_mesh(T, N, r)` gives the times `t_n = T (n/N)^r`: with r = 1 the steps are equal, with r > 1 they are small near zero. `caputo_pc` returns one value of y for each time.

## Step 2: why the steps are not equal

The solution of this equation starts with an unbounded derivative. Equal steps cannot follow it, and the largest error is near t = 0 (left plot). Smaller steps there lower it: with α = 0.3 and 1,280 steps it goes from 7.4e-4 to 2.8e-5 with r = 2.

Largest error on the grid for `D^α y = -y`, t in [0, 1], 1,280 steps:

| α | r = 1 | r = 2 | r = 3 | r = 4 |
|---:|---:|---:|---:|---:|
| 0.3 | 7.4e-4 | 2.8e-5 | 9.9e-6 | 1.4e-5 |
| 0.5 | 1.0e-4 | 2.5e-6 | 4.3e-6 | 6.4e-6 |
| 0.8 | 6.2e-7 | 5.1e-7 | 9.6e-7 | 1.5e-6 |
| 1.0 | 3.7e-8 | 1.3e-7 | 2.6e-7 | 4.4e-7 |

r = 2 is a good value for α up to 0.8. For α = 1 the equal steps are the best.

## Step 3: too few steps

The scheme is explicit: each value is predicted and then corrected once. For a faster decay, `D^0.5 y = -10 y`, and only 80 steps, the answer is wrong, and a graded grid makes it worse (right plot):

| steps | r = 1 | r = 2 | r = 3 | r = 4 |
|---:|---:|---:|---:|---:|
| 80 | 4.0e-1 | 2.1e+1 | 1.2e+4 | 3.2e+5 |
| 160 | 1.5e-1 | 3.1e-3 | 5.0e-2 | 2.7e+0 |
| 320 | 4.8e-2 | 7.8e-4 | 8.4e-4 | 2.4e-3 |

Nothing warns about it. Compare two numbers of steps before trusting a result.

## Step 4: the numbers of the article

The article that proposes the scheme gives, in its Table 3, the error at t = 1 of `D^α y = -y` for α = 0.1, 0.3, 0.5, 0.7 and 0.9 with 10 to 320 equal steps. With r = 1 this header gives all 30 values to the three digits printed. The script is `check_paper.py`, the table `check_paper.csv`.

## Step 5: the maps

![Four maps of the absolute error: along the time for each order alpha, and the largest error for each pair of alpha and lambda, with equal steps on the left and r = 2 on the right](assets/fractional_ode/maps.png)

**Top:** the error along the time, for α from 0.1 to 1, with λ = 1 and 320 steps. With equal steps the first times are the worst, for small α; the grey area has no grid points. With r = 2 the grid reaches t = 1e-5 and the error near zero is lower, but for α near 0.1 it does not disappear. The thin dark line is where the error changes sign.

**Bottom:** the largest error on the grid with 80 steps, for α from 0.1 to 1 and λ from 0.1 to 20. The dark red corner, small α and large λ, has errors of 1 or more: the answer is useless there.

| of the 2,208 pairs (α, λ) | r = 1 | r = 2 |
|---|---:|---:|
| largest error above 0.01 | 690 | 432 |
| largest error above 1 | 305 | 344 |

The graded grid makes fewer pairs inaccurate and slightly more pairs completely wrong.

The maps are drawn by `maps.py`, with the numbers in `map_alpha_t.csv` and `map_alpha_lambda.csv`. Here the reference is the series of E_α(−x) for x ≤ 1 and its integral representation for x > 1, checked against the Arb series on 75 points, largest difference 4.3e-15.

## Limits

1. **Linear equation only.** Nonlinear problems and systems have not been tested.
2. **No error estimate and no step control.**
3. **The whole past is used at every step,** so the time grows with the square of the number of steps and the memory with the number of steps. Timings were not measured.
4. **The instability of Step 3** probably comes from the longer last steps of a graded grid; this was not checked on its own. For stiff equations the article suggests more corrector steps, which are not implemented.
5. **One compiler.** The runs were made with clang (`zig c++`) on Windows.

## Details

The table of all runs is `scripts/fractional_ode/check_linear.csv`, made by `check_linear.py`: α in {0.3, 0.5, 0.8, 1}, three pairs of λ and final time, 80 to 1,280 steps, r from 1 to 4, against the Mittag-Leffler series summed in ball arithmetic with [Arb](https://arblib.org). The case α = 0.3, λ = 10 was skipped: its reference cost too much. The figure is made by `figure.py`. Both need `python-flint` and a compiler in `CXX`.

On uneven steps the weights of the scheme are differences of nearly equal powers when a step is small against its distance. There the header uses a series.

## References

K. Diethelm, N. J. Ford, A. D. Freed, "A predictor-corrector approach for the numerical solution of fractional differential equations", Nonlinear Dynamics 29 (2002) 3-22. Read for this page in the [authors' preprint of December 2001](https://ntrs.nasa.gov/citations/20020024453) on the NASA Technical Reports Server.
