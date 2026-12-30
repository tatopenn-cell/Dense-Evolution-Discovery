# A table for Mellin-Barnes integrals, when only z changes

[![Fan-shaped branches repeating at smaller and smaller scales inside a window of the Mittag-Leffler fractal; click for the image at 4000 by 4000 pixels](assets/mellin_table/cloud_preview.jpg)](assets/mellin_table/cloud_4000.png)

The picture is a preview; click it to open the original at 4000×4000 (25 MB).

Many special functions are an integral along a vertical line:

$$H(z) = \frac{1}{2\pi} \int_{-\infty}^{\infty} G(c + iy)\, z^{-c - iy}\, dy .$$

G is a ratio of Gamma functions and depends only on the parameters of the function. A fractal, or any picture of the complex plane, asks for millions of values with the same parameters and a different z. G can then be computed **once**, at fixed points of the line, and each new z costs one logarithm and a run of complex multiplications.

The files are in `scripts/mellin_table/`; run the commands from that folder.

## Step 1: one table, many values

`FoxTable` takes the parameters of a Fox H function; a Meijer G function is the case where all weights are 1. Here it is 2 K_ν(2√z) with ν = 1/2.

```cpp
#include <cstdio>
#include "fox_h_table.hpp"
int main() {
  const special_mellin::FoxTable t(2, 0, {}, {{0.25, 1.0}, {-0.25, 1.0}});
  const auto v = t({1.0, 0.0});
  std::printf("%.12f\n", v.real());
}
```

This prints `0.239875543936`. The value is NaN when z is closer than 0.15 radians to the edge of the sector |arg z| < πΔ/2, or when the sum on the even points and the sum on the odd points differ by more than 1e-7 of the sum of the sizes of the terms.

## Step 2: accuracy and time

300 random points with |z| ≤ 30 inside the sector, seed 1. The reference is ball arithmetic; `fox_h` is the [adaptive routine](mittag_leffler_mellin.md) that computes G again for every z.

| function | method | largest error | median error | refused | time per value |
|---|---|---:|---:|---:|---:|
| E_0.6(−z) | table | 2.9e-13 | 2.1e-15 | 0 | 9.3 µs |
| E_0.6(−z) | `fox_h` | 2.9e-13 | 2.3e-15 | 0 | 1892 µs |
| 2 K_½(2√z) | table | 6.7e-14 | 4.9e-15 | 0 | 21.7 µs |
| 2 K_½(2√z) | `fox_h` | 7.0e-14 | 3.7e-15 | 0 | 1023 µs |

```bash
python check.py
```

It compiles `fox_h_cli.cpp` and writes `accuracy.csv`. It needs python-flint.

## Step 3: in the fractal

`cloud.cpp` is the [Mittag-Leffler fractal](mittag_leffler_fractal.md) with the integral taken from a table. On an 80×80 grid in the window of the picture above, with 60 steps:

| method inside the iteration | calls | time per call, line integral | time per call, table |
|---|---:|---:|---:|
| series | 237130 | 0.85 µs | 0.68 µs |
| asymptotic formula | 9162 | 3.56 µs | 2.01 µs |
| integral | 41434 | 4021.8 µs | 36.1 µs |

The integral was almost all of the time: the whole grid went from 21.6 s to 0.4 s, and 1 pixel of 6400 changed, without changing between escaped and not escaped. The numbers are in `method_times.csv`, measured with `method_times.cpp`.

```bash
python draw.py 600
```

This draws the window of the picture above at 600×600: α = 0.6, c = 1.1905 + 2.5815i, half width 0.02, 300 steps.

The 4000×4000 picture, with 4 samples per pixel, was drawn by `cloud_4000_kaggle.py` on the 4 threads of a Kaggle CPU in 11878 s (3 h 18 min). Of its 64,000,000 orbits 47,414,962 escaped. The branch of the integral was called 1,097,518,745 times, at 37.3 µs per call, and took 40899 thread-seconds: it is still the largest part of the time.

## Limits

1. **Parameters fixed.** A new set of parameters needs a new table.
2. **Sector only.** Outside it, and near its edge, another formula is needed.
3. **Poles.** `FoxTable` needs a straight line that separates the two families of poles; it returns NaN otherwise. `fox_h` handles that case with residues.
4. **Fixed spacing** of 1/16 on the line: the check on even and odd points is not an error bound.
5. **Cancellation** for values much smaller than the integrand is not removed.
6. **Measured cases only:** two functions, |z| ≤ 30, one laptop, clang through zig. The times of Step 2 vary by some tens of per cent between runs.
7. **Pixels** were not checked against high-precision orbits.
