# A number made of two doubles, multiplied and added by one double

A pair of `double` numbers, `hi` and `lo`, holds about twice the digits of one: the value is `hi + lo`, and `lo` carries what `hi` cannot. Multiplying or adding two such pairs takes a fixed amount of work. When the second operand is a plain `double`, half of that work multiplies or adds a zero. This page measures what the shorter formulas give.

The files are in `scripts/double_limb/`; run the commands from that folder.

## Step 1: one product and one sum

`limb::mul(x, y)` and `limb::add(x, y)` take a pair and a `double` and return a pair.

```cpp
#include <cstdio>
#include "limb.hpp"

int main()
{
   const limb::pair x { 1.0 / 3.0, 1.850371707708594e-17 };
   const limb::pair p = limb::mul(x, 3.0), s = limb::add(x, 1.0);
   std::printf("%.17g %.3g\n%.17g %.3g\n", p.hi, p.lo, s.hi, s.lo);
}
```

```bash
g++ -std=c++17 -O3 -march=native -ffp-contract=off example.cpp -o example && ./example
```

```text
1 -3.08e-33
1.3333333333333333 7.4e-17
```

The product takes the rounding error of `x.hi * y` with a fused multiply-add, adds `x.lo * y` to it and renormalises. The sum does the same with the exact error of `x.hi + y`.

## Step 2: the error

The comparison is with `cpp_double_fp_backend<double>` of Boost.Multiprecision, where `y` is first turned into a pair with a zero low part. The reference is `cpp_bin_float` with 100 digits, on one million points. The unit is u², with u = 2⁻⁵³.

| operation | formula | largest error | mean error |
|---|---|---:|---:|
| x · y | pair by pair | 2.71 | 0.234 |
| x · y | pair by double | 1.78 | 0.179 |
| x + y | pair by pair | 1.74 | 0.076 |
| x + y | pair by double | 1.74 | 0.076 |

![How many points have each error, for the product on the left and the sum on the right](assets/double_limb/errors.png)

The shorter product has a smaller error. The two sums give the same error figures.

## Step 3: the time

| operation | pair by pair | pair by double |
|---|---:|---:|
| x · y | 12.02 ns | 1.19 ns |
| x + y | 8.95 ns | 1.95 ns |

The pair-by-pair column is the library operator, with its tests for zero, infinity, NaN and overflow. The pair-by-double column has **none of these tests**, so the gain inside the library will be smaller than these two columns show.

To reproduce the two tables, with a copy of Boost and of the Multiprecision sources:

```bash
g++ -std=c++17 -O3 -march=native -ffp-contract=off -DBOOST_MP_STANDALONE -Imultiprecision/include -Iboost bench.cpp -o bench && ./bench && python figure.py
```

The program writes `results.csv`, `timing.csv` and `histogram.csv`.

## Limits

1. **No special values.** `limb.hpp` does not treat zero with its sign, infinity, NaN, overflow or subnormal numbers.
2. **Only `double`.** `float` and `long double` were not measured.
3. **Sample.** One million points with exponents between −30 and 30, seed 1; one sum in four has `y` close to `-x.hi`. The errors are the largest seen, not a bound.
4. **One machine and one compiler:** Intel i5-8250U, clang through zig, Windows. GCC and MSVC were not tried.
5. **Library version:** Multiprecision `develop` at commit `1c25586`, with the headers of Boost 1.86.
6. **Reference not read.** These are the usual double-word formulas, described by Joldes, Muller and Popescu (2017); that paper was not read for this page.
