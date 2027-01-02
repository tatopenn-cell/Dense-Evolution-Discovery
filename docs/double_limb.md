# A number made of two doubles, multiplied and added by one double

![Error of the product and of the sum by number of points, and time of each operation: the shorter formulas are several times faster and the product has a smaller error](assets/double_limb/errors.png)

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

The shorter product has a smaller error. The two sums give the same error figures. The distribution of the errors is in the picture at the top.

## Step 3: the time

| operation | pair by pair | by double, no checks | by double, inside the library |
|---|---:|---:|---:|
| x · y | 12.02 ns | 1.19 ns | 3.25 ns |
| x + y | 8.95 ns | 1.95 ns | 3.87 ns |

The pair-by-pair column is the library operator, with its tests for zero, infinity, NaN and overflow. `limb.hpp` has **none of these tests**. Inside the library the short formulas keep them, by going back to the pair-by-pair path near the edges; that change is proposed in [Boost.Multiprecision pull request 805](https://github.com/boostorg/multiprecision/pull/805). Its errors are the same as in Step 2, and are in `library_results.csv`.

To reproduce the two tables, with a copy of Boost and of the Multiprecision sources:

```bash
g++ -std=c++17 -O3 -march=native -ffp-contract=off -DBOOST_MP_STANDALONE -Imultiprecision/include -Iboost bench.cpp -o bench && ./bench && python figure.py
```

The program writes `results.csv`, `timing.csv` and `histogram.csv`. The last column comes from `libbench.cpp`, built the same way with the headers of the pull request in place of `multiprecision/include`; it writes the files whose names start with `library_`.

## Step 4: with GCC

The same two programs with GCC 13.3 on Linux (a shared Intel Xeon at 2.20 GHz on Kaggle), against `develop` at commit `0ced0a0`, where the pull request is merged. The output is in [`gcc_kaggle.txt`](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/blob/main/scripts/double_limb/gcc_kaggle.txt).

| operation | pair by pair | by double, no checks | by double, inside the library |
|---|---:|---:|---:|
| x · y | 21.41 ns | 1.44 ns | 15.24 ns |
| x + y | 15.55 ns | 1.58 ns | 14.87 ns |

| operation | largest error, pair by pair | largest error, by double |
|---|---:|---:|
| x · y | 2.71 | 1.83 |
| x + y | 1.97 | 1.97 |

**Inside the library the gain is much smaller than with clang:** the product is 1.4 times faster and the sum is about the same, against 3.7 and 2.3 times above. The formulas without checks stay several times faster. The cause is in Step 5. The errors differ a little from Step 2 because the standard library of GCC draws other points from the same seed.

## Step 5: why GCC gains so little

The library classifies the arguments of its operations with its own `ccmath::fpclassify`, `fabs`, `isinf` and `isnan`. Some of these are chains of comparisons, one of them on the sign. The same measurement with copies of the header that differ only in these checks. Times are in ns; x and y are a pair and a `double`, X and Y are two pairs.

| checks in the library | signs | x · y | x + y | X · Y | X + Y | X − Y | X / Y |
|---|---|---:|---:|---:|---:|---:|---:|
| as merged | random | 18.0 | 16.5 | 22.0 | 19.3 | 17.5 | 23.7 |
| as merged | all positive | 9.5 | 11.2 | 11.4 | 10.3 | 7.9 | 13.1 |
| `std::isnormal` | random | 11.8 | 10.8 | 23.0 | 19.8 | 17.5 | 23.8 |
| and `std::fabs` in the short path | random | 3.7 | 4.5 | 23.4 | 19.3 | 17.9 | 24.3 |
| standard functions in the whole header | random | 3.8 | 4.4 | 10.7 | 8.1 | 8.8 | 11.8 |
| as merged, **clang** | random | 3.5 | 3.6 | 12.6 | 8.9 | 9.2 | 13.3 |

**The argument checks are the cause, and they slow the pair-by-pair operations too.** With the standard functions in the whole header GCC takes about half the time for `+ - * /` between two pairs, and reaches the times of clang, which are the same with and without the change. With positive data the merged header is faster with GCC, which shows that branches on the sign cost time. The `fma` call costs nothing measurable. The pair-by-pair operations were not changed by pull request 805.

The rows with the standard functions are a test on a local copy, **not a fix**: the library needs these checks during constant evaluation too, and `std::isnormal` is `constexpr` only from C++23. The results of the changed copies were not compared with those of the merged header.

```bash
python cause.py path/to/multiprecision
```

The script takes a clone at commit `0ced0a0` and prints all the rows from `cause.cpp`. The table is in `cause.csv`, and the output of both compilers, with the isolated checks and the machine code counts, in [`cause_kaggle.txt`](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/blob/main/scripts/double_limb/cause_kaggle.txt).

## Step 6: the change in three functions

`fabs`, `isinf` and `fpclassify` call the standard function at run time with GCC 9 and later. The patch is [`checks.patch`](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/blob/main/scripts/double_limb/checks.patch), against `develop` at commit `c472c23`.

```bash
git clone https://github.com/boostorg/multiprecision && cd multiprecision && git checkout c472c23 && git apply ../checks.patch
```

During constant evaluation the functions of the library are used as before, as `floor` and `sqrt` of the same header already do. `float128` keeps the present code, and so do clang, MSVC and GCC older than 9.

**GCC 6 was found by the CI of the pull request, not by the tests below.** The first version of the patch was active with every GCC. With g++-6 (`-std=gnu++14`) the tests of the edge cases, of the special functions and `reduced_cpp_double_fp` failed in [boostorg/multiprecision#814](https://github.com/boostorg/multiprecision/pull/814). Up to GCC 8 the library detects constant evaluation with `__builtin_constant_p`; that this is the cause was not verified. The patch now starts at GCC 9, and below it the compiled code is the one of `develop`. Everything measured on this page is with GCC 13.3, where the new condition is true.

Times in ns with GCC 13.3 (`-O3 -march=native`, Kaggle, Intel Xeon at 2.20 GHz, the faster of two runs, `cause.cpp`):

| operation | develop | with the patch |
|---|---:|---:|
| x · y, pair by double | 10.06 | 4.63 |
| x + y, pair by double | 9.66 | 5.38 |
| X + Y, pair by pair | 17.03 | 8.64 |
| X − Y | 13.02 | 8.62 |
| X · Y | 17.72 | 9.44 |
| X / Y | 23.75 | 12.10 |

**The results are the same, bit for bit.** `same.cpp` hashes `+ - * /`, the comparisons, `abs`, `fpclassify`, `isinf`, `isnan` and the sign on 382,900 pairs for each of `float`, `double` and `long double`, with zeros of both signs, subnormals, the largest values, infinities and NaN (all NaN counted as equal). The three hashes are equal before and after.

```bash
g++ -std=gnu++17 -O2 -Imultiprecision/include -Iboost same.cpp -lquadmath -o same && ./same
```

**Constant evaluation still works:** `cx.cpp` compiles with `-std=c++14` and `-std=c++20`, before and after.

**Tests:** the 21 test programs of the `cpp_double` types that were run pass with `-std=gnu++14` and `-std=gnu++20`. The output is in [`checks_kaggle.txt`](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/blob/main/scripts/double_limb/checks_kaggle.txt).

**With clang nothing is meant to change,** because the new call is compiled only with GCC 9 and later. A first version without that restriction made x + y with a `double` slower with clang, from about 4.2 to 5 ns. With the restriction, three runs on an Intel i5-8250U give the ranges below; they overlap, and the laptop varies by about 20 % from run to run ([`checks_clang.txt`](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/blob/main/scripts/double_limb/checks_clang.txt)).

| operation | develop | with the patch |
|---|---:|---:|
| x · y, pair by double | 3.88 – 4.27 | 3.93 – 4.16 |
| x + y, pair by double | 4.14 – 4.50 | 4.29 – 4.84 |
| X + Y | 10.12 – 11.95 | 10.29 – 12.20 |
| X · Y | 14.77 – 15.34 | 14.18 – 17.33 |

The GCC run was made before the restriction to GCC was written; with GCC the restriction is true, so the compiled code is the same. `long double`, MSVC and `float128` were not timed.

## Limits

1. **No special values.** `limb.hpp` does not treat zero with its sign, infinity, NaN, overflow or subnormal numbers.
2. **Only `double`.** `float` and `long double` were not measured.
3. **Sample.** One million points with exponents between −30 and 30, seed 1; one sum in four has `y` close to `-x.hi`. The errors are the largest seen, not a bound.
4. **Two machines and two compilers:** clang through zig on Windows (Intel i5-8250U) and GCC 13.3 on Linux (a shared Xeon, one run). The two machines differ, so their times do not compare directly. MSVC was not tried.
5. **Library version:** Steps 2 and 3 use Multiprecision `develop` at commit `1c25586` plus the pull request, with the headers of Boost 1.86; `libbench.cpp` gives the same errors and nearly the same times with the merged commit `0ced0a0`.
6. **Reference not read.** These are the usual double-word formulas, described by Joldes, Muller and Popescu (2017); that paper was not read for this page.
