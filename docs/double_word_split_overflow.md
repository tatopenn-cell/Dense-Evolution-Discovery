# NaN at the top of the range in a number made of two doubles

`cpp_double_double` in Boost.Multiprecision stores a number as two `double` values, a large one and a small correction, and gets about 32 digits. Close to
the largest `double`, its `*` and `/` give NaN for arguments that are perfectly finite. This page shows the cause and a fix for `float` and `double`.

```cpp
#include <boost/multiprecision/cpp_double_fp.hpp>
#include <iostream>
#include <limits>
int main() {
  using dd = boost::multiprecision::cpp_double_double;
  const dd big = (std::numeric_limits<double>::max)(), one = 1, q = 0.25;
  std::cout << big * one << "\n" << big / big << "\n" << big / q << "\n";
}
```

| expression | on `develop` (0ced0a0) | with the fix | right value |
|---|---|---|---|
| `big * one` | nan | 1.79769e+308 | the largest `double` |
| `big / big` | nan | 1 | 1 |
| `big / q` | nan | inf | above the range |

## Step 1: the cause

To know the rounding error of a product, both routines cut each number into a high and a low half (the **split** of Dekker). For a number close to the
largest one the high half rounds up to 2^1024, which is infinity, and the result becomes NaN. It happens from `max * (1 - 2^-27)` up for `double` and from
`max * (1 - 2^-13)` for `float`. The division has a second case: a quotient above the range is not checked, and gives NaN instead of infinity.

## Step 2: the fix

A **fused multiply-add**, `fma(a, b, c)`, computes a * b + c with one rounding. So `fma(a, b, -a * b)` is exactly the error of the product, with no split.

```cpp
#include <cmath>
#include <cstdio>
int main() {
  const double a = 0.1, b = 0.3, c = a * b;
  std::printf("%.17g\n", std::fma(a, b, -c));
}
```

For the quotient C = a_hi / b_hi, `fma(-C, b_hi, a_hi)` is the remainder, and the product C * b_hi, which can overflow, is never formed. The patch is
[`fix.patch`](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/blob/main/scripts/double_word_overflow/fix.patch).

At compile time the header computes `fma` as `x * y + z`, with two roundings, so constant evaluation keeps the split. The NaN stays there.

## Step 3: what changes

The files are in `scripts/double_word_overflow/`. `bench.cpp` is compiled once against `develop` and once with the patch.

**Normal range** (exponents from -20 to 20, 200,000 random pairs): every result of `*` and `/` is identical, bit for bit. The largest relative errors, in
units of u^2 with u half the machine epsilon, on the first 50,000 pairs against 100 digits:

| type | `*` | `/` |
|---|---:|---:|
| `float` | 2.85 | 5.58 |
| `double` | 3.37 | 5.82 |

**Time per operation**, best of 7 runs, `develop` -> with the fix. The second column is built with `-mcpu=x86_64`, without FMA instructions.

| operation | with FMA instructions | x86-64 baseline |
|---|---:|---:|
| `float` `*` | 11.1 -> 7.1 ns | 30.2 -> 11.5 ns |
| `float` `/` | 11.5 -> 7.8 ns | 32.2 -> 12.7 ns |
| `double` `*` | 11.7 -> 8.3 ns | 121.0 -> 34.6 ns |
| `double` `/` | 12.7 -> 8.3 ns | 123.2 -> 37.7 ns |

**Extreme exponents** (up to 100 for `float`, 900 for `double`): the results that differ, from `compare.py` applied to the output of `dump.cpp`.

| type | case | results that differ | what happens |
|---|---|---:|---|
| `double` `/` | quotient above the range | 18468 | NaN becomes infinity |
| `float` `/` | quotient above the range | 12976 | NaN becomes infinity |
| `double` `*` | very small products | 867 | more accurate in 733, less in 134 |
| `float` `*` | very small products | 2849 | more accurate in 2393, less in 456 |

Where the new product is less accurate, it is by at most one smallest subnormal number.

## Step 4: with GCC

GCC 13.3 on Linux, with the patch, on `develop` 0ced0a0. The new test and the single-limb test pass in C++14, 20 and 23, at `-O0` and at
`-O3 -march=native`, with no warning under `-Wall -Wextra -Wshadow=local`; constant evaluation works in C++20 and 23. In the `cpp_double_fp` test suite 23 of
24 targets pass in C++14 and C++20. The other one, the standalone arithmetic test, does not compile because of ambiguous calls with `__float128`, with or
without the patch. Without the patch the new test reports 1252 errors. The output is in
[`gcc_kaggle.txt`](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/blob/main/scripts/double_word_overflow/gcc_kaggle.txt).

## Run it

```bash
clang++ -O2 -std=c++17 -I <multiprecision>/include -I <boost> nan.cpp -o nan
clang++ -O2 -std=c++17 -I <multiprecision>/include -I <boost> bench.cpp -o bench
clang++ -O2 -std=c++17 -I <multiprecision>/include -I <boost> dump.cpp -o dump
clang++ -O2 -std=c++17 -I <patched>/include -I <boost> dump.cpp -o dump_patched
./dump > old.txt
./dump_patched > new.txt
python compare.py old.txt new.txt
```

## Limits

1. **Times on one machine:** clang through zig on Windows, Intel i5-8250U. MSVC is not checked.
2. **`float` and `double` only.** `long double` and `__float128` keep the split.
3. **Run time only:** constant evaluation keeps the old path.
4. **Random operands**; the times are for independent operations in a loop.
5. **Other routines that use the split**, such as the square root, are not examined here.
