# Exact B_2m for a single m: Voronoi's congruence and the Chinese remainder theorem, against the tangent numbers

![A grid of residues of B_2m / 2m modulo p, one row for each prime below 200: gold cells lie on a fan of straight lines, pink cells repeat along the rows of the irregular primes](assets/bernoulli_crt/residues.png)

In the figure, each cell is B_2m / 2m modulo a prime p, with m from 1 to 300 across and the 44 primes from 5 to 199 upwards. These are the values from which the method of this page rebuilds a Bernoulli number.

- **Gold:** p - 1 divides 2m. Here p is in the denominator of B_2m (von Staudt-Clausen, Step 1) and there is no residue. The cells line up on a fan of straight lines, p = 2m/j + 1.
- **Blue:** the residue, darker when it is smaller. Along a row it repeats with period (p - 1)/2 in m, by the Kummer congruences ([DLMF §24.10(ii)](https://dlmf.nist.gov/24.10#ii)).
- **Pink:** the residue is zero. Below 200 there are 9 pairs (p, 2m) with 2m ≤ p - 3 where this happens, the first ones (37, 32), (59, 44), (67, 58) and (101, 68): these primes are called irregular.

The figure is drawn by `python residue_map.py` in `scripts/bernoulli_crt/`, which needs `python-flint` and matplotlib. It computes one period of each row with Voronoi's congruence, and 300 cells drawn at random (seed 5) are equal to the exact fractions of Arb reduced modulo p; the counts are in `residue_map.csv`.

The Bernoulli numbers of Boost.Math are computed all at once, B_2 up to B_2n, from the tangent numbers, and kept in a cache. In January 2020 C. Kormanyos asked, in the wish list of [boostorg/math#303](https://github.com/boostorg/math/issues/303#issuecomment-573814617), whether the progress in the literature on Bernoulli numbers could "save memory and/or time compared with extracting Bn from tangent numbers". This page is a first, small experiment on that question: one B_2m, exact, from its residues modulo many primes, written in plain Python, against the tangent-number recurrence written in exact Python integers. Both give exactly the same fraction, checked against sympy for 44 values of m up to 250.

On the four values of m measured, from 100 to 1000, the congruence method uses between 3.0 and 32.9 times less peak memory than the tangent numbers in the same exact integers (25.9 KB against 420.3 KB at m = 500, B_1000), and is 40 to 52 times slower in time (24.5 s against 0.51 s at m = 500). Boost.Math itself was measured separately (the section on Boost.Math itself) and the numbers are **not comparable** with these: its numbers are of a fixed precision, in C++. A C++ version exists now (section "C++ against Boost.Math"): its first version uses less memory than Boost.Math from n of about 1000, 7 times less at n = 4000, and is 12 to 45 times slower. The header `bernoulli_single.hpp` (section "One number with no cache") is much faster: the exact value at n = 4000 in 1.8 s against 1.0 s for Boost.Math, and the value alone to 50 digits, with no congruences, in 3.4 ms.

A whole table of Bernoulli numbers with many digits, computed with the zeta formula, takes 2.2 ms against 290 ms for Boost.Math at 100 digits and 2,000 values, and 87 ms against 1,007 ms at 1000 digits (section "The whole table, with many digits").

## Step 1: the denominator

B_2m is a fraction N / D in lowest terms. The denominator is known in advance: the Von Staudt-Clausen theorem ([DLMF §24.10(i)](https://dlmf.nist.gov/24.10#i), 24.10.1) says that D is the product of the primes p for which p - 1 divides 2m.

```python
from bernoulli_crt import von_staudt_clausen_den
print(von_staudt_clausen_den(1000))
```

For 2m = 1000 the divisors d of 1000 with d + 1 prime are 1, 2, 4, 10, 40, 100 and 250, so D = 2 · 3 · 5 · 11 · 41 · 101 · 251 = 342,999,030. The function tries every divisor d of 2m and keeps d + 1 where it is prime.

## Step 2: B_2m modulo one prime

Voronoi's congruence ([DLMF §24.10(iii)](https://dlmf.nist.gov/24.10#iii), 24.10.7; the notes of DLMF give Uspensky and Heaslet, 1939, p. 261, and Ireland and Rosen, 1990, p. 237) says that for B_2n = N / D, any integer M ≥ 2 and any integer b prime to M,

(b^(2n) - 1) N ≡ 2n b^(2n-1) D · Σ_{k=1..M-1} k^(2n-1) ⌊k b / M⌋ (mod M).

Taking for M a prime p above 2n + 1, p does not divide D, and the congruence gives B_2n mod p with one sum of p - 1 terms. The function takes the smallest b for which b^(2n) - 1 is not zero modulo p.

```python
from bernoulli_crt import bernoulli_mod_p_voronoi
print(bernoulli_mod_p_voronoi(1000, 1009))
```

It prints 363: B_1000 is congruent to 363 modulo 1009.

The sum is the whole cost: p - 1 modular powers for each prime, and it keeps no table of earlier numbers, which is why the memory is small.

## Step 3: the Chinese remainder theorem

N = B_2m · D is an integer. A bound for its size, of the form (2m)! / (2π)^(2m) · D times a small constant (e² in the code), says how many bits are needed (and 64 more are added); the primes above 2m + 1 are taken until their product has that many, N is rebuilt from its residues, and its sign is that of B_2m (negative when m is even). This is the multimodular scheme of D. Harvey ([Math. Comp. 79 (2010), 2361-2370](https://doi.org/10.1090/s0025-5718-2010-02367-1), [arXiv:0807.1347](https://arxiv.org/abs/0807.1347)), whose abstract says: compute B(k) modulo many small primes p and rebuild it by the Chinese remainder theorem. Only the abstract of that paper was read for this note; the residues here are computed in the plainest way, one loop of p - 1 modular powers for each prime.

```python
from bernoulli_crt import bernoulli_crt_exact
n, d, primes = bernoulli_crt_exact(500)
print(len(str(abs(n))), d, primes)
```

For m = 500 it takes 530 primes and returns a numerator of 1,779 digits.

The same three steps in C++17 with 64/128-bit modular arithmetic and a small big-integer for the final reconstruction (Garner's algorithm), with no external library, are in `scripts/bernoulli_crt/bernoulli_crt_64.cpp`. It prints `RESULT m |N| D` with `--print`, and `check_crt64.py` compares them with `sympy.bernoulli(2 m)` (numerator, denominator and the sign rule, 51 values of m: 1 to 40, 50, 77, 100, 137, 250, 270, 333, 360, 420, 500 and 504): no difference. The comparison with Boost.Math, on the same machine, is in the section "C++ against Boost.Math".

## Step 4: the tangent numbers, for reference

Boost.Math gets B_2n from the tangent number T_n, B_2n = (-1)^(n-1) 2n T_n / (2^(2n) (2^(2n) - 1)), with T_n from a triangle of n integers that is updated n times (`bernoulli_details.hpp`, `tangent` and `tangent_numbers_series`). `bernoulli_tangent_exact` writes the same recurrence in exact Python integers.

```python
from bernoulli_crt import bernoulli_tangent_exact
n, d = bernoulli_tangent_exact(500)
print(len(str(abs(n))), d)
```

## Results

Exact equality with `sympy.bernoulli(2 m)`, for the two methods and for m = 1 to 40, 60, 100, 150 and 250: no difference (`check_exact.py`). Time and peak memory, one run of each (`benchmark.py`; the memory is the peak of `tracemalloc`, the allocations of Python objects during the call):

| m | B_2m, digits of N | Primes | Congruence, s | Congruence, KB | Tangent, s | Tangent, KB | Memory, tangent / congruence | Time, congruence / tangent |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 222 | 110 | 0.53 | 5.2 | 0.01 | 15.8 | 3.0 | 39.9 |
| 250 | 743 | 250 | 4.51 | 12.5 | 0.09 | 98.3 | 7.9 | 51.7 |
| 500 | 1,779 | 530 | 24.50 | 25.9 | 0.51 | 420.3 | **16.2** | 47.9 |
| 1000 | 4,152 | 1,110 | 128.04 | 55.6 | 3.18 | 1,832.5 | **32.9** | 40.3 |

In these four points the memory of the congruence method grows 2.1 to 2.4 times when m doubles, and that of the tangent numbers 4.3 to 6.2 times; the ratio of memories grows 2.0 to 2.6 times. The ratio of times is between 40 and 52 and does not follow a trend. Nothing is said beyond m = 1000.

## Boost.Math itself

`boost::math::bernoulli_b2n<T>(n)` of the tree of Boost.Math (develop, `19936002e`), for `cpp_bin_float_50` and `cpp_bin_float_100`, compiled with clang at -O2 (`boost_bernoulli_b2n.cpp`, one type per process). The time is of one call; the memory is the growth of the peak working set of the process, which is coarse (pages). The values agree with `sympy.bernoulli` to 13 digits.

| n | Type | Time of one call | Growth of the peak working set |
| ---: | :--- | ---: | ---: |
| 100 | `cpp_bin_float_50` | 0.78 ms | 120 KB |
| 100 | `cpp_bin_float_100` | 0.88 ms | 120 KB |
| 250 | `cpp_bin_float_50` | 4.61 ms | 144 KB |
| 250 | `cpp_bin_float_100` | 4.90 ms | 156 KB |
| 500 | `cpp_bin_float_50` | 17.23 ms | 192 KB |
| 500 | `cpp_bin_float_100` | 34.98 ms | 216 KB |
| 1000 | `cpp_bin_float_50` | 66.34 ms | 288 KB |
| 1000 | `cpp_bin_float_100` | 72.54 ms | 384 KB |

The 34.98 ms at n = 500 and 100 digits was 19.05 ms in an earlier run of the same call; one run of each is all there is.

These numbers cannot be set beside the table above:

- **The output is not the same.** The Python methods return the exact fraction, with the 1,779 digits of the numerator at m = 500. Boost.Math returns B_2n to the precision of its type, 50 or 100 digits, and the recurrence runs in that type, not in exact integers: the tangent triangle of the Python replica holds integers that grow with n, and that growth, which gives the ratios of memory in the table above, is not in the code of Boost.
- **What is counted is not the same.** `tracemalloc` counts allocations of Python objects; the working set counts everything the process touched, the program and the libraries included.
- **Boost.Math computes and keeps all of B_2 to B_2n** (the cache `bernoulli_numbers_cache` holds the vectors `bn`, `tn` and `m_intermediates`, each of about n values of the type, 64 or 80 bytes each here), while the congruence computes one number.

## C++ against Boost.Math

`bernoulli_crt_64 --mem m` (the congruence method with the CRT, exact B_2m) and `boost_bernoulli_b2n n 50` (`boost::math::bernoulli_b2n<cpp_bin_float_50>(n)`, develop `1757ade34`), m = n, clang at -O3 and -O2 (zig c++, MinGW), one value per process, median of three runs up to n = 1000 and one run beyond. The time is of one call; the memory is the growth of the peak working set of the process, which is coarse (pages) and includes about 170 KB that the first call of anything touches.

| m = n | Congruence + CRT, time | Growth of the peak working set | Boost.Math, time | Growth of the peak working set | Time, congruence / Boost | Memory, Boost / congruence |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 9.1 ms | 168 KB | 0.8 ms | 124 KB | 12.0 | 0.7 |
| 250 | 70.4 ms | 172 KB | 4.2 ms | 148 KB | 16.7 | 0.9 |
| 500 | 359.7 ms | 172 KB | 16.8 ms | 196 KB | 21.4 | 1.1 |
| 1000 | 1,846.6 ms | 188 KB | 66.7 ms | 292 KB | 27.7 | 1.6 |
| 2000 | 9,304 ms | 208 KB | 258.7 ms | 564 KB | 36.0 | 2.7 |
| 4000 | 46,224 ms | 260 KB | 1,025.7 ms | 1,824 KB | 45.1 | 7.0 |

The outputs are not the same (the exact fraction, with 21,387 digits of the numerator at m = 4000, against 50 digits) and Boost.Math keeps all of B_2 to B_2n. The times on this machine are about 1.7 times those of the Colab run quoted before for the same code (4.7, 40, 208 and 1,065 ms). The raw lines are in `scripts/bernoulli_crt/results_cpp.txt`.

## One number with no cache: `bernoulli_single.hpp`

A header with no dependency, `scripts/bernoulli_crt/bernoulli_single.hpp`, with two functions: the exact fraction, and the value in a floating-point type. Run it from that folder.

```cpp
#include <cstdio>

#include "bernoulli_single.hpp"

int main()
{
   const auto f = bernoulli_single::exact(10);
   std::printf("%s / %s\n", f.numerator.c_str(), f.denominator.c_str());
   std::printf("%.15g\n", bernoulli_single::value<double>(10));
}
```

It prints:

```text
-174611 / 330
-529.124242424242
```

`exact(m)` is the method of the three steps with one change. The sum of Step 2 is taken in the order k = g^i, where g is a primitive root modulo p: then k^(2m-1) is the previous power times a constant, and each term costs two multiplications instead of a modular power. A second argument gives the number of threads, since the primes are independent.

`value<T>(m)` does not use residues. It is the formula B_2m = (-1)^(m+1) 2 (2m)! / (2π)^(2m) ζ(2m) ([DLMF 24.8.1](https://dlmf.nist.gov/24.8#i) at x = 0), with the product taken factor by factor and ζ(2m) summed until it stops changing; below m = 32 the value comes from the exact fraction.

Time on one machine, clang at -O3 (zig c++), one value per process, median of three runs. Boost.Math 1.86 is `bernoulli_b2n<cpp_bin_float_50>` at -O2.

| m = n | `value<cpp_bin_float_50>` | Boost.Math | `exact`, 1 thread | `exact`, 4 threads |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 0.12 ms | 0.80 ms | 0.67 ms | 1.5 ms |
| 250 | 0.23 ms | 4.3 ms | 4.3 ms | 3.1 ms |
| 500 | 0.44 ms | 17.6 ms | 19.0 ms | 8.8 ms |
| 1000 | 0.85 ms | 67.8 ms | 87.7 ms | 37.8 ms |
| 2000 | 1.7 ms | 263 ms | 396 ms | 160 ms |
| 4000 | 3.4 ms | 1,030 ms | 1,783 ms | 662 ms |

`exact` returns the whole fraction, the other two a value of 50 digits, and Boost.Math also keeps all the numbers before it. The memory of the header was not measured.

The relative error of `value<cpp_bin_float_50>` against the same function in `cpp_bin_float_100` grows with m, from about 3e-49 at m = 100 to 1.1e-47 at m = 4000: a few of the last digits are lost in the product. `check_single.py` compares `exact` with `sympy.bernoulli` for 72 values of m up to 1000, among them 270, 360, 420 and 504: no difference. Only clang was tried, not GCC or MSVC.

## The whole table, with many digits

In [#303](https://github.com/boostorg/math/issues/303#issuecomment-7925779357) C. Kormanyos pointed at the cost of computing all the Bernoulli numbers at the start of a program when the digit count is high. Boost.Math 1.86 takes them from the tangent numbers also in multiprecision. `scripts/bernoulli_crt/bernoulli_table.cpp` computes B_2 to B_2N with the zeta formula, each value from the one before: the factor 2 (2m)! / (2π)^(2m) takes one multiplication and one division, and each term k^(-2m) of zeta(2m) one division by k². The first p / 12 values, p being the bits of the type, still come from the tangent numbers, so that at most 64 terms are needed afterwards. To time it, from that folder, with the program built against the headers of Boost:

```text
bernoulli_table mine  2000 100
bernoulli_table boost 2000 100
```

Time of the whole table in `cpp_bin_float`, clang at -O2 (zig c++), one machine, one table per process, median of three runs, and the largest relative error against Boost.Math run with more digits:

| Digits | N | Zeta | Boost.Math | Error, zeta | Error, Boost.Math |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 200 | 0.6 ms | 3.1 ms | 2.9e-99 | 3.9e-100 |
| 100 | 1000 | 1.3 ms | 73 ms | 1.3e-98 | 7.6e-100 |
| 100 | 2000 | 2.2 ms | 290 ms | 2.3e-98 | 1.0e-99 |
| 300 | 200 | 3.3 ms | 4.7 ms | 1.6e-299 | 2.8e-300 |
| 300 | 1000 | 6.2 ms | 110 ms | 1.5e-298 | 8.9e-300 |
| 300 | 2000 | 9.5 ms | 438 ms | 3.2e-298 | 1.2e-299 |
| 1000 | 200 | 33 ms | 12 ms | 2.3e-1001 | 2.3e-1001 |
| 1000 | 1000 | 64 ms | 247 ms | 3.4e-998 | 6.6e-1000 |
| 1000 | 2000 | 87 ms | 1,007 ms | 7.2e-998 | 7.7e-1000 |

For long tables the zeta formula is 4 to 130 times faster and loses about two digits more. At 1000 digits and N = 200 it is 3 times slower: all 200 values are below p / 12 and come from the tangent loop of the program, which is slower than that of Boost.Math. The memory was not measured. Boost.Math also keeps the tangent numbers in its cache, which this table does not. The formula is classical; the literature on computing tables of Bernoulli numbers was not reviewed. Only clang and Boost 1.86 were tried. The raw lines are in `table_results.txt`.

## For #303

In exact integers, a single B_2m can be computed with much less peak memory than the tangent triangle needs (up to 32.9 times less at m = 1000, in Python). In C++ (`bernoulli_crt_64.cpp`, no external library) the exact value of one B_2m against `boost::math::bernoulli_b2n<cpp_bin_float_50>` of the same index: Boost.Math is 12 times faster at n = 100 and 45 times faster at n = 4000, and the congruence method uses less memory from n of about 1000 (1.6 times less at n = 1000, 2.7 times at 2000, 7.0 times at 4000). Those are the figures of the first version of the code. With `bernoulli_single.hpp` the exact value takes less than twice the time of Boost.Math at n = 4000 on one thread. For a single value of fixed precision neither residues nor a cache are needed: the zeta formula took 3.4 ms at n = 4000. Whether Boost.Math should use it for one isolated index was not studied.

## Details

### Limits

- Python for the tables above, C++ for the last section; one machine. The congruence method at m = 500 took 25.7 s in a first run and 24.5 s in the run of the table; the times of one run vary, and only the ratios are meant to be read.
- The congruence method here is the plain one: every prime costs a loop of p - 1 modular powers. The primitive root of `bernoulli_single.hpp` removes the powers; the faster scheme of Harvey's paper was not implemented.
- The memory of the congruence method does not stay constant: it holds the product of the primes and a sum of that size, about 6,000 bits at m = 500; it grows from 5.2 to 55.6 KB between m = 100 and m = 1000.
- The comparison is with exact integers on both sides on purpose: that is the only comparison in which the two methods give the same answer. It says nothing on Boost.Math, which is the reason of the section on Boost.Math itself.

**A correction.** Until this version `bernoulli_crt_64.cpp` kept the denominator D in 64 bits. From m = 270 D can be larger (315 values of m up to 5000), and there the result was wrong with no warning. D is now a big integer. The values of the tables of this page were not affected.

### Origin of the note

This experiment grew out of looking at modular projections before decimal carry propagation — inspired by the structure-vs.-randomness decomposition (T. Tao, [arXiv:math/0512114](https://arxiv.org/abs/math/0512114)) — and specializing it to exact arithmetic via Voronoi's congruence and the Chinese remainder theorem.

### Files

`scripts/bernoulli_crt/`: `bernoulli_crt_64.cpp` (the C++ version; `--print`, `--mem`), `check_crt64.py` (against sympy), `results_cpp.txt`, `bernoulli_crt.py` (the two methods), `check_exact.py` (against sympy; needs `sympy`), `benchmark.py` (`python benchmark.py 100 250 500 1000`), `bernoulli_single.hpp`, `test_bernoulli_single.cpp` (`--compare` and `--time m`, needs the headers of Boost), `check_single.py` (takes the compiled test as argument; needs `sympy`), `bernoulli_table.cpp` and `table_results.txt` (the whole table), `boost_bernoulli_b2n.cpp` (needs the headers of Boost.Math and, to build with MinGW, `-lpsapi`) and `results.txt`, with every output quoted above.
