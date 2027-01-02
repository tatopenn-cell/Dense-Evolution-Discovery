# What the reduction of the argument costs in sin, cos and tan of a number made of two floating-point values

To compute sin x, the multiple of π/2 nearest to x is subtracted first. [boostorg/multiprecision#813](https://github.com/boostorg/multiprecision/pull/813) does that subtraction at three times the precision for the `cpp_double_fp` types, which had done it at working precision. This page measures what that costs.

## Times

ns per call, before (`c472c23`) and after (`b52b30f`). GCC 13.3, `-std=gnu++17 -O3 -march=native -ffp-contract=off`, Kaggle, Intel Xeon at 2.20 GHz. Arguments drawn uniformly in each range with `std::mt19937_64` seed 1: 2000 of them, 200 for `float128`. Each figure is the best of 7 passes and of 2 runs. A result is added to a sum at each call, and that addition is in the time.

| type | x | sin before | sin after | cos before | cos after | tan before | tan after |
|---|---|---:|---:|---:|---:|---:|---:|
| `cpp_double_float` | 0.1 to 1.5 | 1247 | 1234 | 1304 | 1711 | 2548 | 2967 |
| `cpp_double_float` | 2 to 4 | 1364 | 1764 | 1368 | 1798 | 2722 | 3568 |
| `cpp_double_float` | 1e6 to 2e6 | 1375 | 1777 | 1368 | 1807 | 2758 | 3587 |
| `cpp_double_double` | 0.1 to 1.5 | 1484 | 1440 | 1565 | 2002 | 3062 | 3488 |
| `cpp_double_double` | 2 to 4 | 1622 | 2057 | 1673 | 2130 | 3286 | 4185 |
| `cpp_double_double` | 1e6 to 2e6 | 1641 | 2095 | 1642 | 2120 | 3317 | 4234 |
| `cpp_double_double` | 1e20 to 2e20 | 1664 | 2377 | 1677 | 2413 | 3346 | 4796 |
| `cpp_double_long_double` | 0.1 to 1.5 | 60122 | 60745 | 61123 | 61746 | 123460 | 124130 |
| `cpp_double_long_double` | 2 to 4 | 61234 | 61078 | 61131 | 61441 | 123758 | 124236 |
| `cpp_double_long_double` | 1e6 to 2e6 | 60851 | 60866 | 61095 | 60669 | 124641 | 123641 |
| `cpp_double_long_double` | 1e20 to 2e20 | 63062 | 62447 | 63102 | 62821 | 127944 | 126609 |
| `cpp_double_float128` | 0.1 to 1.5 | 207835 | 208423 | 210994 | 230144 | 427286 | 449484 |
| `cpp_double_float128` | 2 to 4 | 215480 | 234219 | 220077 | 236679 | 452695 | 480095 |
| `cpp_double_float128` | 1e6 to 2e6 | 217408 | 238249 | 220001 | 238615 | 443258 | 479988 |
| `cpp_double_float128` | 1e20 to 2e20 | 219483 | 243433 | 222729 | 243934 | 449267 | 498588 |

## What it says

* Where a multiple of π/2 is subtracted, the cost grows by about 30 % for the types made of `float` and of `double`, and by about 43 % for `double` at 10²⁰.
* For `float128` it grows by 5 to 11 %, and for `long double` it does not change beyond the noise of the run.
* `sin` on [0.1, 1.5] needs no subtraction and does not change. `cos` on the same range does.

## Limits

One machine and one compiler, clang and MSVC not timed. The accuracy that the extra time buys is not measured here: the description of the pull request gives it.

## Files

[`trig_cost.cpp`](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/blob/main/scripts/double_word_trig_cost/trig_cost.cpp) · [`kaggle.txt`](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/blob/main/scripts/double_word_trig_cost/kaggle.txt) · [`table.py`](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/blob/main/scripts/double_word_trig_cost/table.py) · [`results.csv`](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/blob/main/scripts/double_word_trig_cost/results.csv)

```bash
git clone https://github.com/boostorg/multiprecision && cd multiprecision && git checkout b52b30f
g++ -std=gnu++17 -O3 -march=native -ffp-contract=off -Iinclude trig_cost.cpp -lquadmath -o trig_cost && ./trig_cost
```

Boost headers are needed besides those of the repository. `python table.py` rebuilds the table from `kaggle.txt`.
