# Lerch transcendent with complex a (work in progress)

For a Boost.Math pull request after [#1748](https://github.com/boostorg/math/pull/1748), which takes a real `a`.
The files are those of the branch `lerch-phi` (commit e84bbac06) with the changes of `complex_a.patch` (`include`, `test` and `doc` of this folder are the changed files;
the data file `test/lerch_phi_complex_a_data.ipp`, 125 points of Arb at 600 bits, seed 2701, is made by `gen_complex_a_data.py` and is not in the patch).

The changes are

- the truncated series for a complex `a` (the remainder bound holds with `Re a`);
- the Euler-Maclaurin formula for a complex `a`: the argument of `-w ln z`, with `w = a + N`, can pass pi, and `Gamma(1 - s, -w ln z)` is then taken back to the sheet of the integral;
- a small `Re a` shifted by one, `Phi(z, s, a) = a^(-s) + z Phi(z, s, a + 1)`, as it already is in `float`, only when the caller has a complex `a`;
- the expansion in `ln z` (Erdelyi et al., vol. 1, section 1.11) tried last, without the limits `abs(a ln z) <= 2` and `abs(z - 1) <= 0.45` that it has near `z = 1`, for `abs(ln z) < 6.2`; it is used for a real and for a complex `a`;
- the estimate of `mellin_barnes` multiplied by 16 in `float` and for a complex `a`, the estimate of the expansion in `ln z` by 16 where it is used without its limits;
- two public overloads of `lerch_phi` with a complex `a` of type `C` (`Re a > 0`; the domain errors are those of a real `a`).

Against Arb, on seven samples of 1500 points (`gen_points.py`, seeds 2327, 5151, 7777, 9999, 4242, 8888 and 1234: `abs(s)` in [0.3, 40], `Re a` in [0.1, 30], `abs(Im a)` in [0.05, 20], `abs(z)` in [0.05, 20]). With a complex `a`:

| Seed | `double`: answered | above tolerance | `long double`: answered | above tolerance | `float`: answered | above tolerance |
| --- | --- | --- | --- | --- | --- | --- |
| 2327 | 1425 | 0 | 1428 | 0 | 1159 of 1492 | 0 |
| 5151 | 1423 | 0 | 1432 | 0 | 1187 of 1483 | 0 |
| 7777 | 1440 | 0 | 1441 | 0 | 1184 of 1484 | 0 |
| 9999 | 1432 | 0 | 1438 | 0 | 1216 of 1491 | 0 |
| 4242 | 1435 | 0 | 1440 | 0 | 1183 of 1485 | 0 |
| 8888 | 1445 | 0 | 1451 | 0 | 1209 of 1484 | 0 |
| 1234 | 1439 | 0 | 1444 | 0 | 1202 of 1481 | 0 |

and with a real `a`, where the expansion in `ln z` is the only change that adds answers (the margin in `float` takes some away):

| Seed | `double`: answered | above tolerance | `long double`: answered | above tolerance | `float`: answered | above tolerance |
| --- | --- | --- | --- | --- | --- | --- |
| 2327 | 1492 | 0 | 1493 | 0 | 1297 of 1492 | 0 |
| 5151 | 1491 | 0 | 1494 | 0 | 1286 of 1486 | 0 |
| 7777 | 1498 | 0 | 1497 | 0 | 1324 of 1485 | 0 |
| 9999 | 1497 | 1 (1.0e-10) | 1497 | 0 | 1344 of 1495 | 0 |
| 4242 | 1494 | 0 | 1495 | 1 (2.9e-12) | 1297 of 1489 | 0 |
| 8888 | 1496 | 0 | 1497 | 0 | 1333 of 1484 | 0 |
| 1234 | 1494 | 0 | 1493 | 0 | 1329 of 1485 | 0 |

One change after the other, `double`, complex `a`, seed 2327: PR 1314, truncated series 1318, Euler-Maclaurin 1356, shift of a small `Re a` 1374, expansion in `ln z` 1425; the margins do not change it. With a real `a` on the same seed the PR answers 1484 and the expansion in `ln z` 1492.

**The expansion in `ln z`.** For a complex `a` it adds 51 in `double` on seed 2327. It answers 7 of the 16 points with `abs(z) < 1` that the direct series cannot sum: there `Re s` is between -13 and -37, the terms `z^k (a + k)^(-s)` grow to about 1e77 before they decay, the cancellation index is 1e8 to 1e15 and the error up to 1e53. The limits that the code had were for a real `a`; `ln z` is small only when `arg z` is small too, and `abs(ln z) < 2 pi` is what the formula asks. With a real `a`, on the 113 points of the six samples that the PR refuses in `double`, it answers 81 (87 of 114 in `long double`) with the factor 16, none above the tolerance at any of the factors 1, 4 and 16; on seed 1234, not used to choose anything, 1479 to 1494 in `double`.

**The margins.** Where the estimate of a branch is under the tolerance, the error was larger than the estimate: in `float` the contour integral had 39 answers above the tolerance (16 with a real `a`, 23 with a complex one, the same defect is in the code of `lerch-phi`), the error being 3 times the estimate in the median and up to 33 times; with a complex `a` in `double` and `long double`, 3 of 4800 answers with the shift were above it (2.9 times at most), and 3 more on seed 1234 without the shift (1.4 times at most); the expansion in `ln z` was up to 4 times too low (4 wrong of 1600). Factor 16 was chosen on seeds 2327 and 5151 for `float`, on six seeds for the complex `a` and checked on 7777 and 9999, 1234 and 5678: with 8 some answers stayed above, with 16 none. The cost is coverage: in `float`, for a real `a` 10 to 27 answers of 1500 are lost, for a complex `a` 69 to 94; in `double` and `long double` with a complex `a`, 7 answers on seven samples (0.3 to 0.5 % of those of the contour integral); nothing is gained by it. `double` and `long double` with a real `a` are not changed by the margins.

**What stays above the tolerance.** On the seven seeds (10500 answers per type and kind of `a`): with a complex `a`, none in `double`, `long double` and `float`. With a real `a`, `float` none, and two points of `mellin_barnes` that have the values of `lerch-phi`: one `double` (seed 9999, 1.0e-10 against 1.01e-10) and one `long double` (seed 4242, 2.9e-12 against 1.04e-12). The answers for a real `a` that the PR gives are the same, but for the last bit of 2 Euler-Maclaurin values of 2958 on seed 4242 (1e-16), which come from doing the arithmetic in complex numbers with a zero imaginary part.

**What a complex `a` does not reach.** A real `a` answers and a complex one refuses on 425 of 10500 points in `double` and 393 in `long double`: 247 and 242 of them by `inversion_general`, 84 and 67 by the reflection formula. Both come from the Fourier duality of the Lerch transcendent, which sends `a` to the argument `exp(-+2 pi i a)`, of modulus `exp(2 pi abs(Im a))` for a complex `a`. The reflection formula sums a series in it, which diverges. The inversion formula integrates at that argument and loses all the digits in `double`; with 50 digits the points of the table are answered (100 of 100). The other points are those where the expansion or Euler-Maclaurin refuse with a complex `a` on their estimate, because the terms `(a + k)^(-s)` with a large `abs(Im a)` have moduli growing like `exp(Im s arg(a + k))`. In `double` 55 to 77 points of 1500 are refused for complex `a` (75, 77, 60, 68, 65, 55 and 61 on the seven seeds), most of them with `abs(z) > 1` (62, 60, 44, 56, 51, 41 and 51).

**Tests and Multiprecision.** `test_lerch_phi.cpp` has a table of 125 points of Arb with a complex `a` (105, 122 and 123 answered in `float`, `double` and `long double`, none above the tolerance), the recurrence `Phi(z, s, a) = a^(-s) + z Phi(z, s, a + 1)`, the overload with `Im a = 0` equal to the real one, the policy and the domain, and a row of the table in every 5th and 10th position for quadruple precision and 50 digits. MSVC 14.5 (C++17, C++20) and GCC 15 (C++17, C++20, `gnu++17`, and the compile test with `-Wall -Wextra -Wshadow=local -Werror`) pass. With a complex `a`: 124 of 125 points answered in quadruple precision, 100 of 100 with 50 digits and 63 of 64 with 100 digits, none above the tolerance, the slowest in 8 s. With 400 digits (`cpp_complex<400>`, the limit of the header raised) 6 points were run: errors from 1e-389 to 1e-399 against a tolerance of 1e-240, in 4 to 12 s for four of them and 140 s and 273 s for the two with `abs(z)` close to 1; the header keeps its limit of 100 digits.

Open: the release note, a call with a complex `a` in the compile test, the text of the pull request, the rebase on `develop` after the merge of #1748, and, if the change in `float` and the expansion for a real `a` go into #1748, its text and the real-`a` numbers of its manual.

The files and the programs that measure the tables are in
[`scripts/lerch_transcendent/complex_a`](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/tree/main/scripts/lerch_transcendent/complex_a).


## Run

With the files of the branch `lerch-phi` and, over them, `include`, `test` and `doc` of this folder:

```
cp pts_2327.txt pts.txt
g++ -O2 -std=c++17 -I<boost> v.cpp -o v && ./v > out.txt && python chk.py
```

`v.cpp` calls `detail::lerch_impl` with the complex `a` and, for each point, a real `a` (`Im a = 0`); `chk.py` compares with Arb and prints the lines of the tables. The points of every seed: `python gen_points.py SEED`.
