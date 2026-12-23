# Lerch transcendent with complex a (work in progress)

For a Boost.Math pull request after [#1748](https://github.com/boostorg/math/pull/1748), which takes a real `a`.
The files are those of the branch `lerch-phi` (commit e84bbac06) with the changes of `complex_a.patch` (`include`, `test` and `doc` of this folder are the changed files):

- the truncated series for complex `a` (the remainder bound holds with `Re a`);
- a small `Re a` shifted by one, `Phi(z, s, a) = a^(-s) + z Phi(z, s, a + 1)`, when the caller has a complex `a`;
- the Euler-Maclaurin formula for complex `a`, with `Gamma(1 - s, -w ln z)` taken back to the sheet of the integral when
  the argument of `-w ln z` passes pi;
- the expansion in `ln z` (Erdelyi et al., vol. 1, section 1.11), valid for `abs(ln z) < 2 pi`, tried last for a complex `a`
  without the limits `abs(a ln z) <= 2` and `abs(z - 1) <= 0.45` that a real `a` needs; its estimate is multiplied by 16;
- the estimate of `mellin_barnes` multiplied by 16 in `float` (this one changes the answers for a real `a` too), and by 8 on the path with the shift of a small `Re a` in `double` and `long double`.

The public functions have two overloads with a complex `a` of type `C` with `Re a > 0` (the domain errors are those of a real `a`); the program `v.cpp` calls `detail::lerch_impl`. For `double` and `long double` the answers for a real `a` are
the same as those of `lerch-phi` (e84bbac06) on all the points below, but for the last bit of 2 Euler-Maclaurin values of 2958 on seed 4242
(1e-16); for `float` they are not (see below).

## Measured, against Arb

1500 points per seed (`gen_points.py`: `abs(s)` in [0.3, 40], `Re a` in [0.1, 30], `abs(Im a)` in [0.05, 20], `abs(z)` in [0.05, 20]).

Complex `a`, `double`, seed 2327, one change after the other: PR 1314, truncated series 1318, Euler-Maclaurin 1356, shift of a small
`Re a` 1374, expansion in `ln z` 1425.

| Seed | `double`: answered | above tolerance | `long double`: answered | above tolerance | `float`: answered | above tolerance |
| --- | --- | --- | --- | --- | --- | --- |
| 2327 | 1425 | 0 | 1428 | 0 | 1159 of 1492 | 0 |
| 5151 | 1424 | 0 | 1433 | 0 | 1187 of 1483 | 0 |
| 7777 | 1442 | 0 | 1441 | 0 | 1184 of 1484 | 0 |
| 9999 | 1433 | 0 | 1438 | 0 | 1216 of 1491 | 0 |
| 4242 | 1435 | 0 | 1440 | 0 | 1183 of 1485 | 0 |
| 8888 | 1446 | 0 | 1451 | 0 | 1209 of 1484 | 0 |

No answer was lost with any change. The factor 16 was chosen on seeds 2327 and 5151 (the estimate of the expansion was up to 4 times
too low where it is under the tolerance: 4 wrong of 1600) and checked on seed 7777. Above the tolerance, on the six seeds (9000 answers per type and kind of `a`): with a complex `a`, none in `double`, `long double` and `float`. With a real `a`, `float` none, and two points from `mellin_barnes` that have the values of `lerch-phi`: one `double` (seed 9999, 1.04e-10 against 1.01e-10) and one `long double` (seed 4242, 2.9e-12 against 1.04e-12). Two points with a complex `a` were above the tolerance, both from `mellin_barnes` after the shift of a small `Re a` (seed 7777 `double`, 1.2e-10 against 1.0e-10; seed 9999 `long double`, 3.0e-12 against 1.0e-12), until the estimate of the shifted path was multiplied by 8: on about 4800 answers with the shift the worst was 2.9 times the tolerance, the factor 8 removes the three that were found, on seeds 4242 and 8888 none was above, and 1 answer was lost on four seeds. The code of `lerch-phi` has, on seed 7777, a point of the same kind with a complex `a` (2.1e-10), out of reach of the public functions, which take a real `a`.
In `float` the estimate of `mellin_barnes` was too low: of its answers, 39 on seeds 2327, 5151 and 7777 were above the tolerance, 16 with a real `a` and 23 with a complex `a` (the same defect is in the code of `lerch-phi`), and the error was 3 times the estimate in the median and up to 33 times. The estimate is now multiplied by 16 in `float`. The factor was chosen on seeds 2327 and 5151 and checked on 7777 and 9999: with 8 five answers stayed above the tolerance on the checking seeds, with 16 none. The cost is coverage: for a real `a` 10 to 27 answers of 1500 are lost (1 to 2 points), for a complex `a` 69 to 94 (5 to 6 points), none are gained; `double` and `long double` do not change by a bit. Real `a`, `float`, seeds 2327, 5151, 7777 and 9999: 1297, 1286, 1324 and 1344 answers of about 1490, all with 0 above the tolerance (before: 7, 2, 7 and 0).
`test_lerch_phi.cpp` passes. Compiled with Clang (`zig c++ -O2`, Windows).

## Tests and manual

`test/test_lerch_phi.cpp` and `test/lerch_phi_complex_a_data.ipp` (125 points of Arb at 600 bits, seed 2701, `gen_complex_a_data.py`; the patch does not contain
this data file): a table for `float`, `double` and `long double` (105, 122 and 123 answered of 125, none above the tolerance), a row of the table
in every 5th (quadruple precision, 124 of 125 answered in the program of the measurements) and 10th (50 digits) position, the recurrence in `a`,
the overload with `Im a = 0` equal to the real one, the policy and the domain errors. The text of the manual is `doc/sf/lerch_phi.qbk`.
With 400 digits (`cpp_complex<400>`, the limit of the header raised to 1400 bits) 6 points were run: errors from 1e-389 to 1e-399 against a tolerance of 1e-240,
in 4 to 12 s for four of them and 140 s and 273 s for the two with `abs(z)` close to 1; the limit of the header stays at 100 digits.

## Open

- 75, 76, 58, 67, 65 and 54 `double` points of 1500 (seeds 2327, 5151, 7777, 9999, 4242, 8888) are refused for complex `a`, most of them with `abs(z) > 1` (62, 59, 43, 55, 51 and 40).
- The inversion through two contour integrals does not help there: its arguments have modulus `exp(2 pi abs(Im a))`.
- The reflection formula cannot take a complex `a` as it is: one of its two series has `abs(u) = exp(2 pi abs(Im a)) > 1` and diverges.
- Release note, a call with a complex `a` in the compile test, MSVC, the text of the pull request, and the rebase on `develop` after the merge of #1748.

## Run

With the headers of the branch `lerch-phi` and, over them, the files of `include` of this folder:

```
cp pts_2327.txt pts.txt
g++ -O2 -std=c++17 -I<boost> v.cpp -o v && ./v > out.txt && python chk.py
```
