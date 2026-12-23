# Lerch transcendent with complex a (work in progress)

For a Boost.Math pull request after [#1748](https://github.com/boostorg/math/pull/1748), which takes a real `a`.
`lerch_phi.hpp` is the header of the branch `lerch-phi` (commit e84bbac06) with the changes of `complex_a.patch`:

- the truncated series for complex `a` (the remainder bound holds with `Re a`);
- a small `Re a` shifted by one, `Phi(z, s, a) = a^(-s) + z Phi(z, s, a + 1)`, when the caller has a complex `a`;
- the Euler-Maclaurin formula for complex `a`, with `Gamma(1 - s, -w ln z)` taken back to the sheet of the integral when
  the argument of `-w ln z` passes pi;
- the expansion in `ln z` (Erdelyi et al., vol. 1, section 1.11), valid for `abs(ln z) < 2 pi`, tried last for a complex `a`
  without the limits `abs(a ln z) <= 2` and `abs(z - 1) <= 0.45` that a real `a` needs; its estimate is multiplied by 16;
- in `float`, the estimate of `mellin_barnes` multiplied by 16 (this one changes the answers for a real `a` too).

The public functions still declare `a` real: the program calls `detail::lerch_impl`. For `double` and `long double` the answers for a real `a` are
identical to those of `lerch-phi` (e84bbac06) on all the points below; for `float` they are not (see below).

## Measured, against Arb

1500 points per seed (`gen_points.py`: `abs(s)` in [0.3, 40], `Re a` in [0.1, 30], `abs(Im a)` in [0.05, 20], `abs(z)` in [0.05, 20]).

Complex `a`, `double`, seed 2327, one change after the other: PR 1314, truncated series 1318, Euler-Maclaurin 1356, shift of a small
`Re a` 1374, expansion in `ln z` 1425.

| Seed | `double`: answered | above tolerance | `long double`: answered | above tolerance | `float`: answered | above tolerance |
| --- | --- | --- | --- | --- | --- | --- |
| 2327 | 1425 | 0 | 1428 | 0 | 1159 of 1492 | 0 |
| 5151 | 1424 | 0 | 1433 | 0 | 1187 of 1483 | 0 |
| 7777 | 1443 | 1 (1.2e-10) | 1441 | 0 | 1184 of 1484 | 0 |
| 9999 | 1433 | 0 | 1438 | 1 (3.0e-12) | 1216 of 1491 | 0 |

No answer was lost with any change. The factor 16 was chosen on seeds 2327 and 5151 (the estimate of the expansion was up to 4 times
too low where it is under the tolerance: 4 wrong of 1600) and checked on seed 7777. Above the tolerance, on the four seeds (24000 answers per type and kind of `a`, `double` and `long double`): all from `mellin_barnes`. With a complex `a`, after the shift of a small `Re a`: one `double` point (seed 7777, 1.2e-10 against 1.0e-10) and one `long double` point (seed 9999, 3.0e-12 against 1.0e-12). With a real `a`: one `double` point (seed 9999, 1.04e-10 against 1.01e-10), which is also in the code of `lerch-phi`; that code has, on seed 7777, a point of the same kind for a complex `a` (2.1e-10), out of reach of the public functions, which take a real `a`.
In `float` the estimate of `mellin_barnes` was too low: of its answers, 39 on seeds 2327, 5151 and 7777 were above the tolerance, 16 with a real `a` and 23 with a complex `a` (the same defect is in the code of `lerch-phi`), and the error was 3 times the estimate in the median and up to 33 times. The estimate is now multiplied by 16 in `float`. The factor was chosen on seeds 2327 and 5151 and checked on 7777 and 9999: with 8 five answers stayed above the tolerance on the checking seeds, with 16 none. The cost is coverage: for a real `a` 10 to 27 answers of 1500 are lost (1 to 2 points), for a complex `a` 69 to 94 (5 to 6 points), none are gained; `double` and `long double` do not change by a bit. Real `a`, `float`, seeds 2327, 5151, 7777 and 9999: 1297, 1286, 1324 and 1344 answers of about 1490, all with 0 above the tolerance (before: 7, 2, 7 and 0).
`test_lerch_phi.cpp` passes. Compiled with Clang (`zig c++ -O2`, Windows).

## Open

- 75, 76, 57 and 67 `double` points of 1500 (seeds 2327, 5151, 7777, 9999) are refused for complex `a`, most of them with `abs(z) > 1` (62, 59, 42 and 55).
- The inversion through two contour integrals does not help there: its arguments have modulus `exp(2 pi abs(Im a))`.
- The reflection formula cannot take a complex `a` as it is: one of its two series has `abs(u) = exp(2 pi abs(Im a)) > 1` and diverges.
- The public interface, tests and documentation.

## Run

With the headers of the branch `lerch-phi` and this `lerch_phi.hpp` in `boost/math/special_functions/`:

```
cp pts_2327.txt pts.txt
g++ -O2 -std=c++17 -I<boost> v.cpp -o v && ./v > out.txt && python chk.py
```
