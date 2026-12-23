# Lerch transcendent with complex a (work in progress)

For a Boost.Math pull request after [#1748](https://github.com/boostorg/math/pull/1748), which takes a real `a`.
`lerch_phi.hpp` is the header of the branch `lerch-phi` (commit e84bbac06) with the changes of `complex_a.patch`:

- the truncated series for complex `a` (the remainder bound holds with `Re a`);
- a small `Re a` shifted by one, `Phi(z, s, a) = a^(-s) + z Phi(z, s, a + 1)`, when the caller has a complex `a`;
- the Euler-Maclaurin formula for complex `a`, with `Gamma(1 - s, -w ln z)` taken back to the sheet of the integral when
  the argument of `-w ln z` passes pi;
- the expansion in `ln z` (Erdelyi et al., vol. 1, section 1.11), valid for `abs(ln z) < 2 pi`, tried last for a complex `a`
  without the limits `abs(a ln z) <= 2` and `abs(z - 1) <= 0.45` that a real `a` needs; its estimate is multiplied by 16.

The public functions still declare `a` real: the program calls `detail::lerch_impl`. Answers for a real `a` are identical to those of
`lerch-phi` (e84bbac06) on all the points below.

## Measured, against Arb

1500 points per seed (`gen_points.py`: `abs(s)` in [0.3, 40], `Re a` in [0.1, 30], `abs(Im a)` in [0.05, 20], `abs(z)` in [0.05, 20]).

Complex `a`, `double`, seed 2327, one change after the other: PR 1314, truncated series 1318, Euler-Maclaurin 1356, shift of a small
`Re a` 1374, expansion in `ln z` 1425.

| Seed | `double`: answered | above tolerance | `long double`: answered | above tolerance | `float`: answered | above tolerance |
| --- | --- | --- | --- | --- | --- | --- |
| 2327 | 1425 | 0 | 1428 | 0 | 1253 of 1492 | 9 (worst 1.2e-4) |
| 5151 | 1424 | 0 | 1433 | 0 | 1256 of 1483 | 5 (worst 4.8e-5) |
| 7777 | 1443 | 1 (1.2e-10) | 1441 | 0 | 1264 of 1484 | 9 (worst 1.2e-4) |

No answer was lost with any change. The factor 16 was chosen on seeds 2327 and 5151 (the estimate of the expansion was up to 4 times
too low where it is under the tolerance: 4 wrong of 1600) and checked on seed 7777. The `double` point above the tolerance of
seed 7777 is from `mellin_barnes` with a complex `a` (1.2e-10 against 1.0e-10); the code of `lerch-phi` has a point of the same
kind on this seed (2.1e-10), out of reach of the public functions, which take a real `a`.
`test_lerch_phi.cpp` passes. Compiled with Clang (`zig c++ -O2`, Windows).

## Open

- 57 to 76 `double` points of 1500 are still refused for complex `a`, most of them with `abs(z) > 1`.
- The inversion through two contour integrals does not help there: its arguments have modulus `exp(2 pi abs(Im a))`.
- The reflection formula cannot take a complex `a` as it is: one of its two series has `abs(u) = exp(2 pi abs(Im a)) > 1` and diverges.
- The public interface, tests and documentation.

## Run

With the headers of the branch `lerch-phi` and this `lerch_phi.hpp` in `boost/math/special_functions/`:

```
cp pts_2327.txt pts.txt
g++ -O2 -std=c++17 -I<boost> v.cpp -o v && ./v > out.txt && python chk.py
```
