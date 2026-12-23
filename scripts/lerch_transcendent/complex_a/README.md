# Lerch transcendent with complex a (work in progress)

For a Boost.Math pull request after [#1748](https://github.com/boostorg/math/pull/1748), which takes a real `a`.
`lerch_phi.hpp` is the header of the branch `lerch-phi` (commit e84bbac06) with the changes of `complex_a.patch`:

- the truncated series for complex `a` (the remainder bound holds with `Re a`);
- a small `Re a` shifted by one, `Phi(z, s, a) = a^(-s) + z Phi(z, s, a + 1)`, when the caller has a complex `a`;
- the Euler-Maclaurin formula for complex `a`, with `Gamma(1 - s, -w ln z)` taken back to the sheet of the integral when
  the argument of `-w ln z` passes pi.

The public functions still declare `a` real: the program calls `detail::lerch_impl`.

## Measured, against Arb

1500 points, `abs(s) <= 40`, `Re a` in [0.1, 30], `abs(Im a)` in [0.05, 20], `abs(z)` in [0.05, 20] (`pts.txt`, seed 2327).

| Type | `a` | Answered before | Answered now | Above tolerance now |
| --- | --- | --- | --- | --- |
| `float` | complex | 1224 | 1253 of 1492 in range | 9 (worst 1.2e-4) |
| `float` | real | 1324 | 1324 | 7 (worst 3.0e-5) |
| `double` | complex | 1314 | 1374 of 1500 | 0 |
| `double` | real | 1484 | 1484 | 0 |
| `long double` (x87) | complex | 1312 | 1374 of 1500 | 0 |
| `long double` (x87) | real | 1483 | 1483 | 0 |

No answer was lost. Answers for a real `a` are identical to those of `lerch-phi` (e84bbac06). In `double`: truncated series +4, Euler-Maclaurin +38, shift of a small `Re a` +18. `test_lerch_phi.cpp` passes. Compiled with Clang (`zig c++ -O2`, Windows).

## Open

- 126 `double` points are still refused for complex `a`, 106 of them with `abs(z) > 1`.
- The inversion through two contour integrals does not help there: its arguments have modulus `exp(2 pi abs(Im a))`.
- The reflection formula cannot take a complex `a` as it is: one of its two series has `abs(u) = exp(2 pi abs(Im a)) > 1` and diverges.
- Public interface, tests and documentation.

## Run

With the headers of the branch `lerch-phi` and this `lerch_phi.hpp` in `boost/math/special_functions/`:

```
g++ -O2 -std=c++17 -I<boost> v.cpp -o v && ./v > out.txt && python chk.py
```
