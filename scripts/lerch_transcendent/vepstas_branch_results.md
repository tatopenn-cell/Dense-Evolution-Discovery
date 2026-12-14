# The branch `vepstas` of the polylogarithm in lerch_phi.hpp: results (14-15 December 2026)

Not on the page of the Lerch transcendent (by decision): the numbers are here.

The branch computes the Borwein-type formula of Vepstas (arXiv:math/0702243, formula 5.1) in double-word arithmetic for abs(z^2/(z - 1)) < 4, and is tried only when the other branches of the
polylogarithm (direct, erdelyi, hasse_dd, inversion) have failed. n runs over 10, 14, ..., 80; a value is accepted when it agrees with the one for n + 5 to 1e-12 (a check of the truncation,
not a bound); the estimate is 2e-29 kappa + 1.2e-16 + (the difference between n and n + 5), and is at most tol = 1e-10 for an answer.

Against arb at 800 bits, `g++ -O2`, the 450 points of the polylogarithm domain (seeds 9301 to 9303), with the estimate that has the truncation in it:

| | Before | With `vepstas` |
| :--- | ---: | ---: |
| Answered | 363 (80.7 %) | 411 (91.3 %) |
| NaN | 87 | 39 |
| Wrong (error above 1e-10) | 0 | 0 |
| Answered with an error above the estimate | 0 | 0 |
| Time per point | 0.13 to 0.24 ms | 0.20 ms |

The 48 points that the branch answers have an error with a median of 5.9e-16 and a maximum of 6.0e-14, with n up to 85. With the first version of the estimate (without the difference between n and n + 5) 16 of the 48 had an error above their estimate: the
truncation accepted up to 1e-12 was not in it, which is why it is now.

The map `polylog_map_cpp_vepstas.png` (Li_s(z), s = 2.5 + i, a grid of 61 x 61 over [-2.5, 2.5] x [-2.5, 2.5], from `cpp_lerch_map.cpp` and `map_plot.py`): `vepstas` fills the two grey wedges on the sides of the disc around 1;
3,588 of 3,721 points are answered (96.4 %, 92.1 % without the branch), the largest error against arb on the grid is 5.4e-13 (on the border of the region that is still NaN), and the 133 points that remain NaN are around z = 1 and on the cut [1, infinity).

What is not shown: only a = 1 (the polylogarithm); one value of s on the map; no calibration of the constant 2e-29 for this formula (it is that of the Hurwitz sum); the points of `cpp_lerch_blind_points_with_vepstas.csv` are the ones on which it was developed (the same 450 as the
prototype in `vepstas_polylog_prototype.py`), so they are not a blind test of this branch: a blind test needs other seeds. Prototype and C++ agree (48 of 82 points inside the region of the formula answered, in both).
