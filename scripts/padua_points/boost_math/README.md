# Padua points for Boost.Math

A header-only C++17 version of the Padua points, their cubature weights and the interpolant, in the layout of Boost.Math, to be reviewed before it is proposed there. The Python version and its checks are on the page [Padua points](../../../docs/padua_points.md).

- `include/boost/math/interpolators/padua.hpp`: `padua_points<Real>(n, policy)` returns the (n+1)(n+2)/2 points of degree n with their weight and type (vertex, edge, interior); `padua_interpolant<Real>(n, values)` is the polynomial of total degree n through the values at those points, with `operator()(x1, x2)` and `degree()`. A point outside the square [-1, 1]^2 and a wrong number of values are domain errors.
- `test/test_padua.cpp`: uses `math_unit_test.hpp`. For n = 1..40 and float, double, long double, `cpp_bin_float_50` and `float128`: the number of points, no repeated point, two vertices, the weights add up to 1, every coordinate and weight within 4 ulp of the same quantity in `cpp_bin_float_100`; the cubature is exact up to total degree 2n except for T_2n(x1) (n = 1, 2, 3, 4, 8, 13); the interpolant reproduces a polynomial of degree n at the nodes and on a grid of 121 points (n = 1, 2, 3, 4, 8, 13); n = 1 by hand; the domain errors. `real_concept` for the structure and the cubature.
- `test/compile_test/test_interpolators_padua_incl.cpp`: the header includes what it needs.
- `doc/interpolators/padua.qbk` and `PATCHES.txt` (the line of `math.qbk` and the two lines of `test/Jamfile.v2`).
- `dump.cpp`: prints the points of double for n = 1..40, for the comparison below.

The cosine is written as sin(pi (m - 2j) / (2m)) with the numerator and the denominator exact, so that the values near the zero of the cosine keep their digits.

## Checked (Kaggle, Boost develop at fc7881c, g++ 13.3)

- `test_padua.cpp` compiles with `-Wall -Wextra -pedantic` in gnu++17 and gnu++20 with 0 warnings and 0 errors, and passes in both.
- With the lines of `PATCHES.txt` added to `Jamfile.v2`, `b2 cxxstd=17` builds and passes `test_padua` and `test_interpolators_padua_incl`.
- python-flint at 300 bits against `dump.cpp` (12,340 points, n = 1..40): largest error 1.382 ulp on the coordinates and 0.495 ulp on the weights. Where the cosine is 0 the C++ value is exactly 0.
- The tolerance of the interpolant test is 64 (n+1)^2 epsilon; the actual errors were not measured.

## Not done

The `.qbk` page was not built, and its two code snippets were not compiled. The cubature for the Lebesgue measure, the other three rotated families, degrees above 40 in the test and the bound on the Lebesgue constant are not covered. The interpolant is built in O(n^4) operations and evaluated in O(n^2), which is fine for the degrees tested and was not optimised. The CI of Boost.Math was not run, only `b2` on the two targets above.
