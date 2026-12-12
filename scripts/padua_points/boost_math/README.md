# Padua points for Boost.Math (step 1: points and weights)

A header-only C++17 version of the Padua points and their cubature weights, in the layout of Boost.Math, to be reviewed before it is proposed there. The Python version and its checks are on the page [Padua points](../../../docs/padua_points.md).

- `include/boost/math/interpolators/padua.hpp`: `padua_points<Real>(n, policy)` returns the (n+1)(n+2)/2 points of degree n with their weight and type (vertex, edge, interior).
- `test/test_padua.cpp`: uses `math_unit_test.hpp`. For n = 1..40 and float, double, long double, `cpp_bin_float_50` and `float128`: the number of points, no repeated point, two vertices, the weights add up to 1, every coordinate and weight within 4 ulp of the same quantity in `cpp_bin_float_100`; the cubature is exact up to total degree 2n except for T_2n(x1) (n = 1, 2, 3, 4, 8, 13); n = 1 by hand; n = 0 is a domain error. `real_concept` for the structure and the cubature.
- `test/compile_test/test_interpolators_padua_incl.cpp`: the header includes what it needs.
- `dump.cpp`: prints the points of double for n = 1..40, for the comparison below.

The cosine is written as sin(pi (m - 2j) / (2m)) with the numerator and the denominator exact, so that the values near the zero of the cosine keep their digits.

## Checked (Kaggle, Boost develop at fc7881c, g++ 13.3)

- Compiles with `-Wall -Wextra -pedantic` in gnu++17 and gnu++20: 0 warnings, 0 errors. The test passes in both and the compile test compiles in gnu++17.
- python-flint at 300 bits against `dump.cpp` (12,340 points, n = 1..40): largest error 1.382 ulp on the coordinates and 0.495 ulp on the weights. Where the cosine is 0 the C++ value is exactly 0.

## Not done

The interpolant, the Quickbook page, the `Jamfile.v2` lines, the cubature for the Lebesgue measure, the other three rotated families, degrees above 40 in the test, and the bound on the Lebesgue constant. `tests/integration` of Boost.Math and the CI of the library were not run (the test was built directly with g++, not with b2).
