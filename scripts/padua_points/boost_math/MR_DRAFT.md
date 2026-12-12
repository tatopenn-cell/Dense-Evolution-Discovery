# Draft of the merge request text (not opened)

Title: Add Padua points: nodes, cubature weights and interpolant in two variables

Refs #1713.

## What it adds

`boost/math/interpolators/padua.hpp`, header-only, C++17:

- `padua_points<Real>(n, family, policy)`: the (n+1)(n+2)/2 Padua points of the square [-1, 1]^2, for any of the four families (the generating-curve set and its rotations by 90, 180 and 270 degrees), each with its weight for the Chebyshev measure and its type (vertex, edge, interior).
- `padua_lebesgue_weights<Real>(n, family, policy)`: the weights, in the same order, of the cubature formula for the Lebesgue measure dx1 dx2 (the integral of the interpolant). These are the nodes and weights for discretizing an integral equation on the square. Exact for polynomials of total degree at most n; they add up to 4.
- `padua_interpolant<Real>(n, values, family, policy)`: the polynomial of total degree n through the values at the points.

Also: `test/test_padua.cpp`, `test/compile_test/test_interpolators_padua_incl.cpp`, `doc/interpolators/padua.qbk`, the two lines of `test/Jamfile.v2`, the include in `doc/math.qbk`, the line in `module/math.cppm`, and a roadmap entry.

Reference: M. Caliari, S. De Marchi, A. Sommariva, M. Vianello, "Near-optimal interpolation and quadrature in two variables: the Padua points", 5th European Congress of Mathematics, Amsterdam, 2008.

## Tests and results

- Every coordinate and Chebyshev weight, n = 1..40 and four families, is within 1.4 ulp of the value computed at 300 bits (python-flint); `test_padua.cpp` compares each type against `cpp_bin_float_100`.
- The Lebesgue weights agree with the 300-bit formula to 1.6e-14 of 1/(n(n+1)) (n up to 40); for n = 1..12 they agree to 1e-83 with the solution of the linear system that asks the rule to integrate every monomial of degree at most n exactly.
- The Lebesgue rule integrates exp(x1 + x2) over the square to 7e-16 (double, n >= 15), on the four families.
- The interpolant reproduces a degree-n polynomial to 5e-13 at worst (n up to 40) and interpolates exp(x1 + x2) to 4e-14 at n = 20, on the four families.
- Built and run with `b2` (gcc 13, C++17 and C++20); the C++14 job skips the tests (`requires cxx17_if_constexpr`).

## Not covered

Not run yet: the CI of this repository (MSVC, clang, macOS, MinGW, the C++20 module build). The interpolant costs O(n^4) to build and O(n^2) to evaluate; the fast algorithms of the poster are not implemented. Only the square is covered, not rectangles. The Lebesgue-constant bound of the poster is not tested. No Python bindings (`nanobind/`).

## Questions

- Is `interpolators/` the right place, or `quadrature/` for the weights?
- Do you want the bindings in `nanobind/`?
