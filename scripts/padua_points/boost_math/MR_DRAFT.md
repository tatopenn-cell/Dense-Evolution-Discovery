# Draft of the merge request text (not opened)

Title: Add Padua points: nodes, cubature weights and interpolant in two variables

Refs #1713.

## What it adds

`boost/math/interpolators/padua.hpp`, header-only, C++17. The Padua points are the first known near-optimal set of (n+1)(n+2)/2 points of the square for interpolating with polynomials of total degree n; there are four families of them, each the previous one rotated by 90 degrees (Caliari, De Marchi, Sommariva, Vianello, "Near-optimal interpolation and quadrature in two variables: the Padua points", 5th European Congress of Mathematics, 2008).

- `padua_points<Real>(n, family, rectangle, policy)`: the points of one of the four families (`padua_family::rotation_0`, `rotation_90`, `rotation_180`, `rotation_270`) on a rectangle (`padua_rectangle<Real>{x1_min, x1_max, x2_min, x2_max}`, the square [-1, 1]^2 by default), each with its weight for the Chebyshev measure and its type (vertex, edge, interior).
- `padua_lebesgue_weights<Real>(n, family, rectangle, policy)`: in the same order, the weights of the cubature formula for the Lebesgue measure dx1 dx2, that is, of the integral of the interpolant. These are the nodes and weights for discretizing an integral equation on a rectangle. The rule is exact for polynomials of total degree at most n, and the weights add up to the area of the rectangle.
- `padua_interpolant<Real>(n, values, family, rectangle, policy)`: the polynomial of total degree n through the values at the points. `operator()(x1, x2)` evaluates it (O(n^2) per point), `integrate()` returns its integral over the whole rectangle in O(n^2) operations from the coefficients, without computing the weights, and `degree()` and `domain()` return what they say. The construction takes O(n^3) operations: the coefficients are the product of three matrices built from the two grids of Chebyshev-Lobatto points that the nodes belong to.

Also: `test/test_padua.cpp`, `test/compile_test/test_interpolators_padua_incl.cpp`, `doc/interpolators/padua.qbk`, the two lines of `test/Jamfile.v2`, the include in `doc/math.qbk`, the line in `module/math.cppm`, and a roadmap entry.

A complete example, the integral of exp(x1 + x2) over [0, 2] x [-1, 3] from the interpolant, whose exact value is (e^2 - 1)(e^3 - e^-1):

```cpp
padua_rectangle<double> r{0.0, 2.0, -1.0, 3.0};
auto pts = padua_points<double>(20, padua_family::rotation_0, r);
std::vector<double> v;
for (const auto& p : pts) { v.push_back(std::exp(p.x1 + p.x2)); }
padua_interpolant<double> f(20, v, padua_family::rotation_0, r);
double total = f.integrate();
```

`total` is 125.97721979210138 (the code is in `padua.qbk` and was compiled and run).

## A use case

The interpolant is useful where a function is expensive or fails to evaluate outside a few good points. 2F1(1.5, 120.5; 110.25; z) on the patch [1.3, 1.7] x [0.3, 0.7] of the complex plane, which SciPy 1.18.1 returns as `nan` at z = 1.5 + 0.5i, was evaluated only at the nodes (with an arbitrary-precision evaluator), one interpolant was built for the real part and one for the imaginary part, and they were compared with the reference at 301 points and with a Gauss-Legendre integral over the patch. With n = 20 (231 nodes) the relative error is 9.5e-12 at worst on the 301 points and 5.5e-16 on the integral, on each of the four families; with n = 28 it is 7.1e-15 at worst. The code is in the Dense-Evolution-Discovery repository, folder `scripts/padua_points/boost_math/use_case`, and not in this request, because Boost.Math has no complex 2F1.

## Tests and results

- Every coordinate and Chebyshev weight, n = 1..40 and four families, is within 1.4 ulp of the value computed at 300 bits (python-flint); `test_padua.cpp` compares each type with `cpp_bin_float_100`.
- The Lebesgue weights agree with the formula at 300 bits to 1.6e-14 of 1/(n(n+1)) (n up to 40); for n = 1..12 and the four families the formula agrees to 1.8e-84 with the solution of the linear system that asks the rule to integrate every monomial of total degree at most n exactly.
- The Lebesgue rule integrates exp(x1 + x2) over the square to 3e-16 to 7e-16 (double, n = 15 to 40), on the four families.
- The interpolant reproduces a polynomial of degree n to 4.4e-13 at worst (n up to 40) and interpolates exp(x1 + x2) to 4e-14 at n = 20, on the four families; on the rectangle [0, 2] x [-1, 3] the points, the weights, the exactness on the monomials, the interpolant and `integrate()` are tested on the four families, in double and in 100 digits.
- The construction of the interpolant, double, gcc 13 -O2: 0.025 ms for n = 20 (231 nodes), 0.14 ms for n = 40, 0.96 ms for n = 80, 6.2 ms for n = 160 (13,041 nodes), against 0.14, 1.9, 26 and 380 ms for the sum node by node that it replaces; the values agree to 1e-14.
- Built and run with `b2` (gcc 13, C++17 and C++20) and the five code snippets of the documentation page compiled with `-Werror` and run. The C++14 job skips the tests (`requires cxx17_if_constexpr`: `b2 cxxstd=14` builds nothing and reports no error).

## Open points

- The CI of this repository (MSVC, clang, macOS, MinGW, the C++20 module build) has not run on the change yet. The header uses no `++` on `Real`; the tolerances of the tests are multiples of epsilon, except the checks on exp(x1 + x2), fixed at 1e-12 in double (measured 4e-14) and at 1e-30 and 1e-28 in 100 digits.
- The documentation page was checked by compiling its code, and has not been built with the Quickbook toolchain.
- The fast algorithm of the poster with the two-dimensional FFT (O(n^2 log n)) is not implemented; the construction is O(n^3).
- The Lebesgue-constant bound of the poster is not tested.
- Python bindings (`nanobind/`) are not included.

## Questions

- Is `interpolators/` the right place, or should the weights go in `quadrature/`?
- Do you want the bindings in `nanobind/`?
