# Guard digits in hurwitz_zeta (multiprecision types, negative Re s)

For a negative `Re s` the terms of the Euler-Maclaurin formula grow like `N^(1 - Re s)` and cancel. Where the estimated error is above 100 unit roundoffs and the type has a wider one (`cpp_bin_float`, `cpp_dec_float`), `hurwitz_zeta` evaluates again with 24 decimal digits more (64 if the estimate asks for more) and rounds to the type.

- `guard_digits.patch`: the commit (header, doc, test with the six points of the comment of ckormanyos on boostorg/math#1757), on top of the branch of #1757.
- `hz_guard_ulps.cpp`, `before.cpp`, `make_before_header.py`, `run.log`: the ulps maps of `ulps_heatmap.hpp`, `cpp_bin_float_50`, develop and the branch side by side, 80 x 60 pixels and 1200 random probes, clipped at 1e6 ulps. The reference is the Euler-Maclaurin code of `reporting/accuracy/hurwitz_zeta_ulps_heatmap.cpp` in 100 digits (160 terms summed). `before.cpp` includes a copy of the header of develop in the namespace `boost::math::before_hz`, made by `make_before_header.py <math checkout> before_header.hpp` (a second copy of the whole library in a namespace does not work with Boost.Multiprecision, which names `boost::math`).
- `ulps_heatmap_multiprecision.patch`: the tool draws with `double` coordinates, so that it does not compile for a coarse type of 50 digits. The eight lines of the drawing code (axis positions and tick labels) take any coordinate type here; the ulps themselves are computed by the unchanged code. The header in the repository is not changed.
- `cost.cpp`: milliseconds per call at six points, 20 calls each. `epsilon_and_trigger.cpp`: the estimated error over epsilon of the type and whether the guard digits trigger.

Maps (`cpp_bin_float_50`, largest error in ulps, develop / branch with the threshold of 100 unit roundoffs; with a threshold of 1000 the first map had 38 ulps on the branch):

| Slice | develop | branch | pixels over half an ulp (develop / branch) |
| --- | --- | --- | --- |
| s = x + i y, x in [-12, -1], y in [-30, 30], a = 0.3125 + 0.8125 i | 1.7e21 | 2.3 | 4796 / 2125 of 4800 |
| s = -6.5 + 2.25 i, a = x + i y, x in [0.05, 5], y in [-4, 4] | 5.9e14 | 2.1 | 4800 / 2187 of 4800 |

The six points of the comment (cpp_complex_100), against Arb at 800 bits: develop 1e-86 to 1e-89 in 13 to 41 ms; this branch 7e-101 to 2e-100 in 30 to 111 ms.

Milliseconds per call at (Re s, Im s) = (-1.6, 6.5), (-3, 10), (-6, 5), (-8, -20), (-5, 0.5), (-2, -30), `a = 0.3125 + 0.8125 i`, `cpp_bin_float_50` (the epsilon of the type is 5.35e-51), clang (zig c++) -O2:

| | | | | | | |
| --- | --- | --- | --- | --- | --- | --- |
| develop | 2.8 | 2.6 | 2.6 | 3.5 | 2.5 | 3.7 |
| threshold 1000 | 2.8 | 9.3 | 8.1 | 9.7 | 8.0 | 12.0 |
| threshold 100 | 8.9 | 8.3 | 16.3 | 21.7 | 17.4 | 26.2 |

Hermite's integral generalized to 100 digits (not in the patch): 2206 evaluations of the integrand per call at each of the six points, 1.2 to 2.8 s per call, the integral of the sixth point reaches 3e-56 only.
