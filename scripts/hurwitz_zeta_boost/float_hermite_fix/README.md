# float hurwitz_zeta: false convergence of Hermite's integral

Where `hurwitz_zeta` in `float` takes Hermite's integral (Re s about -36 to -20, a just above an integer), the quadrature can stop on a false convergence and the function returned a value with a relative error of 1. The patch refuses such an integral in single precision.

- `hurwitz_float_hermite.patch`: the change (header and the test of 47 points), against develop `1757ade34`.
- `dbg2.cpp`: the integrand and the quadrature at one point (17 calls in float, the peak at r = 4 never sampled; 172 calls in double).
- `diag.cpp`: the Euler-Maclaurin and Hermite results at a point, in float and in double.
- `hz_float_ulps.cpp`, `before.cpp`, `run.log`, `hz_float_s_plane.svg`, `hz_float_a_plane.svg`: the ulps heatmaps of Boost.Math (`ulps_heatmap.hpp`), develop and the branch side by side. `before.cpp` is compiled against develop with `-DBOOST_MATH_NAMESPACE_COMPONENTS=before`; `plot.exe 120 90` writes the two maps.
- `cmp.py`: the comparison with Arb of the float samples (seeds 5851, 5852, 5860; the points are from `../gen_points.py` and `../float_targeted_5860.py`).
