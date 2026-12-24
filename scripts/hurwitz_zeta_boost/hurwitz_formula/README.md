# Hurwitz's formula in hurwitz_zeta (a real, negative Re s)

- `hurwitz_formula.patch`: the change against develop f9aa4f3 (header, doc, test).
- `hz_formula_ulps.cpp`, `before.cpp`, `run.log`: the ulps maps of `ulps_heatmap.hpp` (develop and the branch side by side, double, 120 x 90 pixels); `before.cpp` is compiled against develop with `-DBOOST_MATH_NAMESPACE_COMPONENTS=before`.
- The timings and the comparison with Arb on 500 and 300 points: `../negative_s_fast_branches/`.
