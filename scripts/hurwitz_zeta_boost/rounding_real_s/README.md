# hurwitz_zeta for a real negative s: maps and table of boostorg/math#1757

- `hz_rounding_ulps.cpp`: draws the maps with `boost/math/tools/ulps_heatmap.hpp` (`float`, 900 x 600) and computes the table (`table` as first argument). The reference is the Euler-Maclaurin formula in `cpp_bin_float_100` with 160 terms. For the `float` map it is interpolated at the Padua points (`boost/math/interpolators/padua.hpp`, degree 48, tiles of width 3 in s), with the direct value near the zeros.
- `before_real.cpp`, `first_real.cpp`: develop (56a7093b7) and the first commit (daf23ab7f), each compiled against its own headers with `-DBOOST_MATH_NAMESPACE_COMPONENTS=before` and `=first`; the program is compiled against the branch (5f7c27fbc) and linked with the two objects.
- `check_padua.cpp`, `check_arb.py`: the same program with a mode that prints the Padua reference, and its comparison with Arb (python-flint, 600 bits): 1,001 points (seed 1757), largest difference 3e-5 `float` ulp. Run as `python check_arb.py check.exe`.
- `table.log`, `maps.log` (the float map): the output. Built with clang (zig c++, C++17, -O2), Windows.

Map: `docs/assets/hurwitz_zeta_boost/ulps/hz_rounding_float.svg`.
