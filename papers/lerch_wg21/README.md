# Complex Hurwitz zeta function, Lerch transcendent and polylogarithm: a proposal for the C++ standard library

A draft (R0) of a WG21 proposal for C++29: `hurwitz_zeta`, `lerch_phi` and `polylog` of complex arguments, in `<complex>`.

- The text: `main.tex`, compiled with `tectonic main.tex` into `main.pdf` (a copy: `lerch_wg21.pdf`); the figure is `figures/lerch_phi_boost_map.png` (made by `scripts/lerch_transcendent/complex_a/map_branches.cpp` and `map_branches.py`).
- The numbers are those of Boost.Math pull request 1722 (`hurwitz_zeta`, merged on 2026-12-17) and pull request 1748 (`lerch_phi`, open, commit `08f1c7f46`); the programs and the points are in `scripts/lerch_transcendent/complex_a`.
- Facts about the standard were read in the working draft (https://eel.is/c++draft/) on 2026-12-23: [sf.cmath.general], [sf.cmath.riemann.zeta], [sf.cmath.assoc.laguerre] and [complex.transcendentals].
- Status: a draft. The wording is not reviewed, the document number is not assigned, nothing was submitted. Open points are in Section 6 of the paper (the questions for the committee).
- The paper page of the site (`docs/papers`) is not part of this folder and is not changed by it.
