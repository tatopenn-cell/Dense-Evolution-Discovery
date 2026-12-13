# The Hurwitz zeta function and the Lerch transcendent for complex arguments in double-double arithmetic, in C++17, with an estimate of their own error

- Paper, published: `docs/papers/hurwitz_lerch.md` (the text is written once, there; the LaTeX is built from it, nothing is typed twice)
- The LaTeX package: `main.tex`, `references.bib` and the compiled `hurwitz_lerch.pdf` (a copy is served by the site at `docs/papers/assets/hurwitz_lerch/hurwitz_lerch.pdf`, linked at the top of the paper page); `build_tex.py` writes the tex from the markdown and `tectonic main.tex` compiles it (`python papers/hurwitz_lerch/build_tex.py`, then `tectonic main.tex` in this folder; the compiled file is `main.pdf`)
- Notes it comes from: `docs/hurwitz_zeta.md` and `docs/lerch_transcendent.md`
- Code and numbers: `scripts/hurwitz_zeta/` (the Python version, the C++17 header `hurwitz_zeta.hpp`, its test and the blind-test points) and `scripts/lerch_transcendent/` (the Python version, the C++17 header `lerch_phi.hpp` and its blind-test points)
- Status: written; not submitted. Open points, in the paper's own list of limits: no proof of the estimate (the remainder of the Euler-Maclaurin formula is checked against the bound of Johansson on four of five domains, not for large abs(a)); the five Lerch formulas are checked against arb only; the references other than Johansson were not read for the paper.
