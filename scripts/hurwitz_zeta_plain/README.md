# The Hurwitz zeta function in plain double (no double-word arithmetic)

A prototype, in Discovery, of the question of the pull request boostorg/math#1722: methods that are well conditioned instead of the double-word arithmetic. Nothing here is in the pull request.

- `hurwitz_zeta_plain.hpp`, `bernoulli_hi.inc`: the three branches (Euler-Maclaurin with compensated sums, the Fourier series of Hurwitz, the Hermite integral by an exp-sinh quadrature) and the routing by the estimated error.
- `plain_test.cpp`, `run_plain_check.py`, `run_branch_check.py`: the test against arb at 800 bits and against the double-word `hurwitz_zeta` of the pull request (`python run_branch_check.py plain_test 1800 [seed]`, needs python-flint).
- `results_seed4242.txt`, `results_seed9001.txt`: the full output of `run_branch_check.py` for two sets of 4,200 points.
- `plain_ulps_heatmap.cpp`: the ulps heatmaps of the pull request with the plain function.
- `hurwitz_zeta_real_pieces.hpp`, `real_pieces_port.py`: the three pieces of N. Thompson for real s and a, joined, and a port to Python for the check of the logic.
- `literature_check.py`: the checks of the claims of `docs/hurwitz_negative_re_s.md` (the Fourier series, the Taylor expansion, the asymptotic expansion, the integral of Hermite).
- `fourier_check.py`, `plain_double_by_re_s.py`: the two checks that came first (mpmath; the error of plain Euler-Maclaurin by Re s).

The results and their limits are in section 12 of `../hurwitz_zeta/generic_design.md`.
