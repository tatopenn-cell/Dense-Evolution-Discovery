# The Hurwitz zeta function for Re s < 0: the methods of the literature, checked

Prepared in Discovery on 16 December 2026 after the comment of Nick Thompson on boostorg/math#1722 ("for Re(s) < 0 the function is quite inaccurate even with the double-double arithmetic: let's do a literature review"). Nothing here is in the pull request. Every number below was computed: `scripts/hurwitz_zeta_plain/literature_check.py` (mpmath, 30 digits) for the series and the integral, `scripts/hurwitz_zeta_plain/results_seed*.txt` and the heatmaps for the prototype in plain double. The papers of the quantum rag were not consulted (the session was not opened in its folder); the formulas were instead checked against mpmath, and the references were looked up on the web: DLMF §25.11 and arXiv:1702.05316. Items that could not be checked are marked **not checked**.

## 1. The Fourier series of Hurwitz (the functional equation)

For 0 < a <= 1 and Re w > 1: zeta(1 - w, a) = 2 Gamma(w) (2 pi)^(-w) sum_{n>=1} n^(-w) cos(pi w/2 - 2 pi n a) (DLMF §25.11(iv), the Hurwitz formula; the number of the equation, 25.11.9, was **not checked** on the page). With w = 1 - s it is a series for Re s < 0. The prototype (`hzp::fourier`) evaluates it in log form and a in (1, 32] by a recurrence shift.

- Cancellation index kappa = 1 for a real (all the terms are of the order of the first one); prototype: error at most 1.2e-13 on 1,600 points per seed, 7 us per call (median 7.0 to 7.2 us in the two runs; not the 5.2 us of the brief).
- Terms needed for a relative tail bound of 1e-14 (a = 0.3, Im s = 0, bound n^(1 - Re w) / (Re w - 1) times the prefactor): Re s = -8: 47; -6: 180; -5: 674; -4: 2,510; -3: 58,536; -2: 8.6 million; -1 and -0.5: more than 10 million. So the series is useful for Re s <= -4 and the prototype uses it for Re s <= -6 (a guard on the phase, 1e3 rad, refuses part of the rest).
- For Im a != 0 it diverges: the terms grow as exp(2 pi n abs(Im a)). At s = -3 + 2i, a = 0.3 + 0.2i the size of the terms n = 1, 5, 10, 20 is 4e1, 1e1, 3e2, 6e6; at Im a = 0.05 it falls to a minimum of 2.7e-2 at n = 10 and then grows (usable only as an asymptotic series cut at the smallest term, for abs(Im a) << 1).

## 2. The Taylor expansion around a = 1 and the recurrence shift

zeta(s, 1 + x) = sum_k (s)_k / k! (-x)^k zeta(s + k) for abs(x) < 1, then zeta(s, a) = zeta(s, 1 + x) - sum_{j<m} (1 + x + j)^(-s). The formula is correct (relative difference 5e-20 at s = -0.5 + 2i, x = 0.5; 3e-26 at s = -8 + 3i).

- The convergence is geometric as abs(x)^k only after the factor (s)_k / k!, which grows as k^(Re s - 1) / Gamma(s), has passed its maximum: at s = -5 + 20i, x = 0.5, 30 terms give 4e-4, 60 terms 2e-13 and 120 terms 6e-31. "2^(-k)" holds for abs(s) small; for abs(s) = 20 more than 60 terms are needed for double.
- Cancellation: kappa = 3.5 (s = -0.5 + 2i), 22 (s = -8 + 3i), 60 (s = -5 + 20i, x = 0.5), 1.9 (the same s with x = 0.1), 14 (s = -3 + 0.5i, x = -0.4). It is a well conditioned series for small x, not at abs(x) = 1/2 with large abs(Im s).
- For s = -n: (s)_k vanishes for k > n, but zeta(s + k) has its pole at k = n + 1, so the term k = n + 1 is the finite limit of 0 times infinity (here: the terms k = 0..6 of s = -3 are 8.3e-3, 4e-22, 4e-2, 3.2e-2, 6.4e-3, 8e-24, 8e-25; the sum to k = 4 equals zeta(-3, 1.4) to 1e-20). The sum ends at k = n + 1, not at k = n; the pair (s + k - 1) zeta(s + k) has to be computed together near the pole.
- It needs a complex Riemann zeta(s + k) in the working precision, which is the same problem of the Re s < 0 region (Nick's 0.78 us timing: **not checked**; no such test was run here). It covers real a and abs(Im a) < 1 after the shift (a shift of m costs m terms); for large a the cost O(a) is right.

## 3. The asymptotic expansion for large a, with the bound of Nemes

zeta(s, a) = a^(1-s) (1/(s-1) + 1/(2a) + sum_{n=1}^{N-1} B_2n / (2n)! (s)_(2n-1) a^(-2n) + R_N). The paper is G. Nemes, "Error bounds for the asymptotic expansion of the Hurwitz zeta function", [arXiv:1702.05316](https://arxiv.org/abs/1702.05316) (Proc. R. Soc. A, 2017); that it gives sharp, realistic error bounds for the remainder is in its abstract. The number of the theorem (1.3), the exact form of the bound and the 45 ns of the brief are **not checked** (the paper itself was not read).

- The brief says the terms cancel badly for Re s < 0 and small a and that a >= 0.73 abs(s) + 1 is needed to avoid it. The check does not support this. The cancellation index of the optimal truncation is between 1 and 4 for every case tried (s = -5, -10 + 5i, -5 + 20i, 2 + 20i, -3 + 40i; a = 5 to 80; one case reaches 10, s = -10 + 5i, a = 5). What limits the expansion is the truncation: the size of the smallest term relative to the sum. For s = -5 + 20i: 1e-4 at a = 5, 1e-18 at a = 10; for s = -3 + 40i: 0.5 at a = 5, 2e-7 at a = 10, 1e-32 at a = 20; s = 2 + 20i: 1e-3 at a = 5, 3e-15 at a = 10. So the expansion is valid for double from about a = 0.5 abs(s) to 0.6 abs(s) (a size of the same order as 0.73 abs(s) + 1 but with another cause), whatever the sign of Re s.
- It leaves uncovered a < about 0.5 abs(s), as the brief says, which is the whole region of the maps 2, 3 and 7 with a of the order of 1.

## 4. The integral of Hermite (Abel-Plana), by exp-sinh

DLMF 25.11.29 (found on the page): zeta(s, a) = a^(-s)/2 + a^(1-s)/(s-1) + 2 int_0^inf sin(s arctan(t/a)) / ((a^2 + t^2)^(s/2) (exp(2 pi t) - 1)) dt for Re a > 0. The formula is right (3e-30 against zeta at s = -5 + 28i, a = 1).

- Valid for complex a with Re a > 0. The integrand is not positive: for s = -5 + 28i the integral of the absolute value of the integrand is 8.9e9 for abs(zeta) = 3.9e3 (cancellation index of the order 2e6), and the growth is exp(pi abs(Im s) / 2) at the side of a - it, a + it. At s = 0.5 + 10i it is 5.5 for 1.5.
- For Re a -> 0+ with Im a != 0 the integrand has a branch point near the path (a - it = 0 at t = Im a): the quadrature loses its convergence. Not measured.
- Cost in the prototype: 126 to 131 us per call (median of the two runs; the 172 us of the brief is not a median of ours), 700 evaluations; at theta = 1e-12 it is used for 30 to 50 % of the points of the complex-a set, with an estimate that holds (error over estimate at most 0.04 median) but a maximum error of 1e13 where the estimate is large (they are refused).

## 5. What the maps say (hybrid with guard at abs(Im s) > 20, 16 December 2026)

| Map | double-word: refused / outside the envelope / worst | plain double: refused / outside / worst | hybrid (plain double where the estimate is 1e-10 or less, double-word elsewhere): refused / outside / worst |
|---|---|---|---|
| 1 (real) | not recorded / 119 pixels (0.1 %) / 800 ulp | 17 / 21 % / 2.5e4 ulp | 0 / 21 % / 2.5e4 ulp |
| 2 (abs zeta(s, 1)) | 0 / 18 % / 13 ulp | 888 / 42 % / 4.9e4 ulp | 0 / 36 % / 1.0e4 ulp |
| 3 (a complex) | not recorded / 755 pixels (0.6 %) / 15 ulp | 5,791 / 35 % / 7.3e4 ulp | 0 / 32 % / 3.7e4 ulp |
| 7 (large abs(s)) | not measured | 62 / 23 % / 5e178 ulp | 0 / 17 % / 8.2e3 ulp |

- The hybrid of the maps uses the default tolerance of the function (1e-10), not the threshold of 1e-12 of the routing on the 4,200 points; the share outside the envelope is probably this tolerance (the cause was **not tested**; the run with 1e-12 has not been made).
- On the 4,200 points with a threshold of 1e-12 the hybrid answers 99.6 to 99.8 % with a maximum error of 1.1e-12, against 93 to 94 % and 7.5e-12 of the double-word: the two comparisons measure two things (the tolerance of the answer and the envelope of the conditioning) and do not contradict each other.
- The error of the plain double for a complex and Re s > 0 (6e-3 at most, Re s in [2, 8), 1,800 points, Im s up to 30) is the one of plain Euler-Maclaurin alone, a complex; for a real the same test has a maximum of 5.4e-14 there. So for Re s > 0 and a real, Nick's statement (well inside the conditioning limit without double-word) agrees with the data; for a complex it does not.
- The double-word is itself outside the envelope for 18 % of map 2 (Re s < 0, large abs(Im s)): this is Nick's second point and the data confirm it. The double-word is therefore not "necessary" for Re s < 0 either: it is the best of what was measured, not sufficient.

## 6. Where it leaves the question

| Region | Method that holds, measured | What is missing |
|---|---|---|
| a real, Re s <= -6, a <= 32 | Fourier series: kappa 1, 7 us, error 1.2e-13 | the part below Re s = -6 |
| a real, Re s > 0 | plain Euler-Maclaurin, 3 us, error 5e-14 | not for abs(Im s) large with a small |
| a >= 0.5 abs(s) (any sign of Re s) | asymptotic expansion, kappa below 10 | the bound of the paper not read |
| a = 1 (the Riemann zeta function) and Re s < 0 | the functional equation (the same series as section 1, with a = 1: zeta(s) = 2^s pi^(s-1) sin(pi s/2) Gamma(1 - s) zeta(1 - s) and zeta(1 - s) by Euler-Maclaurin at Re > 1) | **not tested**: it would cover the whole map 2 |
| a complex, Re s < 0, abs(Im s) large | none found in plain double | Hermite cancels; the Fourier series diverges; the double-word is the best measured |
