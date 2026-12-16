# The Hurwitz zeta function for Re s < 0: the methods of the literature, checked

Prepared in Discovery on 16 December 2026 after the comment of Nick Thompson on boostorg/math#1722 ("for Re(s) < 0 the function is quite inaccurate even with the double-double arithmetic: let's do a literature review"). Nothing here is in the pull request. Every number below was computed: `scripts/hurwitz_zeta_plain/literature_check.py` (mpmath, 30 digits) for the series and the integral, `scripts/hurwitz_zeta_plain/results_seed*.txt` and the heatmaps for the prototype in plain double. The formulas were checked against mpmath, and the references were looked up on the web: DLMF §25.11 and arXiv:1702.05316. Items that could not be checked are marked **not checked**.

## Summary, by region

| Region | What was measured | Status |
|---|---|---|
| s and a real, s > 0 | plain Euler-Maclaurin at the conditioning limit (his data); here: a real, Re s in [0, 2): 5.4e-14 at most (1,800 points) | agrees |
| s and a real, s < 0, a above 0.73 abs(s) + 1 | asymptotic expansion (his data, and the threshold reproduced here) | agrees |
| s and a real, s < 0, a below it | Taylor series: 14 to 62 times the limit in his table, series cancellation 145 at s = -10 | his data only |
| a real, Re s <= -6 (complex s too), a <= 32 | Fourier series: kappa 1, 7 us, 1.2e-13 here | measured here |
| a = 1, Re s <= -1, complex s (map 2) | the Riemann zeta by the functional equation in plain double: 96 % of 3,000 points inside 4 eps kappa, 2.5 us against 56 us for the double-word (section 9) | measured: much better than the other plain methods, not equal to the double-word |
| a complex (map 3), Re s > 0 | plain Euler-Maclaurin fails (6e-3, Re s in [2, 8)); Hermite 126 to 131 us with a cancellation of exp(pi abs(Im s) / 2) | measured here |
| a complex, Re s < 0 | Hermite's integral on a rotated ray (section 10): 142 of 150 answered on N. Thompson's own domain, 0 wrong; thins out past abs(Im s) = 40. Where it does not reach, the double-word is the best measured | measured here (section 10); double-word elsewhere |
| map 1 (s and a real) | his three pieces joined (`hurwitz_zeta_real_pieces.hpp`, run 16 December 2026): 9.9 % of the pixels (11,904 of 120,000) outside the envelope, worst 3.4e4 ulp (275 times the envelope); plain Euler-Maclaurin alone 21 % and 2.5e4 ulp; the double-word 0.1 % (119 pixels) and 800 ulp | measured: not equal to the double-word (section 7) |

The sections below are the investigation that produced this table, roughly in the order the comments on the pull request arrived; a changelog of what was corrected along the way is at the end.

## 1. The Fourier series of Hurwitz (the functional equation)

For 0 < a <= 1 and Re w > 1 (DLMF 25.11.9, the Hurwitz formula; checked against the page, erratum of 23 August 2021 by Nemes: the condition for 0 < a < 1 is the wider Re w > 0, Re w > 1 stays required only at a = 1):

```latex
\zeta(1 - w, a) = 2\,\Gamma(w)\,(2\pi)^{-w} \sum_{n \ge 1} n^{-w} \cos\!\left(\frac{\pi w}{2} - 2\pi n a\right)
```

With w = 1 - s it is a series for Re s < 0. The prototype (`hzp::fourier`) evaluates it in log form and a in (1, 32] by a recurrence shift, gated at Re s <= -1 for accuracy reasons measured in this note, well inside even the old, stricter condition above.

- Cancellation index kappa = 1 for a real (all the terms are of the order of the first one); prototype: error at most 1.2e-13 on 1,600 points per seed, 7 us per call (median 7.0 to 7.2 us in the two runs; the 5.2 us that was suggested to me was not measured).
- Terms needed for a relative tail bound of 1e-14 (a = 0.3, Im s = 0, bound n^(1 - Re w) / (Re w - 1) times the prefactor): Re s = -8: 47; -6: 180; -5: 674; -4: 2,510; -3: 58,536; -2: 8.6 million; -1 and -0.5: more than 10 million. So the series is useful for Re s <= -4 and the prototype uses it for Re s <= -6 (a guard on the phase, 1e3 rad, refuses part of the rest).
- N. Thompson (comment of 03:54 UTC) also tried this series for s < 0: as accurate (at most 4 eps kappa) but 65 terms at s about -9, 47,000 at s about -4 and millions above -3. The counts here (47 terms at s = -8, 2,510 at s = -4, 58,536 at s = -3, for a bound of 1e-14 at a = 0.3) are smaller at s = -4; the difference is probably the stopping rule (his: the term below eps times the sum; here: a bound of the tail), not checked. Both agree that the series is useful only below about Re s = -4 and that the Taylor series is the better choice above.
- For Im a != 0 it diverges: the terms grow as exp(2 pi n abs(Im a)). At s = -3 + 2i, a = 0.3 + 0.2i the size of the terms n = 1, 5, 10, 20 is 4e1, 1e1, 3e2, 6e6; at Im a = 0.05 it falls to a minimum of 2.7e-2 at n = 10 and then grows (usable only as an asymptotic series cut at the smallest term, for abs(Im a) << 1).

## 2. The Taylor expansion around a = 1 and the recurrence shift (proposal of N. Thompson, [comment of 16 December 03:30 UTC](https://github.com/boostorg/math/pull/1722#issuecomment-7758163674))

```latex
\zeta(s, 1 + x) = \sum_{k \ge 0} \frac{(s)_k}{k!}\,(-x)^k\,\zeta(s + k), \qquad |x| \le \tfrac{1}{2}
```

with a = m + 1 + x, then zeta(s, a) = zeta(s, 1 + x) - sum_{j<m} (1 + x + j)^(-s) (or + a^(-s) for m = -1); the factor (s + k - 1) of (s)_k is paired with zeta(s + k) near the pole. His measurement (arm64, `-O2`, real s and a in (0.05, 5), 3,150 points, against the double-word result): error over (eps kappa) with a maximum of 4.4 for s in [0, 1), 10 for [-1, 0), 62 for [-5, -1), 14 for [-10, -5); 0.78 us per call against 10.8 us for the double-word `hurwitz_zeta(double, double)`. These numbers are his and were **not reproduced** here (no plain-double implementation of the function was run in Discovery). Reservations that he states: it needs a complex Riemann zeta for complex s, abs(x) < 1 (so it does not cover abs(Im a) >= 1) and the shift costs one term per unit of a.

Checked here (mpmath, `literature_check.py`, sections 2 and 6):

- The formula is correct (relative difference 5e-20 at s = -0.5 + 2i, x = 0.5; 3e-26 at s = -8 + 3i).
- Real s, x = 0.5, terms for a relative 1e-16: 7 at s = -5, 12 at s = -10, 38 at s = -2.5, 48 at s = 0.5, 65 at s = 3, so "2^(-k)" is right for real s (about 53 terms for double). For complex s with abs(s) = 20 it is not: at s = -5 + 20i, x = 0.5, 30 terms give 4e-4, 60 terms 2e-13, 120 terms 6e-31, because the factor (s)_k / k! grows first.
- The cancellation index of the series itself (the sum of the absolute values of the terms over the sum, x = 0.5): 2.5 at s = -5, 145 at s = -10, 1.1 at s = -2.5 and 0.5, 20 at s = 3, and for complex s 3.5 (s = -0.5 + 2i), 22 (-8 + 3i), 60 (-5 + 20i), 1.9 (-5 + 20i with x = 0.1). This is not the condition number of the problem used in the error over (eps kappa) of the measurements above, so the two do not contradict each other: at s = -10 the series itself loses 2 digits, his table says 14 times the limit set by the problem.
- For s = -n the sum ends at k = n + 1: (s)_k vanishes for k > n but zeta(s + k) has the pole at k = n + 1, so that term is the finite limit of 0 times infinity (s = -3: the terms k = 0..6 are 8.3e-3, 4e-22, 4e-2, 3.2e-2, 6.4e-3, 8e-24, 8e-25; the sum to k = 4 equals zeta(-3, 1.4) to 1e-20). His loop does this (`f == 0 ? 1.0 : ...`).
- Complex a: x = a - m - 1 has abs(x) >= abs(Im a), so the series needs abs(Im a) < 1 and converges slowly near 1; the formula was checked here only for real a.

## 3. The asymptotic expansion for large a, with the bound of Nemes (proposal of N. Thompson, [comment of 16 December 03:54 UTC](https://github.com/boostorg/math/pull/1722#issuecomment-7758600820))

```latex
\zeta(s, a) = a^{1-s}\left(\frac{1}{s-1} + \frac{1}{2a} + \sum_{n=1}^{N-1} \frac{B_{2n}}{(2n)!}\,(s)_{2n-1}\,a^{-2n} + R_N\right)
```

The paper is G. Nemes, "Error bounds for the asymptotic expansion of the Hurwitz zeta function", [arXiv:1702.05316](https://arxiv.org/abs/1702.05316) (Proc. R. Soc. A, 2017); that it gives sharp, realistic error bounds for the remainder is in its abstract. What N. Thompson reports of Theorem 1.3 (for real s and a > 0, with N > (1 - s)/2, R_N has the sign of the first neglected term and is smaller than it; for complex s and a the same with the factor abs(s + 2N - 1) / (Re s + 2N - 1)) is **not checked**: the paper was not read here.

His measurements (arm64, `-O2`, a log-uniform in (2, 1e4), 3,000 points per row, against the double-word): error over (eps kappa) with a maximum of 0.51 for s in [-12, -6), 0.82 for [-6, -1), 3.5 for [-1, 0.95), 0.32 for [1.05, 5), 0.19 for [5, 30); about 45 ns per call; not reproduced here. The bound covers the truncation, not the cancellation, so he adds the guard sum abs(terms) <= 4 abs(sum), which gives a > 0.73 abs(s) + 1 for s < 0 and a > 5 + 0.3 s for s > 0.

For real s with a large abs(s) (the cases first tried here had abs(Re s) <= 10), the asymptotic expansion does cancel. The loop of his function, run in mpmath, gives the smallest accepted a for s = -100.5, -40, -20.5, -12.5, -8.5, -4.5, -0.5, 2, 10, 40, 100: 73.8, 30.0, 15.8, 10.0, 7.0, 4.25, 5.25, 6.5, 10.25, 19.0, 33.5, which is the table of his comment (74, 30, 16, 9.9, 7.0, 4.1, 5.0, 6.5, 10, 19, 33) and the rule 0.73 abs(s) + 1 for s < 0. The cancellation index at s = -40 is 2e31 at a = 0.5, 6e4 at a = 5, 80 at a = 10, 8 at a = 20, 4.0 at a = 30, 2.8 at a = 40. At a complex s with a small abs(Re s) (s = -3 + 40i, s = 2 + 20i, s = -5 + 20i) the index is 1 to 4 and the limit is the truncation: smallest term relative to the sum 1e-4 (a = 5) and 1e-18 (a = 10) for s = -5 + 20i; 0.5 (a = 5), 2e-7 (a = 10), 1e-32 (a = 20) for s = -3 + 40i. So the cancellation limit grows with -Re s, and for complex s the effect of a large abs(Im s) at small abs(Re s) is the truncation. It leaves uncovered a < about 0.73 abs(s) + 1 for s < 0, which is what the Taylor series of section 2 has to cover (with a shift of at most that many terms).

## 4. The integral of Hermite (Abel-Plana), by exp-sinh

DLMF 25.11.29 (found on the page), for Re a > 0:

```latex
\zeta(s, a) = \frac{a^{-s}}{2} + \frac{a^{1-s}}{s-1} + 2\int_0^\infty \frac{\sin\!\big(s\arctan(t/a)\big)}{(a^2+t^2)^{s/2}\,\big(e^{2\pi t}-1\big)}\,dt
```

The formula is right (3e-30 against zeta at s = -5 + 28i, a = 1).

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
- The map does not show an inaccurate double-word for Re s < 0 (figure 2, left): the double-word pixels above the envelope are at Re s > 3 and at most 1.8 times it, that is, they are rounding noise a little above the floor of half an ulp of the envelope; for Re s < 3 the double-word map is dark (inside the envelope) except near the trivial zero s = -10. The errors of the plain double and of the hybrid are at Re s < 2 (figure 2, right: up to 127 times the envelope, for Re s in [-8, 1] and abs(Im s) <= 20). His screenshot (the image of his first comment, not seen here) may be of an earlier version of the code.

## 6. Where it leaves the question

N. Thompson's three pieces (comment of 03:54 UTC) for real s and a: the asymptotic expansion above the threshold; for s < 0 below it the Taylor series about a = 1 and a shift of at most 0.73 abs(s) + 1 terms; for s > 0 below it the forward sum of the pull request in the working type. He has not joined them in one function; this note does, in section 7. He has not tested complex s or a; by the time of section 10 this note had, and found a method that holds for most of it. The region-by-region status is in the summary table at the top of this page; at the time this section was written, section 10 did not exist yet, and for complex a with Re s < 0 none of the methods tried so far held (Fourier diverges for Im a != 0, section 1; the Taylor series does not reach abs(Im a) >= 1, section 2; Hermite cancels along the real axis, section 4). The rotated-ray idea that resolves most of that gap came later, from a further comment of N. Thompson, and is in section 10.

## 7. His three pieces on map 1 (s and a real, a in [0.01, 100], s in [-10, 30])

`scripts/hurwitz_zeta_plain/hurwitz_zeta_real_pieces.hpp` joins the two functions of his comments (the code is his) with the routing written here (the expansion if it answers; else the Taylor series for s < 0; else the forward sum for s >= 0; the forward sum starts at a + N = 5 + 0.3 s and grows until the expansion answers, because that threshold alone is too small: 10.25 is needed at s = 10), with the real Riemann zeta of Boost.Math. A port to Python (`real_pieces_port.py`, 600 points, truth by arb at 300 bits) gave no refused point and an error of at most 30 eps kappa (the median 0.13 for the Taylor series); the C++ was run on the ulps map of the pull request (`-DREAL_PIECES`).

| Map 1 | refused | outside the envelope (kappa / 2 ulp) | worst error |
|---|---|---|---|
| double-word (the pull request) | not recorded | 119 pixels (0.1 %) | 800 ulp |
| plain Euler-Maclaurin, three branches | 17 | 21 % | 2.5e4 ulp |
| his three pieces | 0 | **9.9 %** (11,904 of 120,000) | 3.4e4 ulp at a = 0.041, s = -2.2 (275 times the envelope at a = 0.495, s = -2.87) |

The map shows where: for s > 0 and for a above 1 every pixel is inside the envelope; the pixels outside are all at s < 0 and a below about 1, in a noisy region (a below 0.5, s from -3 to -1) and along bands that follow the curves where zeta(s, a) = 0 (for a real the Hurwitz function has real zeros in a for s < 0; the relative error grows there). This agrees with his own table (error over (eps kappa): median 0.17, 99 % 7.3, maximum 62 for s in [-5, -1)): a median below the limit but a tail of several times the limit, and the strict envelope of the map counts the tail. It does not agree with the wish to remove the double-word: by this measure the three pieces are two times better than plain Euler-Maclaurin and about a hundred times worse than the double-word on this map. **With 4 eps kappa and the times** (`real_test.cpp`, `run_real_check.py`, 6,000 random points of map 1 per seed, seeds 1217 and 1218, truth by arb at 300 bits, kappa as in `ulps_heatmap.hpp`; Kaggle, x86-64, g++ 13.3 `-O2 -mfma`; the double-word is `hurwitz_zeta(double, double)` of the pull request). Share of the points inside 4 eps kappa (seed 1217 / 1218) and the worst error over (eps kappa):

| Points | three pieces | plain Euler-Maclaurin (`hzp::zeta`) | double-word |
|---|---|---|---|
| all | 99.4 % / 99.2 %, worst 21.4 / 27.7 | 98.0 % / 98.4 %, worst 91.7 / 84.0 | 100 % / 100 %, worst 3.1 / 4.8 |
| s > 0 | 99.9 % / 99.7 %, worst 7.2 / 17.0 | 99.9 % / 99.8 % | 100 % |
| s < 0, a >= 1 | 100 % / 100 %, worst 2.7 / 2.0 | 93.4 % / 95.3 % | 100 % |
| s < 0, a < 1 | 95.9 % / 95.4 %, worst 21.4 / 27.7 | 90.9 % / 92.9 % | 100 % / 99.9 % |

Inside 1 eps kappa: three pieces 96.0 % / 95.6 %, plain Euler-Maclaurin 92.2 % / 92.6 %, double-word 100 %; by region the three pieces are at 99 % for s > 0, 99.6 % for s < 0 and a >= 1, 71 to 73 % for s < 0 and a < 1. The worst absolute error of the three pieces is 9.5e-12 (seed 1217) and 9.6e-13 (seed 1218), both at s < 0, a < 1. Time per call (best of 5 passes over the same points): three pieces 631 ns and 628 ns (s < 0: 850 and 816 ns; s >= 0: 564 and 563 ns); plain Euler-Maclaurin 9.4 and 10.0 us (s < 0: 35 us); double-word 21.0 and 23.6 us (s < 0: 24 us; s >= 0: 20 us), so the three pieces are about 33 to 37 times faster than the double-word on this sample (a log-uniform in [0.01, 100], s uniform in [-10, 30]; 75 % of the points have s > 0). His 0.78 us (arm64) is of the same order as the 0.63 us here (x86-64) on another set of points. Not measured: map 7 for the real part.

So the statement that fits the evidence is the following (with the correction of section 5). For s and a real the three pieces are good for s > 0 and for a above 1 (inside the envelope) and for s < 0 and a below 1 they leave 10 % of map 1 outside it, so on this measure they do not remove the double-word there (section 7). For complex s the proposal does not apply (it needs a complex Riemann zeta), and for complex a every plain-double method that was tried or analysed fails the envelope on the maps 2 and 3, so the double-word stays the best measured there, and on the corrected maps it is inside the envelope for Re s < 3 on map 2 (section 5, correction). A method for complex a that does hold, found later, is in section 10.

## 8. The maps (strict envelope: error in ulps over max(1/2, kappa/2); 1 or less is dark, the colour scale of each image is its own)

The same four maps of the pull request, drawn with the same program (`plain_ulps_heatmap.cpp` for the right-hand images; the left-hand images are those of the pull request). The scale of each colour bar is printed on the image: read it before comparing two images.

**Map 1** (zeta(s, a), real s and a). Left: double-word. Right: the three pieces of section 7.

| double-word | three pieces (N. Thompson) |
|---|---|
| ![map 1, double-word](assets/hurwitz_negative_re_s/map1_double_word.png) | ![map 1, three pieces](assets/hurwitz_negative_re_s/map1_three_pieces.png) |

Plain Euler-Maclaurin on the same map (21 % outside):

![map 1, plain double](assets/hurwitz_negative_re_s/map1_plain.png)

**Map 2** (abs zeta(s, 1), complex s). Left: double-word, almost everything inside the envelope; the pixels above it are at Re s > 3 and at most 1.77 times the envelope. Right: the hybrid (plain double where the estimate is at most 1e-10, guard at abs(Im s) > 20, the double-word elsewhere): the errors are at Re s in [-8, 1], abs(Im s) <= 20, where the guard does not apply.

| double-word | hybrid, guard at 20 |
|---|---|
| ![map 2, double-word](assets/hurwitz_negative_re_s/map2_double_word.png) | ![map 2, hybrid](assets/hurwitz_negative_re_s/map2_hybrid.png) |

Plain double alone: ![map 2, plain double](assets/hurwitz_negative_re_s/map2_plain.png)

**Map 3** (abs zeta(s, a) with a = 0.3125 + 0.8125i, over the same rectangle of s as map 2).

| double-word | hybrid, guard at 20 |
|---|---|
| ![map 3, double-word](assets/hurwitz_negative_re_s/map3_double_word.png) | ![map 3, hybrid](assets/hurwitz_negative_re_s/map3_hybrid.png) |

Plain double alone: ![map 3, plain double](assets/hurwitz_negative_re_s/map3_plain.png)

**Map 7** (abs zeta(s, 1), Re s in [-20, 100], Im s in [-300, 300]).

| double-word | hybrid, guard at 20 |
|---|---|
| ![map 7, double-word](assets/hurwitz_negative_re_s/map7_double_word.png) | ![map 7, hybrid](assets/hurwitz_negative_re_s/map7_hybrid.png) |

Plain double alone (5e178 ulp at the worst pixel, before the guard): ![map 7, plain double](assets/hurwitz_negative_re_s/map7_plain.png)

## 9. The Riemann zeta function by the functional equation (map 2, Re s <= -1)

```latex
\zeta(s) = 2^s\,\pi^{s-1}\,\sin\!\left(\frac{\pi s}{2}\right)\,\Gamma(1-s)\,\zeta(1-s)
```

with zeta(1 - s) by the Euler-Maclaurin sum of the prototype at Re(1 - s) >= 2 (no cancellation) and the prefactor in log form (`hurwitz_zeta_riemann_fe.hpp`, `riemann_fe_port.py` for the check of the logic, `riemann_test.cpp` and `run_riemann_check.py` for the measure). It is the Fourier series of section 1 for a = 1, which is why it needs no new method. Re s > -1 is left to the other branches.

Random points s = x + iy, x in [-10, -1], y in [-30, 30], 3,000 per seed (seeds 1217 and 1218), against arb at 300 bits, kappa = (abs(x) + abs(y)) abs(zeta'/zeta); full output in `results_riemann_fe.txt`:

| | functional equation (plain double) | double-word (the pull request) |
|---|---|---|
| inside 4 eps kappa | **95.6 % / 96.3 %** | 100 % |
| inside eps kappa | 48.9 % / 48.9 % | 100 % |
| error over (eps kappa): median, 99 %, max | 1.02, 7.3, 27.5 / 1.02, 6.7, 16.8 | 0.00, 0.0, 0.4 |
| largest relative error | 3.0e-14 / 2.7e-14 | 5.6e-16 / 2.0e-15 |
| time per call | **2.5 us** | 55.8 us |

By region (inside 4 eps kappa, seed 1217 / 1218): Re s in [-10, -6): 99.8 % / 99.7 %; [-6, -3): 98.2 % / 97.4 %; [-3, -1]: 84.0 % / 87.9 %; abs(Im s) > 20: 100 % / 100 %; abs(Im s) <= 5: 89.4 % / 89.6 %. The weak part is small abs(Im s) and Re s near -1, where kappa is small and the error of the log of the Gamma function and of the exponent (a few eps times the size of the exponent, 10 to 40) is a few times the limit. It is 22 times faster than the double-word, but it is not at the level of the double-word, which is within 0.4 eps kappa on these points. Plain Euler-Maclaurin was not measured on this set of points with the same metric, so no ratio between the two is given. The map of the pull request with this branch for Re s <= -1 (and the hybrid for the rest) has 43 % of the pixels above the strict envelope (kappa / 2 ulp), up to 32 times it in the left half; with the strict envelope the three methods are compared with a criterion 8 times tighter than 4 eps kappa.

![map 2, functional equation for Re s <= -1](assets/hurwitz_negative_re_s/map2_functional_equation.png)

The second half of the figure (Re s > -1) is the hybrid of section 8: the errors at Re s in [-1, 2] and abs(Im s) <= 20 are plain Euler-Maclaurin accepted by its own estimate (worst 299 times the envelope at s = -0.84 - 14.0i).

## 10. Complex a, by Hermite's integral on a rotated ray (proposal of N. Thompson, [comment of 16 December 14:58 UTC](https://github.com/boostorg/math/pull/1722#issuecomment-7775059004))

Section 7 said every plain-double method tried or analysed fails the envelope for complex a; this one does not. The Hermite integral of section 4 cancels along the real axis like exp(pi abs(Im s) / 2); tilting its contour to t = r exp(i phi), r >= 0, with the sign of phi opposite to the sign of Im(s), keeps the same value (Cauchy's theorem, no singularity crossed) but reduces the cancellation by 2 to 4 orders of magnitude on the points tried (checked against mpmath at 40 digits, not in the checked-in script). phi has to stay clear of the branch cuts of log(a -+ i t), which run from the branch points t = -+ i a straight away from the origin: capped at 0.9 of the angle to them (atan2(abs(Re a), abs(Im a))), the method answers correctly; without the cap, some nodes of the exp-sinh quadrature cross a cut and the function returns a confidently wrong value (kappa near 1, not a NaN).

N. Thompson's second idea for complex a, Euler-Maclaurin with the smallest forward sum the rule of Nemes accepts at a + N, was tried on the same points and abandoned: the rule is proved for real a, and extended to complex a it can accept while the true remainder stays large, which kappa (a measure of cancellation, not of truncation) does not catch. Combining the two methods by the smaller reported kappa made things worse than the rotated integral alone, for the same reason.

On N. Thompson's own domain (Re s in [-13, 3], abs(Im s) <= 40, Re a in (0.05, 8), abs(Im a) <= 8, seed 31415, 150 points), against arb: **149 of 150 within 1e-9, 0 confidently wrong**. The one point left is at abs(Im s) near 40, the edge of what was tried, with an honestly reported kappa of 9.1e3 (no rotation angle answered better there). Code and the check: `scripts/hurwitz_zeta_plain/hermite_rotated_complex_a.py`, `hermite_rotated_complex_a_check.py`.

**In C++ (`hermite_rotated`, `hermite_best`), wired into the router's fourier_only regime.** Through the full router (`hzp::zeta`), on the same domain: 142 of 150 answered, 0 wrong, worst error 1.4e-12 (`hermite_rot_test.cpp`, `hermite_rot_domain_points.txt`). Past abs(Im s) = 40, which N. Thompson had not tried, the same domain extended to abs(Im s) in [40, 150] (seed 9001, 150 points): 79 of 150 answered, 0 wrong, worst error 4.4e-12 - degrading gradually, not failing outright or confidently wrong anywhere:

| abs(Im s) | answered |
| :--- | ---: |
| [40, 60) | 11 of 12 (92 %) |
| [60, 80) | 29 of 40 (73 %) |
| [80, 100) | 14 of 26 (54 %) |
| [100, 120) | 8 of 26 (31 %) |
| [120, 140) | 10 of 30 (33 %) |
| [140, 160) | 7 of 16 (44 %) |

`hermite_rot_beyond40_points.txt`, `hermite_rot_beyond40_result.txt`.

![The branch hzp::zeta chooses for zeta(s, a), a = 1.5 + 0.3i fixed, on a grid of Re s in [-15, 5], Im s in [-150, 150] (121 x 121), and the relative error against arb](assets/hurwitz_negative_re_s/map10_hermite_rotated.png)

*Figure, section 10. Left: the branch, for a = 1.5 + 0.3i fixed (euler_maclaurin covers Re s >= 0 entirely; for Re s < 0, the real-axis Hermite integral (orange) answers a diamond-shaped core around abs(Im s) <= 20 to 35, and the rotated integral (olive) extends a band on both sides of it, thinning out as abs(Im s) grows past 100, past which it is NaN (grey) again). Right: log10 of the relative error against arb where answered; no point above 2.53e-12 on this grid. Made by `hurwitz_map.cpp` (grid) and `hurwitz_map_plot.py` (the figure). Regenerated after unifying the Hermite quadrature and the O(n) Fourier acceleration (both in `hurwitz_zeta_plain.hpp`, same file): the branch counts are unchanged (6,467 of 14,641 answered, same split by branch).

## Changelog

- 16 December 2026, after writing section 3: the first version of this section said the asymptotic expansion does not cancel and that its only limit is the truncation. That held for the small abs(Re s) tried up to then; for real s with a large abs(s) it cancels too, as the rest of section 3 now states directly.
- 16 December 2026, after drawing the maps of section 8: an earlier version of section 5 read the 18 % of map 2 outside the envelope for the double-word as being at Re s < 0, taking that as confirmation that the double-word is inaccurate there. The maps show otherwise (the pixels above the envelope are at Re s > 3, and are rounding noise just above the floor of half an ulp); section 5 now states this directly.
- 16 December 2026: section 10 added, after a further comment of N. Thompson proposing the rotated-ray integral. It resolves most of the "a complex, Re s < 0" gap that section 6 and 7 had left to the double-word; the summary table at the top of this page reflects that, and section 6 keeps only the state of the question as of its own writing.
