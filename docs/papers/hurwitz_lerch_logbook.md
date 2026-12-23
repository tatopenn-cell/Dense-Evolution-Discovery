# The Hurwitz zeta function and the Lerch transcendent for complex arguments in double-double arithmetic, in C++17, with an estimate of their own error

Salvatore Pennacchio, December 2026.

**This is the logbook of the first implementation** (double-double arithmetic), kept whole: the measurements, the bound on the remainder of the Euler–Maclaurin formula and the defects found by the review are here. The paper of the final method, the implementation in Boost.Math, is [The Hurwitz zeta function and the Lerch transcendent for complex arguments in generic C++17](hurwitz_lerch.md).

[Download the logbook as a PDF](assets/hurwitz_lerch/hurwitz_lerch_logbook.pdf)

## Abstract

We compute the Hurwitz zeta function ζ(s, a) for complex s and a with Re a > 0, the Lerch transcendent Φ(z, s, a) for complex z and s and real a > 0, and the polylogarithm Li_s(z), in fixed precision (double, with double-double inside), in a C++17 header-only code that uses no library but the standard library and compiles without `-ffast-math`. Every call returns, or can return, an estimate of its relative error from a cancellation index κ, and the result is NaN when the estimate is above 1e-10; there is no fallback to a slower evaluation. On blind samples against arb at 800 bits (4,500 points for the Python version and 3,000 for the Hurwitz C++ header, 1,699 for the Lerch C++ header) no answered value has an error above 1e-10 and no answer is above its own estimate. The price of the rule is the coverage, which we report as it was measured: the Hurwitz function answers all 435 points of the sample with Re s in [0, 100] and abs(Im s) up to 100, about 11 % of the points with Re s in [-20, 0) are NaN and nearly all of those with Re s below -60; the Lerch transcendent answers 40 % to 93 % of the points of the three domains and 81 % of those of the polylogarithm. The remainder of the Euler–Maclaurin formula is bounded with the bound of Johansson (arXiv:1309.2877, Theorem 1) and with a tighter one that follows from its proof for complex a: on 593 points of the five domains tested the tighter bound is below 4e-21 of the value on 586 of them, and the other 7 are points where the theorem does not apply and where the measured remainder is below 3e-35 of the value. The estimate itself, which includes the cancellation and the arithmetic, and the five Lerch formulas are not proved. Section 10 reports the later implementation of the same functions in Boost.Math, without double-double arithmetic and with a complex a, and its measurements.

## 1. The problem and what exists

Boost.Math has the Riemann zeta function for a real argument, and no Hurwitz zeta function, no Lerch transcendent and no polylogarithm; the wish list of the library (issue 303 [1]) has the item "make further progress on zeta, phi and friends (Lerch phi transcendent, polylog, and more)". The library that has all of them, for complex arguments, with a proved error, is arb [2]: it works with balls at the precision that the user chooses, and its Hurwitz zeta function uses the Euler–Maclaurin formula with a bound of the remainder, which is the content of Johansson's paper [3]. What a user of a fixed-precision library wants is different: a function of `double` that is fast, has no dependency, and says when it cannot answer.

The contribution of this paper is a way of getting that, with three parts. The Hurwitz zeta function is computed by the Euler–Maclaurin formula in double-double arithmetic [4], so that the cancellation of the terms, which in double would make most of the plane useless, costs digits that the double-double has to spare. A cancellation index κ, the sum of the absolute values of the terms over the absolute value of their sum, gives an estimate of the error of the result, and a point whose estimate is above a tolerance is not answered. The Lerch transcendent is then a selector between five formulas by the regime of its arguments and by the same index, with the Hurwitz zeta function and a complex gamma function in double-double as the only special functions that it needs. What we do not do is prove the estimate. We show where it was checked, against which reference, how many points were wrong or above the estimate (none), and what share of the points was refused.

## 2. The Hurwitz zeta function

For Re a > 0 and Re s > 1 the series ζ(s, a) = Σ (a + k)^(-s), the sum over k ≥ 0, converges. For every s ≠ 1 the Euler–Maclaurin formula gives its analytic continuation: with N terms summed and w = a + N,

```latex
\zeta(s, a) = \sum_{k<N} (a+k)^{-s} + \frac{w^{1-s}}{s-1} + \frac{w^{-s}}{2} + \sum_{j=1}^{M} \frac{B_{2j}}{(2j)!}\,(s)_{2j-1}\, w^{-s-2j+1} + R_{N,M}(s) ,
```

where (s)_n is the rising factorial, B_2j are the Bernoulli numbers, and the remainder is the integral R = -∫_N^∞ B̃_2M(t) (s)_2M / ((2M)! (a+t)^(s+2M)) dt [3]. The code takes N from abs(s) (at least 10), adds the terms j = 1, 2, ... until the next one is below 1e-33 of the sum or starts to grow (at most 60 terms), and if it does not get there it makes N larger, up to 6,000. The coefficients B_2j/(2j)! are constants in hexadecimal double-double, written from exact fractions.

Near the pole s = 1 the terms w^(1-s)/(s-1) and the rest of the sum are large and nearly opposite, and s itself is not representable when abs(s - 1) < 1e-16. Two things are done. The offset ε = s - 1 can be given as an argument, so that s = 1 + ε is held exactly in double-double; and for abs(s - 1) < 0.5 the regular part ζ(s, a) - 1/(s - 1) is computed, in which (w^(1-s) - 1)/(s - 1) is the Taylor series of (e^x - 1)/x with x = -(s - 1) ln w, and 1/(s - 1) is added at the end. At s = 1 the regular part is -ψ(a), the digamma function. For abs(s - 1) ≥ 0.5 the pole term is kept whole, because splitting it there made the cancellation worse: with the split always on, 35 % of the points of the first domain were NaN.

The domain of the function is Re a > 0 and abs(s) ≤ 400, s ≠ 1. Outside it the Boost policies raise a domain error (or a pole error at s = 1) and the value is NaN when the policy does not throw. For Re a ≤ 0 the formula of reflection or the shift a → a + n is not implemented.

## 3. Double-double arithmetic in C++17

A double-double number is a pair of doubles (hi, lo) with hi + lo exact and abs(lo) ≤ ulp(hi)/2. The header uses the arithmetic that Boost.Math already has in `boost/math/tools/compensated_arithmetic.hpp` (branch `develop`): the error-free `two_sum`, `two_product` (with `fma` where the platform has a correct one, and the splitting of Dekker and Veltkamp [4] where it has not), and the sum, product and quotient of `double_word_arithmetic`, the "sloppy" operations whose error is about u² times the operands, u the unit roundoff, which is the error that the cancellation index of Section 4 counts. On top of these a header of its own (`double_word_functions.hpp`, next to the library's, so that they exist once) has `exp`, `log`, `sin`, `cos` and `atan2` of a double-double number, which the library does not have, and the complex logarithm and exponential, written for the purpose; the types carry no checks, and the functions handle zeros, NaN, infinities, overflow, underflow and subnormal numbers, each with a test (`exp` by argument reduction and nine squarings, `log` by one Newton step from the `log` of a double, `sin` and `cos` by the Taylor series after a reduction to abs(x) < π/16 and four doublings), and `atan2` by one Newton step. We measured the accuracy of the C++ versions against mpmath at 60 digits, at the points of the test of that header, with the 8 configurations of Table 4: `exp` 7e-30 relative, `log` 2.2e-30 relative (also near 1, where the first version, a Newton step only, had 2e-19 and was replaced by a series in (x - 1)/(x + 1) for x between 0.99 and 1.01), `sin` and `cos` 1.6e-29 absolute for abs(x) up to 1000, `atan2` 1.0e-31 absolute, and the complex logarithm and exponential 1e-31 relative to the modulus. The Python versions of the same algorithms, with the accurate sum of the Python arithmetic, had `exp` 1.9e-30, `log` 3.8e-31 and `sin`, `cos` about 2e-28 (the last is more than the C++ figure, which is on 60 points and not on the same ones) The complex gamma function of Section 5 is the Stirling series of ln Γ(w) after a shift to Re w ≥ 20 (20 terms), and the reflection formula for Re z < 1/2.

These transformations are exact only if every floating-point operation is rounded as IEEE 754 says. **The header must not be compiled with `-ffast-math` or `/fp:fast`.** A contraction of a·b + c into an `fma` by the compiler is harmless, because the products already use `fma`; we checked it (Table 4). The type of the result is `float` or `double`; `long double` and the multiprecision types are not supported, and a `static_assert` says so.

## 4. The estimate of the error, and what is proved

Let T be the list of terms that the formula adds, S their sum, and κ = Σ |t| / |S|. The double-double has about 32 digits, so a κ of 1e16 still leaves 16 digits. The estimated relative error is

```latex
\hat e = 2\cdot 10^{-29}\,\kappa + 1.2\cdot 10^{-16} ,
```

the first term for the double-double and the second for the rounding of the result to a double. The constant 2e-29 was set on the calibration seeds 5601 to 5603, where the largest ratio error over κ was 6.1e-30; a first constant, 1e-27, was too cautious (it refused points that were right). The function returns NaN when ê > 1e-10, when κ > 2^106 (every bit of the double-double is lost), when the series does not converge, and when a value leaves the range of double.

**What is proved, and what is not.** The estimate is empirical: it holds on all the answered points of the blind tests below, and it is not a bound. What can be proved is the part of the error that the stopping rule leaves, the remainder R of the formula. Johansson's Theorem 1 [3] gives, for σ = Re s, α = Re a, τ = Im s, β = Im a, and N and M such that α + N > 1 and σ + 2M > 1,

```latex
|R_{N,M}(s)| \le \frac{4\,|(s)_{2M}|}{(2\pi)^{2M}}\; K\; \frac{(\alpha+N)^{1-\sigma-2M}}{\sigma+2M-1}, \qquad K = \exp\Bigl(\max\bigl(0,\ \tau \arctan\tfrac{\beta}{\alpha+N}\bigr)\Bigr) .
```

(This is the term k = 0 of the theorem, in which the symbols of the constants C and K were read from the proof in the text of the paper, the extraction of the file having lost the Greek letters; the logarithm term C does not enter at k = 0.) The factor (α + N)^(1-σ-2M) comes from bounding the modulus of a + t by α + t, which is crude when abs(β) is large against α, as it is in the Large a domain (abs(Im a) up to 100). Keeping the modulus gives a bound that follows from the same proof. With w = a + N and θ = arg w, abs(a + t) increases with t, and cos of arg(a + t) increases too, so the integral of abs(a + t)^(-(σ+2M)) over t ≥ N is at most sec θ · abs(w)^(1-σ-2M)/(σ + 2M - 1), and

```latex
\left|R_{N,M}(s)\right| \le \frac{4\,|(s)_{2M}|}{(2\pi)^{2M}}\; K\; \sec\,theta\; \frac{|w|^{1-\sigma-2M}}{\sigma+2M-1}, \qquad K = \exp\Bigl(\max\bigl(0,\ \tau \arctan\tfrac{\beta}{\alpha+N}\bigr)\Bigr) ,
```

valid for α + N > 0 and σ + 2M > 1; for β = 0 it is the bound above. This is a step we took, not a theorem of the paper that we read, so we tested it: against the true remainder (the difference between ζ(s, a) at 3,000 bits and the formula with the same N and M), on 40 answered points of each domain, it was never violated, and the ratio of the bound to the true remainder was at least 4.4. We evaluated both bounds at the N and M that the code used, on 120 answered points of every domain of the Python blind test (the seeds 5701 to 5703), against the value of the function:

| Domain | Points | Without bound | Largest, Johansson | Above 1.2e-16 | Largest, tighter | Above 1.2e-16 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Moderate | 120 | 0 | 2.9e-23 | 0 | 4.5e-29 | 0 |
| Large s | 116 | 4 | 1.4e-26 | 0 | 3.0e-27 | 0 |
| Large a | 117 | 3 | 2.4e-10 | 3 | 3.0e-21 | 0 |
| Near the pole | 120 | 0 | 2.0e-35 | 0 | 2.0e-35 | 0 |
| Real a | 120 | 0 | 2.3e-33 | 0 | 2.3e-33 | 0 |

*Table 1. The remainder bound of Johansson (Theorem 1, k = 0) and the tighter bound above, at the number of terms used, over the value. "Without bound" counts the points for which the theorems do not apply (σ + 2M ≤ 1).*

With the tighter bound the truncation error of the formula is covered on all five domains: the largest bound over the value is 3.0e-21 (Large a), where Johansson's bound reached 2.4e-10. The 7 points without a bound (4 in Large s, 3 in Large a) have σ + 2M between -14.7 and 1, so the remainder integral of the formula diverges for that M and no bound applies; there the code was checked by measurement: the difference between the true value and the formula with the same N and M is at most 3e-35 of the value (largest 2.9e-35, in the points with σ + 2M = -2.1), which is far below the digits of a double-double and below the tolerance, but is a measurement and not a proof. In the blind test the error of every answered point is below 4.3e-12, and 0 in four of the five domains. The estimate ê itself, which includes the cancellation and the arithmetic, is not covered by the bound in any domain.

## 5. The Lerch transcendent and the polylogarithm

Φ(z, s, a) = Σ z^k (a + k)^(-s), the sum over k ≥ 0 [5], for abs(z) < 1 and by analytic continuation outside, contains ζ(s, a) at z = 1 and Li_s(z) = z Φ(z, s, 1). The header chooses between five formulas, tries those whose region contains the point in the order below, and takes the first whose estimate ê is at most 1e-10:

| Branch | Region | Formula |
| :--- | :--- | :--- |
| `direct` | abs(z) ≤ 0.72 | the series |
| `erdelyi` | abs(z - 1) ≤ 0.45 and abs(a ln z) ≤ 2 | an expansion in ln z whose coefficients are ζ(s - k, a), Γ(1 - s) and ψ(a) [6] |
| `hasse_dd` | abs(z/(1 - z)) ≤ 0.72, a real | Hasse's series in w = -z/(1 - z), in double-double [7] |
| `uniform_ml` | a ≥ 250 and abs(s) ≤ 0.25 a | a uniform expansion for large a |
| `inversion` | a = 1, abs(z) > 1 | $\mathrm{Li}_s(z) = -(-1)^s \mathrm{Li}_s(1/z) + (2 \pi i)^s / \Gamma(s) \zeta(1 - s, 1/2 + ln(-z)/(2 \pi i))$ [8] |

*Table 2. The five branches.*

The estimates are ε κ (4 + |s| ln(a + K) + K) for `direct` (ε = 2.2e-16, K the number of terms), ε κ (4 + K) for `erdelyi`, 1e-27 κ + 2ε for `hasse_dd`, the constant 3e-11 for `uniform_ml`, and for `inversion` ε κ (6 + 3 abs(s)) plus the estimate of the branch that computed Li_s(1/z) and the one of the Hurwitz zeta of complex argument, weighted by the size of their terms. In the Python version of the code the coefficients of `erdelyi` and `inversion` came from arb; in the C++ header they are the Hurwitz function of Section 2 and the gamma function of Section 3, so that the header needs nothing else. The sign of the inversion formula was checked at s = 2 (Li_2 of a number outside the unit disc). For z on the cut [1, ∞) the function is not defined and is NaN. There is no proof for these five formulas in this paper: they were checked against arb, and the papers that they come from were not all read.

![The branch chosen by the C++ lerch_phi for Li_s(z), s = 2.5 + i, with the branch vepstas, and the relative error against arb at 800 bits](assets/hurwitz_lerch/polylog_map_cpp_vepstas.png)

*Figure 1a. The result, the final result: the branch chosen by the C++ version of `lerch_phi` for Li_s(z), s = 2.5 + i, on a grid of 61 × 61 points of [-2.5, 2.5]² (left), and the relative error against arb at 800 bits (right). The branch `vepstas` (cyan) fills the two wedges beside the disc around z = 1 that are NaN in the map of the Python version below: 3,588 of the 3,721 points are answered (96.4 %, against 92.1 % without it), the largest error is 5.4e-13, and the points that remain NaN are around z = 1 and on the cut [1, ∞). Only a = 1 and this one value of s are on the map. Figure 1b is the map of the Python version, before this branch; the branch is described with Table 6. The thin olive band against the cut (`euler_maclaurin`) is the later branch of §8: 3,681 of 3,721 answered (98.9 %), largest error 1.29e-14.*

![The branch chosen by the Python version of lerch_phi in the z plane for Φ(z, 2.5 + i, 1.5) and for Li_s(z), s = 2.5 + i, and the relative error against arb at 800 bits; the grey (white in the lower row) area is NaN](assets/hurwitz_lerch/region_map.png)

*Figure 1b. The regimes of the selector and the error on one slice of the arguments (s = 2.5 + i, a = 1.5 for Φ, a = 1 for Li_s). The map is made with the Python version, which has the same selector as the C++ header; the grey area is NaN. Hasse's series (orange) answers on a lens to the left of the unit circle, the direct series (blue) on abs(z) ≤ 0.72, the Erdélyi expansion (green) around z = 1, the inversion (red) outside the unit circle for the polylogarithm only, and the cut [1, ∞) is NaN. In the lower row the relative error is mostly between 1e-17 and 1e-15. The grey wedges beside the disc around z = 1 in the lower row are the ones that the sixth branch, `vepstas`, answers in C++ (Figure 1a, above).*

## 6. Results

The reference is arb at 800 bits (python-flint); a point is dropped when arb gives less than 60 bits; a point is *wrong* when the value is not NaN and the relative error is above 1e-10; it is *above the estimate* when the error is above ê and above 1e-15. The seeds 5601 to 5603 calibrated the Hurwitz estimate and the seeds below were not used before. The five Hurwitz domains are (the first four with abs(s) up to 140): Moderate (Re s in [-10, 30], Im s in [-30, 30], Re a in [0.05, 20], Im a in [-10, 10]), Large s (Re s and Im s in [-100, 100]), Large a (abs(a) log-uniform in [20, 1e5]), Near the pole (s = 1 + ε, abs(ε) log-uniform in [1e-30, 1e-2]) and Real a (a log-uniform in [1e-3, 1e3]).

| Domain | Points | Answered | NaN | Wrong | Above the estimate | Largest error | Time per point |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Moderate | 900 | 899 | 1 | **0** | **0** | 0 | 10 ms |
| Large s | 900 | 601 | 299 | **0** | **0** | 4.2e-12 | 115 ms |
| Large a | 900 | 900 | 0 | **0** | **0** | 0 | 9 ms |
| Near the pole | 900 | 900 | 0 | **0** | **0** | 0 | 11 ms |
| Real a | 900 | 900 | 0 | **0** | **0** | 0 | 10 ms |

*Table 3a. The Hurwitz zeta in Python, seeds 5701 to 5703. An error of 0 is the double nearest to the value of arb.*

| Domain | Points | Answered | NaN | Wrong | Largest error | Time per point |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Moderate | 600 | 598 | 2 | **0** | 1.1e-15 | 0.1 ms or less |
| Large s | 600 | 410 | 190 | **0** | 3.9e-12 | 0.3 ms |
| Large a | 600 | 600 | 0 | **0** | 0 | 0.1 ms or less |
| Near the pole | 600 | 600 | 0 | **0** | 0 | 0.1 ms or less |
| Real a | 600 | 600 | 0 | **0** | 0 | 0.1 ms or less |

*Table 3b. The Hurwitz zeta in C++ (`g++ -O2`), seeds 5801 to 5803, 200 points per domain and seed. With `-O3 -march=native -ffp-contract=fast` the counts are the same and the largest errors 1.3e-15 and 3.9e-12. The header is the version on the arithmetic of `compensated_arithmetic.hpp`; the first version, with its own copy of the arithmetic, had the same counts and the largest errors 1.2e-15 and 3.4e-12.*

The test of the header (220 points of arb, 24 near the pole, the identities $\zeta(s,1)=\zeta(s)$, $\zeta(s,1/2)=(2^s-1)\zeta(s)$, $\zeta(0,a)=1/2-a$, $\zeta(-1,a)=-B_2(a)/2$ and $\zeta(2,a)-\zeta(2,a+1)=1/a^2$, `float`, and the error cases) printed "No errors detected" with the eight configurations of Table 4, all with `-Wall -Wextra -Werror`.

| Compiler | Standard | Flags |
| :--- | :--- | :--- |
| g++ | C++17 | `-O0` |
| g++ | C++17 | `-O2` |
| g++ | C++20 | `-O3 -march=native` |
| g++ | C++17 | `-O2 -ffp-contract=off` |
| g++ | C++17 | `-O2 -ffp-contract=fast` |
| g++ | gnu++17 | `-O2 -fsanitize=undefined,address` |
| clang++ | C++17 | `-O2` |
| clang++ | C++20 | `-O1 -ffp-contract=off` |

*Table 4. The configurations of the test of `hurwitz_zeta.hpp`, all passed; with C++14 the header stops at an `#error`.*

| Domain | Points | Answered | NaN | Wrong | Above the estimate | Time per point |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Moderate | 450 | 189 (42.0 %) | 261 | **0** | **0** | 0.1 ms |
| Large s | 450 | 182 (40.4 %) | 268 | **0** | **0** | 0.1 ms |
| Large a | 349 | 325 (93.1 %) | 24 | **0** | **0** | 0.02 ms |
| Polylogarithm | 450 | 363 (80.7 %) | 87 | **0** | **0** | 0.2 ms |

*Table 5. The Lerch transcendent and the polylogarithm in C++ against arb, seeds 9301 to 9303 (150 points per domain and seed; points where arb gave less than 60 bits dropped, 1,699 points in all), with `g++ -O2`, `g++ -O3 -march=native -ffp-contract=fast` and `clang++ -O2 -ffp-contract=off`; the three runs have the same counts. The domains are those of the Lerch page: $z = r e^{i\theta}$ with r in [0, 3]; Moderate and Large s have a log-uniform in [0.1, 50] and s in Re [-5, 15] and [-20, 40]; Large a has a in [250, 500]; the polylogarithm has a = 1.*

By branch the largest errors are 1.1e-14 (`direct`, Moderate), 1.4e-16 (`hasse_dd`), 8.3e-15 (`erdelyi`, 5 points of Large s), 9.0e-14 (`uniform_ml`, median 5.8e-15; it was 1.9e-11 and 9.3e-13 until the tail of its Mittag-Leffler sum, cut at j = 80, was closed with the Euler–Maclaurin formula; the tail goes as j^(-k-1) and is the whole of the old error) and 4.3e-12 (`inversion`, 173 points). The branch `erdelyi` answers only 14 of the 1,699 points, because its region is small, so the Hurwitz and gamma coefficients of that branch are tested by 14 points and the inversion, which uses the same gamma and a Hurwitz zeta of complex argument, by 173.

**The sixth branch of the polylogarithm.** The polylogarithm has a sixth branch in C++, `vepstas`: the Borwein-type formula of Vepštas (arXiv:math/0702243, formula 5.1), Li_s(z) = Σ_{k=1}^{n} z^k k^(-s) + (1 - z)^(-n) Σ_{k=n+1}^{2n} z^k k^(-s) Σ_{j=0}^{2n-k} C(n, j) (-z)^j, valid for abs(z²/(z - 1)) < 4. The binomial coefficients cost about n bits, so it is computed in double-word arithmetic (106 bits), with n from 10 to 85. It is tried only when the other branches have failed, so no answer that existed before changes. A value is accepted when the values for n and n + 5 agree to 1e-12, and the estimate is 1e-27 κ + 1.2e-16 plus that difference. The constant 1e-27 comes from the points of the seeds 9401 to 9403 (the largest error over κ was 2.6e-28, at κ = 1.8e15; with the first constant, 2e-29, one point of those had an error 6.8 times its estimate) and was then tested on the seeds 9501 to 9503, which no constant was fitted to.

*Table 6. The branch `vepstas` of the polylogarithm.* Polylogarithm domain, 450 points per set, against arb at 800 bits, `g++ -O2`:

| Seeds | Answered before | Answered with `vepstas` | NaN | Wrong | Above the estimate | Points of `vepstas` | Largest error of `vepstas` | Time per point |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9301-9303 (where it was written) | 363 (80.7 %) | 411 (91.3 %) | 39 | **0** | **0** | 48 | 6.0e-14 | 0.21 ms |
| 9401-9403 (where the constant was set) | 375 (83.3 %) | 424 (94.2 %) | 26 | **0** | **0** | 49 | 4.6e-13 | 0.19 ms |
| 9501-9503 (blind) | 369 (82.0 %) | 414 (92.0 %) | 36 | **0** | **0** | 45 | 1.1e-13 | 0.23 ms |

The map of Figure 1a is the grid of 61 × 61 points described in its caption. On the grid of 61 × 61 points of the figure (z in [-2.5, 2.5]², s = 2.5 + i) the branch `vepstas` (cyan) fills the two wedges on both sides of the disc around z = 1 that were grey before: 3,588 of 3,721 points are answered (96.4 %, against 92.1 % without it), with a largest error of 5.4e-13 against arb. The 133 points that remain NaN are around z = 1 and on the cut [1, ∞). Only a = 1 and one value of s are on the map.

**The error in ulps.** The page of the Hurwitz function draws three heatmaps of its error in ulps (the tool of Boost.Math, `ulps_heatmap.hpp`, with a reference in 50 digits that was checked against arb at 25 points to 3.3e-43): zeta(s, a) for real s in [-10, 30] and a in [0.01, 100], and the modulus of zeta(s, 1) and of zeta(s, 0.3125 + 0.8125 i) for s in [-10, 30] x [-30, 30], 120,000 pixels each. On the real function 1,233 pixels (1.0 %) are above half an ulp, one pixel is NaN, and the worst error, 351.7 ulps, is at s = -9.93 and a = 0.484, next to a zero of zeta(-10, a) = -B_11(a)/11, where the error in ulps is unbounded. On the two maps of the modulus a quarter of the pixels are above half an ulp, which is partly the rounding of the modulus in double and not of the function, and the worst errors are 7.3 and 8.2 ulps, next to the trivial zero s = -10. The maps do not cover Re s below -10 or above 30.

## 7. Coverage: where the function answers and where it does not

**The Hurwitz zeta function and Re s.** The refusal is a function of Re s and not of Im s. In the Large s domain of the Python blind test (900 points, Re s and Im s uniform in [-100, 100]):

| Re s | [-100, -80) | [-80, -60) | [-60, -40) | [-40, -20) | [-20, 0) | [0, 100) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Points | 91 | 93 | 80 | 114 | 87 | 435 |
| NaN | 91 (100 %) | 91 (98 %) | 55 (69 %) | 52 (46 %) | 10 (11 %) | 0 (0 %) |

*Table 6. The share of NaN by the real part of s, Large s domain, Python, seeds 5701 to 5703.*

![Left: the share of answered points of the Large s domain by Re s. Right: the relative error against the cancellation index for the 4,200 answered points of the five Hurwitz domains, with the estimate](assets/hurwitz_lerch/hurwitz_coverage.png)

*Figure 2. Left: the share of answered points of the Hurwitz zeta function in the Large s domain by Re s, in bins of 10 (the number of points of each bin is written in it); below Re s = -70 nothing is answered, between -70 and 0 the share grows from 4 % to 95 %, and from 0 on every point is answered. Right: the relative error against arb against the cancellation index κ for the 4,200 answered points of the five domains (Python, seeds 5701 to 5703), with the estimate 2e-29 κ + 1.2e-16 and the tolerance 1e-10; the points with error 0 (the double nearest to the value of arb) are drawn on the line 1e-17. No point is above the estimate, and the 20 errors above 1e-15 are all at κ above 1e15.*

Every one of the 435 points with Re s in [0, 100] and Im s in [-100, 100] is answered, with a largest error of 4.2e-12 over the whole domain; the points with Re s below about -60 are all but refused. The share of NaN by abs(Im s) is the same in the four bins of Im s (30 %, 35 %, 34 % and 33 %), so it is the real part of s that decides. In the calibration run every one of the 52 points where the series did not converge had Re s between -100 and -81 and abs(ζ) between 1e90 and 1e149; the other refused points were refused by the estimate, and the ones of them that the reference could evaluate had an error above 1 in 179 of 247 cases, so the refusal was right. In the other four domains (Re s from -10 to 30, abs(a) large, near the pole and real a) the NaN count is 1 of 900, 0, 0 and 0.

**The Lerch transcendent.** The share of answered points is 42 %, 40 % and 93 % for Moderate, Large s and Large a, and 81 % for the polylogarithm (Table 5; in the Python version, with other seeds and 1,200 points per domain, 49 %, 43 %, 94 % and 84 %). It depends on abs(z): in the Python tables 99 % of the points with abs(z) < 0.72 are answered, 63 % of those between 0.72 and 1, 46 % between 1 and 1.5, 31 % between 1.5 and 2 and 9 % between 2 and 3. The polylogarithm inversion takes the share of answered points with abs(z) from 2 to 3 from 7 % to 83 %. The formulas have no region that covers the neighbourhood of the unit circle (except for the polylogarithm), so for Φ about half of the disc abs(z) ≤ 3 is NaN, and for a ≠ 1 no inversion is known to us that this header implements. The neighbourhood of abs(z) = 1 itself was closed later, by the branch described in §8.

## 8. Limits

- **No proof of the estimate.** The estimate ê is empirical. The part of it that is the remainder of the Euler–Maclaurin formula is covered by a bound on all five domains (Table 1, with the tighter bound that we derived, which was tested against the true remainder and not proved in a published paper) except 7 of 593 points, where it was measured; the arithmetic of the double-double, the functions `exp`, `log`, `sin` and `cos` written for it and the cancellation are not covered by a bound. The five Lerch formulas are checked against arb only.
- **Coverage.** The function refuses points where the estimate is above 1e-10; that is a third of the points with abs(s) up to 140 and most of those with Re s below -60 for the Hurwitz zeta, and about half of the points of Φ at abs(z) ≤ 3.
- **Domain.** Re a > 0 and abs(s) ≤ 400 for the Hurwitz zeta; a real and positive for the Lerch transcendent; the cut [1, ∞) is not defined. Complex a for Φ is not supported.
- **Precision.** `float` and `double` only; the header is not accurate beyond about 1e-16 (the result is rounded to a double), and `uniform_ml` is accurate to 1e-13 (C++; the Python version of the page still has the old tail).
- **Compiler.** Not `-ffast-math`. The tests ran on gcc and clang on one cloud machine; Microsoft Visual C++ was not tried, and `/fp:fast` would break the arithmetic.
- **The samples.** The domains are uniform samples that the author chose, not a survey of the uses of the functions; the reference arb gave less than 60 bits for 277 of the 1,200 points of the Large a domain of the Lerch tests and these were dropped.
- **Boost.Math.** The Hurwitz zeta function and the complex gamma functions that it needs are in Boost.Math (pull request boostorg/math#1722, merged on 2026-12-17, in the type-agnostic form and without double-word arithmetic); the Lerch transcendent and the polylogarithm are in the pull request boostorg/math#1748, which is open, and Section 10 gives its results.
- **Prior work on the Lerch transcendent.** The uniform expansion of the branch `uniform_ml` is, in structure, Proposition 2.3 of Navas-Palencia [9], found after the code was written (it was checked against arb, not term by term against the paper); the same paper applies the Euler–Maclaurin formula to the Lerch transcendent with a rigorous remainder bound, for abs(log z) < 2 pi, which is a candidate for the region around abs(z) = 1 where Section 7 shows NaN, and was not tried here. For the Hurwitz function, Coffey [10] gives Borwein-type algorithms (a weighted sum of the terms (j + a)^(-s), with a polynomial of degree n) whose propositions are stated for Re s > 1 (Proposition 2) and Re s > 0 (Proposition 3), and Vepštas [11] finds the Euler–Maclaurin series "a clear performance winner" for the Hurwitz function; neither covers the region Re s < 0 where the sum refuses.
- **Re s < 0 in plain double, after the pull request.** The refusal at Re s < 0 above is that of the double-word header of this paper. In plain `double` the region was studied later, in the note "The Hurwitz zeta function for Re s < 0" (`docs/hurwitz_negative_re_s.md`, https://tatopenn-cell.github.io/Dense-Evolution-Discovery/hurwitz_negative_re_s/), with three pieces suggested by N. Thompson in the discussion of boostorg/math#1722 (the Taylor series about a = 1, the asymptotic expansion with the stopping rule of Nemes [arXiv:1702.05316], the forward sum) and with the functional equation of the Riemann zeta function. For s and a real the three pieces are inside 4 ε κ at 99.4 % and 99.2 % of the points of two samples of 6,000 (100 % for s < 0 and a ≥ 1), and the functional equation at 96 % of 3,000 points for a = 1 and Re s ≤ -1. What stays open: for s < 0 and a < 1, 4 to 5 % of the points are above 4 ε κ, and for complex a no method in plain double was found that holds. The double-word is still the only one that is inside the envelope everywhere on the samples.
- **The neighbourhood of abs(z) = 1 for Φ, closed, but only there.** The gap noted in §7 was closed in the repository, after this paper, by a seventh branch: the Euler-Maclaurin formula of Navas-Palencia [9] (Proposition 2.1), Φ(z, s, a) = S + I + T, proved for abs(log z) < 2π, in double-word arithmetic, with the two building blocks it needs (the terminating polynomial U(-n, b, x) of DLMF 13.2.9, and the complex upper incomplete gamma function) written from scratch and the Bernoulli ratio B_2k/(2k)! taken from the Riemann zeta function of this paper rather than formed from B_2k and (2k)! on their own, which overflow a double. N and M are grown together with a cancellation-index check, because the formula itself can lose all its digits to cancellation for some parameters [9, §4]; a point where that happens is refused, not answered wrongly. On a grid of 18,648 points around abs(z) = 1 (any angle, a in {0.3, 1, 5, 50}), the branch answers 6,105 of the points that no other branch did, within 1.73e-11 of arb (none above 1e-10), and every point still NaN is on the cut [1, ∞), where Φ is not defined. A wider check on the Moderate domain of §6 (abs(z) up to 3, any angle) found the branch answering 22 of 146 points above 1e-10, one off by a factor of 1.7e5, with a confident estimate: the cancellation-index check does not hold outside abs(z) in [0.8, 1.2], for a reason not yet found. The branch is restricted to that interval, where it was actually measured; the formula's own proved domain is wider, but the code does not trust it there yet. Described in `docs/lerch_transcendent.md`, section "The branch `euler_maclaurin` in C++".
- **The inversion for a ≠ 1.** The functional equation of Φ for abs(z) > 1 and any a > 0, which for a = 1 is the branch `inversion`, was checked against Arb on 40 points (`scripts/lerch_transcendent/lerch_inversion_check.py`, seed 7001): 39 answered, the largest relative error is 2.0e-11 at a cancellation index of 6.4e4. It is a check of the formula and not a branch: the two Lerch transcendents that it needs are on abs(z) = 1 and have a complex second argument, Arb computes them there, and our selector answers none of them (0 of 80 on the same points; it takes a real `a`), so for a ≠ 1 the points with abs(z) > 1 stay NaN.
- **Defects of the older header, found by a review of the pull request and fixed there.** The numbers of this paper were measured on the older header; the corrected, type-agnostic one is `scripts/hurwitz_zeta_generic/hurwitz_zeta_generic.hpp`. In regimes that none of the samples of this page reaches it returned a wrong value with an estimate of 1e-16: `hurwitz_zeta_near_one(1e-161, 1)` was 1.2 % off (NaN below 1e-162, the square of the divisor of the complex division is subnormal), and `hurwitz_zeta(3, a)` for a = 1e105, 1e106 and 1e107 had errors of 1.5e-9, 1.3e-6 and 2e-3 (the term w^(-s) is subnormal and was multiplied by w; the function refused a above 1e108). For `long double` a below 1e-300 was a domain error and the estimate for a sum beyond the range of a double was a NaN that passed the tolerance; the estimate did not cover the logarithm of a small a; zeta(0, a) and the trivial zeros zeta(-2k, 1) were refused; three `float` points whose value is in the range of a float were returned as an overflow (9 overflow, 26 underflow and 3 evaluation errors are the right counts, and not 12 and 26). All of it is reproduced by `scripts/hurwitz_zeta_generic/review_check.cpp` and tested in the pull request (`test_hurwitz_zeta.cpp`).
- **Reading.** Johansson's paper [3] was read for Theorem 1 and its proof; the papers of the other formulas ([6], [7], [8]) are cited as their source and were not read for this paper; [9] was read in its Section 2.2, [10] in its Propositions 1 to 3 and [11] in its abstract and introduction.

## 9. Reproduction

All the files are in `scripts/hurwitz_zeta/` and `scripts/lerch_transcendent/` of the repository. The Python version of the Hurwitz zeta is `hurwitz_zeta_dd.py` (it imports the double-double functions of `scripts/lerch_transcendent/lerch_phi.py`), and the Python blind test is `python benchmark_hurwitz.py --seeds 5701,5702,5703` (it needs `python-flint`). The C++ headers are `hurwitz_zeta.hpp` and `lerch_phi.hpp`, the test of the first is `test_hurwitz_zeta.cpp` with its table `hurwitz_zeta_data.ipp` (written by `gen_cpp_tables.py` from exact fractions and arb), and the C++ blind tests are `gen_cpp_blind.py` with `cpp_blind.cpp` and `gen_cpp_lerch_blind.py` with `cpp_lerch_blind.cpp`; the points and the error of every point are in the files `python_blind_points_5701-5703.csv`, `cpp_blind_points_5801-5803.csv` and `cpp_lerch_blind_points_9301-9303.csv`. A compile line is `g++ -std=c++17 -O2 -Wall -Wextra -Werror -I<boost> test_hurwitz_zeta.cpp` with the headers copied to `boost/math/special_functions/`. The runs were made on a Kaggle machine (g++ and clang++ of its image, numpy 2.1.3, scipy 1.16.3 for the Python parts). The plain-double code for Re s < 0 is in `scripts/hurwitz_zeta_plain/` (README and results files there). The LaTeX source of this paper is in `papers/hurwitz_lerch/` and compiles with `tectonic main.tex`.

## 10. The implementation in Boost.Math, December 2026

The code of Sections 2 to 9 was rewritten for Boost.Math after this paper. The differences are these: there is no double-word arithmetic (it was removed following the review of boostorg/math#1722); the engine is generic on the complex type, so `float`, `double`, `long double` (80-bit or IEEE quadruple) and the complex types of Boost.Multiprecision up to 100 decimal digits are supported; `a` is real or complex with Re a > 0; and a point where no branch reaches the tolerance raises an evaluation error through the policy of the library instead of returning NaN. The tolerance is 0.25 ε^0.6: 1.7e-5 for `float`, 1.0e-10 for `double`, 1.0e-12 for the 80-bit `long double`, 1.5e-21 in quadruple precision, 1.7e-31 with 50 digits and 1.8e-61 with 100. The Hurwitz zeta function is in the library (boostorg/math#1722, merged on 2026-12-17, with the complex `lgamma`, `tgamma` and `digamma`); `lerch_phi` and `lerch_polylog` are in boostorg/math#1748, open, and the numbers below are those of its commit `08f1c7f46`. The header is `lerch_phi.hpp`; it is not the header of Sections 5 to 9.

The selector has nine branches and takes the first whose own estimate is within the tolerance: the defining series for abs(z) < 1; the expansion in ln z near z = 1; a uniform expansion for a ≥ 250; a Mellin–Barnes contour integral (with the contour moved to Re u = N − 1/2 for 15 < abs(s) ≤ 40, and the trapezoidal rule in v, with y = 2 sinh(v), above 64 bits); the inversion formula for abs(z) > 1; the Euler–Maclaurin formula of Navas-Palencia [9] (Proposition 2.1) with an incomplete gamma function; the series stopped where its remainder is bounded, for Re s > 1; Lerch's transformation formula [6, Section 1.11, equation (7)] for Re s < -0.5 (not in `float`); and, last, the expansion in ln z again, without the limits that it has near z = 1, for abs(ln z) < 2π. The branches `hasse_dd` and `vepstas` of this paper are not in it. For a complex a the transformation and the inversion formulas are not used: they work at the arguments exp(∓2πi a), of modulus exp(2π abs(Im a)), where the series of the first diverges and the integrals of the second lose all the digits.

**Real a, against arb** (the 2,500 points are close to the cut, abs(arg z) < 0.05 and abs(z) in [0.8, 6]; the float sample of 3,000 points, seed 2701, was not used to set any limit; the points and the programs are in `scripts/lerch_transcendent/complex_a/real_a`):

| Sample | Type | In the range of the type | Answered | Above the tolerance | Largest error |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 300 points | `double` | 300 | 299 | 0 | 2.7e-12 |
| 300 points | `long double` | 300 | 289 | 0 | 2.7e-14 |
| 3,000 points | `float` | 2,999 | 2,915 | 0 | 1.1e-5 |
| 2,500 near the cut | `float` | 2,500 | 1,748 | 2 | 3.1e-5 |
| 2,500 near the cut | `double` | 2,500 | 2,500 | 0 | 3.7e-11 |
| 2,500 near the cut | `long double` | 2,500 | 2,500 | 0 | 3.0e-13 |
| 6,000, abs(s) ≤ 100, abs(z) ≤ 100, a ≤ 100 | `float` | 4,700 | 3,056 | 1 | 1.9e-5 |
| 6,000, abs(s) ≤ 100, abs(z) ≤ 100, a ≤ 100 | `double` | 6,000 | 5,724 | 1 | 1.2e-10 |
| 6,000, abs(s) ≤ 100, abs(z) ≤ 100, a ≤ 100 | `long double` | 6,000 | 5,709 | 0 | 8.4e-13 |

*Table 7. The Lerch transcendent of Boost.Math, real a, against arb, commit `08f1c7f46`.*

**Complex a, against arb**, on seven samples of 1,500 points (seeds 2327, 5151, 7777, 9999, 4242, 8888 and 1234; abs(s) ≤ 40, Re a in [0.1, 30], abs(Im a) in [0.05, 20], abs(z) in [0.05, 20]; the generator is `scripts/lerch_transcendent/complex_a/gen_points.py`):

| Type | Answered, per sample | Above the tolerance |
| :--- | ---: | ---: |
| `float` | 1,159 to 1,216 of about 1,490 | 0 |
| `double` | 1,423 to 1,445 of 1,500 | 0 |
| `long double` | 1,428 to 1,451 of 1,500 | 0 |

*Table 8. The Lerch transcendent of Boost.Math, complex a, against arb. With the same samples and a real a: 1,286 to 1,344 answered in `float`, 1,476 to 1,498 in `double` and 1,479 to 1,497 in `long double`; two answers of 10,500 are above the tolerance, one in `double` (1.0e-10 against 1.01e-10) and one in `long double` (2.9e-12 against 1.04e-12), both of the contour integral and both also in the first version of the pull request.*

A real a answers and a complex a does not on 425 of 10,500 points in `double`, 393 in `long double`: 247 and 242 of them are points that the inversion formula answers, 84 and 67 the transformation formula, which cannot be used for a complex a for the reason above.

**Multiprecision**, through the public functions, with the tolerance of the type:

| Type | Real a, 260 points | Complex a | Median time of a point | Slowest point |
| :--- | ---: | ---: | ---: | ---: |
| `cpp_complex_quad` | 259 answered | 124 of 125 | 8 ms | 3.6 s |
| `cpp_complex_50` | 260 | 100 of 100 | 36 ms | 5.4 s |
| `cpp_complex_100` | 260 | 63 of 64 | 0.7 s | 33 s |

*Table 9. The Lerch transcendent of Boost.Math with Multiprecision; none above the tolerance. With 400 digits (the limit of the header raised in a copy) 6 points with complex a were answered with errors below 1e-389 in 4 to 273 s; the header keeps its limit of 100 digits.*

For the Hurwitz zeta function the manual of Boost.Math gives the error in units of ε κ, with κ the condition number with respect to s and a, in `double`, on a 64³ grid of Re s in [-13, 30], Im s in [0, 40] and Re a in [0.05, 100] against the same function at 50 digits: for Im a = 0, all points answered, 99.98 % within 4 ε κ, 99.99 % within 10 ε κ and the worst 30.5 ε κ; for Im a = 2, 100 %, 99.2 %, 99.7 % and 350 ε κ.

![The branch that answers lerch_phi of Boost.Math in double over the z plane, with real a above and complex a below](assets/hurwitz_lerch/lerch_phi_boost_map.png)

*Figure 3. The branch that answers the Boost.Math `lerch_phi` in `double` over the z plane (abs(z) from 0.05 to 20, logarithmic, and arg z) for s = 0.5, 20 + 2i, -12 + 4i and 35 + 10i, with a = 2 above and a = 2 + 1.5i below; 14,400 points per panel; grey is refused. With a real a every point is answered; with a complex a, 480 of 14,400 for s = 20 + 2i and 13 for s = -12 + 4i are refused. 2,390 of the points (one in 48) were compared with arb: none is above the tolerance, the worst error being 7.0e-11. The maps of Figure 1 are those of the double-word header.*

**The estimate had to be corrected by measurement.** Where the estimate of a branch was within the tolerance, the error was larger than the estimate: in `float` the contour integral had 39 answers above the tolerance on three samples (16 with a real a, 23 with a complex one), the error being 3 times the estimate in the median and up to 33 times; with a complex a in `double` and `long double` 3 of 4,800 answers that use the shift of a small Re a were above it (up to 2.9 times), and on one more sample (seed 1234) 3 points of `long double`, 1.0 to 1.4 times the tolerance, two of them without the shift, which led to apply the factor to every complex a; and the last expansion in ln z was up to 4 times too low (4 wrong of 1,600 points). The estimate of the contour integral is now multiplied by 16 in `float` and for a complex a, and that of the last expansion by 16; the factors were chosen on two to six samples and checked on others, and with 8 some answers stayed above the tolerance. The cost is coverage: in `float`, 10 to 27 answers of 1,500 with a real a and 69 to 94 with a complex a; in `double` and `long double` with a complex a, 7 answers on seven samples. This is the same defect that Section 4 describes for the double-word code, an estimate that is an empirical one and not a bound, and the same remedy.

**Limits of this implementation.** abs(s) > 40 is refused, and so is abs(s) > 15 unless Re s > 0 and abs(z) ≤ 1.2; the points that a complex a refuses and a real a answers are about 4 % in `double`; more than 100 digits is rejected at compile time; the error estimates are measured on samples and are not bounds. The programs and the points are in `scripts/lerch_transcendent/complex_a` (`gen_points.py`, `v.cpp`, `chk.py`, `map_branches.cpp`, `check_map.py`), and a draft of a proposal for the C++ standard library that uses these results is in `papers/lerch_wg21`.

## References

1. Boost.Math, issue 303, "Wishlist": the item "make further progress on zeta, phi and friends (Lerch phi transcendent, polylog, and more)", https://github.com/boostorg/math/issues/303.
2. F. Johansson, Arb: efficient arbitrary-precision midpoint-radius interval arithmetic, IEEE Transactions on Computers 66 (2017) 1281–1292.
3. F. Johansson, Rigorous high-precision computation of the Hurwitz zeta function and its derivatives, arXiv:1309.2877, 2013; Numerical Algorithms, doi 10.1007/s11075-014-9893-1.
4. T. J. Dekker, A floating-point technique for extending the available precision, Numerische Mathematik 18 (1971) 224–242 (the double-double arithmetic of this paper is built on error-free transformations of this kind).
5. NIST Digital Library of Mathematical Functions, Section 25.14 (the Lerch transcendent) and Section 25.12 (polylogarithms).
6. A. Erdélyi, W. Magnus, F. Oberhettinger and F. G. Tricomi, Higher Transcendental Functions, Volume I, McGraw-Hill, 1953, Section 1.11 (the Lerch transcendent).
7. H. Hasse, Ein Summierungsverfahren für die Riemannsche ζ-Reihe, Mathematische Zeitschrift 32 (1930) 458–464.
8. NIST Digital Library of Mathematical Functions, Section 25.12 (the functional equation of the polylogarithm, used for the inversion formula).
9. G. Navas-Palencia, Numerical methods and arbitrary-precision computation of the Lerch transcendent, arXiv:2302.05928, 2023.
10. M. W. Coffey, An efficient algorithm for the Hurwitz zeta and related functions, Journal of Computational and Applied Mathematics 225 (2009) 338–346, doi 10.1016/j.cam.2008.07.040.
11. L. Vepštas, An efficient algorithm for accelerating the convergence of oscillatory series, useful for computing the polylogarithm and Hurwitz zeta functions, arXiv:math/0702243, 2007; Numerical Algorithms 47 (2008).
12. Boost.Math, pull request 1722, "Add complex Hurwitz zeta and complex gamma functions", merged on 2026-12-17, https://github.com/boostorg/math/pull/1722.
13. Boost.Math, pull request 1748, "Add the Lerch transcendent and the polylogarithm", open, https://github.com/boostorg/math/pull/1748, and issue 1731, https://github.com/boostorg/math/issues/1731.
