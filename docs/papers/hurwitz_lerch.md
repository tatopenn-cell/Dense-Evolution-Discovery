# The Hurwitz zeta function and the Lerch transcendent for complex arguments in generic C++17, with an estimate of their own error

Salvatore Pennacchio, December 2026.

[Download the paper as a PDF](assets/hurwitz_lerch/hurwitz_lerch.pdf). The logbook of the first implementation, in double-double arithmetic, is kept whole on [its own page](hurwitz_lerch_logbook.md).

## Abstract

We describe the Hurwitz zeta function $\zeta(s, a)$, the Lerch transcendent $\Phi(z, s, a)$ and the polylogarithm $\mathrm{Li}_s(z)$ for complex arguments, as they are implemented in Boost.Math: in C++17, header-only, generic on the complex type (`std::complex` of `float`, `double` and `long double`, and the binary complex types of Boost.Multiprecision up to 100 decimal digits), without double-word arithmetic. The Hurwitz function is in the library (merged on 2026-12-17); the Lerch transcendent is in an open pull request. The Hurwitz zeta function is computed by the Euler–Maclaurin formula, with the functional equation and Hermite's integral where its terms cancel. The Lerch transcendent is computed by a selector over nine analytic branches: the defining series, two expansions in $\ln z$, a uniform expansion for a large $a$, a Mellin–Barnes contour integral, an inversion formula, the Euler–Maclaurin formula with an incomplete gamma function, a truncated series and Lerch's transformation formula. Every branch estimates its own relative error, and a point where no estimate reaches the tolerance $0.25\,\varepsilon^{0.6}$ raises an evaluation error through the policy of the library; the estimates are measured and not bounds, and had to be corrected by measurement, by factors up to 16. Against Arb, with a real $a$, the Lerch transcendent answers 99.4 % to 99.9 % of 1,500-point samples in `double` and none of the answers with a complex $a$, on seven samples of 1,500 points in `float`, `double` and `long double`, is above the tolerance; two answers with a real $a$ are (1.0e-10 against 1.01e-10, and 2.9e-12 against 1.04e-12). The price of the refusal rule is coverage, reported as it was measured: with a complex $a$ about 4 % of the points that a real $a$ answers are refused, because the transformation formula cannot be used and the inversion formula loses its digits at arguments of modulus $\exp(2\pi\,|\mathrm{Im}\,a|)$.

## 1. The problem and what exists

The Hurwitz zeta function, the polylogarithm and the Riemann zeta function are special cases of one function, the Lerch transcendent [1]:

$\Phi(z, s, a) = \sum_{k \ge 0} z^k (a + k)^{-s}$, convergent for $|z| < 1$ and continued analytically to the rest of the complex plane,

with $\zeta(s, a) = \Phi(1, s, a)$ for $\mathrm{Re}\, s > 1$ (DLMF 25.14.2) and $\mathrm{Li}_s(z) = z\,\Phi(z, s, 1)$ for $\mathrm{Re}\, s > 1$ and $|z| \le 1$ (DLMF 25.14.3). We take $\mathrm{Re}\, a > 0$ and the branch cut of $\Phi$ on the real half-line $z \ge 1$.

What exists. Arb [3] computes these functions with rigorous error bounds and arbitrary precision, in C; it is the reference of this paper. The library mpmath has `lerchphi` [7], and Mathematica has `LerchPhi` [8]. In the C++ standard, the working draft has the Riemann zeta function of a real argument (`riemann_zeta`, [sf.cmath.riemann.zeta]) and no function of a complex argument among its mathematical special functions [13]. Boost.Math had none of the three functions: the wish list of issue 303 [12] named the Lerch transcendent and the polylogarithm.

What this paper gives is the implementation in Boost.Math and its measured behaviour: the algorithms (Sections 2 and 3), the way that each estimates its own error and what had to be corrected (Section 4), and measurements against Arb on all the supported types (Section 5), with the limits (Section 6). The Hurwitz zeta function is in the library [9]; the Lerch transcendent and the polylogarithm are in an open pull request [10], and the numbers of this paper are those of its commit `08f1c7f46`. A first implementation, in double-double arithmetic, is described in the logbook [14] and in Section 8.

## 2. The Hurwitz zeta function

**The formula.** For $\mathrm{Re}\, a > 0$ the function is computed by the Euler–Maclaurin formula, with $w = a + N$:

$\zeta(s, a) = \sum_{k < N} (a + k)^{-s} + \dfrac{w^{1-s}}{s - 1} + \dfrac{w^{-s}}{2} + \sum_{j=1}^{M} \dfrac{B_{2j}}{(2j)!}\,(s)_{2j-1}\, w^{-s-2j+1} + R$,

with $N$ chosen so that $|w|$ is about $|s|/2 + 4$ and the remainder $R$ bounded by Theorem 1 of Johansson [4]; the implementation does not evaluate that bound at run time. The arithmetic is that of the type $T$ itself, and the complex gamma functions of the same pull request [9] are used where they are needed.

**Where the terms cancel.** For $\mathrm{Re}\, s < 0$ and a small $a$ the terms of the formula cancel. For `float`, `double` and `long double` the function then uses the functional equation of the Riemann zeta function, $\zeta(s) = 2^s \pi^{s-1} \sin(\pi s/2)\, \Gamma(1-s)\, \zeta(1-s)$, with the complex `lgamma`, when $a = 1$, and $\zeta(s, 1/2) = (2^s - 1)\zeta(s)$ when $a = 1/2$. For another $a$ it also evaluates Hermite's integral, $\zeta(s, a) = a^{-s}/2 + a^{1-s}/(s-1) + 2\int_0^\infty \sin(s \arctan(t/a))\,(a^2 + t^2)^{-s/2}/(e^{2\pi t} - 1)\,dt$, with the `exp_sinh` quadrature of Boost along a ray turned towards the saddle point $t = -s/(2\pi)$ and clear of the branch points $t = \pm i a$, and keeps the result whose terms cancel less. The Multiprecision types use the Euler–Maclaurin formula alone, and the function raises an evaluation error where it cancels.

**Domain and the pole.** $\mathrm{Re}\, a > 0$, $|s| \le 400$ and $s \ne 1$; $\zeta(1, a)$ is a pole. The function `hurwitz_zeta_1p(eps, a)` is $\zeta(1 + \varepsilon, a)$ with the offset $\varepsilon$ taken exactly, for $|\varepsilon| < 10^{-16}$, where $1 + \varepsilon$ is not representable; near the pole $\zeta(1 + \varepsilon, a) = 1/\varepsilon - \psi(a) + O(\varepsilon)$.

## 3. The Lerch transcendent and the polylogarithm

### 3.1 The selector

The function chooses between nine branches, in this order, and takes the first whose own estimate of the relative error is within the tolerance. Table 1 lists them. The names are those of the code.

| Branch | What it computes | Region of use |
| :--- | :--- | :--- |
| `direct` | the defining series | $\lvert z\rvert < 1$, up to 5000 terms |
| `erdelyi` | the expansion in $\ln z$ with Hurwitz zeta coefficients [2] | $\lvert z - 1\rvert \le 0.45$ and $\lvert a \ln z\rvert \le 2$ |
| `uniform_ml` | a uniform expansion for a large $a$, with an Euler–Maclaurin correction of its tail | $\lvert a\rvert \ge 250$ and $\lvert s\rvert \le \lvert a\rvert/4$; its accuracy is about 3e-11, so only `float` and `double` |
| `mellin_barnes` | a contour integral (Section 3.2) | $z$ off the cut; $\lvert s\rvert \le 15$, or $15 < \lvert s\rvert \le 40$ with $\mathrm{Re}\, s > 0$ and $\lvert z\rvert \le 1.2$; no limit on $\lvert s\rvert $ above 64 bits of mantissa |
| `inversion` | for $\lvert z\rvert > 1$: for $a = 1$ from $\mathrm{Li}_s(1/z)$ and the Hurwitz zeta function, for another real $a$ two contour integrals with arguments on the unit circle times $\Gamma(1 - s)$ | $\lvert z\rvert > 1$, real $a$ |
| `euler_maclaurin` | the formula of Navas-Palencia [5] with an incomplete gamma function (Section 3.3) | $\lvert z\rvert \le 6$, $\lvert \ln z\rvert < 6.2$, $\lvert s\rvert \le 60$, $0.1 \le \mathrm{Re}\, a \le 30$, $\lvert \mathrm{Im}\, a\rvert \le 30$ |
| `truncated` | the series stopped where its remainder is bounded below the tolerance | $\mathrm{Re}\, s > 1$ |
| `reflection` | Lerch's transformation formula [2] (Section 3.4) | $\mathrm{Re}\, s < -0.5$, real $a \le 100$, not `float` |
| `erdelyi` again | the expansion in $\ln z$, without the limits of its first use | $\lvert \ln z\rvert < 2\pi$ (6.2 in the code) |

*Table 1. The nine branches of the selector, in the order in which they are tried.*

For $|\ln z| < 2\pi$ the expansion in $\ln z$ is $\Phi(z, s, a) = z^{-a}\left[\Gamma(1-s)(-\ln z)^{s-1} + \sum_{k \ge 0} \zeta(s - k, a)\, (\ln z)^k / k!\right]$ [2]. Its first use is limited to a neighbourhood of $z = 1$ because the factor $z^{-a}$ and the coefficients cancel when $|a \ln z|$ is large; the last use is the one that the other branches leave open, and its estimate is multiplied by 16 (Section 4).

### 3.2 The contour integral

For $z$ off the cut and $\mathrm{Re}\, a > 0$,

$\Phi(z, s, a) = -\dfrac{1}{2\pi i}\displaystyle\int_{c - i\infty}^{c + i\infty} (-z)^u\, (a + u)^{-s}\, \dfrac{\pi}{\sin \pi u}\, du$, with $-\min(1, \mathrm{Re}\, a) < c < 0$.

The kernel has a simple pole at every integer $u = k$ with residue $(-1)^k/\pi$: closing the contour to the right for $|z| < 1$ gives the defining series back, and the integral is its analytic continuation for every $z$ off the cut. The device is the one of Hardy's proof of Ramanujan's master theorem [6]. The integrand decays like $\exp(-(\pi - |\arg(-z)|)\,|\mathrm{Im}\, u|)$ and $(a + u)^{-s}$ adds a factor of size $\exp(\mathrm{Im}\, s\,\arg(a + u))$; both enter the cut-off of the contour.

For $15 < |s| \le 40$, $\mathrm{Re}\, s > 0$ and $|z| \le 1.2$ the contour is moved to $c = N - 1/2$ with $N = \min(60, \mathrm{round}(2|s|/3))$ and the residues passed on the way, the terms $z^k (a + k)^{-s}$ for $k < N$, are added. On $\mathrm{Re}\, u = N - 1/2$ the kernel is $\sin(\pi u) = (-1)^{N-1}\cosh(\pi y)$, so that the integrand is evaluated through $\log\cosh(\pi y)$ without overflow. A small $\mathrm{Re}\, a$ ($< 1.5$) is shifted first in `float` and for a complex $a$, $\Phi(z, s, a) = a^{-s} + z\,\Phi(z, s, a + 1)$, because the contour at $c = -\mathrm{Re}\, a/2$ passes close to the singularity of $(a + u)^{-s}$ at $u = -a$.

The quadrature is composite 64-point Gauss–Legendre, and every result is checked against a finer grid, because a fixed number of panels can alias with the oscillation of the integrand without any sign of cancellation. Above 64 bits of mantissa it is the trapezoidal rule in $v$ with $y = 2\sinh v$ the height on the line: the nodes gather next to the poles and spread out on the tails, the step is a power of two so that a halving keeps the values already computed, and the values of a node that do not depend on the arguments ($\sinh$, $\cosh$, $\log\cosh(\pi y)$) are kept per thread and type. The result is accepted when two successive halvings agree within the tolerance. This took the 260 points of the Multiprecision test from 901 s with Gauss panels to 68 s at 50 digits, and from 241 s to 26 s in quadruple precision.

### 3.3 The Euler–Maclaurin formula with an incomplete gamma function

For $|\ln z| < 2\pi$, with $w = a + N$ [5, Proposition 2.1]:

$\Phi(z, s, a) = \sum_{k < N} z^k (a + k)^{-s} + (-\ln z)^{s-1} z^{-a}\, \Gamma(1 - s, -w \ln z) + z^N w^{-s}\left(\dfrac12 + \sum_{k \ge 1} \dfrac{B_{2k}}{(2k)!}\, U(-2k + 1,\, 2 - 2k - s,\, -w \ln z)\, w^{1-2k}\right)$,

with $U$ the confluent hypergeometric function, a terminating polynomial here. The upper incomplete gamma function is computed by the series of the lower function or by Legendre's continued fraction, and near the negative real axis by the series, because the continued fraction converges to the value on another sheet. For a complex $a$ the argument of $-w \ln z$ can pass $\pi$, and the function is taken back to the sheet of the integral by $\Gamma(\alpha, x e^{2\pi i m}) = e^{2\pi i m \alpha}\,\Gamma(\alpha, x) + (1 - e^{2\pi i m \alpha})\,\Gamma(\alpha)$. A result is accepted when the corrections of two numbers of terms agree.

### 3.4 The transformation formula, and why it is not used for a complex a

For $\mathrm{Re}\, s < 0$ and $z = e^{2\pi i x}$ with $0 < x < 1$, Lerch's transformation formula [2, Section 1.11, equation (7)] is

$\Phi(z, s, a) = \dfrac{\Gamma(1-s)}{(2\pi)^{1-s}} \left[ e^{i\pi(1-s)/2 - 2\pi i a x}\, \Phi(e^{-2\pi i a}, 1 - s, x) + e^{-i\pi(1-s)/2 + 2\pi i a (1 - x)}\, \Phi(e^{2\pi i a}, 1 - s, 1 - x) \right]$,

and for a real $a$ the two $\Phi$ on the right are series on the unit circle, convergent because $\mathrm{Re}(1 - s) > 1.5$. The same duality, which sends $a$ to the arguments $e^{-2\pi i a}$ and $e^{2\pi i a}$, is in the inversion formula for $|z| > 1$. For a complex $a$ one of the two arguments has the modulus $\exp(2\pi\,|\mathrm{Im}\, a|)$, above 1: the series diverges for every $\mathrm{Im}\, a \ne 0$, and the integrals of the inversion formula lose the digits of a `double` as $|\mathrm{Im}\, a|$ grows. So with a complex $a$ the transformation formula is not used, the inversion formula answers only points where $|\mathrm{Im}\, a|$ is small, and about 4 % of the points that a real $a$ answers are refused (Section 5.3).

### 3.5 Complex a, types and arithmetic

For a complex $a$ the branches are the series, the two expansions in $\ln z$, the uniform expansion, the contour integral (with the shift of a small $\mathrm{Re}\, a$), the inversion formula (where it answers), the Euler–Maclaurin formula and the truncated series. The engine is a template on the complex type $C$ with $T$ = `C::value_type`: its constants are scaled with $\varepsilon$ of $T$ (those found by measurement for `double`, the others scaled), the quadrature nodes come from `boost::math::quadrature::gauss<T, 64>`, and the mathematical functions are found by argument-dependent lookup, so that `cpp_complex_N` works. The accepted types are `std::complex` of `float`, `double` and `long double` (80-bit or IEEE quadruple) and the binary complex types of Boost.Multiprecision up to 100 digits; the double-double `long double` of PowerPC is excluded. A `float` is evaluated in `float`, and a policy that promotes it evaluates in `double`.

## 4. The estimate of the error

**Hurwitz.** The estimate is computed from the cancellation index $\kappa_c$, the sum of the moduli of the terms over the modulus of the result; above $\sqrt{\varepsilon}$ the function raises an evaluation error.

**Lerch.** Each branch returns a value, an estimate of its relative error and a cancellation index; a value is returned when the estimate is within the tolerance $0.25\,\varepsilon^{0.6}$: 1.7e-5 for `float`, 1.0e-10 for `double`, 1.0e-12 for the 80-bit `long double`, 1.5e-21 in quadruple precision, 1.7e-31 with 50 digits and 1.8e-61 with 100. A point where no branch reaches it raises an evaluation error. The function is not a few-ulp function: 1.0e-10 is about 4.5e5 ulps in `double`.

**The estimates are measured, not proved.** Nothing here proves them: the remainder of the Euler–Maclaurin formula is covered by the bound of Johansson [4], which was checked for the first implementation (logbook [14]) and was not checked again for the parameters of this one, and the rounding of the terms, of the exponentials and of the quadrature is covered by no bound. Where the estimate of a branch was within the tolerance the error was larger than the estimate, and the estimates were corrected by measurement:

- In `float` the contour integral had 39 answers above the tolerance on three samples (16 with a real $a$, 23 with a complex $a$), the error being 3 times the estimate in the median and up to 33 times. The estimate is now multiplied by 16 in `float`.
- With a complex $a$ in `double` and `long double`, 3 of 4,800 answers that use the shift of a small $\mathrm{Re}\, a$ were above the tolerance (up to 2.9 times), and on one more sample 3 points of `long double`, 1.0 to 1.4 times the tolerance, two of them without the shift. The estimate of the contour integral is now multiplied by 16 for every complex $a$.
- The last use of the expansion in $\ln z$ was up to 4 times too low (4 wrong of 1,600 points); its estimate is multiplied by 16.

The factors were chosen on two to six samples and checked on others; with 8 some answers stayed above the tolerance, with 16 none did. The cost is coverage: in `float`, 10 to 27 answers of 1,500 with a real $a$ and 69 to 94 with a complex $a$ are lost; in `double` and `long double` with a complex $a$, 7 answers on seven samples. A margin that was found on samples can fail on another; that is the weakness of the method, and it is the reason why Section 5 reports samples that were not used to choose anything.

## 5. Results

All the values are compared with Arb [3] (python-flint), at 300 to 2,400 bits, with the arguments rounded to `float` so that every type evaluates the same point. A point is "in the range of the type" if the true value is a normal number of that type.

### 5.1 The Hurwitz zeta function

The function was compared with Arb on two samples of 1,500 points (seeds 5851 and 5852, 3,000 points in all; generator `scripts/hurwitz_zeta_boost/gen_points.py`), in six sets of 250 points per sample (three domains, each with a real and with a complex $a$ ($|\mathrm{Im}\, a|$ in [0.05, 10])): *moderate* ($\mathrm{Re}\, s$ in [-5, 10], $\mathrm{Im}\, s$ in [-20, 20], $\mathrm{Re}\, a$ in [0.1, 20]), *negative* ($\mathrm{Re}\, s$ in [-30, 0), $\mathrm{Im}\, s$ in [-40, 40], $\mathrm{Re}\, a$ in [0.05, 50]) and *large* ($\mathrm{Re}\, s$ in [0, 100], $\mathrm{Im}\, s$ in [-100, 100], $\mathrm{Re}\, a$ in [0.1, 100]). The error is the relative error divided by $\varepsilon\,\kappa$, with $\kappa = (|s|\,|\partial_s \zeta| + |a|\,|\partial_a \zeta|)/|\zeta|$ the condition number of the function with respect to $s$ and $a$ (computed with Arb, $\partial_s$ by a central difference at 700 bits), which is the unit used by the library for its own error.

| Type | Domain | Points in the range of the type | Answered | Within 4 εκ | Within 10 εκ | Worst, in εκ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `float` | moderate, real $a$ | 500 | 96.8 % | 100.0 % | 100.0 % | 0.993 |
| `float` | moderate, complex $a$ | 500 | 86.6 % | 100.0 % | 100.0 % | 1.8 |
| `float` | negative $\mathrm{Re}\, s$, real $a$ | 492 | 75.4 % | 99.5 % | 99.5 % | 9.34e+04 |
| `float` | negative $\mathrm{Re}\, s$, complex $a$ | 482 | 54.6 % | 100.0 % | 100.0 % | 1.05 |
| `float` | large $s$, real $a$ | 310 | 29.7 % | 100.0 % | 100.0 % | 0.575 |
| `float` | large $s$, complex $a$ | 261 | 25.7 % | 100.0 % | 100.0 % | 0.664 |
| `double` | moderate, real $a$ | 500 | 100.0 % | 99.8 % | 100.0 % | 8.51 |
| `double` | moderate, complex $a$ | 500 | 98.0 % | 94.5 % | 96.3 % | 119 |
| `double` | negative $\mathrm{Re}\, s$, real $a$ | 500 | 100.0 % | 100.0 % | 100.0 % | 1.52 |
| `double` | negative $\mathrm{Re}\, s$, complex $a$ | 500 | 92.2 % | 88.7 % | 90.9 % | 9.89e+03 |
| `double` | large $s$, real $a$ | 500 | 100.0 % | 100.0 % | 100.0 % | 0.821 |
| `double` | large $s$, complex $a$ | 500 | 99.8 % | 99.4 % | 99.6 % | 78.6 |
| `long double` | moderate, real $a$ | 500 | 100.0 % | 99.8 % | 99.8 % | 14.9 |
| `long double` | moderate, complex $a$ | 500 | 99.0 % | 92.9 % | 94.7 % | 1.43e+05 |
| `long double` | negative $\mathrm{Re}\, s$, real $a$ | 500 | 100.0 % | 100.0 % | 100.0 % | 2.8 |
| `long double` | negative $\mathrm{Re}\, s$, complex $a$ | 500 | 94.4 % | 87.1 % | 88.3 % | 1.81e+05 |
| `long double` | large $s$, real $a$ | 500 | 100.0 % | 100.0 % | 100.0 % | 0.653 |
| `long double` | large $s$, complex $a$ | 500 | 99.8 % | 99.2 % | 99.6 % | 33.9 |

*Table 2. The Hurwitz zeta function of Boost.Math in `float`, `double` and `long double`, against Arb, in units of εκ; only the points whose true value is in the range of the type.*

For `double`, 98.3 % of the 3,000 points are answered, and of the answered 97.2 % are within 4 εκ and 97.9 % within 10 εκ; the worst is 9.89e+03 εκ, at a negative $\mathrm{Re}\, s$ and a complex $a$, which is the weak zone of the function: there 91 % of the answers of `double` and 88 % of those of `long double` are within 10 εκ. For `long double` the same: 98.9 % answered, 96.6 % within 4 εκ and 97.2 % within 10 εκ, the worst 1.81e+05 εκ. With a real $a$ the function is within 4 εκ on 99.8 % to 100 % of the answers of every domain.

For `float` the function answers 67.2 % of the 2,545 points, because it refuses most of the large and of the negative domains, and the answered values are within 4 εκ in 99.88 % of the cases, with **two exceptions that are wrong**. Two answers of the sample (seed 5852) have a relative error of 1, at $\mathrm{Re}\, s$ about -29 with $a = 1.007$ and $a = 4.007$ and a true value of the order of $10^{20}$, and the estimate did not detect it. A targeted sample (seed 5860: $\mathrm{Re}\, s$ in [-36, -20], $\mathrm{Im}\, s$ in [-45, 45], real $a$ in [0.5, 8], 2,000 points in the range of `float`) is answered at 634 points, and 47 of these answers (7 %) have a relative error of about 1, far above the refusal threshold $\sqrt{\varepsilon} = 3.5 \cdot 10^{-4}$; they are at $\mathrm{Re}\, s$ from -35.8 to -21.7, often with $a$ close to an integer. This defect is in the code of the pull request [9]; it was found by this campaign and it is not corrected in this paper.

For the Multiprecision types the unit of εκ is not a fair one: the rule of the function is to raise an evaluation error where the estimate is above $\sqrt{\varepsilon}$, and no answer of the campaign is above it. Table 3 gives the correct digits of the answers.

| Type | Domain | Points | Answered | Correct digits, median | Correct digits, minimum |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `cpp_complex_quad` | moderate | 1000 | 99.8 % | 32.3 | 18.8 |
| `cpp_complex_quad` | negative $\mathrm{Re}\, s$ | 1000 | 68.4 % | 28.4 | 18.2 |
| `cpp_complex_quad` | large $s$ | 1000 | 99.9 % | 31.7 | 26.4 |
| `cpp_complex_50` | moderate | 1000 | 100.0 % | 48.7 | 33.7 |
| `cpp_complex_50` | negative $\mathrm{Re}\, s$ | 1000 | 83.1 % | 41.5 | 26.9 |
| `cpp_complex_50` | large $s$ | 1000 | 100.0 % | 48.2 | 34.5 |
| `cpp_complex_100` | moderate | 1000 | 100.0 % | 98.5 | 81.8 |
| `cpp_complex_100` | negative $\mathrm{Re}\, s$ | 1000 | 100.0 % | 84.5 | 53.6 |
| `cpp_complex_100` | large $s$ | 1000 | 100.0 % | 98.1 | 82.7 |

*Table 3. The Hurwitz zeta function of Boost.Math with Multiprecision, against Arb, in correct digits ($-\log_{10}$ of the relative error); 3,000 points per type. The types have 34 digits (quadruple), 50 and 100.*

With 100 digits the median answer has 98 correct digits in the moderate and in the large domains and 84.5 at a negative $\mathrm{Re}\, s$, where the terms of the Euler–Maclaurin formula cancel; the minimum there is 53.6 digits, the guaranteed one being 49.5 ($= -\log_{10}\sqrt{\varepsilon}$). The same loss is in quadruple precision and with 50 digits, where the function also refuses a part of the points at a negative $\mathrm{Re}\, s$ (68 % and 83 % answered).

### 5.2 The Lerch transcendent, real a

| Sample | Type | In the range of the type | Answered | Above the tolerance | Largest error |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 300 points | `double` | 300 | 299 | 0 | 2.7e-12 |
| 300 points | `long double` | 300 | 289 | 0 | 2.7e-14 |
| 3,000 points | `float` | 2,999 | 2,915 | 0 | 1.1e-5 |
| 2,500 near the cut | `float` | 2,500 | 1,748 | 2 | 3.1e-5 |
| 2,500 near the cut | `double` | 2,500 | 2,500 | 0 | 3.7e-11 |
| 2,500 near the cut | `long double` | 2,500 | 2,500 | 0 | 3.0e-13 |
| 6,000, $\lvert s\rvert \le 100$, $\lvert z\rvert \le 100$, $a \le 100$ | `float` | 4,700 | 3,056 | 1 | 1.9e-5 |
| 6,000, $\lvert s\rvert \le 100$, $\lvert z\rvert \le 100$, $a \le 100$ | `double` | 6,000 | 5,724 | 1 | 1.2e-10 |
| 6,000, $\lvert s\rvert \le 100$, $\lvert z\rvert \le 100$, $a \le 100$ | `long double` | 6,000 | 5,709 | 0 | 8.4e-13 |

*Table 4. The Lerch transcendent, real a, against Arb. The 2,500 points are close to the cut, $|\arg z| < 0.05$ and $|z|$ in [0.8, 6]; the `float` sample of 3,000 points (seed 2701) was not used to set any limit. The points and the programs are in `scripts/lerch_transcendent/complex_a/real_a`.*

### 5.3 The Lerch transcendent, complex a

On seven samples of 1,500 points (seeds 2327, 5151, 7777, 9999, 4242, 8888 and 1234; $|s| \le 40$, $\mathrm{Re}\, a$ in [0.1, 30], $|\mathrm{Im}\, a|$ in [0.05, 20], $|z|$ in [0.05, 20]):

| Type | Answered, per sample, complex $a$ | Above the tolerance | Answered, per sample, real $a$ | Above the tolerance |
| :--- | ---: | ---: | ---: | ---: |
| `float` | 1,159 to 1,216 of about 1,490 | 0 | 1,286 to 1,344 | 0 |
| `double` | 1,423 to 1,445 of 1,500 | 0 | 1,476 to 1,498 | 1 (1.0e-10) |
| `long double` | 1,428 to 1,451 of 1,500 | 0 | 1,479 to 1,497 | 1 (2.9e-12) |

*Table 5. The Lerch transcendent, complex a and, on the same samples, real a. The two points above the tolerance with a real $a$ are of the contour integral, and are 3 % and 3 times above it.*

A real $a$ answers and a complex $a$ does not on 425 of 10,500 points in `double` and 393 in `long double`: 247 and 242 of them are points that the inversion formula answers, 84 and 67 the transformation formula, which cannot be used for a complex $a$ (Section 3.4). In the other direction, 2 and 1 points.

### 5.4 Multiprecision

| Type | Real $a$, 260 points | Complex $a$ | Median time of a point | Slowest point |
| :--- | ---: | ---: | ---: | ---: |
| `cpp_complex_quad` | 259 answered | 124 of 125 | 8 ms | 3.6 s |
| `cpp_complex_50` | 260 | 100 of 100 | 36 ms | 5.4 s |
| `cpp_complex_100` | 260 | 63 of 64 | 0.7 s | 33 s |

*Table 6. The Lerch transcendent with Multiprecision, through the public functions; none above the tolerance. With 400 digits (the limit of the header raised in a copy) 6 points with a complex $a$ were answered with errors below 1e-389 in 4 to 273 s; the header keeps its limit of 100 digits.*

### 5.5 Coverage and the ULPs maps

![The branch that answers lerch_phi in double over the z plane, with real a above and complex a below](assets/hurwitz_lerch/lerch_phi_boost_map.png)

*Figure 1. The branch that answers `lerch_phi` in `double` over the z plane ($|z|$ from 0.05 to 20, logarithmic, and $\arg z$) for $s = 0.5$, $20 + 2i$, $-12 + 4i$ and $35 + 10i$, with $a = 2$ above and $a = 2 + 1.5i$ below; 14,400 points per panel; grey is refused. With a real $a$ every point is answered; with a complex $a$, 480 of 14,400 for $s = 20 + 2i$ and 13 for $s = -12 + 4i$ are refused. 2,390 of the points (one in 48) were compared with Arb: none is above the tolerance, the worst error being 7.0e-11.*

The error in ulps of $|\Phi|$ in `double` was mapped on five slices of the arguments with `boost/math/tools/ulps_heatmap.hpp`, against the same function in `cpp_complex_quad` (so the reference is the same code at a higher precision, which was compared with Arb, and is not independent of it): the $z$ plane at $s = 1.5 + 2i$, $a = 1.5$ (worst error 640 ulps), at $s = -3.2 + i$, $a = 0.7$ (3.0e5 ulps, about 7e-11, under the tolerance), with $a = 1.5 + i$ (7.7e3); the $s$ plane at $z = 0.7 + 0.5i$ (1.1e4); the complex $a$ plane at $z = -1.5 + 0.5i$, $s = 2.5 + i$ (77). All 2,400 pixels of each are defined. The files are in `docs/assets/lerch_transcendent/ulps` and the program in `scripts/lerch_transcendent/complex_a/ulps`.

### 5.6 Time and platforms

Time per point on a CI runner (GCC 15.2, `-O3`, 2.8 GHz), mean over 256 points, in microseconds:

| Domain | `float` | `double` | `long double` |
| :--- | ---: | ---: | ---: |
| $\lvert z\rvert < 0.9$ | 89 | 4.4 | 22 |
| near $z = 1$ | 825 | 775 | 5640 |
| $\lvert z\rvert $ near 1 | 423 | 382 | 3623 |
| $\lvert z\rvert $ in [1.2, 4] | 646 | 512 | 5620 |
| large $a$ | 22 | 18 | 2195 |
| large $s$ | 317 | 14 | 134 |
| polylogarithm | 312 | 175 | 1570 |

*Table 7. The Lerch transcendent, real a, time per point.*

The tests of the pull request (a table of Arb values for the three native types and for the three Multiprecision types, a table of 125 points with a complex $a$, identities, the errors of the policy and regression points) pass with b2 on MSVC 14.5 (C++17 and C++20) and GCC 15 (C++17, C++20 and `gnu++17`), with `-Wall -Wextra -Wshadow=local -Werror` for the compile test, and compile for ARM64 and s390x; the 55 checks of the CI of the pull request were green on its commit `08f1c7f46`.

## 6. Limits

- **No proof of the estimates.** They are empirical, and the factors of Section 4 were found on samples.
- **Coverage.** $|s| > 40$ is refused, and so is $|s| > 15$ unless $\mathrm{Re}\, s > 0$ and $|z| \le 1.2$, where only another branch can answer; with a real $a$, 0.1 % to 0.6 % of the points of the samples with $|s| \le 40$ are refused in `double`, 4.6 % of the wider sample of 6,000 points and about 10 % in `float`; with a complex $a$, about 4 % more.
- **Two answers above the tolerance** with a real $a$ (Table 5), both of the contour integral.
- **Types.** More than 100 digits is rejected at compile time (400 digits was run on 6 points, with a time up to 273 s). The double-double `long double` of PowerPC is not supported. The header requires C++17.
- **The samples** are uniform samples that the author chose, not a survey of the uses of the functions.
- **The reference.** Arb [3] was used at 300 to 2,400 bits, and a point is kept only if its radius is below $2^{-46}$ to $2^{-60}$ of the value; none was dropped in the samples of this paper.
- **Reading.** DLMF 25.14, the pages of mpmath and Mathematica and the C++ draft were read on 2026-12-23. Johansson [4] was read for Theorem 1 and its proof (for the first implementation); Navas-Palencia [5] in its Section 2.2 and Proposition 2.1; Erdélyi et al. [2] and Hardy [6] are cited as the source of the formulas and were not read again for this paper.

## 7. Reproduction

The Hurwitz campaign is in `scripts/hurwitz_zeta_boost` (`gen_points.py`, `hz.cpp`, `hz_check.py`, seeds 5851 and 5852), and the Lerch samples, programs and points are in `scripts/lerch_transcendent/complex_a` (`gen_points.py` with the seeds 2327, 5151, 7777, 9999, 4242, 8888 and 1234, `v.cpp`, `chk.py`, the folder `real_a`, `map_branches.cpp` and `check_map.py` for Figure 1, the folder `ulps` for the maps of ulps). The compiler of the tests was Clang (`zig c++ -O2`) on Windows, and the same code on GCC 15 and MSVC 14.5 in the workflows `lerch-phi-boost.yml` and `lerch-phi-complex-a.yml`. The LaTeX source is in `papers/hurwitz_lerch` and compiles with `tectonic main.tex`; it is built from this page by `build_tex.py`, so that the text is written once.

## 8. The first implementation, in double-double arithmetic

Before this implementation the functions were written in double-double arithmetic (a `double` with a second `double` for the error of the first), with the branches `hasse_dd` and `vepstas` for the polylogarithm, and measured against Arb on blind samples of 4,500 points (Python) and 3,000 and 1,699 points (C++). That implementation is not the one of this paper: it was removed following the review of the Boost.Math pull request [9], which asked for no double-word arithmetic, and the type-generic code replaced it. Its text, the bound on the remainder of the Euler–Maclaurin formula (with a tighter bound derived from Johansson's proof and tested on 593 points), the coverage tables and the defects that the review found are kept whole in the logbook [14]. What the later code kept from it are the Euler–Maclaurin formula for the Hurwitz function, the idea of the cancellation index as the base of the estimate, and the refusal rule.

## References

1. NIST Digital Library of Mathematical Functions, Sections 25.11, 25.12 and 25.14 (Lerch's transcendent), https://dlmf.nist.gov/25.14.
2. A. Erdélyi, W. Magnus, F. Oberhettinger and F. G. Tricomi, Higher Transcendental Functions, Volume I, McGraw-Hill, 1953, Section 1.11 (the Lerch transcendent).
3. F. Johansson, Arb: efficient arbitrary-precision midpoint-radius interval arithmetic, IEEE Transactions on Computers 66 (2017) 1281–1292.
4. F. Johansson, Rigorous high-precision computation of the Hurwitz zeta function and its derivatives, arXiv:1309.2877, 2013; Numerical Algorithms, doi 10.1007/s11075-014-9893-1.
5. G. Navas-Palencia, Numerical methods and arbitrary-precision computation of the Lerch transcendent, arXiv:2302.05928, 2023.
6. G. H. Hardy, Ramanujan: Twelve Lectures on Subjects Suggested by His Life and Work, Cambridge University Press, 1940, chapter XI.
7. mpmath, `lerchphi`, https://mpmath.org/doc/current/functions/zeta.html.
8. Wolfram Language documentation, `LerchPhi`, https://reference.wolfram.com/language/ref/LerchPhi.html.
9. Boost.Math, pull request 1722, "Add complex Hurwitz zeta and complex gamma functions", merged on 2026-12-17, https://github.com/boostorg/math/pull/1722.
10. Boost.Math, pull request 1748, "Add the Lerch transcendent and the polylogarithm", open, https://github.com/boostorg/math/pull/1748.
11. Boost.Math, issue 1731, "Lerch transcendent and polylogarithm", https://github.com/boostorg/math/issues/1731.
12. Boost.Math, issue 303, "Wishlist": the item "make further progress on zeta, phi and friends (Lerch phi transcendent, polylog, and more)", https://github.com/boostorg/math/issues/303.
13. C++ working draft, [sf.cmath], [sf.cmath.riemann.zeta], https://eel.is/c++draft/, read on 2026-12-23.
14. S. Pennacchio, The Hurwitz zeta function and the Lerch transcendent for complex arguments in double-double arithmetic, in C++17, with an estimate of their own error (the logbook of the first implementation), https://tatopenn-cell.github.io/Dense-Evolution-Discovery/papers/hurwitz_lerch_logbook/.
