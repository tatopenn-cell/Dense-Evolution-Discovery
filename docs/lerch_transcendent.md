# The Lerch transcendent Φ(z, s, a) and polylogarithms

The Lerch transcendent Φ(z, s, a) = Σ z^k (a + k)^(-s), the sum over k ≥ 0, contains the Hurwitz zeta function (z = 1), the Riemann zeta function (z = 1, a = 1) and the polylogarithm Li_s(z) = z Φ(z, s, 1). The wish list of Boost.Math ([boostorg/math#303](https://github.com/boostorg/math/issues/303)) has the item "make further progress on zeta, phi and friends (Lerch phi transcendent, polylog, and more)", and the checkout of Boost.Math read for this page has `zeta` for real arguments only, with no Hurwitz zeta, no Lerch transcendent and no polylogarithm. This page shows a method (`lerch_phi`) that chooses between four ways of computing Φ by the regime of (z, s, a) and by a cancellation index, gives an estimate of its own error, and returns NaN where no way is good enough. It never calls a high-precision evaluation of Φ itself.

![For eight choices of s and a over the z plane, which formula answers and the relative error against Arb](assets/lerch_transcendent/lerch_phi_error_map.png)

`lerch_phi` of [boostorg/math#1748](https://github.com/boostorg/math/pull/1748) (commit `446fa955e`), in plain `double`, with no double-word arithmetic: for each s, **which formula answers** and, under it, **the relative error against Arb**, at 6,400 points of the z plane, with real a in the two upper rows and complex a in the two lower ones. Of 51,200 points 50,982 are answered, and none of the answers is above the tolerance of 1.0e-10. The grey areas are refused points.

| s | a | Answered of 6,400 | Above tolerance | Median error | Largest error |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 0.5 | 2 | 6400 | 0 | 4.2e-16 | 1.8e-14 |
| 20 + 2i | 2 | 6400 | 0 | 1.3e-16 | 9.4e-11 |
| -12 + 4i | 2 | 6400 | 0 | 5.0e-15 | 6.9e-11 |
| 35 + 10i | 2 | 6400 | 0 | 2.2e-15 | 2.0e-11 |
| 0.5 | 2 + 1.5i | 6400 | 0 | 4.2e-16 | 1.4e-14 |
| 20 + 2i | 2 + 1.5i | 6187 | 0 | 1.3e-15 | 5.5e-12 |
| -12 + 4i | 2 + 1.5i | 6395 | 0 | 3.9e-15 | 2.2e-11 |
| 35 + 10i | 2 + 1.5i | 6400 | 0 | 5.4e-15 | 8.1e-11 |

The programs are `map_errors.py` and `map_errors.cpp`, the table `map_errors.csv`, in [`scripts/lerch_transcendent/complex_a`](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/tree/main/scripts/lerch_transcendent/complex_a); they need `CXX`, `BOOST_ROOT` and `BOOST_MATH_INCLUDE`. How the method got there is in [How we got here](#how-we-got-here).

On uniform samples against arb at 800 bits (4,523 points with a reference) the method gave **no wrong answer** and no answer with an error above its own estimate. For Φ it answers 43 % to 94 % of the points, and about half of the disc abs(z) ≤ 3 is NaN. For the polylogarithm the inversion formula (Step 5) raises the share of answered points from 49 % to 84 % on the same 1,200 points (Results and Limits).

## Step 1: the series and where it fails

For abs(z) < 1 the definition converges, and for abs(z) ≤ 0.72 it needs a few hundred terms at most. It can still lose digits: for z = -0.52 - 0.16i, s = -18 + 16i, a = 0.68 the terms are large and almost cancel.

```python
from flint import acb, ctx
from lerch_phi import lerch_direct

z, s, a = -0.52 - 0.16j, -18 + 16j, 0.68
ctx.prec = 800
ref = complex(acb(z.real, z.imag).lerch_phi(acb(s.real, s.imag), acb(a)))
v, est, kappa, terms = lerch_direct(z, s, a)
print(abs(v - ref) / abs(ref), kappa, est, terms)
```

```
1.9e-08 2.7e+07 1.8e-06 174
```

The relative error of the direct sum is 1.9e-08 (1.8e-08 on the cloud machine of the tables below: the last digit depends on the math library). The number `kappa` is the cancellation index, the sum of the absolute values of the terms over the absolute value of their sum: 2.7e+07 here, so about 7 digits are lost in the summation, and the rest in the evaluation of the powers.

## Step 2: five ways, one selector

| Branch | Where it is used | What it computes |
| :--- | :--- | :--- |
| `direct` | abs(z) ≤ 0.72 | the series |
| `erdelyi` | abs(z - 1) ≤ 0.45 and abs(a ln z) ≤ 2 | an expansion in ln z with Hurwitz zeta coefficients |
| `hasse_dd` | abs(z / (1 - z)) ≤ 0.72 | Hasse's series in w = -z / (1 - z), in double-double |
| `uniform_ml` | a ≥ 250 and abs(s) ≤ 0.25 a | a uniform expansion for large a |
| `inversion` | a = 1 (the polylogarithm), abs(z) > 1, when no other branch answers | Li_s(z) from Li_s(1/z) and a Hurwitz zeta (Step 5) |

The selector tries the branches whose region contains the point, in this order, and takes the first one whose estimated error is at most `tol` (1e-10). If none is, it returns NaN, and a point on the cut [1, ∞) is NaN too. The selector is not a table of thresholds on s: it is the estimate that decides.

The estimates are (ε = 2.2e-16, `kappa` the cancellation index of the branch, K the number of terms):

```latex
\hat e_{\text{direct}} = \varepsilon \,\kappa\, (4 + |s| \ln(a + K) + K), \qquad
\hat e_{\text{erdelyi}} = \varepsilon \,\kappa\, (4 + K), \qquad
\hat e_{\text{hasse}} = 10^{-27} \kappa + 2\varepsilon ,
```

a constant 3e-11 for `uniform_ml`, and, for the inversion, the cancellation index of the sum of its two terms times ε (6 + 3 abs(s)) plus the estimate of the branch that computed Li_s(1/z). The constants of the first four were chosen after a first run, the one of the inversion before any run (Details).

## Step 3: Hasse's series in double-double

For a point with a large `kappa` in the direct series, such as the point of Step 1, the series of Hasse can be used. With w = -z / (1 - z),

```latex
\Phi(z, s, a) = \frac{1}{1 - z} \sum_{n \ge 0} w^n \sum_{k=0}^{n} (-1)^k \binom{n}{k} (a + k)^{-s} ,
```

and the inner sum is the n-th forward difference of (a + k)^(-s), computed by the recursion on a list of n + 1 values. The differences cancel: the values (a + k)^(-s) must be accurate to many more digits than the result. `hasse_dd` computes them in double-double arithmetic (about 32 digits), with exp, log, sin and cos written for that arithmetic, and no other library:

| Function (200 random points) | Largest relative error against mpmath at 60 digits |
| :--- | :---: |
| exp, argument in [-200, 50] | 1.9e-30 |
| log, argument in [0.05, 400] | 3.8e-31 |
| sin, argument in [-300, 300] (relative to max(abs value, 1e-3)) | 1.9e-28 |
| cos, same | 3.4e-28 |

On the point of Step 1 the double-double branch has `kappa` 3.7e+07 and an error of 0 (the value is the double nearest the reference):

| z | s | a | direct: error, estimate, kappa | `hasse_dd`: error, estimate, kappa | answer |
| :--- | :--- | :--- | :--- | :--- | :--- |
| -0.52-0.16j | -18+16j | 0.68 | 1.8e-08, 1.8e-06, 2.7e+07 | 0.0e+00, 4.4e-16, 3.7e+07 | `hasse_dd` |
| -0.52-0.16j | -18+16j | 3.0 | 1.4e-08, 1.8e-06, 2.7e+07 | 0.0e+00, 4.4e-16, 3.6e+07 | `hasse_dd` |
| 0.5+0.5j | -20+20j | 2.0 | 1.6e-13, 8.9e-12, 9.5e+01 | none | `direct` |
| -0.6+0.1j | -30+5j | 0.3 | 1.5e+06, 1.8e+02, 1.7e+15 | none | `NaN` |
| -1.5+0.4j | 3-2j | 0.8 | none | 0.0e+00, 4.4e-16, 2.3e+02 | `hasse_dd` |
| 0.3+0.2j | 2.5+1j | 1.5 | 4.2e-16, 1.1e-14, 1.0e+00 | 0.0e+00, 4.4e-16, 3.8e+00 | `direct` |

The first two lines are the example of Step 1 (and the same with a = 3). On the third the direct series is accurate (`kappa` 95) and z is outside the region of Hasse's series (abs(z / (1 - z)) is 1), so the answer is the direct one. On the fourth line the direct series has `kappa` 1.7e+15 and an error of 1.5e+06; its estimate is 1.8e+02, above `tol`, and Hasse's series does not converge either, so the selector returns NaN and the answer is not wrong.

## Step 4: the polylogarithm

For a = 1 the function is the polylogarithm, Li_s(z) = z Φ(z, s, 1), and the Hurwitz zeta of `erdelyi` is the Riemann zeta. The function `polylog(s, z)` of the module does this, with the same selector. It was tested against `acb.polylog` of arb at 800 bits, an independent routine.

```python
from lerch_phi import polylog

v, branch, est, kappa, terms = polylog(2.5 + 1j, 0.3 + 0.2j)
print(v, branch)
```

```
(0.323035873425653+0.2130972504831862j) direct
```

The value agrees with the one of arb at 800 bits to a relative 5.6e-16.

## Step 5: the inversion formula, for abs(z) > 1

The branches of Φ stop near abs(z) = 1.4, and half of a disc of radius 3 is NaN. For the polylogarithm the points outside the unit disc come back inside it: for z not on [1, ∞) and the principal branches,

```latex
\mathrm{Li}_s(z) = -(-1)^s\, \mathrm{Li}_s(1/z) + \frac{(2\pi i)^s}{\Gamma(s)}\, \zeta\!\left(1 - s,\ \tfrac12 + \frac{\ln(-z)}{2\pi i}\right) ,
```

with (-1)^s = exp(iπs) and (2πi)^s = exp(s ln(2πi)). The sign of the second term is plus: the form with a minus, which can be found written, fails the check at s = 2 against the known identity Li_2(z) + Li_2(1/z) = -π²/6 - ln²(-z)/2, where both sides agree to 1e-15 with the plus sign. The first term is computed with the branches above (abs(1/z) < 1). The second term needs a Hurwitz zeta whose second argument is complex, which is not in the checkout of Boost.Math and which the module takes from arb (python-flint) at 250 bits: this is the part to write in C++.

```python
from lerch_phi import polylog

v, branch, est, kappa, terms = polylog(2.5 + 1j, 2.0 + 1.0j)
print(v, branch)
```

```
(2.726492779592054+2.7013303671116273j) inversion
```

The value agrees with the one of arb at 800 bits to a relative 7.8e-16; Li_s(1/z) comes from the branch of Φ chosen for abs(1/z) = 0.45.

The two terms of the formula can nearly cancel; the selector estimates the cancellation index of their sum, and returns NaN when the estimate is above `tol`.

## Results

Python version against arb at 800 bits, with z = r exp(i θ), r uniform in [0, 3], θ uniform, 400 points for every seed. The seeds are 7301, 7302 and 7303 for Moderate, Large s and Large a, and 9101, 9102 and 9103 for the two polylog lines. A point is wrong when the value is not NaN and the relative error is above 1e-10; "above the estimate" counts the answered points whose error is above the estimate of the branch.

- Moderate: Re s in [-5, 15], Im s in [-5, 5], a log-uniform in [0.1, 50].
- Large s: Re s in [-20, 40], Im s in [-20, 20], a log-uniform in [0.1, 50].
- Large a: a uniform in [250, 500], Re s in [-5, 100], Im s in [-5, 5]. 277 of the 1,200 points were dropped because arb at 800 bits did not give 60 bits of accuracy, so the table has 923.
- Polylog: a = 1, s as in Moderate, the reference is `acb.polylog`; with the inversion formula of Step 5. The inversion was calibrated on the seeds 8101 to 8103 (84.2 % answered, 0 wrong, the error never above 0.54 of the estimate, so no constant was changed) and the seeds above were not used before.
- Polylog without inversion: the same 1,200 points with the branches of Φ only.

| Domain | Points | Answered | NaN | NaN rejected by the estimate | Wrong | Above the estimate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Moderate | 1200 | 593 (49.4 %) | 607 | 0 | **0** | **0** |
| Large s | 1200 | 513 (42.8 %) | 687 | 5 | **0** | **0** |
| Large a | 923 | 867 (93.9 %) | 56 | 0 | **0** | **0** |
| Polylog, with inversion | 1200 | 1006 (83.8 %) | 194 | 106 | **0** | **0** |
| Polylog, without inversion | 1200 | 589 (49.1 %) | 611 | 0 | **0** | **0** |

| Domain | Branch | Points | Largest error | Median error | Above 1e-13 | Above 1e-10 | Largest error / estimate |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Moderate | `direct` | 304 | 2.2e-13 | 5.6e-16 | 2 | 0 | 0.19 |
| Moderate | `erdelyi` | 27 | 4.9e-16 | 2.0e-16 | 0 | 0 | 0.10 |
| Moderate | `hasse_dd` | 262 | 1.9e-16 | 0.0e+00 | 0 | 0 | 0.43 |
| Large s | `direct` | 262 | 2.2e-12 | 1.4e-15 | 7 | 0 | 0.22 |
| Large s | `erdelyi` | 27 | 3.3e-15 | 3.2e-16 | 0 | 0 | 0.69 |
| Large s | `hasse_dd` | 224 | 1.7e-16 | 0.0e+00 | 0 | 0 | 0.38 |
| Large a | `direct` | 287 | 1.1e-13 | 1.1e-14 | 1 | 0 | 0.49 |
| Large a | `hasse_dd` | 150 | 0.0e+00 | 0.0e+00 | 0 | 0 | 0.00 |
| Large a | `uniform_ml` | 430 | 2.1e-11 | 9.3e-13 | 391 | 0 | 0.71 |
| Polylog, with inversion | `direct` | 314 | 1.4e-13 | 1.7e-16 | 1 | 0 | 0.06 |
| Polylog, with inversion | `erdelyi` | 35 | 3.6e-15 | 1.7e-16 | 0 | 0 | 0.37 |
| Polylog, with inversion | `hasse_dd` | 240 | 2.9e-16 | 4.5e-17 | 0 | 0 | 0.65 |
| Polylog, with inversion | `inversion` | 417 | 9.0e-12 | 1.9e-15 | 54 | 0 | 0.55 |
| Polylog, without inversion | `direct` | 314 | 1.4e-13 | 1.7e-16 | 1 | 0 | 0.06 |
| Polylog, without inversion | `erdelyi` | 35 | 3.6e-15 | 1.7e-16 | 0 | 0 | 0.37 |
| Polylog, without inversion | `hasse_dd` | 240 | 2.9e-16 | 4.5e-17 | 0 | 0 | 0.65 |

The cancellation index decides which branch answers. The next figure has, for every answered point, the `kappa` of the branch that answered and its error: the direct series answers only with `kappa` up to 3.6e+03 and has errors up to 2.2e-12, the double-double Hasse series answers with `kappa` up to 4.3e+15 and has errors of 2.9e-16 at most, and the inversion answers with `kappa` up to 6.8e+03 and has errors up to 9.0e-12.

![Relative error against the cancellation index of the branch that answered, for the domains of the table together](assets/lerch_transcendent/kappa_error.png)

The coverage depends on abs(z). Φ is the Moderate and Large s domains together (a < 250); the polylogarithm is the same 1,200 points with and without the inversion:

| abs(z) | Points | Φ, a < 250 | Li_s, with inversion | Li_s, without inversion |
| :--- | ---: | ---: | ---: | ---: |
| [0, 0.72) | 593 (Φ), 315 (Li) | 99.2 % | 100.0 % | 100.0 % |
| [0.72, 1) | 256 (Φ), 122 (Li) | 62.9 % | 70.5 % | 70.5 % |
| [1, 1.5) | 376 (Φ), 211 (Li) | 45.5 % | 69.7 % | 54.0 % |
| [1.5, 2) | 382 (Φ), 159 (Li) | 30.9 % | 83.0 % | 29.6 % |
| [2, 3] | 793 (Φ), 393 (Li) | 8.6 % | 83.0 % | 6.9 % |

## How we got here

The earlier maps of this work, from the first C++ version to the plain-double selector.

![The branch chosen by the C++ lerch_phi for Li_s(z), s = 2.5 + i, with the branch vepstas, and the relative error against arb at 800 bits](assets/lerch_transcendent/polylog_map_cpp_vepstas.png)

*The branch chosen by the C++ version of `lerch_phi` for Li_s(z), s = 2.5 + i, on a grid of 61 × 61 points of [-2.5, 2.5]² (left), and the relative error against arb at 800 bits (right). The branch `vepstas` (cyan) fills the two wedges beside the disc around z = 1 that are NaN in the map of the Python version below: 3,588 of the 3,721 points are answered (96.4 %, against 92.1 % without it), the largest error is 5.4e-13, and the points that remain NaN are around z = 1 and on the cut [1, ∞). Only a = 1 and this one value of s are on the map. How it was reached is below: the map of the Python version (the next figure), then the branch `vepstas` (section "The branch `vepstas` of the polylogarithm (C++)"). The thin olive band against the cut (`euler_maclaurin`) is the later branch of the same name: with it, 3,681 of 3,721 points are answered (98.9 %), the largest error against arb is 1.29e-14.*

The map of the Python version, for Φ(z, 2.5 + i, 1.5) and for Li_s(z), before the branch `vepstas`:

![The branch chosen by lerch_phi in the z plane for Φ(z, 2.5 + i, 1.5) and for Li_s(z), s = 2.5 + i, and the relative error against arb at 800 bits; the grey area is NaN](assets/lerch_transcendent/region_map.png)

*The map is made with the Python version. The grey wedges beside the disc around z = 1 in the polylogarithm row are the ones that the branch `vepstas` answers in C++ (the first map of this section); the branch is described in the section [The branch `vepstas` of the polylogarithm (C++)](#the-branch-vepstas-of-the-polylogarithm-c).*

**The plain-double selector (17 December 2026).** the selector then came to exist in plain `double`, with no double-word arithmetic anywhere. Three branches above (`hasse_dd`, `vepstas`, `euler_maclaurin`) depend on double-word arithmetic, which Boost.Math has since removed ([boostorg/math#1722](https://github.com/boostorg/math/pull/1722)); `scripts/lerch_transcendent/lerch_phi_native.hpp` replaces them with `mellin_barnes` (a contour integral), the series `direct` extended to every abs(z) < 1, the inversion formula for a ≠ 1, and the native complex `hurwitz_zeta` and `complex_gamma.hpp` of that pull request. It also takes a complex `a`.

![Branch chosen by the double-word selector with all its branches, euler_maclaurin included (left), and by the plain-double selector (right) on two slices of the near-abs(z)=1 grid, a = 1, s = 0.5 (top) and s = 20 + 2i (bottom, where the lever acts): grey is NaN](assets/lerch_transcendent/lerch_phi_native_near_one.png)

*On the full 18,648-point grid behind this slice (`a` in {0.3, 1, 5, 50}, 6 fixed `s`, `abs(z)` in [0.80, 1.20], `arg(z)` in [-180°, 180°]) the double-word selector with all its branches, `euler_maclaurin` included, answers 18,384 points and leaves 264 NaN, all on the cut z ≥ 1. The plain-double selector answers the same 18,384 points (98.6 %) and refuses the same 264. Every one of its answers was checked against Arb at 300 bits: 0 above 1e-10, worst 5.6e-13; the two selectors agree to 1.7e-11 where both answer. An earlier version of this note compared with a double-word selector that did not yet have `euler_maclaurin` (12,033 answered, 6,615 NaN, as the grid was first mapped); that is not the selector with all its branches, which answers 18,384, and the distance between the two on this grid is no point, not 6,615. The plain-double selector reached 18,384 in four steps: 17,128 points (91.8 %) without the lever on the contour that lets `mellin_barnes` reach 15 < abs(s) ≤ 40, 17,472 (93.7 %) with it for abs(z) ≤ 1.05, 18,368 (98.5 %) with it up to abs(z) ≤ 1.2, and 18,384 with the limit 1.2 plus 8 ε (16 points at abs(z) = 1.2 exactly, whose computed modulus is a last digit above 1.2, were still refused); the limit 1.2 was tried on 300 blind points and on the whole grid (0 above 1e-10 in all). On the 4,523 points of the benchmark samples below (not blind for this selector: several of its fixes were chosen after seeing which of those points failed) it answers 4,044 (89.4 %) and gets 1 wrong (error 1.1e-10, at abs(s) = 12.5 in the run of Kaggle, just past the range its contour branch was calibrated on; on a local build the point is another one, 1.11e-10). For a complex `a`, now in five of its six branches: about 800 points against Arb, 0 wrong above 1e-10. The header is generic on the type since 18 December: `float`, `double` and an x87 `long double` on 360 points each, none above the tolerance, and `cpp_complex_50` and `cpp_complex_100` on small samples, none above either (section [The engine on other types](#the-engine-on-other-types-float-long-double-cpp_complex_50-and-cpp_complex_100)). Everything, including what was found wrong along the way, is in [the plain-double selector](#the-plain-double-selector-lerch_phi_nativehpp) under Details.*

## Details

### Limits

- **About half of the disc abs(z) ≤ 3 is NaN for Φ, and 16 % for the polylogarithm.** The branches of Φ cover abs(z) ≤ 0.72, a lens on the left (abs(z / (1 - z)) ≤ 0.72), a disc around 1 and, for large a, the uniform expansion. For abs(z) ≥ 2 only 8 % of the points of Φ are answered. The inversion formula exists here only for a = 1; for another a no inversion or functional equation was verified, and the points with abs(z) > 1 stay NaN (in the double-word selector; the plain-double one has that inversion, see below). For the polylogarithm 106 of the 194 NaN points are rejected by the estimate of the inversion (the two terms cancel) and 88 are in no region, mostly near the unit circle.
- **The Python version uses arb for two branches; the C++17 version does not.** In `lerch_phi.py` the coefficients of `erdelyi` and `inversion` (Hurwitz zeta with a complex second argument, gamma, digamma) are python-flint at 250 bits, converted to double. In `lerch_phi.hpp` they are the C++ Hurwitz zeta of [the Hurwitz page](hurwitz_zeta.md) and a complex gamma function in double-double (the Stirling series after a shift to Re ≥ 20, and the reflection formula); see "The C++17 version" below. The reference of the tests is arb at 800 bits.
- **`uniform_ml` is not accurate to machine precision.** On 430 points the median error is 9.4e-13 and the largest is 2.1e-11, with 391 points above 1e-13. Its estimate is a constant. The expansion is, in structure, the uniform asymptotic expansion of Proposition 2.3 of Navas-Palencia (arXiv:2302.05928, 2023): the saddle point s/a, r = z/(e^(s/a) - z), the polynomials P_k(s) and the Eulerian polynomials A_k(e^(s/a)/z), which that paper evaluates through a Mittag-Leffler decomposition (the `ml` of the name). That paper was read, in its Section 2.2, after the code was written; the code was checked against arb and not term by term against the paper. That the limit of 2e-11 comes from truncating the Mittag-Leffler sum at 80 poles is a guess and was not tested.
- **The estimates are not bounds.** They held on every answered point of the blind samples, and an estimate above 1 means "do not trust" (Step 3, fourth line); they are fitted to the sampled domains. The constants of `erdelyi`, `hasse_dd` and `uniform_ml` were changed after a first run on the seeds 6201 to 6203, where the error was above the estimate on 3, 12, 8 and 3 points (the worst ratio, 10.2, was `erdelyi`); the seeds above are the second run, and the first seeds are not blind any more.
- **A real and positive (double-word version).** `lerch_phi.hpp` and `lerch_phi.py` take `a` real and positive. The plain-double selector takes a complex `a` with Re(a) > 0 through `direct`, `erdelyi` and `mellin_barnes`, and answers abs(z) > 1 through `mellin_barnes` and the inversion formulas; see [the plain-double selector](#the-plain-double-selector-lerch_phi_nativehpp).
- **Tolerance.** The target is a relative error of 1e-10 on the answered points; 99.6 % of them are within 1e-13 (the answers of `uniform_ml` excepted).
- **No proof.** The four samples show that the method works on these points. The formulas of the branches (Hasse's series, the expansion of Erdélyi in ln z, the uniform expansion) were checked against arb only; the papers they come from were not read for this page.
- **The Python version is slow.** About 0.02 to 0.05 s per point for the double-double branch; the C++17 version takes 0.04 to 0.24 ms per point on the same kind of points. The C++ version has `double` and `float` results only.
- **Reference.** 277 points of the Large a domain were dropped because the reference was not accurate enough; the polylog domain has no dropped point.
- **The inversion for a ≠ 1.** The functional equation of Φ for abs(z) > 1 and any a > 0, which for a = 1 is the branch `inversion`, was checked against Arb on 40 points (`scripts/lerch_transcendent/lerch_inversion_check.py`, seed 7001): 39 answered, the largest relative error is 2.0e-11 at a cancellation index of 6.4e4. It is a check of the formula and not a branch: the two Lerch transcendents that it needs are on abs(z) = 1 and have a complex second argument, Arb computes them there, and our selector answers none of them (0 of 80 on the same points; it takes a real `a`), so for a ≠ 1 the points with abs(z) > 1 stay NaN in the double-word selector. The plain-double selector has it as a branch, `inversion_general`, with `mellin_barnes` computing those two transcendents on abs(z) = 1; see [the plain-double selector](#the-plain-double-selector-lerch_phi_nativehpp).

### The C++17 version

`lerch_phi.hpp` ([scripts/lerch_transcendent](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/tree/main/scripts/lerch_transcendent)) is the same selector and the same five branches in C++17, on top of `hurwitz_zeta.hpp`, with no arb and no other library: `lerch_phi(z, s, a)` and `polylog(s, z)` for `float` and `double`, with the policies of Boost.Math (NaN as an evaluation error), and `lerch_phi_with_estimate` and `polylog_with_estimate`, which also return the estimated error, the cancellation index and the name of the branch. Same rule as the Hurwitz header: never `-ffast-math`.

Blind test against arb at 800 bits on points that no constant was fitted to (seeds 9301, 9302 and 9303, 150 points each, the domains of the table above; points where arb gave less than 60 bits dropped, 1,699 points in all), with `g++ -O2`, `g++ -O3 -march=native -ffp-contract=fast` and `clang++ -O2 -ffp-contract=off`, all with `-Wall -Wextra -Werror`; the three runs have the same counts:

| Domain | Points | Answered | NaN | Wrong | Above the estimate | Time per point |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Moderate | 450 | 189 (42.0 %) | 261 | **0** | **0** | 0.1 ms |
| Large s | 450 | 182 (40.4 %) | 268 | **0** | **0** | 0.1 ms |
| Large a | 349 | 325 (93.1 %) | 24 | **0** | **0** | 0.02 ms |
| Polylog, with inversion | 450 | 363 (80.7 %) | 87 | **0** | **0** | 0.2 ms |

| Domain | Branch | Points | Largest error | Median error |
| :--- | :--- | ---: | ---: | ---: |
| Moderate | `direct` | 106 | 1.1e-14 | 5.0e-16 |
| Moderate | `erdelyi` | 2 | 1.6e-16 | 1.6e-16 |
| Moderate | `hasse_dd` | 81 | 1.3e-16 | 0 |
| Large s | `direct` | 92 | 4.9e-13 | 1.8e-15 |
| Large s | `erdelyi` | 5 | 8.3e-15 | 1.9e-16 |
| Large s | `hasse_dd` | 85 | 1.4e-16 | 0 |
| Large a | `direct` | 103 | 9.0e-14 | 1.1e-14 |
| Large a | `hasse_dd` | 53 | 0 | 0 |
| Large a | `uniform_ml` | 169 | 9.0e-14 | 5.8e-15 |
| Polylog | `direct` | 106 | 2.8e-13 | 2.5e-16 |
| Polylog | `erdelyi` | 7 | 4.3e-16 | 2.7e-16 |
| Polylog | `hasse_dd` | 77 | 2.2e-16 | 7.3e-17 |
| Polylog | `inversion` | 173 | 4.3e-12 | 1.9e-15 |

The share of answered points is the same as in the Python tables (42 %, 40 %, 93 % and 81 % against 49 %, 43 %, 94 % and 84 %; the seeds are different, and the polylog domain has 450 points here against 1,200). The branch `erdelyi` answers only 14 points of 1,699 because its region is small, so the gamma and Hurwitz coefficients of that branch are tested by 14 points; the inversion, which uses the same gamma and a Hurwitz zeta of complex argument, by 173. The largest errors are those of the Python version (inversion 4.3e-12 against 9.0e-12). After the Hurwitz header was moved to the arithmetic of `compensated_arithmetic.hpp` of Boost.Math (the sloppy double-word operations, in place of its own copy), the same 1,699 points were run again with the same three compilers: the counts and the largest errors of every branch are the same as above. The points and the error of each point (of the first run) are in `cpp_lerch_blind_points_9301-9303.csv`. The remainder of the Euler–Maclaurin formula of the Hurwitz zeta function, evaluated at the number of terms that the code used, is below 3e-23 of the value with the bound of Johansson (arXiv:1309.2877, Theorem 1) for the moderate, large-s, near-pole and real-a points, and for the points with large abs(a) the bound of the paper is crude (above 1.2e-16 for 3 of 117 points); a tighter bound that follows from its proof for complex a is below 3e-21 of the value on all five domains, except 7 of 593 points where the theorems do not apply and the remainder was measured (the paper [Hurwitz and Lerch](papers/hurwitz_lerch.md), Section 4).

### The branch `vepstas` of the polylogarithm (C++)

The polylogarithm has a sixth branch in C++, `vepstas`: the Borwein-type formula of Vepštas (arXiv:math/0702243, formula 5.1), Li_s(z) = Σ_{k=1}^{n} z^k k^(-s) + (1 - z)^(-n) Σ_{k=n+1}^{2n} z^k k^(-s) Σ_{j=0}^{2n-k} C(n, j) (-z)^j, valid for abs(z²/(z - 1)) < 4. The binomial coefficients cost about n bits, so it is computed in double-word arithmetic (106 bits), with n from 10 to 85. It is tried only when the other branches have failed, so no answer that existed before changes. A value is accepted when the values for n and n + 5 agree to 1e-12, and the estimate is 1e-27 κ + 1.2e-16 plus that difference. The constant 1e-27 comes from the points of the seeds 9401 to 9403 (the largest error over κ was 2.6e-28, at κ = 1.8e15; with the first constant, 2e-29, one point of those had an error 6.8 times its estimate) and was then tested on the seeds 9501 to 9503, which no constant was fitted to.

Polylogarithm domain, 450 points per set, against arb at 800 bits, `g++ -O2`:

| Seeds | Answered before | Answered with `vepstas` | NaN | Wrong | Above the estimate | Points of `vepstas` | Largest error of `vepstas` | Time per point |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9301-9303 (where it was written) | 363 (80.7 %) | 411 (91.3 %) | 39 | **0** | **0** | 48 | 6.0e-14 | 0.21 ms |
| 9401-9403 (where the constant was set) | 375 (83.3 %) | 424 (94.2 %) | 26 | **0** | **0** | 49 | 4.6e-13 | 0.19 ms |
| 9501-9503 (blind) | 369 (82.0 %) | 414 (92.0 %) | 36 | **0** | **0** | 45 | 1.1e-13 | 0.23 ms |

The map of this section is the first one of [How we got here](#how-we-got-here). On the grid of 61 × 61 points of the figure (z in [-2.5, 2.5]², s = 2.5 + i) the branch `vepstas` (cyan) fills the two wedges on both sides of the disc around z = 1 that were grey before: 3,588 of 3,721 points are answered (96.4 %, against 92.1 % without it), with a largest error of 5.4e-13 against arb. The 133 points that remain NaN are around z = 1 and on the cut [1, ∞). Only a = 1 and one value of s are on the map. (The figure as it now stands also has the branch `euler_maclaurin`, described further down the page, closing a thin band of what was NaN here: 3,681 of 3,721 answered, 98.9 %.)

The "Answered before" column is the number answered minus the points of `vepstas`, because the branch is tried only when the others have failed; the Polylog line of the table of seeds 9301 to 9303 above (363 of 450) is without this branch. The code, the points and the grid are in `scripts/lerch_transcendent/` (`lerch_phi.hpp`, `cpp_lerch_blind_points_with_vepstas.csv` (9301 to 9303), `polylog_points_9401.csv`, `polylog_points_9501.csv`, `cpp_lerch_map.cpp`, `map_plot.py`).

### The branch `euler_maclaurin` in C++: the region around abs(z) = 1

A seventh branch, tried last and for every a, closes the region around abs(z) = 1 that the six branches above leave NaN once abs(a ln z) or abs(z - 1) grow past their own regions: the Euler-Maclaurin formula of Navas-Palencia (arXiv:2302.05928, Proposition 2.1),

Φ(z, s, a) = S + I + T, proved for abs(log z) < 2π but tried here only for abs(z) in [0.8, 1.2] (any angle) - the reason for that narrower guard is below - with

- S = Σ_{k=0}^{N-1} z^k (a + k)^(-s), the direct sum of the first N terms;
- I = (-log z)^(s-1) z^(-a) Γ(1-s, W), W = -(a + N) log z, the integral term, with the complex upper incomplete gamma function;
- T = z^N (a + N)^(-s) ( 1/2 + Σ_{k=1}^{M} B_{2k}/(2k)! U(-2k+1, 2-2k-s, W) (a + N)^(-(2k-1)) ), the correction sum, with U(a, b, x) the confluent hypergeometric function of the second kind.

Two pieces of it are not ordinary library calls. U(-n, b, x), with a negative integer first parameter, is a terminating polynomial of degree n (DLMF 13.2.9), built the same way as the binomial coefficients of the branch `vepstas` above, with no factorial of n formed. B_{2k}/(2k)! is taken as (-1)^(k+1) 2 ζ(2k) / (2π)^(2k) from the Riemann zeta function of [the Hurwitz page](hurwitz_zeta.md) (`hz_regular`), rather than forming B_{2k} and (2k)! on their own, which overflow a double well before the k this branch reaches. The complex upper incomplete gamma Γ(a, x) is the series for the lower incomplete gamma (subtracted from Γ(a)) when abs(x) is not well past abs(a), and Legendre's continued fraction (the modified Lentz algorithm) otherwise - compared by modulus, not by the real parts alone, which misjudges a few points where x has a large imaginary part. Everything is in double-word arithmetic.

N and M are grown together, not chosen once: for N in (10, 20, 30, 40), M grows term by term, tracking the cancellation index κ over every term formed so far (S, I and the T terms); a term is accepted once it and the one before it both bring the estimate ε_dw κ + (last term)/(running sum) under the tolerance. If ε_dw κ alone is already past the tolerance, no M can help - Navas-Palencia's own Section 4 notes this failure mode of the formula ("performance deterioration... due to catastrophic cancellation") - and the next N is tried instead. A point where every N fails is refused (NaN), not answered with a false estimate; this is what caught a point where the naive rule (looking only at the size of the last term, without κ) accepted a wrong answer off by 5.4e-6 during the design of this branch.

On a grid of abs(z) in [0.80, 1.20] (21 steps), every 10° of angle (37 steps), a in {0.3, 1, 5, 50} and 6 values of s (18,648 points, `scripts/lerch_transcendent/lerch_near_one_map.cpp`), against arb:

| Branch | Points |
| :--- | ---: |
| `hasse_dd` | 9,647 |
| `euler_maclaurin` | 6,105 |
| `inversion` | 913 |
| `erdelyi` | 870 |
| `vepstas` | 849 |
| NaN | 264 |

Before this branch (but with `inversion` and `vepstas` already reaching the general selector for a = 1, not only the polylogarithm) the NaN count on this grid was 6,615; before that, 8,131. The 264 points still NaN are, every one of them, on the cut [1, ∞) (z real, abs(z) ≥ 1), where Φ is not defined - coverage is complete everywhere on this grid that the function exists. The 6,105 points this branch newly answers are within 1.73e-11 of arb, none above 1e-10 (`scripts/lerch_transcendent/check_euler_maclaurin.py`, `map_near_one_full.txt`).

**Why the branch is restricted to abs(z) in [0.8, 1.2].** The formula is proved for abs(log z) < 2π, a much wider region, and the branch first tried that wider guard. Rerunning the Moderate domain of the Results section (abs(z) up to 3, any angle) with it found the branch answering 252 of 450 points, 27 of them above 1e-10 - one off by a factor of 1.7e5, with the estimate confidently reporting 1.6e-12. The cause was chased into the complex upper incomplete gamma (a slow-converging case of Legendre's continued fraction can report a stable-looking but wrong value in double-word before 300 iterations), but fixing that did not fix the Moderate domain: 22 of 146 points sampled were still wrong afterwards, so the cancellation-index check of the branch as a whole does not bound the true error once abs(z) leaves the region actually measured, for a reason not yet found. The guard was narrowed to abs(z) in [0.8, 1.2] - with a 1e-9 margin at the edges, where abs(z) computed back from `std::polar` can miss the boundary by a rounding error and wrongly refuse a point of the grid above. With the narrower guard, the Moderate domain (450 points) has 0 wrong and 0 above its own estimate (33 points answered by this branch, largest error 1.5e-13), and the 18,648-point grid above is unchanged (every one of its points has abs(z) in [0.8, 1.2] already).

### The branch `uniform_ml` in C++: the tail of its sum

The branch `uniform_ml` in C++ was not accurate to machine precision (largest error 1.9e-11, median 9.3e-13 on the seeds 9301 to 9303). The source was found by computing the same algorithm in mpmath (`uniform_ml_truncation_check.py`): the error is the tail of the Mittag-Leffler sum over j, cut at j = 80, which goes as j^(-k-1) and is the largest for k = 2; it falls by 1,000 for every factor 10 in the cut (4.4e-14, 4.5e-17, 3.9e-20 for j = 80, 800 and 8000 on one point) while stopping the sum over k at 1e-17 or running it to k = 40 changes nothing. The tail is now closed with the Euler–Maclaurin formula (three correction terms, formulas in the comment of `lp_eulerian_scaled_ml`; `uniform_ml_tail_em.py`: 1e-20 against `lerchphi` at 40 digits with the sum cut at j = 20), so the sum has four times fewer terms. In C++ against arb, Large a, three sets of seeds (150 points per seed; the first is the one of the table above):

| Seeds | Points of `uniform_ml` | Largest error | Median error | Wrong | Above the estimate | Time per point (domain) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 9301-9303 | 169 | 9.0e-14 | 5.8e-15 | **0** | **0** | 0.02 ms |
| 9401-9403 | 152 | 5.3e-14 | 6.8e-15 | **0** | **0** | 0.01 ms |
| 9501-9503 | 155 | 6.1e-14 | 5.6e-15 | **0** | **0** | 0.01 ms |

The error is now that of the double-precision products of the terms, the same size as that of the `direct` branch (median 1e-14). The estimate of the branch is still the constant 3e-11, which is 300 times the largest error seen; it has not been lowered, because the selector compares estimates and lowering it moves points between branches. Not in the tables above: the rows for `uniform_ml` of the table of Python and of the table of branches (1.9e-11) are those measured before this change. The points are in `scripts/lerch_transcendent/large_a_points_9301.csv`, `_9401.csv` and `_9501.csv`.

### A candidate branch in plain double: `mellin_barnes`, for z off the branch cut (z real, >= 1)

Wired, since 17 December 2026, into the plain-double selector (next section) - first written as a standalone, checked prototype (`scripts/lerch_transcendent/lerch_mellin_barnes.hpp` and `.py`), written after Boost.Math removed its double-word arithmetic (boostorg/math#1722) and the branches `hasse_dd`, `vepstas` and `euler_maclaurin` above, which all depend on it, would need the same kind of rework before a Boost.Math follow-up.

Written and tuned for the corona `abs(z)` in `[0.72, 0.99]` (where `direct` needs too many terms and Hasse's series has not yet taken over); the formula itself does not need `abs(z) < 1` - only closing the contour to sum residues into the direct series does - so it was also checked on `abs(z)` in `[1.01, 3.0]`, outside the unit circle, with the same code and no change beyond the fix below.

A Mellin-Barnes contour integral (kernel 1/sin(π u)), inspired by the residue device Hardy uses in his proof of Ramanujan's master theorem (Hardy 1978, ch. XI) - not the theorem itself, and adapted and recalibrated here (checked against `mpmath.lerchphi`, not re-derived symbolically):

```latex
\Phi(z, s, a) = -\frac{1}{2\pi i} \int_{c - i\infty}^{c + i\infty} (-z)^u\,(a+u)^{-s}\,\frac{\pi}{\sin(\pi u)}\,du, \qquad -\min(1, a) < c < 0 ,
```

in plain double, no double-word anywhere. `π/sin(π u)` has a simple pole at every integer `u = k` with residue `(-1)^k`; closing the contour to the right (valid for `abs(arg(-z)) < π`, i.e. `z` off the branch cut, and `abs(z) < 1` so the series the poles sum to converges) picks up exactly the terms `z^k (a+k)^(-s)`. The contour integral itself is not limited to `abs(z) < 1`: it converges for any `z` off the branch cut, which is why it still gives the right answer for `abs(z) >= 1` (checked against `mpmath`, not re-derived symbolically).

Three numerical issues were found and fixed while checking it:

- A fixed panel step of 10 units along the contour can resonate with the integrand's own oscillation at specific panel counts and lose 7 to 8 digits with the cancellation index κ unchanged (not a cancellation error, an aliasing one): 16 and 32 panels were exact to machine precision at a point where 21 was wrong by 8e-8. A step of 4 units removes it on the points tried; a nested-grid check (the same integral at twice the panels) catches what is left and refuses rather than returning a confident wrong answer.
- The cutoff of the contour, based only on the kernel's own `exp(-π abs(Im u))` decay, is too short once `Im(s)` grows, because `(a+u)^(-s)` adds its own `exp(Im(s) arg(a+u))` factor along it; a term proportional to `abs(Im(s))` compensates.
- Extending to `abs(z) >= 1` surfaced a third: the per-sample exponent cutoff (`exp(e) = 0` once `e.real() < -55`, meant only to dodge overflow) silently drops terms of order `exp(-55) ~ 1.9e-24`, negligible against a Φ of order 1 but not against a Φ that is itself only `~1e-14` (some large-`a`, `abs(z) >= 1` points) - the dropped terms there are a relative error of `~1e-24 / 1e-14 = 1e-10`, which is exactly what one point showed. Lowering the cutoff to -300 (still far above the double underflow floor near -745) fixed it: that point went from 9.9e-11 to 5.1e-15 relative error. Confirmed by replicating the same discretized sum in 30-digit arithmetic, which matches the double answer under the old cutoff and `mpmath.lerchphi` under the new one at every panel count tried - not a quadrature or resonance issue, and the nested-grid check above cannot catch it, since both grids share the cutoff and agree with each other while both are equally wrong.

Checked in Python and in C++ (self-contained, no Boost dependency), both against `mpmath.lerchphi`:

- 50 random points, seed 42, `abs(z)` in [0.72, 0.99], `Re(s)` in [-12, 15], `Im(s)` in [-12, 12], `a` log-uniform in [0.2, 20]: 33 answered, 0 wrong, worst error 2.6e-12 (Python) / 3.9e-12 (C++); the 17 refused are mostly large positive `Re(s)`, where `direct` is the better method, not a gap this branch needs to cover.
- 60 random points, seed 7, same `s` and `a` ranges, `abs(z)` in [1.01, 3.0] (outside the unit circle, up to the branch cut): 47 answered, 0 wrong, worst error 3.8e-11 (Python) / 48 answered, 0 wrong, worst error 6.5e-11 (C++) - small, expected differences between `cmath` and `std::complex`, not a correctness gap (`scripts/lerch_transcendent/gen_lerch_mb_outside_points.py`, `lerch_mb_outside_points.txt`, `lerch_mb_outside_result.txt`).
- Measured against the double-word branches directly, on the same 18,648-point grid already used to map them (`a` in {0.3, 1, 5, 50}, 6 fixed `s`, `abs(z)` in [0.80, 1.20] over 21 steps, `arg(z)` in [-180°, 180°] over 37 steps - `scripts/lerch_transcendent/lerch_mb_near_one_coverage.py`, `_result.txt`): the double-word selector as it was then (`hasse_dd`/`vepstas`/`inversion`/`erdelyi`, before `euler_maclaurin` was added; with it, 18,384) answers 12,033 of the 18,648 points, leaving 6,615 NaN. `mellin_barnes` alone answers 15,683 of the 18,648 (84%): of the 6,615 the double-word selector could not answer, it answers 5,190 (checked against `mpmath`, 0 wrong, worst error 8.6e-13); of the 12,033 the double-word selector did answer, it also answers 10,493 and agrees with every one of them (0 disagreeing, worst difference 1.1e-11).

### Numerical Evaluation of the Lerch Transcendent via Shifted Mellin–Barnes Contours

The series Φ(z, s, a) = Σ z^k (a+k)^(-s) converges slowly near abs(z) = 1 and diverges outside. A vertical contour integral gives the same function for every z off the real half line [0, ∞), and moving the contour splits it into a finite sum plus a remainder. Summing a series by residues with this kernel is a classical device; no novelty is claimed for the representation.

**Setting.** Let Re(a) > 0, s complex, abs(arg(-z)) < π, principal branches, and

```latex
f(u) = (-z)^u\,(a+u)^{-s}\,\frac{\pi}{\sin \pi u}, \qquad I(c) = -\frac{1}{2\pi i}\int_{c-i\infty}^{c+i\infty} f(u)\,du .
```

**1. The integral converges.** With u = c + iy, the modulus of (-z)^u is abs(z)^c e^(-y arg(-z)) and π / sin(π u) decays like e^(-π abs(y)). The factor (a+u)^(-s) grows at most like a power of abs(y), times a bounded factor from Im(s) arg(a+u). The integrand therefore decays like e^(-(π - abs(arg(-z))) abs(y)). The only singularities of (a+u)^(-s) lie on u = -a - t, t ≥ 0, to the left of every contour with c > -Re(a).

**2. Residues at the poles.** Near u = k, sin(π u) = (-1)^k π (u - k) + O((u - k)^3), so

```latex
\operatorname{Res}_{u=k} f(u) = (-1)^k (-z)^k (a+k)^{-s} = z^k (a+k)^{-s}, \qquad k = 0, 1, 2, \dots
```

**3. The representation.** Take -min(1, Re(a)) < c < 0 and abs(z) < 1. Closing the contour to the right goes clockwise, the large arcs through u = N - 1/2 give no contribution, and the sum of the residues is the series:

```latex
\Phi(z,s,a) = I(c) .
```

I(c) is analytic in z on the plane cut along [0, ∞), so it is the analytic continuation of Φ to every z off that half line, including abs(z) ≥ 1.

**4. The shifted contour.** Moving the line from c to N - 1/2 crosses the poles k = 0, …, N-1. The horizontal segments vanish by step 1, so

```latex
\Phi(z,s,a) = \sum_{k=0}^{N-1} z^k (a+k)^{-s} + I\!\left(N - \tfrac12\right) .
```

The substitution u = N + v gives (-z)^u / sin(π u) = z^N (-z)^v / sin(π v), hence the remainder is itself a Lerch transcendent:

```latex
I\!\left(N - \tfrac12\right) = z^N\,\Phi(z, s, a+N) .
```

On this line the kernel has no oscillation and no small denominator:

```latex
\sin\!\left(\pi \left(N - \tfrac12 + iy\right)\right) = (-1)^{N-1} \cosh(\pi y) .
```

**5. Choice of the path.** `lerch_mellin_barnes.hpp` uses the following rules. They were set by measurement; they are not a saddle point and are not proved optimal.

| Domain | Contour | Residue terms |
| --- | --- | --- |
| abs(s) ≤ 15 | c = -min(1, Re(a)) / 2, half way between the singularities | none |
| 15 < abs(s) ≤ 40, Re(s) > 0, abs(z) ≤ 1.2 + 8 ε | c = N - 1/2, N = min(60, round(2 abs(s) / 3)) | k < N |
| other abs(s) > 15, in `double` and `float` | c = N - 1/2 with N ≥ 1 chosen for the point ([below](#the-contour-chosen-per-point)) | k < N |
| π - abs(arg(-z)) < 0.05 | refused | |

For Re(s) > 0 a line further to the right has a larger abs(a+u), so abs((a+u)^(-s)) is smaller there and less cancels between the parts of the sum; for abs(z) > 1 the factor abs(z)^c grows with c, which is why the shift is limited in abs(z).

**6. Check.** `scripts/lerch_transcendent/check_mb_derivation.py` (needs `mpmath` and `python-flint`) evaluates these identities by quadrature at 12 random points, seed 20261226, abs(z) in [0.3, 2], abs(arg(z)) in [0.6, 3], complex s and a, N from 1 to 8, with Arb as the reference. It does not test the domain limits of the table.

| Identity | Worst relative error |
| --- | --- |
| residue at u = k | 1.7e-31 |
| Φ = I(c) | 5.5e-14 |
| Φ = finite sum + I(N - 1/2) | 9.7e-17 |
| I(N - 1/2) = z^N Φ(z, s, a+N) | 1.4e-13 |

#### How to cite

```bibtex
@misc{pennacchio2026lerchmb,
  author       = {Pennacchio, Salvatore},
  title        = {Numerical Evaluation of the {Lerch} Transcendent via Shifted {Mellin--Barnes} Contours},
  year         = {2026},
  howpublished = {Dense Evolution Discovery, \url{https://tatopenn-cell.github.io/Dense-Evolution-Discovery/lerch_transcendent/}},
  doi          = {10.5281/zenodo.21855619}
}
```

### The plain-double selector (`lerch_phi_native.hpp`)

`scripts/lerch_transcendent/lerch_phi_native.hpp` (C++17, no double-word anywhere; everything in this section and above was measured for `double`, the other types are in the next section) chooses between six branches, tried in this order, taking the first whose estimate is at most 1e-10 and returning NaN when none is; there is no slower fallback. The complex `hurwitz_zeta`, `lgamma`, `tgamma` and `digamma` it needs are those of [boostorg/math#1722](https://github.com/boostorg/math/pull/1722), at the commit d41a376 of its branch (the branch was still moving that day).

| Branch | Where | Complex `a` | Notes |
| :--- | :--- | :---: | :--- |
| `direct` | abs(z) < 1, up to 5,000 terms | yes | was abs(z) ≤ 0.72 and 600 terms; see below |
| `erdelyi` | abs(z - 1) ≤ 0.45 and abs(a ln z) ≤ 2 | yes | coefficients from the native `hurwitz_zeta`, `tgamma`, `digamma` |
| `uniform_ml` | abs(a) ≥ 250 and abs(s) ≤ 0.25 abs(a) | yes | the expansion is in 1/a with s/a fixed, and every use of `a` in it is analytic; tried before `mellin_barnes` for abs(a) ≥ 250 |
| `mellin_barnes` | z off the cut; abs(s) ≤ 15, or 15 < abs(s) ≤ 40 with Re(s) > 0 and abs(z) ≤ 1.2 + 8 ε; in `double` and `float` also other abs(s) > 15, with a contour [chosen per point](#the-contour-chosen-per-point) | yes | the contour integral of the section above, with the lever at 2/3 for the second range (below); replaces `hasse_dd` |
| `inversion` | a = 1, abs(z) > 1 | no | Li_s(z) from Li_s(1/z) and a Hurwitz zeta of complex second argument |
| `inversion_general` | a ≠ 1, abs(z) > 1 | yes, with limits (below) | Re(a) brought to (0, 1] by the recurrence, then two Lerch transcendents on abs(z) = 1 with a complex second argument, computed by `mellin_barnes`, times Γ(1 - s) / (2π)^(1 - s) (combined in log space) |

**Benchmark samples** (the points of `benchmark_blind.py`, regenerated by `gen_blind_points_for_cpp.py`, Arb at 800 bits as the reference; a point is wrong above 1e-10). The first three rows are the same points as the table in Results; the polylog row uses the seeds 7301 to 7303, not the 9101 to 9103 of that table, so it is not comparable with it. These samples are blind for the double-word selector but not for the plain-double one: the limit abs(s) ≤ 15, the order of `uniform_ml` before `mellin_barnes` for a ≥ 250, the extension of `direct` and the choice of the lever were made after seeing which of their points failed, so the numbers are in-sample; no fresh seeds have been run on them (the complex-a points below are fresh seeds).

| Domain | Points | Double-word, answered | Plain double, answered | Wrong |
| :--- | ---: | ---: | ---: | ---: |
| Moderate | 1200 | 593 (49.4 %) | 1185 (98.8 %) | **0** |
| Large s | 1200 | 513 (42.8 %) | 809 (67.4 %) | **1** |
| Large a | 923 | 867 (93.9 %) | 860 (93.2 %) | **0** |
| Polylog (seeds 7301 to 7303) | 1200 | not the same points | 1190 (99.2 %) | **0** |

The largest error of an answered point is 2.2e-12 for `direct`, 8.6e-15 for `erdelyi`, 6.7e-14 for `uniform_ml`, 4.5e-11 for `inversion_general`, and 1.1e-10 for `mellin_barnes`, which holds the one wrong point (z = 0.454 - 1.155i, s = 2.416 - 12.276i, a = 1.436; abs(s) = 12.5, a little past the Im(s) ≤ 12 of the points that branch was tuned on). Before the lever, Large s had 631 answered points and the total was 3,864 of 4,523; the lever raised Large s to 781 (`mellin_barnes` itself 228 to 235 points, and `inversion_general` 10 to 153, because its two sub-evaluations can now have abs(1 - s) above 15), and the total to 4,015 (88.8 %), with the same single wrong point. Large a answers 7 points fewer than the double-word version: `hasse_dd` answered 150 of its points with no error, and `direct` (402) and `uniform_ml` (457) answer 859 between them.

**The near-abs(z)=1 grid** (18,648 points): 18,384 answered (98.6 %) with the lever up to abs(z) ≤ 1.2 + 8 ε, 18,368 with the limit exactly 1.2, 17,472 (93.7 %) with 1.05, 17,128 (91.8 %) without the lever, against 18,384 for the double-word selector with all its branches (the 12,033 of an earlier version of this page was that selector before `euler_maclaurin`). All 18,384 answers were compared with Arb at 300 bits by `lerch_phi_native_near_one_arb_check.py` (result in `lerch_phi_native_near_one_arb_check_result.txt`): none above 1e-10, and per value of s the worst errors are 1.8e-13 (s = -3.2), 5.6e-13 (-3.2 + 5i), 1.2e-14 (0.5), 1.2e-14 (1.5 - 0.3i), 1.4e-14 (2.5 + i) and 2.1e-14 (20 + 2i); by branch 5.6e-13 for `direct`, 1.8e-14 for `erdelyi` and 2.1e-14 for `mellin_barnes`. The branches used are `mellin_barnes` 10,154, `direct` 7,417 and `erdelyi` 813 (the branch `inversion` is not reached any more on this grid, `mellin_barnes` answers the points it did). For each of the six values of s, 3,064 of 3,108 points are answered: the 44 refused in each are the cut z ≥ 1, where Φ is not defined, so every point off the cut is answered (for s = 20 + 2i, 2,152 with the lever up to 1.05 only, 1,808 without it). The 264 refused points are the cut, which the double-word selector leaves NaN as well. Point by point the plain-double selector answers every point of the three branches that it replaces or does not have: the 9,647 of `hasse_dd`, the 6,105 of `euler_maclaurin` (2,472 by `direct`, 3,441 by `mellin_barnes`, 192 by `erdelyi`) and the 849 of `vepstas`; with the limit exactly 1.2 it was 6,099 and 847, the 16 missing being at abs(z) = 1.2 exactly. `scripts/lerch_transcendent/near_one_native_result.txt` has in its first nine columns the result of the double-word selector with all its branches (`map_near_one_full.txt`) and in the last three that of this selector, from a local build (clang, libc++, limit 1.2 + 8 ε). The time of one call was about 0.5 ms on Kaggle (4,523 points in 2.9 s and 18,648 in 8.5 s, -O2, one core), measured with the limit 1.05. **Complex `a`** (60 points per row, `abs(z)` and `a` as in `gen_lerch_mb_complex_a_points.py` and `gen_direct_erdelyi_complex_a_points.py`; Arb as the reference for abs(z) > 1, mpmath below 1.05, see the last point of the list below). 0 wrong in every row, for each branch called directly and for the selector:

| Points | `erdelyi` answered | `mellin_barnes` answered | Selector answered | Worst error |
| :--- | ---: | ---: | ---: | ---: |
| near z = 1, abs(a ln z) ≤ 1.8 | 50 | 28 | 58 | 9.9e-11 |
| abs(z) in [1.01, 3.0] | 2 | 50 | 52 | 4.3e-11 |
| abs(z) in [0.72, 0.99] | 3 | 54 | 59 | 7.4e-13 |
| abs(z) in [0.95, 1.05] | 10 | 54 | 59 | 1.0e-11 |
| abs(z) in [0.1, 0.95] (`direct`) | 0 | 53 | 60 | 7.3e-13 |

The table is from the run with the lever; before it `mellin_barnes` answered 27, 50, 51, 51 and 49 of the five rows and the selector 58, 51, 59, 58 and 60. `uniform_ml` and `inversion_general` take a complex `a` too, and are measured on their own points (`gen_complex_a_large_points.py`, Arb at 800 bits for the first and 300 for the second, points kept only where the Arb ball is at most 1e-12 of the value, about half of the large-a points being dropped by this):

| Branch | Points | Answered | Above 1e-10 | Worst error | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `uniform_ml`, abs(a) ≥ 250 (seed 8701) | 150 | 149 | **0** | 1.05e-13 | Re(a) in [0.5, 500], Im(a) in [-500, 500], at every phase of a from 0° to 90°; the selector answers 150 (58 by `direct`, 91 by `uniform_ml`) |
| `inversion_general`, abs(z) in [1.15, 6] (seed 8702) | 200 | 99 | **0** | 3.4e-12 | Re(a) in [0.15, 12], Im(a) in [-3, 3]; the selector answers all 200, but all by `mellin_barnes`, so `inversion_general` is not reached on these points |

For `inversion_general` the formula itself holds for a complex `a`: with Arb for the two sub-evaluations, 40 of 40 points agree (worst 1.5e-12). The two sub-evaluations are at abs(z) = exp(± 2π Im a) and not on the unit circle, so with `mellin_barnes` for them the error is that of `mellin_barnes` multiplied by the cancellation index κ, and its own estimate does not bound it (error over estimate up to 6e4). Two limits were chosen on a first seed of 300 points (8401): κ ≤ 30, and the cancellation index of each sub-evaluation ≤ 1e4 (the wrong sub-evaluations had 7.7e4 and 1.3e5). With them there were 0 above 1e-10 on the seed 8401 (166 answered, worst 8.3e-12), on a second seed 8501 (158 answered, worst 1.9e-11) and on the points above (99 answered). For a real `a` this branch is unchanged, with its old limit κ ≤ 1e6.

What was found wrong, and fixed, while building this (the numbers above are after these):

- **Exceptions.** With the default policy `hurwitz_zeta` raises `evaluation_error` where it cannot converge, which stopped the run of the grid at its 5,435th point. All four calls to it, `tgamma`, `lgamma` and `digamma` now use a policy that returns NaN, inside a `try`.
- **A prefactor outside the range of a double.** In `inversion_general`, Γ(1 - s) and (2π)^(1 - s) were formed separately; for Re(s) up to 99 and a up to 330 each is far outside the range of a double while their ratio is ordinary, and three points came out wrong by factors up to 1e233 with a small cancellation index. The prefactor is now a single exponential of a sum of logarithms.
- **`mellin_barnes` past abs(s) = 15.** The branch had been tuned on Re(s) in [-12, 15], Im(s) in [-12, 12]. Nine points of those samples with abs(s) above 16.5 were wrong, one with a cancellation index of 3.4, so neither that index nor the nested-grid check warned. The branch refused abs(s) > 15; this was a refusal, not an extension of its calibration, and it cost the Large s domain half of its points. The next item reopens part of it.
- **The lever at 2/3, for 15 < abs(s) ≤ 40.** Where Re(s) > 0 and abs(z) ≤ 1.2 + 8 ε (1.05 until 18 December; the 8 ε so that a point at abs(z) = 1.2 whose computed modulus is one digit above is not left out), the vertical line of the contour is moved to c = N - 1/2, with N = min(60, round(2 abs(s) / 3)); the N residues passed on the way are the first N terms z^k (a + k)^(-s), added to the integral on the new line, where sin(π (N - 1/2 + i y)) = (-1)^(N-1) cosh(π y) exactly, formed in log space; the panel step grows as (abs(s) / 10)^(2/3) (steps 4, 4 (abs(s)/10)^(2/3) and 4 / (abs(s)/10)^(2/3) gave the same errors, and the widest is the cheapest). In Python against Arb: about 280 answered points with abs(s) in [15, 60], real and complex `a`, abs(z) in [0.8, 1.05], 0 wrong, worst 3.2e-12. In C++, on 150 new points (seed 9201, abs(s) in (15, 40]): `mellin_barnes` 149 answered, 0 wrong, worst 1.0e-12. The limit 40 was chosen first; the Python sample was clean to 60. A first draft of the rule that was tried (it clipped the margin of arg(-z) at 0.12, used 6 nodes per panel and took N = 0 above abs(z) = 1.05) was wrong: on 32 points within 4° of the positive real axis with Re(s) small and Im(s) large, 30 were above 1e-10 (up to 2.8e17, with an estimate of 3.6e-12 at the worst), and at the two points with abs(z) > 1.05 the error was 0.6. The version in the header keeps the refusal at margin 0.05, the 64 nodes and the nested-grid check: on the same kind of points (60 more, seed 9202) `mellin_barnes` answers 7 and refuses 53, 0 wrong, and the selector answers all 60 (by `erdelyi`, worst 2.5e-14). Below abs(s) = 15 the code is the one it was. Raising the limit on abs(z) from 1.05 to 1.2 (18 December), against Arb: 300 blind points with 1.05 < abs(z) ≤ 1.2 and 15 < abs(s) ≤ 40, 40 % with a complex `a` (Re in [0.3, 5], Im in [-2, 2]), 40 % with a real `a` in {0.05, 0.1, 0.3, 1, 5, 50} and 20 % log-uniform in [0.05, 50] (seed 9701, `gen_mb_lever_wide_points.py`): `mellin_barnes` alone answers 294 and refuses 6, with none above 1e-10 (worst 4.3e-11), and the selector answers all 300 (worst 1.6e-13); with the limit at 1.05 `mellin_barnes` answered none of them and the selector 47. On the grid the 912 points that were NaN are answered (896 with the limit exactly 1.2, the other 16 being at abs(z) = 1.2 exactly), none above 1e-10; on the benchmark of 4,523 points Large s goes from 784 to 809 answered (on this machine) with the same single wrong answer; of the files of complex `a`, one point more is answered (52 to 53 in the file of abs(z) in [1.01, 3]) and none is wrong. Before this raise, in Python, 272 of 280 points with a = 1 and s = 20 + 2i were answered correctly, 0 wrong. Nothing was tried beyond 1.2. (All the outputs are in `lerch_phi_native_mb_lever_wide_result.txt`.)
- **a ≥ 250.** `mellin_barnes` was never tested above a = 20 and was wrong on 9 of 388 points there (worst 7.7e-8); `uniform_ml`, which is accurate there, is now tried first.
- **`direct` stopped at 0.72.** The series converges for every abs(z) < 1; 0.72 was an engineering choice. `mellin_barnes` refuses every positive real z, below 1 as well as above (arg(-z) is exactly π and its contour needs a margin), so the real z just below 1 had no branch. Letting `direct` run to abs(z) < 1 with up to 5,000 terms (the worst point of the grid, z = 0.98, needs about 1,650) raised the grid from 15,544 to 17,128 answered and the blind samples from 3,761 to 3,864.
- **The reference.** `mpmath.lerchphi` is wrong for abs(z) > 1 with a complex `a`: the same wrong value at 50, 100 and 200 digits (a deterministic wrong answer, not a rounding error). Against it, `erdelyi` looked wrong on 4 of 60 points (one by a factor 1e25) and `mellin_barnes` on 6 of 60, and a guard on abs(z) > 1.05 was added for the second; both were errors of the reference. At the erdelyi points, the Erdélyi sum with exact zeta, an independent integral representation (Φ = 1/Γ(s) ∫ t^(s-1) e^(-at) / (1 - z e^(-t)) dt, for Re s > 0) and Arb at about 290 bits agree to every digit printed. The two files of abs(z) > 1 points now have Arb references (`refresh_complex_a_refs_with_arb.py`), the guard is gone, and the results above are against them.

What is not done:

- `inversion` (a = 1, the polylogarithm) takes a real `a` by its nature: for a complex `a` the selector does not try it.
- abs(z) above 1.2 with abs(s) > 15: the lever does not apply there. In `double` and `float` the [chosen contour](#the-contour-chosen-per-point) covers most of it; `long double` and Multiprecision still refuse. The counts of the tables above were measured before the chosen contour.
- The lever's limit of 40 is the one asked for; the Python sample was clean to 60, the C++ one only to 40.
- The limits of `inversion_general` for a complex `a` (κ ≤ 30, sub-evaluation κ ≤ 1e4) come from two seeds of 300 points and one of 200; they are fitted limits, not bounds.
- `vepstas` and `euler_maclaurin` were not ported: the first needs about 80 bits for the binomial sums it uses, the second a complex incomplete gamma function that does not exist in plain double here. The grid no longer needs them for abs(s) ≤ 15.
- The estimate of `inversion_general` is a flat 8 ε κ (for a complex `a` plus the estimates of its two sub-evaluations weighted by κ), not fitted to anything; it held on the samples above and has not been tested beyond them.
- The constants of the branches (5,000 terms, the limits on the cancellation index, the constants of the estimates) were found for `double` and are scaled with the epsilon of the type for the other types where that is meaningful; they are those of a prototype, and for the types of the next section they were checked on the samples given there, not fitted to them.
- It was compiled and run on Kaggle (`g++ -std=c++17 -Wall -Wextra -O2 -DLERCH_PHI_NATIVE_USE_BOOST -I <branch>/include`), not on the machine that wrote it, which has no compiler. Without that macro the header uses its own stand-ins for the gamma and Hurwitz functions; that path was not measured.

The files are in `scripts/lerch_transcendent/`: `lerch_phi_native.hpp`, `lerch_mellin_barnes.hpp`, the drivers `test_lerch_phi_native_blind.cpp`, `test_lerch_phi_native_near_one.cpp`, `test_lerch_phi_native_complex_a.cpp`, `test_lerch_phi_native_complex_methods.cpp` and `test_lerch_phi_native_complex_a_large.cpp`, the point generators `gen_complex_a_large_points.py` and `gen_mb_lever_points.py` (with the seeds), and the results `lerch_phi_native_blind_result.txt`, `lerch_phi_native_near_one_coverage_result.txt`, `lerch_phi_native_complex_a_arb_result.txt`, `lerch_phi_native_complex_a_large_result.txt` and `lerch_phi_native_mb_lever_result.txt`.

### The contour chosen per point

Where the rules above refuse and abs(s) > 15, `lerch_phi_native.hpp` now picks the line c = N - 1/2 for the point itself: N ≥ 1 makes smallest the sum of the magnitudes of the N residue terms and of the integral of the modulus of the integrand, estimated on a coarse grid. N is tried in steps of 6 and then refined. The integration interval is the one where the integrand is within e^(-42) of its peak.

The answer is kept only with abs(a) < 250, abs(Φ) between e^(-250) and e^250, and a cancellation index below 1e4. It is used for the value the caller asks for, not for the two inner evaluations of `inversion_general`. It applies to `double` and to `float`, which is computed in `double`; on the 360 typed points `float` goes from 296 to 315 answers and `double` from 334 to 353, none wrong.

GCC 13.3, Boost.Math `develop` at `0aab705`, reference Arb at 800 bits, a point is wrong above 1e-10:

| Points | Answered before | Answered now | Wrong before | Wrong now |
| --- | --- | --- | --- | --- |
| benchmark of 4,523 points | 4,040 | 4,431 | 1 | 1 |
| small a, seed 9910 (800) | 260 | 800 | 1 | 0 |
| new sample, seed 9920 (600) | 194 | 590 | 0 | 0 |
| grid near abs(z) = 1 (18,648) | 18,384 | 18,384 | | |

The limits were set on the first two samples; the third was not used to set them. The wrong point of the benchmark is in the `polylog` domain and is the same before and after. The two small samples come from `gen_contour_choice_points.py small_a` and `fresh`, and are read by `test_lerch_phi_native_blind.cpp`.

What was rejected on the way, each one measured: N = 0 as a choice (for a small a its line passes near u = -a, where the integrand has a narrow peak); the chosen contour inside `inversion_general` (57 wrong of 923 points with a large a); no limit on abs(Φ) (the integrand is set to zero below e^(-300), so a Φ of 1e-225 was returned as its first term alone).

### The engine on other types (`float`, `long double`, `cpp_complex_50` and `cpp_complex_100`)

Since 18 December 2026 the header is not `double` only. `lerch_impl<C>` is generic on the complex type `C`, with `T = C::value_type`, and `lerch_phi<T>` and `lerch_polylog<T>` are the interface on the real type of the arguments and of the result (a refused point, or a value outside the range of `T`, gives NaN; a result of 1e-68 would otherwise come back from a `float` as 0, a wrong answer that looks like an answer). What changed, one thing at a time:

- Every tuned constant is the one found for `double` or is scaled with the epsilon of `T`, so that for `double` it is the same: the series stop at 0.05 ε (1.1e-17), the tolerance is 0.25 ε^0.6 (1.03e-10 for `double`, 1.0e-12 for the x87 `long double`, 1.7e-31 for 50 digits, 1.8e-61 for 100), the cutoff of the exponents is 0.42 log(min) and 0.92 log(max) (-300 and 650 for `double`), and the cutoff of the contour integral is the 55 of before times the ratio of the digits.
- The 64 nodes and weights of the Gauss-Legendre quadrature come from `boost::math::quadrature::gauss<T, 64>` and are computed once for each `T`, in place of a table of `double`. The values on the grid of 18,648 points move by at most 1.7e-14 and no point changes its answered or refused state.
- The mathematical functions are called without `std::`, so that `cpp_complex_N` finds its own by argument-dependent lookup (`std::complex<cpp_bin_float_50>` does not compile with the standard library used here, and the standard does not require it to), and π and Euler's constant come from `boost::math::constants`.
- `float` is evaluated in `double` and the result is rounded: computed in `float` itself, 6 of the 314 answered points were above the tolerance (up to 145 times it), because the estimate ε κ does not bound the error at large abs(s) when ε is 1.2e-7.

**Measurements**, against Arb at 900 bits with 130-digit references (`gen_typed_points.py`, seeds 9301 to 9306: six domains of 60 points, with moderate, large s, large a, complex a, abs(z) in [0.8, 1.2] and 15 < abs(s) ≤ 40; the inputs are rounded to `float` first, so every type evaluates the same point; `test_lerch_phi_native_typed_generic.cpp`; a point is wrong when its relative error is above the tolerance of its type; the full output is in `lerch_phi_native_typed_result.txt`):

| Type | Tolerance | Points | Answered | Above the tolerance | Worst error |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `float` (in `double`, rounded) | 1.8e-5 | 360 | **296** | **0** | 0 (the rounded reference, on every answered point) |
| `double` | 1.0e-10 | 360 | **334** | **0** | 2.9e-12 |
| `long double` (x87) | 1.0e-12 | 360 | **324** | **0** | 1.4e-13 |
| `cpp_complex_50` | 1.7e-31 | 36 | 30 | **0** | 8.2e-45 |
| `cpp_complex_100` | 1.8e-61 | 18 | 8 | **0** | 1.0e-98 |

The three first rows are the run of 18 December with the lever up to abs(z) ≤ 1.2 + 8 ε (`double` and `long double` answered 332 and 321 with the limit 1.05), and with the range of the type checked in the working type before the value is rounded. For `float` that is the difference between 330, which an earlier version of this page gave, and 296: the check was made after the rounding to `float`, so 36 values below its smallest number (1.2e-38; below 1.4e-45 they round to 0) were rounded to 0 and counted as answered, with an error of 0 against a reference rounded the same way; they are now refused (an underflow error in the header of the Boost tree, where the default policy gives 0 for it, as everywhere in Boost.Math). The two multiprecision rows are from the earlier run, with the limit 1.05.

For the two multiprecision types the samples are the first 6 and the first 3 points of each domain: a point takes 5 to 35 seconds at 50 digits wherever `mellin_barnes` answers it, and about 70 seconds at 100 digits, which is why they are small and why 0 above the tolerance on 30 and on 8 answers is a weaker statement than the same on 330. What they show:

- At 100 digits `mellin_barnes` answered none of the 9 points it was tried on (moderate, large s, complex a): its nested-grid check does not converge within the 256 panels it is capped at, so it refuses, and every refusal costs about a minute. The 8 answered points are `direct`. The branch is not calibrated for that precision.
- At 50 digits `mellin_barnes` answers 13 of the 36 points (the others go to `direct` or `erdelyi`, or are refused), with errors up to 8e-45 against a tolerance of 1.7e-31.
- `uniform_ml` never answers for `long double` or the multiprecision types: its error is limited to about 3e-11 by the three Bernoulli terms of its closing correction and by its truncation, and its estimate says so, so it is refused where the tolerance is below that (the x87 `long double` answers 48 of the 60 large-a points, `double` 60). A deeper correction was not written.
- The doubles of the points were read as doubles. A first run read them as decimal strings of 50 digits and every answer looked wrong at 1.7e-16: the error was in the test, not in the engine.

Regression for `double`, after the change, with the same compiler before and after: the grid of 18,648 points answers 17,472 points in both (with the limit 1.05 of the lever, which was the one then), the benchmark of 4,523 points has the same single wrong answer (1.1e-10) and 4,019 answered against 4,018 with the old header (4,015 on Kaggle), and every file of complex `a` has 0 wrong, the selector answering the same points to within one. One mistake of the conversion was found by this comparison: the estimate of the inversion used a Hurwitz tolerance of 1e-10 that became 1.03e-10 with the scaling and refused 144 points, so it takes the tolerance it is given. Between this machine and the one of Kaggle 48 points of the slice s = 20 + 2i change branch at abs(z) = 1; most likely the last bit of abs(z), built by the driver with the cosine and sine of another mathematical library, puts it just below or just above 1, but this was not checked, and the comparison above, with one compiler for both headers, does not depend on it.

What is not done for the types: `mellin_barnes` at 100 digits and more, a deeper correction of `uniform_ml`, the Bernoulli terms of the Euler-Maclaurin sums for more than 50 digits, and more points for the multiprecision types than the 36 and 18 above.

### Complex a in the Boost.Math engine (work in progress)

The changes to the code of the pull request [boostorg/math#1748](https://github.com/boostorg/math/pull/1748), which takes a real `a` as agreed in #1731, are

- the truncated series for a complex `a` (the remainder bound holds with `Re a`);
- the Euler-Maclaurin formula for a complex `a`: the argument of `-w ln z`, with `w = a + N`, can pass pi, and `Gamma(1 - s, -w ln z)` is then taken back to the sheet of the integral;
- a small `Re a` shifted by one, `Phi(z, s, a) = a^(-s) + z Phi(z, s, a + 1)`, as it already is in `float`, only when the caller has a complex `a`;
- the expansion in `ln z` (Erdelyi et al., vol. 1, section 1.11) tried last, without the limits `abs(a ln z) <= 2` and `abs(z - 1) <= 0.45` that it has near `z = 1`, for `abs(ln z) < 6.2`; it is used for a real and for a complex `a`;
- the estimate of `mellin_barnes` multiplied by 16 in `float` and for a complex `a`, the estimate of the expansion in `ln z` by 16 where it is used without its limits;
- two public overloads of `lerch_phi` with a complex `a` of type `C` (`Re a > 0`; the domain errors are those of a real `a`).

Against Arb, on seven samples of 1500 points (`gen_points.py`, seeds 2327, 5151, 7777, 9999, 4242, 8888 and 1234: `abs(s)` in [0.3, 40], `Re a` in [0.1, 30], `abs(Im a)` in [0.05, 20], `abs(z)` in [0.05, 20]). With a complex `a`:

| Seed | `double`: answered | above tolerance | `long double`: answered | above tolerance | `float`: answered | above tolerance |
| --- | --- | --- | --- | --- | --- | --- |
| 2327 | 1425 | 0 | 1428 | 0 | 1159 of 1492 | 0 |
| 5151 | 1423 | 0 | 1432 | 0 | 1187 of 1483 | 0 |
| 7777 | 1440 | 0 | 1441 | 0 | 1184 of 1484 | 0 |
| 9999 | 1432 | 0 | 1438 | 0 | 1216 of 1491 | 0 |
| 4242 | 1435 | 0 | 1440 | 0 | 1183 of 1485 | 0 |
| 8888 | 1445 | 0 | 1451 | 0 | 1209 of 1484 | 0 |
| 1234 | 1439 | 0 | 1444 | 0 | 1202 of 1481 | 0 |

and with a real `a`, where the expansion in `ln z` is the only change that adds answers (the margin in `float` takes some away):

| Seed | `double`: answered | above tolerance | `long double`: answered | above tolerance | `float`: answered | above tolerance |
| --- | --- | --- | --- | --- | --- | --- |
| 2327 | 1492 | 0 | 1493 | 0 | 1297 of 1492 | 0 |
| 5151 | 1491 | 0 | 1494 | 0 | 1286 of 1486 | 0 |
| 7777 | 1498 | 0 | 1497 | 0 | 1324 of 1485 | 0 |
| 9999 | 1497 | 1 (1.0e-10) | 1497 | 0 | 1344 of 1495 | 0 |
| 4242 | 1494 | 0 | 1495 | 1 (2.9e-12) | 1297 of 1489 | 0 |
| 8888 | 1496 | 0 | 1497 | 0 | 1333 of 1484 | 0 |
| 1234 | 1494 | 0 | 1493 | 0 | 1329 of 1485 | 0 |

One change after the other, `double`, complex `a`, seed 2327: PR 1314, truncated series 1318, Euler-Maclaurin 1356, shift of a small `Re a` 1374, expansion in `ln z` 1425; the margins do not change it. With a real `a` on the same seed the PR answers 1484 and the expansion in `ln z` 1492.

**The expansion in `ln z`.** For a complex `a` it adds 51 in `double` on seed 2327. It answers 7 of the 16 points with `abs(z) < 1` that the direct series cannot sum: there `Re s` is between -13 and -37, the terms `z^k (a + k)^(-s)` grow to about 1e77 before they decay, the cancellation index is 1e8 to 1e15 and the error up to 1e53. The limits that the code had were for a real `a`; `ln z` is small only when `arg z` is small too, and `abs(ln z) < 2 pi` is what the formula asks. With a real `a`, on the 113 points of the six samples that the PR refuses in `double`, it answers 81 (87 of 114 in `long double`) with the factor 16, none above the tolerance at any of the factors 1, 4 and 16; on seed 1234, not used to choose anything, 1479 to 1494 in `double`.

**The margins.** Where the estimate of a branch is under the tolerance, the error was larger than the estimate: in `float` the contour integral had 39 answers above the tolerance (16 with a real `a`, 23 with a complex one, the same defect is in the code of `lerch-phi`), the error being 3 times the estimate in the median and up to 33 times; with a complex `a` in `double` and `long double`, 3 of 4800 answers with the shift were above it (2.9 times at most), and 3 more on seed 1234 without the shift (1.4 times at most); the expansion in `ln z` was up to 4 times too low (4 wrong of 1600). Factor 16 was chosen on seeds 2327 and 5151 for `float`, on six seeds for the complex `a` and checked on 7777 and 9999, 1234 and 5678: with 8 some answers stayed above, with 16 none. The cost is coverage: in `float`, for a real `a` 10 to 27 answers of 1500 are lost, for a complex `a` 69 to 94; in `double` and `long double` with a complex `a`, 7 answers on seven samples (0.3 to 0.5 % of those of the contour integral); nothing is gained by it. `double` and `long double` with a real `a` are not changed by the margins.

**What stays above the tolerance.** On the seven seeds (10500 answers per type and kind of `a`): with a complex `a`, none in `double`, `long double` and `float`. With a real `a`, `float` none, and two points of `mellin_barnes` that have the values of `lerch-phi`: one `double` (seed 9999, 1.0e-10 against 1.01e-10) and one `long double` (seed 4242, 2.9e-12 against 1.04e-12). The answers for a real `a` that the PR gives are the same, but for the last bit of 2 Euler-Maclaurin values of 2958 on seed 4242 (1e-16), which come from doing the arithmetic in complex numbers with a zero imaginary part.

**What a complex `a` does not reach.** A real `a` answers and a complex one refuses on 425 of 10500 points in `double` and 393 in `long double`: 247 and 242 of them by `inversion_general`, 84 and 67 by the reflection formula. Both come from the Fourier duality of the Lerch transcendent, which sends `a` to the argument `exp(-+2 pi i a)`, of modulus `exp(2 pi abs(Im a))` for a complex `a`. The reflection formula sums a series in it, which diverges. The inversion formula integrates at that argument and loses all the digits in `double`; with 50 digits the points of the table are answered (100 of 100). The other points are those where the expansion or Euler-Maclaurin refuse with a complex `a` on their estimate, because the terms `(a + k)^(-s)` with a large `abs(Im a)` have moduli growing like `exp(Im s arg(a + k))`. In `double` 55 to 77 points of 1500 are refused for complex `a` (75, 77, 60, 68, 65, 55 and 61 on the seven seeds), most of them with `abs(z) > 1` (62, 60, 44, 56, 51, 41 and 51).

**Tests and Multiprecision.** `test_lerch_phi.cpp` has a table of 125 points of Arb with a complex `a` (105, 122 and 123 answered in `float`, `double` and `long double`, none above the tolerance), the recurrence `Phi(z, s, a) = a^(-s) + z Phi(z, s, a + 1)`, the overload with `Im a = 0` equal to the real one, the policy and the domain, and a row of the table in every 5th and 10th position for quadruple precision and 50 digits. MSVC 14.5 (C++17, C++20) and GCC 15 (C++17, C++20, `gnu++17`, and the compile test with `-Wall -Wextra -Wshadow=local -Werror`) pass. With a complex `a`: 124 of 125 points answered in quadruple precision, 100 of 100 with 50 digits and 63 of 64 with 100 digits, none above the tolerance, the slowest in 8 s. With 400 digits (`cpp_complex<400>`, the limit of the header raised) 6 points were run: errors from 1e-389 to 1e-399 against a tolerance of 1e-240, in 4 to 12 s for four of them and 140 s and 273 s for the two with `abs(z)` close to 1; the header keeps its limit of 100 digits.

Open: the release note, a call with a complex `a` in the compile test, the text of the pull request, the rebase on `develop` after the merge of #1748, and, if the change in `float` and the expansion for a real `a` go into #1748, its text and the real-`a` numbers of its manual.

The files and the programs that measure the tables are in
[`scripts/lerch_transcendent/complex_a`](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/tree/main/scripts/lerch_transcendent/complex_a).

### Branch map of the Boost.Math engine

![Branch that answers lerch_phi in double over the z plane, real a on top and complex a below](assets/lerch_transcendent/lerch_phi_boost_map.png)

The branch that answers `lerch_phi` in `double` of the pull request [boostorg/math#1748](https://github.com/boostorg/math/pull/1748) (commit `446fa955e`) over the whole z plane: the radius `abs(z)` from 0.05 to 20, logarithmic, and the angle `arg z`; `s = 0.5`, `20 + 2i`, `-12 + 4i` and `35 + 10i`; `a = 2` on top and `a = 2 + 1.5i` below; 14400 points per panel. With a real `a` every point is answered. With a complex `a` 480 points of 14400 are refused for `s = 20 + 2i` (a wedge close to `arg z = 180` degrees) and 13 for `s = -12 + 4i`; the other panels are answered whole. The map shows who answers, not whether the value is right: 2390 of the points (one in 48, `check_map.py`) were compared with Arb, none is above the tolerance, the worst error being 7.0e-11 against 1.0e-10. The full error map at the top of the page, on a grid of 51,200 points, finds none either: at commit `08f1c7f46` it found 12 that this sample had missed, and the error estimate of the contour integral for a real `a` was raised. The programs are `map_branches.cpp`, `map_branches.py`, `map_sample.cpp` and `check_map.py` in [`scripts/lerch_transcendent/complex_a`](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/tree/main/scripts/lerch_transcendent/complex_a).

### The Python program

Save as `lerch_phi.py` (needs `python-flint` for the coefficients of `erdelyi`, nothing else).

```python
"""The Lerch transcendent Phi(z, s, a) = sum_{k>=0} z^k (a + k)^(-s), with a selector by regime and by cancellation index.

Four ways of computing it, each with an estimate of its own relative error:

  direct       the defining series, for abs(z) <= 0.72;
  erdelyi      an expansion in ln z, for abs(z - 1) <= 0.45 and abs(a ln z) <= 2;
  hasse_dd     Hasse's series in w = -z / (1 - z), for abs(w) <= 0.72, in double-double arithmetic;
  uniform_ml   a uniform expansion for large a (abs(a) >= 250, abs(s) <= 0.25 abs(a)).

The selector takes the first branch whose estimated error is at most `tol` and returns NaN if no branch is. There is no
fallback to a high-precision evaluation of Phi. The branch `erdelyi` calls the Hurwitz zeta, the gamma and the digamma
function of python-flint (arb) for its coefficients: it is the only use of arb, and it is a dependency to replace.

The polylogarithm is Li_s(z) = z Phi(z, s, 1); for a = 1 the Hurwitz zeta is the Riemann zeta.

Needs the module `flint` (python-flint) for the coefficients of `erdelyi` only.
"""

import cmath
import math

EPS = 2.220446049250313e-16
EULER_GAMMA = 0.57721566490153286060651209008240243104215933593992

# ---------------------------------------------------------------------------
# double-double arithmetic: a number is a pair (hi, lo) of floats with hi + lo exact, abs(lo) <= ulp(hi) / 2
# ---------------------------------------------------------------------------


def two_sum(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def quick_two_sum(a, b):
    s = a + b
    return s, b - (s - a)


def split(a):
    t = 134217729.0 * a
    hi = t - (t - a)
    return hi, a - hi


def two_prod(a, b):
    p = a * b
    ah, al = split(a)
    bh, bl = split(b)
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def dd_add(a, b):
    s1, s2 = two_sum(a[0], b[0])
    t1, t2 = two_sum(a[1], b[1])
    s2 += t1
    s1, s2 = quick_two_sum(s1, s2)
    s2 += t2
    return quick_two_sum(s1, s2)


def dd_neg(a):
    return (-a[0], -a[1])


def dd_sub(a, b):
    return dd_add(a, dd_neg(b))


def dd_mul(a, b):
    p1, p2 = two_prod(a[0], b[0])
    p2 += a[0] * b[1] + a[1] * b[0]
    return quick_two_sum(p1, p2)


def dd_mul_d(a, b):
    p1, p2 = two_prod(a[0], b)
    p2 += a[1] * b
    return quick_two_sum(p1, p2)


def dd_div(a, b):
    q1 = a[0] / b[0]
    r = dd_sub(a, dd_mul_d(b, q1))
    q2 = r[0] / b[0]
    r = dd_sub(r, dd_mul_d(b, q2))
    q3 = r[0] / b[0]
    q1, q2 = quick_two_sum(q1, q2)
    return dd_add((q1, q2), (q3, 0.0))


LN2 = (0.6931471805599453, 2.3190468138462996e-17)
TWO_PI = (6.283185307179586, 2.4492935982947064e-16)


def dd_exp(x):
    k = round(x[0] / LN2[0])
    r = dd_mul_d(dd_sub(x, dd_mul_d(LN2, float(k))), 1.0 / 512.0)
    p = dd_mul(r, r)
    s = dd_add(r, dd_mul_d(p, 0.5))
    p = dd_mul(p, r)
    t = dd_div(p, (6.0, 0.0))
    s = dd_add(s, t)
    for n in range(4, 10):
        p = dd_mul(p, r)
        t = dd_div(p, (float(math.factorial(n)), 0.0))
        s = dd_add(s, t)
    for _ in range(9):
        s = dd_add(dd_mul_d(s, 2.0), dd_mul(s, s))
    s = dd_add(s, (1.0, 0.0))
    return (math.ldexp(s[0], k), math.ldexp(s[1], k))


def dd_log(x):
    y = (math.log(x[0]), 0.0)
    e = dd_exp(dd_neg(y))
    return dd_add(y, dd_sub(dd_mul(x, e), (1.0, 0.0)))


def dd_sincos(x):
    k = round(x[0] / TWO_PI[0])
    r = dd_sub(x, dd_mul_d(TWO_PI, float(k)))
    r = dd_mul_d(r, 1.0 / 16.0)
    r2 = dd_mul(r, r)
    sn, cs = r, (1.0, 0.0)
    term_s, term_c = r, (1.0, 0.0)
    for n in range(1, 16):
        term_c = dd_div(dd_mul(term_c, r2), (float((2 * n - 1) * (2 * n)), 0.0))
        term_c = dd_neg(term_c)
        term_s = dd_div(dd_mul(term_s, r2), (float((2 * n) * (2 * n + 1)), 0.0))
        term_s = dd_neg(term_s)
        cs = dd_add(cs, term_c)
        sn = dd_add(sn, term_s)
    for _ in range(4):
        sn, cs = dd_mul_d(dd_mul(sn, cs), 2.0), dd_sub((1.0, 0.0), dd_mul_d(dd_mul(sn, sn), 2.0))
    return sn, cs


# complex double-double: a pair (re, im) of double-double numbers


def c_add(a, b):
    return (dd_add(a[0], b[0]), dd_add(a[1], b[1]))


def c_sub(a, b):
    return (dd_sub(a[0], b[0]), dd_sub(a[1], b[1]))


def c_mul(a, b):
    return (dd_sub(dd_mul(a[0], b[0]), dd_mul(a[1], b[1])), dd_add(dd_mul(a[0], b[1]), dd_mul(a[1], b[0])))


def c_div(a, b):
    den = dd_add(dd_mul(b[0], b[0]), dd_mul(b[1], b[1]))
    num = c_mul(a, (b[0], dd_neg(b[1])))
    return (dd_div(num[0], den), dd_div(num[1], den))


def c_abs(a):
    return math.hypot(a[0][0], a[1][0])


# ---------------------------------------------------------------------------
# the four branches; each returns (value, estimated relative error, cancellation index, terms) or None
# ---------------------------------------------------------------------------


def lerch_direct(z, s, a, max_k=600, window=5):
    ar = a.real if isinstance(a, complex) else a
    total, zk, streak, abs_sum = 0j, 1.0 + 0j, 0, 0.0
    big = 0.0
    for k in range(max_k):
        big = math.log(ar + k)
        term = zk * cmath.exp(-s * big)
        total += term
        abs_sum += abs(term)
        if k > int(abs(s)) + 5 and abs(term) <= 1e-17 * abs(total):
            streak += 1
            if streak >= window:
                break
        else:
            streak = 0
        zk *= z
    else:
        return None
    if total == 0:
        return None
    kappa = abs_sum / abs(total)
    est = EPS * kappa * (4.0 + abs(s) * big + (k + 1))
    return total, est, kappa, k + 1


def lerch_erdelyi(z, s, a, max_k=120):
    from flint import acb, ctx

    ln_z = cmath.log(z)
    if abs(a * ln_z) > 2.0 or abs(z - 1.0) > 0.45:
        return None
    neg_ln_z = -ln_z
    is_pos_int = abs(s.imag) < 1e-14 and s.real >= 1.0 and abs(s.real - round(s.real)) < 1e-13
    m = int(round(s.real)) if is_pos_int else -1
    ctx.prec = 250
    a_acb, s_acb = acb(a.real, a.imag), acb(s.real, s.imag)
    total, lnk, abs_sum = 0j, 1.0 + 0j, 0.0
    for k in range(max_k):
        if is_pos_int and k == m - 1:
            harmonic = sum(1.0 / j for j in range(1, m))
            term = lnk * (harmonic - EULER_GAMMA - complex(a_acb.digamma()) - cmath.log(neg_ln_z))
        else:
            term = complex((s_acb - k).zeta(a_acb)) * lnk
        total += term
        abs_sum += abs(term)
        if k > max(m + 8, 15) and abs(term) <= 1e-17 * abs(total):
            break
        lnk *= ln_z / (k + 1)
    else:
        return None
    if not is_pos_int:
        g = complex((1 - s_acb).gamma()) * cmath.exp((s - 1.0) * cmath.log(neg_ln_z))
        total += g
        abs_sum += abs(g)
    if total == 0:
        return None
    kappa = abs_sum / abs(total)
    est = EPS * kappa * (4.0 + (k + 1))
    return cmath.exp(-a * ln_z) * total, est, kappa, k + 1


def lerch_hasse_dd(z, s, a, max_n=170):
    w_ratio = abs(z / (1.0 - z))
    if w_ratio > 0.72 or a.imag != 0.0 or a.real <= 0.0:
        return None
    ar = a.real
    one_minus_z = (two_sum(1.0, -z.real), (-z.imag, 0.0))
    w = c_div((( -z.real, 0.0), (-z.imag, 0.0)), one_minus_z)
    pref = c_div(((1.0, 0.0), (0.0, 0.0)), one_minus_z)
    wabs = c_abs(w)
    d = []
    total = ((0.0, 0.0), (0.0, 0.0))
    wn = ((1.0, 0.0), (0.0, 0.0))
    fabs = []
    sum_abs = 0.0
    streak = 0
    for n in range(max_n):
        arg = two_sum(ar, float(n))
        lg = dd_log(arg)
        re = dd_mul_d(lg, -s.real)
        im = dd_mul_d(lg, -s.imag)
        ex = dd_exp(re)
        sn, cs = dd_sincos(im)
        fn = (dd_mul(ex, cs), dd_mul(ex, sn))
        d.append(fn)
        fabs.append(c_abs(fn))
        for j in range(n - 1, -1, -1):
            d[j] = c_sub(d[j], d[j + 1])
        term = c_mul(wn, d[0])
        total = c_add(total, term)
        s_n = 0.0
        c = 1.0
        for k in range(n + 1):
            s_n += c * fabs[k]
            c = c * (n - k) / (k + 1)
        sum_abs += (wabs**n) * s_n
        tt = c_abs(term)
        tot = c_abs(total)
        if n > 10 and tt <= 1e-17 * tot:
            streak += 1
            if streak >= 3:
                break
        else:
            streak = 0
        wn = c_mul(wn, w)
    else:
        return None
    val = c_mul(pref, total)
    value = complex(val[0][0] + val[0][1], val[1][0] + val[1][1])
    tot = c_abs(total)
    if tot == 0.0:
        return None
    kappa = sum_abs / tot
    est = 1e-27 * kappa + 2.0 * EPS
    return value, est, kappa, n + 1


def eulerian_scaled_ml(k, w, J=80):
    log_w = cmath.log(w)
    wm1 = w - 1.0
    s_ml = (wm1 / log_w) ** (k + 1)
    for j in range(1, J + 1):
        s_ml += (wm1 / (log_w + 2j * math.pi * j)) ** (k + 1)
        s_ml += (wm1 / (log_w - 2j * math.pi * j)) ** (k + 1)
    return s_ml / w


def lerch_uniform_ml(z, s, a, K_max=40, window=4):
    if abs(a) < 250.0 or abs(s) > 0.25 * abs(a):
        return None
    mu = s / a
    emu = cmath.exp(mu)
    w = emu / z
    r = z / (emu - z)
    pref = (emu / (emu - z)) * cmath.exp(-s * cmath.log(a))
    P = [1.0 + 0j, 0.0 + 0j]
    for k in range(1, K_max):
        P.append(k * (P[k] + s * P[k - 1]))
    total, rk, streak = 1.0 + 0j, r, 0
    for k in range(2, K_max):
        rk *= r
        sign = -1.0 if (k % 2 == 1) else 1.0
        term = sign * P[k] * (rk / (a**k)) * eulerian_scaled_ml(k, w, J=80)
        total += term
        if abs(term) <= 1e-17 * abs(total):
            streak += 1
            if streak >= window:
                break
        else:
            streak = 0
    else:
        return None
    return pref * total, 3e-11, 1.0, k


NAN = complex(float("nan"), float("nan"))


def lerch_phi(z, s, a, tol=1e-10):
    """Phi(z, s, a) for a > 0 real. Returns (value, branch, estimated relative error, cancellation index, terms).

    The value is NaN, with the branch "none", when no branch has an estimated error of at most `tol`, and for z on the
    cut [1, inf).
    """
    z, s, a = complex(z), complex(s), complex(a)
    if a.imag != 0.0 or a.real <= 0.0:
        return NAN, "none", float("inf"), float("inf"), 0
    if z.imag == 0.0 and z.real >= 1.0:
        return NAN, "none", float("inf"), float("inf"), 0
    if z == 0:
        return cmath.exp(-s * math.log(a.real)), "direct", EPS, 1.0, 1
    best = None
    tried = []
    if abs(z) <= 0.72:
        tried.append(("direct", lerch_direct))
    if abs(z - 1.0) <= 0.45 and abs(a * cmath.log(z)) <= 2.0:
        tried.append(("erdelyi", lerch_erdelyi))
    if abs(z / (1.0 - z)) <= 0.72:
        tried.append(("hasse_dd", lerch_hasse_dd))
    if abs(a) >= 250.0 and abs(s) <= 0.25 * abs(a):
        tried.append(("uniform_ml", lerch_uniform_ml))
    for name, fn in tried:
        r = fn(z, s, a)
        if r is None:
            continue
        if best is None or r[1] < best[1][1]:
            best = (name, r)
        if r[1] <= tol:
            return r[0], name, r[1], r[2], r[3]
    if best is not None:
        return NAN, "none", best[1][1], best[1][2], best[1][3]
    return NAN, "none", float("inf"), float("inf"), 0


def polylog_inversion(s, z):
    """Li_s(z) for abs(z) > 1 from Li_s(1/z) and a Hurwitz zeta of complex second argument:

        Li_s(z) = -(-1)^s Li_s(1/z) + (2 pi i)^s / Gamma(s) * zeta(1 - s, 1/2 + ln(-z) / (2 pi i)),

    with the principal branches, z not on [1, inf). Returns (value, estimated relative error, cancellation index, terms) or
    None. The Hurwitz zeta, the gamma function and the second argument come from arb (python-flint), at 250 bits.
    """
    from flint import acb, ctx

    if abs(z) <= 1.0 or (z.imag == 0.0 and z.real >= 1.0):
        return None
    zi = 1.0 / z
    sub = lerch_phi(zi, s, 1.0)
    if sub[1] == "none":
        return None
    li_inv = zi * sub[0]
    ctx.prec = 250
    lz = cmath.log(-z)
    ac = acb(0.5) + acb(lz.real, lz.imag) / acb(0, 2 * math.pi)
    zt = complex(acb(1 - s.real, -s.imag).zeta(ac))
    g = complex(acb(s.real, s.imag).gamma())
    if g == 0 or not (math.isfinite(g.real) and math.isfinite(g.imag) and math.isfinite(zt.real) and math.isfinite(zt.imag)):
        return None
    big_a = -cmath.exp(1j * math.pi * s) * li_inv
    big_b = cmath.exp(s * cmath.log(2j * math.pi)) / g * zt
    total = big_a + big_b
    if total == 0 or not (math.isfinite(total.real) and math.isfinite(total.imag)):
        return None
    kappa = (abs(big_a) + abs(big_b)) / abs(total)
    est = EPS * kappa * (6.0 + 3.0 * abs(s)) + sub[2] * abs(big_a) / abs(total)
    return total, est, kappa, sub[4]


def polylog(s, z, tol=1e-10):
    """Li_s(z) = z Phi(z, s, 1), with the same return as lerch_phi (the value is z times the value of Phi).

    For abs(z) > 1, where no branch of Phi answers, the inversion formula of `polylog_inversion` is tried.
    """
    s, z = complex(s), complex(z)
    v, branch, est, kappa, terms = lerch_phi(z, s, 1.0, tol)
    if branch != "none":
        return z * v, branch, est, kappa, terms
    r = polylog_inversion(s, z)
    if r is not None and r[1] <= tol:
        return r[0], "inversion", r[1], r[2], r[3]
    return NAN, "none", (r[1] if r is not None else est), (r[2] if r is not None else kappa), terms
```

Save as `benchmark_blind.py` (needs `python-flint`; `matplotlib` for `--maps`) and run `python benchmark_blind.py`. It prints the tables of the Results section, writes `lerch_blind_points.csv` (one line per point) and, with `--maps`, the figure at the top.

```python
"""Blind test of lerch_phi on uniform samples, against arb at 800 bits (python-flint).

    python benchmark_blind.py                                  # the tables of the page, on the four domains
    python benchmark_blind.py --maps                           # also the region maps (needs matplotlib)
    python benchmark_blind.py --domains polylog,polylog_noinv --seeds 9101,9102,9103

The seeds of the four domains of the page are 7301, 7302 and 7303 (the first version of the estimates was measured on 6201 to 6203, which are not blind any more). The inversion formula of the polylogarithm was calibrated on the seeds 8101 to 8103 and tested on 9101 to 9103. A point is wrong when
the value is not NaN and its relative error is above 1e-10.
"""

import cmath
import collections
import csv
import math
import random
import sys
import time

from flint import acb, ctx

import lerch_phi as L

SEEDS = (7301, 7302, 7303)
DOMAINS = ("moderate", "large_s", "large_a", "polylog")
N_PER = 400


def draw(rnd, domain):
    r = rnd.uniform(0.0, 3.0)
    z = r * cmath.exp(1j * rnd.uniform(-math.pi, math.pi))
    if domain == "moderate":
        s = complex(rnd.uniform(-5, 15), rnd.uniform(-5, 5))
        a = math.exp(rnd.uniform(math.log(0.1), math.log(50.0)))
    elif domain == "large_s":
        s = complex(rnd.uniform(-20, 40), rnd.uniform(-20, 20))
        a = math.exp(rnd.uniform(math.log(0.1), math.log(50.0)))
    elif domain == "large_a":
        a = rnd.uniform(250.0, 500.0)
        s = complex(rnd.uniform(-5, 100), rnd.uniform(-5, 5))
    else:
        s = complex(rnd.uniform(-5, 15), rnd.uniform(-5, 5))
        a = 1.0
    return z, s, a


def truth(domain, z, s, a):
    ctx.prec = 800
    zz, ss = acb(z.real, z.imag), acb(s.real, s.imag)
    g = zz.polylog(ss) if domain.startswith("polylog") else zz.lerch_phi(ss, acb(a))
    if not g.is_finite() or g.rel_accuracy_bits() < 60:
        return None
    return complex(g)


def run_domain(domain, writer):
    rows = []
    skipped = 0
    for seed in SEEDS:
        rnd = random.Random(seed * 10 + len(domain.replace("_noinv", "")))
        for _ in range(N_PER):
            z, s, a = draw(rnd, domain)
            gt = truth(domain, z, s, a)
            if gt is None or gt == 0:
                skipped += 1
                continue
            if domain == "polylog_noinv":
                v, br, est, kap, terms = L.lerch_phi(z, s, 1.0)
                v = z * v
            elif domain == "polylog":
                v, br, est, kap, terms = L.polylog(s, z)
            else:
                v, br, est, kap, terms = L.lerch_phi(z, s, a)
            err = abs(v - gt) / abs(gt) if v == v else float("nan")
            rows.append((br, err, est, kap, z, s, a, terms))
            writer.writerow([domain, br, "%.3e" % err, "%.3e" % est, "%.3e" % kap, z.real, z.imag, s.real, s.imag, a])
    return rows, skipped


def summarise(domain, rows, skipped):
    n = len(rows)
    nan = [r for r in rows if r[0] == "none"]
    ans = [r for r in rows if r[0] != "none"]
    wrong = [r for r in ans if r[1] > 1e-10]
    over = [r for r in ans if r[1] > r[2] * 1.0000001 and r[1] > 1e-15]
    print("DOMAIN %s: %d points (%d skipped: the reference is not accurate), answered %d, NaN %d, wrong %d, error above the estimate %d" % (domain, n, skipped, len(ans), len(nan), len(wrong), len(over)), flush=True)
    by = collections.defaultdict(list)
    for r in ans:
        by[r[0]].append(r)
    for br, l in sorted(by.items()):
        e = sorted(x[1] for x in l)
        print("  BRANCH %-10s n=%4d  max %.1e  median %.1e  above 1e-13: %3d  above 1e-10: %3d  max err/est %.2f" % (br, len(l), e[-1], e[len(e) // 2], sum(x > 1e-13 for x in e), sum(x > 1e-10 for x in e), max(x[1] / x[2] for x in l)), flush=True)
    cut = sum(1 for r in nan if r[4].imag == 0.0 and r[4].real >= 1.0)
    rejected = sum(1 for r in nan if r[2] != float("inf") and not (r[4].imag == 0.0 and r[4].real >= 1.0))
    print("  NaN: %d on the cut, %d rejected by the estimate, %d in no region" % (cut, rejected, len(nan) - cut - rejected), flush=True)


def hard_cases():
    print("HARD CASES: z, s, a | direct: error, estimate, kappa | hasse_dd: error, estimate, kappa | chosen", flush=True)
    cases = [(-0.52 - 0.16j, -18 + 16j, 0.68), (-0.52 - 0.16j, -18 + 16j, 3.0), (0.5 + 0.5j, -20 + 20j, 2.0), (-0.6 + 0.1j, -30 + 5j, 0.3), (-1.5 + 0.4j, 3 - 2j, 0.8), (0.3 + 0.2j, 2.5 + 1j, 1.5)]
    for z, s, a in cases:
        g = truth("lerch", z, s, a)
        out = []
        for name, fn in (("direct", L.lerch_direct), ("hasse_dd", L.lerch_hasse_dd)):
            r = fn(z, s, a if name == "direct" else complex(a))
            out.append("%s: none" % name if r is None else "%s: %.1e, %.1e, %.1e" % (name, abs(r[0] - g) / abs(g), r[1], r[2]))
        v, br, est, kap, t = L.lerch_phi(z, s, a)
        print("  z=%s s=%s a=%s | %s | %s" % (z, s, a, " | ".join(out), br), flush=True)


def maps(path_prefix):
    import numpy as np
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ["direct", "erdelyi", "hasse_dd", "uniform_ml", "inversion", "none"]
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#d62728", "#dddddd"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for col, (title, s, a, dom) in enumerate([("Phi(z, 2.5 + 1i, 1.5)", 2.5 + 1j, 1.5, "lerch"), ("Li_s(z), s = 2.5 + 1i", 2.5 + 1j, 1.0, "polylog")]):
        xs = np.linspace(-2.5, 2.5, 51)
        ys = np.linspace(-2.5, 2.5, 51)
        B = np.zeros((len(ys), len(xs)), dtype=int)
        E = np.full((len(ys), len(xs)), np.nan)
        for i, y in enumerate(ys):
            for j, x in enumerate(xs):
                z = complex(x, y)
                if abs(y) < 1e-9 and x >= 1:
                    B[i, j] = 5
                    continue
                v, br, est, kap, t = L.polylog(s, z) if dom == "polylog" else L.lerch_phi(z, s, a)
                B[i, j] = names.index(br)
                if br != "none":
                    gt = truth(dom, z, s, a)
                    if gt:
                        E[i, j] = max(abs(v - gt) / abs(gt), 1e-17)
        cm = matplotlib.colors.ListedColormap(colors)
        axes[0, col].imshow(B, origin="lower", extent=[-2.5, 2.5, -2.5, 2.5], cmap=cm, vmin=0, vmax=5)
        axes[0, col].set_title(title + ": branch")
        im = axes[1, col].imshow(np.log10(E), origin="lower", extent=[-2.5, 2.5, -2.5, 2.5], cmap="viridis", vmin=-17, vmax=-10)
        axes[1, col].set_title(title + ": log10 relative error (white: NaN)")
        fig.colorbar(im, ax=axes[1, col])
        for r in (0, 1):
            axes[r, col].set_xlabel("Re z")
            axes[r, col].set_ylabel("Im z")
    handles = [matplotlib.patches.Patch(color=c, label=n) for n, c in zip(["direct", "erdelyi", "hasse_dd", "uniform_ml", "inversion (a = 1)", "NaN"], colors)]
    axes[0, 0].legend(handles=handles, loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path_prefix + "region_map.png", dpi=120)


if __name__ == "__main__":
    t0 = time.time()
    out = open("lerch_blind_points.csv", "w", newline="")
    w = csv.writer(out)
    w.writerow(["domain", "branch", "rel_error", "estimate", "kappa", "z_re", "z_im", "s_re", "s_im", "a"])
    for arg in sys.argv[1:]:
        if arg.startswith("--seeds"):
            SEEDS = tuple(int(x) for x in sys.argv[sys.argv.index(arg) + 1].split(","))
        if arg.startswith("--domains"):
            DOMAINS = tuple(sys.argv[sys.argv.index(arg) + 1].split(","))
    for domain in DOMAINS:
        rows, skipped = run_domain(domain, w)
        summarise(domain, rows, skipped)
    out.close()
    if "polylog" not in DOMAINS or len(DOMAINS) > 1:
        hard_cases()
    if "--maps" in sys.argv:
        maps("lerch_")
    print("time %.0f s" % (time.time() - t0))
```

The accuracy of the double-double functions is checked by `check_dd.py` (needs `mpmath`) in [scripts/lerch_transcendent](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/tree/main/scripts/lerch_transcendent), with the csv of the blind points.

### A weighted tower of retarded Klein–Gordon kernels

A set of fields with masses a + k, each with weight z^k (a+k)^(-σ), has a retarded kernel that is one integral over a Lerch transcendent. The ingredients are known (see the end of the section); no priority is claimed.

**Setting.** 3+1 dimensions, □ = ∂t² − Δ, a > 0, abs(z) < 1, σ complex, Re ν > 3/2, τ = √(t² − r²). The retarded kernel of a single mass m is

```latex
(\Box + m^2)^{-\nu}_{\mathrm{ret}}(t,r) = \theta(t-r)\,\frac{\tau^{\nu-2}\, m^{2-\nu}\, J_{\nu-2}(m\tau)}{\pi\, 2^{\nu+1}\, \Gamma(\nu)} .
```

**1. The mass moves into an exponent.** Poisson's integral for the Bessel function gives

```latex
m^{2-\nu} J_{\nu-2}(m\tau) = \frac{(\tau/2)^{\nu-2}}{\sqrt{\pi}\,\Gamma(\nu - 3/2)} \int_{-1}^{1} (1-u^2)^{\nu-5/2}\, e^{im\tau u}\,du .
```

**2. The sum goes inside the integral.** With m = a + k the sum over k is the Lerch series on the circle of radius abs(z), so for G = Σ z^k (a+k)^(-σ) (□ + (a+k)²)^(-ν) retarded:

```latex
G(t,r) = \theta(t-r)\,\frac{\tau^{2\nu-4}}{\pi^{3/2}\, 2^{2\nu-1}\,\Gamma(\nu)\,\Gamma(\nu-3/2)}
\int_{-1}^{1} (1-u^2)^{\nu-5/2}\, e^{ia\tau u}\, \Phi\!\left(z e^{i\tau u}, \sigma, a\right) du .
```

The light-cone support is that of each single retarded kernel. The Feynman prescription m² − i0 does not give it: the Feynman propagator does not vanish outside the cone. For σ = 0 the function Φ reduces to the geometric series 1 / (1 − z e^(iτu)).

**3. Check.** `scripts/lerch_transcendent/check_tower_green.py` (needs `mpmath` and `python-flint`), with z = 0.6 e^(1.1 i), a = 1.3, Arb for Φ. The reference for the first row is the direct sum of 160 Bessel terms. The second row tests the single-mass kernel independently, through its Fourier–Laplace transform (m² + η²)^(-ν).

| Test | Points | Largest relative error |
| --- | --- | --- |
| integral against direct sum | ν = 3 and 2.7, σ = 0 and 2, τ = 0.4, 2 and 6 | 6e-26 |
| transform of one kernel | ν = 3, η = 1 and 2, k = 0 to 5 | 3e-24 |

**What is known.** Jankov and Pogány, [Integral representation of Schlömilch series](https://doi.org/10.7153/jca-01-08), J. Class. Anal. 1 (2012) 75–84, put the same Poisson integral inside sums Σ α_n J_ν((μ+n)x). Barvinsky and Solodukhin, [Echoing the extra dimension](https://arxiv.org/abs/hep-th/0307011), Nucl. Phys. B675 (2003) 159–178, sum a whole Kaluza–Klein tower of retarded propagators, with unit weights, and obtain a kernel supported inside the light cone.

**Limit.** The formula gives G from Φ. It is not a method to compute Φ.

### Audio demo: band-limited wavetable synthesizer

Evaluating **Φ(r e^(iθ), s, a)** around the circle **|z| = r < 1** produces an infinitely differentiable (**C^∞**) wavetable whose harmonic **k** has weight **r^k (a + k)^(-s)**. The full series has infinitely many harmonics: the wavetable is band-limited when the series is stopped at a harmonic **K** with **K · f₀** below the Nyquist frequency. The real part **Re Φ** (left channel) and imaginary part **Im Φ** (right channel) form a stereo Hilbert quadrature pair, while a non-zero imaginary exponent **Im(s) = τ ≠ 0** introduces logarithmic harmonic dispersion **(a + k)^(-iτ)**.


[lerch_arp_dm_hq (1).wav](https://github.com/user-attachments/files/36588350/lerch_arp_dm_hq.1.wav)

let's play more 

[lerch_tekno_acid_fade (2).mp3](https://github.com/user-attachments/files/36589582/lerch_tekno_acid_fade.2.mp3)



