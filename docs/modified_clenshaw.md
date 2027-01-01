# Modified Clenshaw recurrence for 3-term special functions: structure/residual splitting and dynamic renormalization

![Three wave packets moving in a harmonic oscillator, drawn twice: with the modified recurrence the picture is complete, with the classic one the values beyond position 38 are missing](assets/modified_clenshaw/carpet.png)

In the figure, three wave packets swing in a harmonic oscillator. Each point is the squared modulus of a sum of 1151 Hermite functions, ψ(x, t) = Σ c_k e^(−i(k+½)t) ψ_k(x), with position across and time upwards. **Above** it is computed with `modified_clenshaw_log` of this page. **Below** it is computed with the classic Clenshaw recurrence, which has no value in 23.7 % of the picture, the teal area beyond about |x| = 38, where two of the packets turn back: there ψ₀ is too small for a `double` and the backward values are too large.

With the header no point is without a value. At 25 points drawn at random (seed 7) where the result is above 1e-6, the largest relative difference from a sum in 50 digits is 2.0e-11. The figure is drawn by `python carpet.py` in `scripts/modified_clenshaw/`, which compiles `carpet.cpp` and writes `carpet.csv`.

## The recurrence

In January 2020 C. Kormanyos and N. Thompson listed *"Modified Clenshaw recurrence for all special functions governed by 3-term recurrence relations"* as the opening item of the feature wishlist in [boostorg/math#303](https://github.com/boostorg/math/issues/303).

Standard backward Clenshaw evaluates $S(x) = \sum_{k=0}^N c_k P_k(x)$ for $P_{k+1} = \alpha_k P_k + \beta_k P_{k-1}$ without computing individual $P_k(x)$, but suffers from catastrophic cancellation near boundary regimes ($\alpha_k + \beta_{k+1} \to +1$ or $\alpha_k - \beta_{k+1} \to -1$) and mantissa loss or overflow when the dominant eigenvalue $|\lambda_k| \neq 1$ (e.g., Hermite polynomials at large $x$, or complex arguments $z \in \mathbb{C}$).

## Method: Inverse Structure / Residual Splitting

Inspired by the structure-vs.-randomness dichotomy (T. Tao, `arXiv:math/0512114`)—applied here in the inverse direction of `bernoulli_crt.md`—we isolate the dominant spectral mode of the recurrence before propagating the backward state:

1. **Positive boundary regime ($\alpha_k + \beta_{k+1} \approx +1$, e.g., $x \to +1$):** Reinsch/Abel discrete difference recurrence $d_k = b_k - b_{k+1}$ eliminates boundary subtraction cancellation:
   $$d_k = c_k + (\alpha_k - 1)b_{k+1} + \beta_{k+1}(b_{k+1} - d_{k+1}), \qquad b_k = b_{k+1} + d_k.$$
2. **Alternating boundary regime ($\alpha_k - \beta_{k+1} \approx -1$, e.g., $x \to -1$):** Conjugate sum recurrence $s_k = b_k + b_{k+1}$ preserves full precision at $x = -1 + \varepsilon$:
   $$s_k = c_k + (\alpha_k + 1)b_{k+1} + \beta_{k+1}(s_{k+1} - b_{k+1}), \qquad b_k = s_k - b_{k+1}.$$
3. **General variable-coefficient / complex regime:** the backward state is kept near 1 and its power of two in an integer, applied once to the final sum, as in the recurrence for ${}_1F_1$ with negative integer parameters of Boost.Math (commit [1757ade](https://github.com/boostorg/math/commit/1757ade3458ab6f16ba1b58165a705dccd63071a)). A coefficient much larger than the state raises the exponent before it is added, so a tiny trailing coefficient does not overflow the next one:
   $$b_k = 2^{e} \tilde b_k, \qquad \tilde b_k = 2^{-e} c_k + \alpha_k \tilde b_{k+1} + \beta_{k+1} \tilde b_{k+2}.$$

![Modified Clenshaw precision and overflow stability](assets/modified_clenshaw_precision.png)

## Measured Results (`double` against `mpmath` at 60 digits, $N = 60$, $c_k = \frac{1}{k+1}$)

| Family / Regime | Argument | Relative error | Notes |
| :--- | :--- | :---: | :--- |
| Legendre $P_k(x)$, classic Clenshaw | $x = -1 + 10^{-14}$ | $1.3 \times 10^{-16}$ | Standard backward recurrence |
| Legendre $P_k(x)$, modified | $x = -1 + 10^{-14}$ | $1.9 \times 10^{-16}$ | Conjugate $-1$ boundary regime |
| Chebyshev $T_k(x)$, $+1$ Reinsch | $x = 1 - 10^{-14}$ | $1.1 \times 10^{-15}$ | $d_k = b_k - b_{k+1}$ |
| Chebyshev $T_k(x)$, $-1$ Reinsch | $x = -1 + 10^{-14}$ | $5.4 \times 10^{-17}$ | $s_k = b_k + b_{k+1}$ |
| Hermite $H_k(x)$ | $x = 3.5$ | $4.5 \times 10^{-16}$ | Sum about $2.4 \times 10^{50}$ |
| Laguerre $L_k(x)$ | $x = 2.2$ | $3.8 \times 10^{-16}$ | Variable $\alpha_k, \beta_k$ |
| Bessel $J_k(x)$, minimal solution | $x = 4.5$ | $2.9 \times 10^{-16}$ | Backward, without the dominant $Y_k$ |
| Bessel $J_k(x)$, turning point $k = x$ | $x = 12$ | $3.2 \times 10^{-16}$ | Oscillatory to evanescent |
| Bessel $J_k(x)$ | $x = 30$ | $5.6 \times 10^{-17}$ | Oscillatory up to $k = 30$ |
| Bessel $J_k(x)$ | $x = 40$ | $2.5 \times 10^{-16}$ | Oscillatory up to $k = 40$ |
| Bessel $J_k(x)$ | $x = 100$ | $6.1 \times 10^{-15}$ | All the terms oscillate |
| Bessel $J_k(x)$, zero of $J_0$ | $x = 2.4048\ldots$ | $8.8 \times 10^{-17}$ | Normalized with $J_1$ |
| Jacobi $P_k^{(1.5, 0.5)}(x)$ | $x = 1 - 10^{-13}$ | $2.7 \times 10^{-15}$ | One `(alpha_k, beta_k)` functor |
| Chebyshev $T_k(z)$ | $z = 0.8 + 0.4i$ | $1.8 \times 10^{-15}$ | Sum about $8.9 \times 10^{11}$ |
| Chebyshev, $c_{100} = 10^{-300}$, $c_{40} = 10^{100}$ only | $x = 3$ | $3.0 \times 10^{-16}$ | Sum about $2.1 \times 10^{130}$ |

The values are written to `scripts/modified_clenshaw/modified_clenshaw.csv`:

```
cd scripts/modified_clenshaw
g++ -O3 -std=c++17 measure.cpp -o measure
./measure > measure.txt
python make_page.py measure.txt
```

## The minimal solution: Bessel functions

$J_k(x)$ is the solution of its recurrence that becomes small for $k > x$, so it is computed backward from a high index and then normalized. `modified_clenshaw_minimal(c, alpha, beta, p0, p1)` takes both first values. The starting index comes from the recurrence itself: it is run forward from N until the growing solution has passed the precision of the type, and the function returns NaN if that does not happen. The sum is normalized with p0 or p1, the larger of the two. The cost grows with x, because the start lies beyond it.

**A correction.** Until this version the function started at the fixed index N + 24 and normalized with p0 alone. It gave wrong values with no warning when x was well above N + 24 (relative error 0.10 at x = 100 with N = 60, and 1.6 with N = 20), and at the zeros of $J_0$ (2.5 with N = 60). The argument list has changed: `p1` is now required.

## Where the classic recurrence fails: Hermite functions

The Hermite functions $\psi_k(x) = H_k(x)\,e^{-x^2/2} / \sqrt{2^k k! \sqrt\pi}$, the eigenfunctions of the harmonic oscillator, stay bounded, but they start from $\psi_0 = \pi^{-1/4} e^{-x^2/2}$, about $3 \times 10^{-314}$ at $x = 38$. The backward values $b_k$ make up for it and pass $10^{308}$: the classic recurrence returns `nan`, the modified one keeps their power of two in an integer.

| $x$ | $N$ | $c_k$ | Exact sum | Classic, relative error | Modified, relative error |
| :--- | :--- | :--- | :---: | :---: | :---: |
| 37.6 | 800 | $1/(k+1)$ | 0.00903 | $6.1 \times 10^{-14}$ | $6.1 \times 10^{-14}$ |
| 37.6 | 2000 | $1$ | 6.25 | $5.7 \times 10^{-14}$ | $5.7 \times 10^{-14}$ |
| 38 | 800 | $1/(k+1)$ | 0.00809 | `nan` | $8.3 \times 10^{-11}$ |
| 38 | 800 | $1$ | 5.81 | `nan` | $8.4 \times 10^{-11}$ |
| 38 | 2000 | $1/(k+1)$ | 0.00852 | `nan` | $8.3 \times 10^{-11}$ |
| 38 | 2000 | $1$ | 6.15 | `nan` | $8.5 \times 10^{-11}$ |

All rows are in `modified_clenshaw_hermite.csv`.

- At $x = 38$, $\psi_0$ is a subnormal number with few digits, which limits the error to about $10^{-10}$.
- Beyond $x \approx 38.6$, $\psi_0$ is zero in `double`: the logarithms of the starting values are needed.
- With the classic recurrence the coefficients can be scaled by hand, for example by $2^{-600}$, if the need is known in advance.
- The two boundary regimes near $\pm 1$ do not rescale: the protection is that of the general regime.

## Starting values outside the range of `double`

`modified_clenshaw_log` takes $\ln P_0$ and $\ln P_1$ in place of $P_0$ and $P_1$, with two optional signs for real types:

```cpp
modified_clenshaw_log(c, alpha, beta, ln_p0, ln_p1, sign0, sign1);
```

| $x$ | $N$ | $c_k$ | Exact sum | With logarithms | With $p_0$, $p_1$ |
| :--- | :--- | :--- | :---: | :---: | :---: |
| 38 | 800 | $1/(k+1)$ | 0.00809 | $2.2 \times 10^{-14}$ | $8.3 \times 10^{-11}$ |
| 40 | 1200 | $1$ | 6.34 | $2.5 \times 10^{-14}$ | $1.0$ |
| 100 | 6000 | $1$ | 9.78 | $7.9 \times 10^{-13}$ | $1.0$ |
| 100 | 10000 | $1$ | 10.1 | $7.7 \times 10^{-13}$ | `nan` |
| 500 | 130000 | $1/(k+1)$ | 0.000182 | $1.2 \times 10^{-11}$ | $1.0$ |
| 500 | 130000 | $1$ | 22.7 | $1.2 \times 10^{-11}$ | $1.0$ |

Relative errors; all rows are in `modified_clenshaw_log.csv`.

- The terms that matter reach about $N = x^2/2$: with fewer, the sum is far below the range of `double`.
- The error grows with $x$ because $\ln \psi_0 \approx -x^2/2$ is itself a rounded `double`.

## Prepared for Boost.Math

The scaled recurrence written as a Boost.Math contribution is in [clenshaw.patch](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/blob/main/scripts/modified_clenshaw/boost/clenshaw.patch), made against `develop` at commit `82eda2293`. It has not been proposed to Boost.

It adds `boost::math::tools::clenshaw_recurrence`, `clenshaw_recurrence_log` and `clenshaw_recurrence_minimal`, a test, a compile test, the lines in `test/Jamfile.v2`, a QuickBook page and a release note. Apply it from the root of a Boost.Math clone with `git apply clenshaw.patch`.

GCC 13.3 on Kaggle, with Boost 1.89 for the other libraries, builds and runs both tests with no errors and no warnings in the new files in `c++17`, `gnu++17`, `c++20`, `c++23` and `gnu++23`. clang (`zig c++`) on Windows with `c++17` also runs the test with no errors.

### Three differential equations in a basis of eigenfunctions

A solution expanded in the eigenfunctions of the operator is kept as its vector of coefficients and rebuilt at any point with the recurrence. The coefficients come from the right hand side, by quadrature; the exact solution is used only to measure the error.

| equation | exact solution | eigenfunctions | coefficients | largest error |
|---|---|---|---:|---:|
| ((1 - x^2) u')' = f on (-1, 1) | exp(x) - sinh(1) | Legendre | 15 | 7.5e-15 |
| (1 - x^2) u'' - x u' - u = f on (-1, 1) | exp(x) | Chebyshev | 15 | 1.3e-15 |
| -u'' + x^2 u = f on the line, checked on [-10, 16] | exp(-(x - 3)^2 / 2) | Hermite functions | 50 | 1.7e-15 |

The third one uses `clenshaw_recurrence_log`, so that the first Hermite function, which underflows far from zero, is passed as its logarithm. The errors at other numbers of coefficients are in [results_gcc.csv](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/blob/main/scripts/modified_clenshaw/ode/results_gcc.csv), from [clenshaw_ode_example.cpp](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/blob/main/scripts/modified_clenshaw/ode/clenshaw_ode_example.cpp) built with g++ 13.3. The same three cases are a test in `test_clenshaw.cpp`, with tolerance 1e-13.

The vector of coefficients with the program gives an upper bound on the description length of the solution, not its Kolmogorov complexity.

### The limit of the ordinary recurrence

**Minimal solutions need their own function.** `clenshaw_recurrence` is not suitable for a solution that decays while another one grows. With the Bessel functions J_k(x), starting values J_0 and J_1, and c_k = 1/(k+1), its relative error in `double` is:

| x | n = 10 | n = 30 | n = 60 |
|---:|---:|---:|---:|
| 0.5 | 3.3e-07 | 4.2e+30 | 2.9e+97 |
| 2 | 5.4e-12 | 4.8e+13 | 3.0e+62 |
| 10 | 4.5e-16 | 1.3e-06 | 4.2e+21 |
| 40 | 3.8e-17 | 1.6e-16 | 4.4e-12 |

No error is raised. The program is [bessel_limit.cpp](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/blob/main/scripts/modified_clenshaw/boost/bessel_limit.cpp).

`clenshaw_recurrence_minimal` is the function for this case. It is Miller's backward recurrence: the starting index comes from the recurrence itself, and the sum is normalized with p0 or p1, the larger of the two. It raises the evaluation error of the policy when no solution grows fast enough to find a start. p0 and p1 must belong to the minimal solution, which the function cannot check.

The test compares it with Bessel sums in `cpp_bin_float_100` at x = 0.5, 2, 2.404825557695773, 4.5, 10, 40 and 100, with up to 61 terms. The tolerance is 100 ulp for `float`, `double` and `long double`: g++ 13 reaches 70 ulp in `double` at x = 100, where the terms are more than 20 times the sum.

![ULP plot of the Bessel sum of 31 terms in double](assets/modified_clenshaw/clenshaw_minimal_bessel_double.svg)

The plot is made by [ulp_minimal.cpp](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/blob/main/scripts/modified_clenshaw/boost/ulp_minimal.cpp) with `ulps_plot.hpp`: 31 terms at 1,000 points from 0.5 to 40, against `cpp_bin_float_50`, with the vertical axis clipped at 50 ulp. It was built with clang.

The two plots are made by [ulp.cpp](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/blob/main/scripts/modified_clenshaw/boost/ulp.cpp) with `ulps_plot.hpp` of Boost.Math: a Legendre sum of 61 terms at 20,000 points from -0.99 to 0.99, against the forward sum in `cpp_bin_float_100`. The vertical axis is the error in ulp.

![ULP plot of the Legendre sum in double](assets/modified_clenshaw/clenshaw_legendre_double.svg)

![ULP plot of the Legendre sum in float](assets/modified_clenshaw/clenshaw_legendre_float.svg)

Not tried: a build with `b2`, the build of the documentation, MSVC, and other platforms.

## Details & Limits

- **Scope:** Standalone header-only C++17 (`scripts/modified_clenshaw/modified_clenshaw.hpp`, Boost Software License 1.0) templated over real, complex, and multiprecision types with $O(1)$ auxiliary memory.
- **Near $x = \pm 1$:** on these series at $N \le 80$ the classic and the modified recurrence both stay near $10^{-15}$ (left panel); the Hermite series up to $N = 110$ gives the same values with both (right panel). The difference shows where a scale leaves the range of `double`.
- **Limits:** Regime switching between $+1$ Reinsch, $-1$ Reinsch, and dynamic power-of-2 renormalization currently inspects midpoint recurrence coefficients $(\alpha_{N/2}, \beta_{N/2+1})$; recurrences with turning points inside $[1, N]$ (such as oscillatory-to-evanescent Bessel transitions at large order) benefit from per-step local regime selection.
- **Files:** `scripts/modified_clenshaw/modified_clenshaw.hpp`, `scripts/modified_clenshaw/test_universal_clenshaw.cpp`, `arb_reference.hpp`, `test_arb_suite.cpp`, `measure.cpp`, `make_page.py`, `modified_clenshaw.csv`, `modified_clenshaw_hermite.csv`, `modified_clenshaw_log.csv`. The figures above come from Clang (`zig c++ -O3`, Windows).
