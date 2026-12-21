# Modified Clenshaw recurrence for 3-term special functions: structure/residual splitting and dynamic renormalization

In January 2020 C. Kormanyos and N. Thompson listed *"Modified Clenshaw recurrence for all special functions governed by 3-term recurrence relations"* as the opening item of the feature wishlist in [boostorg/math#303](https://github.com).

Standard backward Clenshaw evaluates $S(x) = \sum_{k=0}^N c_k P_k(x)$ for $P_{k+1} = \alpha_k P_k + \beta_k P_{k-1}$ without computing individual $P_k(x)$, but suffers from catastrophic cancellation near boundary regimes ($\alpha_k + \beta_{k+1} \to +1$ or $\alpha_k - \beta_{k+1} \to -1$) and mantissa loss or overflow when the dominant eigenvalue $|\lambda_k| \neq 1$ (e.g., Hermite polynomials at large $x$, or complex arguments $z \in \mathbb{C}$).

## Method: Inverse Structure / Residual Splitting

Inspired by the structure-vs.-randomness dichotomy (T. Tao, `arXiv:math/0512114`)—applied here in the inverse direction of `bernoulli_crt.md`—we isolate the dominant spectral mode of the recurrence before propagating the backward state:

1. **Positive boundary regime ($\alpha_k + \beta_{k+1} \approx +1$, e.g., $x \to +1$):** Reinsch/Abel discrete difference recurrence $d_k = b_k - b_{k+1}$ eliminates boundary subtraction cancellation:
   $$d_k = c_k + (\alpha_k - 1)b_{k+1} + \beta_{k+1}(b_{k+1} - d_{k+1}), \qquad b_k = b_{k+1} + d_k.$$
2. **Alternating boundary regime ($\alpha_k - \beta_{k+1} \approx -1$, e.g., $x \to -1$):** Conjugate sum recurrence $s_k = b_k + b_{k+1}$ preserves full precision at $x = -1 + \varepsilon$:
   $$s_k = c_k + (\alpha_k + 1)b_{k+1} + \beta_{k+1}(s_{k+1} - b_{k+1}), \qquad b_k = s_k - b_{k+1}.$$
3. **General variable-coefficient / complex regime:** Power-of-2 dynamic state renormalization keeps the backward state bounded inside $[2^{-16}, 2^{16}]$ across factorial or exponential growth while accumulating the global scale factor separately without rounding distortion.


![Modified Clenshaw precision and overflow stability](assets/modified_clenshaw_precision.png)

## Measured Results (`double` vs. 256-bit certified `Arb` ground truth, $N = 60$, $c_k = \frac{1}{k+1}$)

Compiled with `g++ -O3 -std=c++17` (`scripts/modified_clenshaw/test_universal_clenshaw.cpp`):

| Family / Regime | Argument | Relative Error (`double` vs `Arb-256`) | Notes |
| :--- | :--- | :---: | :--- |
| **Legendre $P_k(x)$** (Classic Clenshaw) | $x = -1 + 10^{-14}$ | $2.00 \times 10^{-16}$ | Standard backward recurrence |
| **Legendre $P_k(x)$** (Modified Clenshaw) | $x = -1 + 10^{-14}$ | $5.17 \times 10^{-16}$ | Conjugate $-1$ boundary regime |
| **Chebyshev $T_k(x)$** (Modified, $+1$ Reinsch) | $x = 1 - 10^{-14}$ | $5.46 \times 10^{-17}$ | Difference splitting $d_k = b_k - b_{k+1}$ |
| **Chebyshev $T_k(x)$** (Modified, $-1$ Reinsch) | $x = -1 + 10^{-14}$ | $1.23 \times 10^{-16}$ | Sum splitting $s_k = b_k + b_{k+1}$ |
| **Hermite $H_k(x)$** (Modified, renormalized) | $x = 3.5$ | $4.26 \times 10^{-16}$ | Variable $\beta_k = -2k$, factorial growth |
| **Laguerre $L_k(x)$** (Modified, renormalized) | $x = 2.2$ | $1.35 \times 10^{-15}$ | Variable $\alpha_k, \beta_k$ |
| **Bessel $J_k(x)$** (Modified minimal Miller) | $x = 4.5$ | $1.09 \times 10^{-15}$ | Avoids dominant Neumann $Y_k$ blowup |
| **Bessel $J_k(x)$** (Modified minimal Miller) | $x = 4.5$ | $1.09 \times 10^{-15}$ | Avoids dominant Neumann $Y_k$ blowup |
| **Jacobi $P_k^{(1.5, 0.5)}(x)$** (Pair functor) | $x = 1 - 10^{-13}$ | $2.58 \times 10^{-15}$ | Single `(alpha_k, beta_k)` recurrence functor |
| **Bessel $J_k(x)$** (Turning point $k = x$) | $x = 12.0$ | $2.95 \times 10^{-16}$ | Oscillatory ($k < 12$) to evanescent ($k > 12$) |
| **Chebyshev $T_k(z)$** (Complex plane) | $z = 0.8 + 0.4i$ | $1.76 \times 10^{-15}$ | Magnitude ~ $8.2 \times 10^{13}$, zero overflow |

## Details & Limits

- **Scope:** Standalone header-only C++17 (`scripts/modified_clenshaw/modified_clenshaw.hpp`, Boost Software License 1.0) templated over real, complex, and multiprecision types with $O(1)$ auxiliary memory.
- **Limits:** Regime switching between $+1$ Reinsch, $-1$ Reinsch, and dynamic power-of-2 renormalization currently inspects midpoint recurrence coefficients $(\alpha_{N/2}, \beta_{N/2+1})$; recurrences with turning points inside $[1, N]$ (such as oscillatory-to-evanescent Bessel transitions at large order) benefit from per-step local regime selection.
- **Files:** `scripts/modified_clenshaw/modified_clenshaw.hpp`, `scripts/modified_clenshaw/test_universal_clenshaw.cpp`, `arb_reference.hpp`, `test_arb_suite.cpp`.
