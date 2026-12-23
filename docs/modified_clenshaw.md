# Modified Clenshaw recurrence for 3-term special functions: structure/residual splitting and dynamic renormalization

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
| Bessel $J_k(x)$, minimal solution | $x = 4.5$ | $1.5 \times 10^{-16}$ | Backward, without the dominant $Y_k$ |
| Bessel $J_k(x)$, turning point $k = x$ | $x = 12$ | $1.1 \times 10^{-16}$ | Oscillatory to evanescent |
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

## Details & Limits

- **Scope:** Standalone header-only C++17 (`scripts/modified_clenshaw/modified_clenshaw.hpp`, Boost Software License 1.0) templated over real, complex, and multiprecision types with $O(1)$ auxiliary memory.
- **Near $x = \pm 1$:** on these series at $N \le 80$ the classic and the modified recurrence both stay near $10^{-15}$ (left panel); the Hermite series up to $N = 110$ gives the same values with both (right panel). The difference shows where a scale leaves the range of `double`.
- **Limits:** Regime switching between $+1$ Reinsch, $-1$ Reinsch, and dynamic power-of-2 renormalization currently inspects midpoint recurrence coefficients $(\alpha_{N/2}, \beta_{N/2+1})$; recurrences with turning points inside $[1, N]$ (such as oscillatory-to-evanescent Bessel transitions at large order) benefit from per-step local regime selection.
- **Files:** `scripts/modified_clenshaw/modified_clenshaw.hpp`, `scripts/modified_clenshaw/test_universal_clenshaw.cpp`, `arb_reference.hpp`, `test_arb_suite.cpp`, `measure.cpp`, `make_page.py`, `modified_clenshaw.csv`. The figures above come from Clang (`zig c++ -O3`, Windows).
