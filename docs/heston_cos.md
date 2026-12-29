# A European option under the Heston model with the COS method, in C++17

![Four maps: the largest error for each number of terms and width of the range, and the error over strike and maturity for three of those settings](assets/heston_cos/maps.png)

A **European call** gives the right to buy an asset at a fixed price, the strike K, at a fixed date, the maturity T. In the **Heston model** the variance of the asset is itself random. There is no closed formula for the price, but there is one for the characteristic function, the Fourier transform of the distribution of the logarithm of the price.

The **COS method** of Fang and Oosterlee writes that distribution as a series of cosines on an interval, so that the price becomes a short sum. This page is a header, `scripts/heston_cos/heston_cos.hpp`, without dynamic memory, with the error of its prices measured over strikes and maturities.

## Step 1: three prices

Run it from `scripts/heston_cos/`.

```cpp
#include <cstdio>

#include "heston_cos.hpp"

int main()
{
   const heston::model m = {100, 0, 0, 1.5768, 0.0398, 0.5751, -0.5711, 0.0175};
   const double strikes[3] = {80, 100, 120};
   double prices[3];
   heston::price(m, 1.0, strikes, 3, 768, true, prices, 30);
   for (int j = 0; j < 3; ++j) std::printf("%.0f %.8f\n", strikes[j], prices[j]);
}
```

It prints:

```text
80 21.23663876
100 5.78515543
120 0.48282814
```

The model is, in this order: asset price, interest rate, dividend yield, speed of mean reversion, long-run variance, volatility of the variance, correlation, initial variance. Then come the maturity, the strikes, how many they are, the number of terms N, `true` for calls, the output, and the half width L of the interval in standard deviations. These are the parameters of the test of the article.

## Step 2: two numbers to choose

- **N, the number of terms.** More terms follow the distribution more closely.
- **L, the width.** The distribution is cut outside c₁ ± L √c₂, where c₁ and c₂ are its mean and variance. What is cut is lost, whatever N is.

Largest error of the call price over 2,091 pairs of strike (50 to 150) and maturity (0.05 to 10 years), asset price 100:

| L | N = 192 | N = 384 | N = 768 |
|---:|---:|---:|---:|
| 12 | 3.9e-5 | 3.9e-5 | 3.9e-5 |
| 16 | 9.0e-7 | 6.6e-7 | 6.6e-7 |
| 20 | 3.9e-6 | 1.1e-8 | 1.1e-8 |
| 30 | 1.9e-4 | 1.0e-7 | 5.3e-13 |

A wider interval needs more terms. With L = 12 and any N the error stops at 3.9e-5; with L = 30 and N = 192 it is worse than with L = 12. Choose the two together: (192, 16), (384, 20) or (768, 30).

## Step 3: against the article

The article prices this call at the money and gives reference values for two maturities:

| T | article | reference of this page |
|---:|---:|---:|
| 1 | 5.785155450 | 5.785155434 |
| 10 | 22.318945791 | 22.318945791 |

It also gives the error of the method against N, with L = 12. At T = 10 the header follows it until about 1e-8. **At T = 1 it does not:** with L = 12 the error of this header stops at 3.9e-5, while the article reports 3.2e-7 with 192 terms. The reason was not found. With a wider interval the header passes that accuracy (table above). All the values are in `check_paper.csv`.

## Step 4: the reference

The errors are measured against the Lewis integral of the same characteristic function, computed with a Gauss-Legendre rule. It shares no code with the header. Two checks on it:

| check | largest difference |
|---|---:|
| reference against the same integral in mpmath, 12 points | 3.4e-14 |
| characteristic function against its Riccati equations solved step by step, 9 points | 1.6e-10 |

Run `python check.py` to repeat them and to draw the maps. It needs `numpy`, `mpmath`, `matplotlib` and a compiler in `CXX`.

## Limits

1. **One set of parameters.** The table of N and L holds for the parameters of Step 1. Others need their own measurement.
2. **No error estimate.** The header does not say when N or L are too small.
3. **European options only,** and no sensitivities (the "Greeks").
4. **Timings were not measured.**
5. **One compiler.** The runs were made with clang (`zig c++`) on Windows.

## Details

Calls are computed from puts by put-call parity, as the article advises. The interval is centred on the distribution of the logarithm of the price over each strike, so that strikes far from the asset price lose nothing more; at the money it is the interval of the article. The variance c₂ is obtained numerically from the characteristic function near zero. The numbers are in `width.csv` and `map.csv`.

## References

- F. Fang, C. W. Oosterlee, "A novel pricing method for European options based on Fourier-cosine series expansions", SIAM Journal on Scientific Computing 31 (2008) 826-848; read in the [copy of the CWI repository](https://ir.cwi.nl/pub/13283/13283D.pdf).
- The reference integral is the one known under the name of A. L. Lewis (2000); the book was not read for this page, and the integral is checked against the values of the article.
