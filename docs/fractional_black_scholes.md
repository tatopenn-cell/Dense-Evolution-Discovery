# A time-fractional Black-Scholes price from one Fox H function

An **option** (a European call) pays S - K at a fixed date if the price S of an asset is above the **strike** K, and nothing otherwise. A model says how
likely each final price is, and the value of the option today follows from that.

In the Black-Scholes model the logarithm of the price spreads like heat. In the **time-fractional** version the heat equation has a time derivative of order
γ, with 0 < γ ≤ 1; γ = 1 is Black-Scholes. This page prices a whole curve of strikes in that model with the
[table for Mellin-Barnes integrals](mellin_table.md).

The files are in `scripts/mellin_table/frac_bs/`; run the commands from that folder.

## Step 1: the model

The final price is S_T = F exp(μ + Y), with F = S e^(rτ) the forward price, r the interest rate and τ the time to the date. Y is symmetric, with density

$$g(y) = \frac{1}{2\lambda}\, M_\nu\!\left(\frac{|y|}{\lambda}\right), \qquad \nu = \frac{\gamma}{2}, \qquad \lambda^2 = \frac{\sigma^2}{2}\,\tau^{\gamma} .$$

M is the M-Wright function, and g is the fundamental solution of the time-fractional diffusion equation (equation A.7 of
[Mainardi, Mura and Pagnini](https://arxiv.org/abs/1004.2950)). σ is the volatility. The number μ makes the mean of S_T equal to F:

$$\mu = -\log E_{\gamma}(\lambda^2),$$

where E is the Mittag-Leffler function. For γ = 1 this gives the Gaussian of Black-Scholes.

## Step 2: the tail is one Fox H function

The probability that matters is the tail of M:

$$T(u) = \int_u^{\infty} M_\nu(v)\,dv = \frac{1}{2\pi i} \int_L \frac{\Gamma(s)}{\Gamma(1 + \nu s)}\, u^{-s}\, ds = H^{1,0}_{1,1}\!\left[u \,\middle|\, \begin{matrix} (1, \nu) \\ (0, 1) \end{matrix}\right].$$

A table holds the two Gamma functions, and each new u is cheap.

```cpp
#include <cstdio>
#include "../fox_h_table.hpp"
int main() {
  const special_mellin::FoxTable t(1, 0, {{1.0, 0.4}}, {{0.0, 1.0}});
  std::printf("%.12f\n", t({1.0, 0.0}).real());
}
```

This prints `0.455219928408`, the tail T(1) for γ = 0.8.

## Step 3: from the tail to the price

With k = log(K/F) - μ and z = k/λ, the two terms of the payoff combine and the price is one integral of T. For z ≥ 0:

$$C = e^{-r\tau} F e^{\mu}\, \frac{\lambda}{2} \int_z^{\infty} e^{\lambda u}\, T(u)\, du .$$

For z < 0:

$$C = e^{-r\tau}(F - K) + e^{-r\tau} F e^{\mu}\, \frac{\lambda}{2} \int_{|z|}^{\infty} e^{-\lambda u}\, T(u)\, du .$$

The strike enters only through the end of the integral. So a curve of strikes is one running sum: the strikes are sorted by |z|, and each new one adds the
piece up to the previous one, with 8 Gauss points on each panel.

```bash
clang++ -O2 -std=c++17 fbs.cpp -o fbs
./fbs > prices.csv
python check.py
```

`fbs.cpp` prices 101 strikes from 50 to 200 and prints the times. `check.py` needs mpmath; it integrates the payoff against the series of M in high
precision at 11 strikes, compares γ = 1 with the Black-Scholes formula at all 101, and writes `errors.csv`.

## Results

Spot 100, rate 3%, volatility 20%, one year. Times on an Intel i5-8250U, Windows, clang through zig.

| γ | price at strike 101 | largest error | values of T | curve of 101 strikes | building the table |
|---|---:|---:|---:|---:|---:|
| 1 | 8.918472 | 1.6e-14 | 968 | 4.8 ms | 5.0 ms |
| 0.8 | 8.919599 | 1.8e-14 | 1080 | 4.2 ms | 4.8 ms |
| 0.6 | 8.842791 | 1.5e-14 | 1208 | 4.1 ms | 4.7 ms |

The largest error is against the high-precision integral at 11 strikes. For γ = 1 the largest difference from the Black-Scholes formula over all 101 strikes
is 1.6e-14.

![Call price against the strike for three values of the order, and the difference from Black-Scholes](assets/fractional_black_scholes/curves.png)

The cost of one value of T, with the table and with the [adaptive routine](mittag_leffler_mellin.md) that computes the Gamma functions again each time:

| ν | table | adaptive routine | largest difference |
|---|---:|---:|---:|
| 0.5 | 4.5 µs | 1230 µs | 2.2e-15 |
| 0.4 | 3.7 µs | 944 µs | 2.4e-15 |
| 0.3 | 3.2 µs | 835 µs | 2.9e-15 |

```bash
clang++ -O2 -std=c++17 timing.cpp -o timing
./timing
python draw.py
```

## Limits

1. **One model.** The reduction is for this time-fractional model. It does not cover Heston, SABR or rough volatility.
2. **One date.** μ is chosen so that the mean is right at the date τ; the page does not build a process that keeps it right at every date together.
3. **T depends on γ only.** With γ fixed, T could be tabulated once by any method. The table of Gamma functions helps when γ changes, as in a calibration.
4. **No comparison with Fourier methods**, which also price a curve of strikes at once.
5. **Measured cases only:** the market above, three values of γ, one laptop. The times change by some tens of per cent between runs.
6. **European calls only.**
