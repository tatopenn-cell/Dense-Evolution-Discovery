# Heterogeneous-unit bivariate interpolation: dimensionless Lagrange ratios without spurious unit powers

In February 2020 [boostorg/math#314](https://github.com) (consolidated into the [boostorg/math#303](https://github.com) wishlist) requested support for distinct physical unit types (e.g. `boost::units::quantity`) across independent and dependent interpolation variables.

## Why Standard Barycentric Weights Fail With `Boost.Units`

Precomputing dimensional barycentric weights $w_i = 1 / \prod_{j \neq i}(x_i - x_j)$ multiplies $d$ differences $\Delta x$ inside a loop, generating compile-time unit powers $[X]^d$ that cannot be stored in a single C++ variable.

## Solution: Dimensionless Lagrange Ratios & Exact Tangent Units

Following the order-invariant Lagrange formulation (Gautschi 2012, eq. 6–7, also used in `ebst_lagrange_reference.md`), keeping numerator and denominator paired preserves dimensionless ratios $(x - x_j)/(x_i - x_j)$ at every step for bivariate grids $(X, Y) \to Z$:

$$\ell_i(x) = \prod_{j \neq i} \frac{x - x_j}{x_i - x_j}, \qquad \ell'_i(x) = \sum_{m \neq i} \frac{1}{x_i - x_m} \prod_{j \neq i, m} \frac{x - x_j}{x_i - x_j}.$$

Partial derivatives `partial_x(x, y)` and `partial_y(x, y)` automatically deduce `decltype(Z / X)` and `decltype(Z / Y)` at compile time without finite-difference truncation.


![Heterogeneous-unit bivariate interpolation surface and scale invariance](assets/unit_interpolation_2d.png)

## Measured Results (`double` vs. 256-bit certified `Arb` ground truth, unsorted nodes)

Evaluated for $E(T, V) = c_v T + a V^2$ at $(298.15\,\mathrm{K}, 0.022\,\mathrm{m}^3)$ on unsorted nodes (`scripts/unit_interpolation/test_unit_interpolator.cpp`):

| Quantity | Deduced Physical Unit | Computed Value (`double`) | Relative Error vs. `Arb-256` |
| :--- | :---: | :---: | :---: |
| $E(298.15\,\mathrm{K}, 0.022\,\mathrm{m}^3)$ | $[\mathrm{J}]$ | `3730.747` | $1.64 \times 10^{-16}$ |
| $\partial E / \partial T$ | $[\mathrm{J}/\mathrm{K}]$ | `12.5` | $5.68 \times 10^{-16}$ |
| $\partial E / \partial V$ | $[\mathrm{J}/\mathrm{m}^3 = \mathrm{Pa}]$ | `352.0` | $8.27 \times 10^{-14}$ |

- **Files:** `scripts/unit_interpolation/unit_interpolator.hpp` (Boost Software License 1.0), `scripts/unit_interpolation/test_unit_interpolator.cpp`.
