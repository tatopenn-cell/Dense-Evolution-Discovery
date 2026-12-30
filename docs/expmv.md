# The action of the matrix exponential on a vector, in C++17

![Four maps: the error and the number of matrix-vector products for a convection-diffusion matrix and for a 2 by 2 non-normal matrix](assets/expmv/maps.png)

The solution of the linear system `y' = A y` with `y(0) = b` is `y(t) = exp(tA) b`. For a large sparse matrix A the matrix `exp(tA)` is full and too large to build, but its **action** on b needs only products of A with vectors.

This page is a small header, `scripts/expmv/expmv.hpp`, with the algorithm of Al-Mohy and Higham: cut the time into s steps, and in each step apply the first m terms of the Taylor series of the exponential. The entries can be real or complex. It is a prototype of what [Eigen issue 2638](https://gitlab.com/libeigen/eigen/-/issues/2638) asks for, without using Eigen.

## Step 1: one vector

Run it from `scripts/expmv/`.

```cpp
#include <cstdio>

#include "expmv.hpp"

int main()
{
   const expmv::csr a = {3, {0, 2, 5, 7}, {0, 1, 0, 1, 2, 1, 2}, {-2, 1, 1, -2, 1, 1, -2}};
   expmv::info used{};
   const auto x = expmv::action(a, 1.0, {1, 0, 0}, &used);
   std::printf("%.15f %.15f %.15f\n", x[0], x[1], x[2]);
   std::printf("degree %zu, steps %zu, products %zu\n", used.degree, used.steps, used.products);
}
```

It prints:

```text
0.215060185905783 0.185179115395620 0.079724902669170
degree 25, steps 1, products 22
```

The three numbers agree in all the printed digits with the exponential computed by [Arb](https://arblib.org).

The matrix is given by rows (CSR): its size, where each row starts, the column of each entry and its value. Each column appears at most once in a row. For complex entries the type is `expmv::basic_csr<std::complex<double>>`, and t and b are complex too.

## Step 2: how the two numbers are chosen

The article gives, for each degree m, a largest norm θ_m that the series of degree m can take with an error of the size of the rounding of `double`. The header takes the degrees 5, 10, ..., 55 of its Table 3.1, and for each needs `s = ceil(norm / θ_m)` steps. It chooses the pair with the smallest m·s. Before that it subtracts from A the mean of its diagonal, and it stops a series when two terms in a row are negligible.

The norm can be `‖tA‖₁`, but for a non-normal matrix the powers of A grow much more slowly than the norm says. The article therefore uses `α_p = max(d_p, d_{p+1})`, with `d_p = ‖A^p‖^(1/p)`, for p from 2 to 8. The header estimates each `‖A^p‖₁` with a few products by A and by its adjoint, without building `A^p`. When `‖tA‖₁` is below about 63, the estimates would cost more than they save, and the norm is used directly.

## Step 3: against ball arithmetic

Relative error in the 1-norm against `exp(tA) b` computed by Arb, with b a vector of ones. "Norm only" is the header with the estimate switched off, by passing `false` as the last argument of `expmv::action`.

| matrix | n | t | ‖tA‖₁ | error, norm only | products, norm only | error | products | products of the estimate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| diffusion, symmetric | 30 | 0.1 | 384 | 3.1e-14 | 920 | 3.1e-14 | 920 | 236 |
| convection-diffusion | 30 | 0.1 | 502 | 4.5e-14 | 1,387 | 3.3e-14 | 1,367 | 220 |
| random dense, seed 7 | 30 | 1 | 31.9 | 3.4e-16 | 86 | 1.2e-15 | 37 | 220 |
| skew-symmetric, seed 7 | 30 | 1 | 39.4 | 1.6e-15 | 119 | 1.4e-14 | 83 | 254 |
| skew-symmetric, seed 7 | 30 | 10 | 394 | 7.9e-15 | 1,191 | 2.6e-13 | 728 | 254 |
| 2 × 2 non-normal, a = 1e4 | 2 | 1 | 1.0e4 | 4.5e-15 | 6,137 | 9.4e-21 | 19 | 200 |
| 2 × 2 non-normal, a = 1e4 | 2 | 10 | 1.0e5 | 8.2e-14 | 60,690 | 1.4e-16 | 87 | 200 |
| complex dense, seed 7 | 30 | 1 | 23.1 | 3.6e-16 | 63 | 3.6e-16 | 63 | 0 |
| complex upper triangular, non-normal | 30 | 1 | 601 | 2.1e-15 | 865 | 1.1e-15 | 169 | 220 |

On two planes of 961 points (the maps at the top):

| map | points measured | median error | largest error | above 1e-12 | all products, norm only | all products, with estimates |
|---|---:|---:|---:|---:|---:|---:|
| convection-diffusion, c from 0 to 200, t from 1e-4 to 1 | 873 | 7.5e-16 | 2.5e-12 | 24 | 1,403,853 | 1,503,720 |
| [[1, a], [0, -1]], a from 1 to 1e4, t from 0.1 to 10 | 961 | 1.5e-16 | 1.1e-15 | 0 | 1,819,884 | 147,674 |

The other 88 points of the first map, the grey corner, have a solution below 1e-290, under the range of `double`. There the header returns numbers whose sum is at most 5.7e-313.

## Step 4: when the estimate pays

It pays for strongly non-normal matrices: on the 2 × 2 plane the largest cost falls from 60,690 products to 289. It does not pay everywhere. On the convection-diffusion plane all the products together are 7% more, because the estimate costs about 200 products and saves little. Fewer steps also mean longer series: on the skew-symmetric matrix at t = 10 the error grows from 7.9e-15 to 2.6e-13.

The estimate is computed again at every call, so for one matrix and many times it should be computed once and kept.

## Step 5: in Eigen

The same algorithm is written as an Eigen class, `MatrixExponentialAction`, for dense and sparse matrices, real and complex. It is not part of Eigen: it is proposed to the project and still under review. Here it is as a patch on Eigen commit `f35ba7e`.

```bash
git clone https://gitlab.com/libeigen/eigen.git
cd eigen
git checkout f35ba7e
git apply expm_action.patch
```

The example solves the heat equation on five points with a sparse matrix:

```cpp
SparseMatrix<double> A(n, n);
for (int i = 0; i < n; ++i) {
  A.insert(i, i) = -2.0;
  if (i > 0) A.insert(i, i - 1) = 1.0;
  if (i + 1 < n) A.insert(i, i + 1) = 1.0;
}
MatrixExponentialAction<SparseMatrix<double>> action(A);
const VectorXd x = action.apply(VectorXd::Unit(n, n / 2), 0.5);
```

It gives `0.0489318 0.20781 0.465743 0.20781 0.0489318` in 19 matrix-vector products, the same digits as the dense `exp()` of Eigen.

The tests of Eigen's `MatrixFunctions` module, with the new one, on Kaggle:

| configuration | compiler | tests | failed | warnings in the new files |
|---|---|---:|---:|---:|
| C++14 | GCC 13.3.0 | 39 | 0 | 0 |
| C++17 | GCC 13.3.0 | 39 | 0 | 0 |
| C++20 | GCC 13.3.0 | 39 | 0 | 0 |
| C++17, address and undefined sanitizers | GCC 13.3.0 | 4 | 0 | 0 |

This run was made before a last correction (the counter of the estimation products is reset by `compute()`); the corrected version and its new test passed with clang, C++14, on Windows.

Files, in [`scripts/expmv/eigen/`](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/tree/main/scripts/expmv/eigen): [the patch](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/blob/main/scripts/expmv/eigen/expm_action.patch), the class, the test, the example, the Kaggle program and `tests.csv`. They keep Eigen's licence, MPL-2.0.

Not measured: speed and large sparse matrices. A real matrix with a complex time or vector is not supported: the matrix must be stored as complex.

## Limits

1. **The estimates are lower bounds** of the norms, made with one vector. The article uses a block of two. No balancing.
2. **One vector, one time.** The article also treats several vectors and a sequence of times.
3. **Small matrices only.** The measurements use n = 30 and n = 2; large sparse matrices and timings were not measured.
4. **No error estimate is returned.**
5. **One compiler.** The runs were made with clang (`zig c++`) on Windows.

## Details

The tables are `scripts/expmv/cases.csv`, `map_convection.csv` and `map_pair.csv`, made by `python check.py`, which needs `python-flint`, `numpy`, `matplotlib` and a compiler in `CXX`. The convection-diffusion matrix is the centred difference of `u'' + c u'` on 30 points of (0, 1).

## References

A. H. Al-Mohy, N. J. Higham, "Computing the action of the matrix exponential, with an application to exponential integrators", SIAM Journal on Scientific Computing 33 (2011) 488-511; read in the [authors' copy, MIMS EPrint 2010.30](https://eprints.maths.manchester.ac.uk/1591/1/covered/MIMS_ep2010_30.pdf).
