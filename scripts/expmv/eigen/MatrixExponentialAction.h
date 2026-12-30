// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2026 Salvatore Pennacchio
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_MATRIX_EXPONENTIAL_ACTION_H
#define EIGEN_MATRIX_EXPONENTIAL_ACTION_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {

namespace internal {

/* Constants theta_m for m = 5, 10, ..., 55, Table 3.1 of Al-Mohy and Higham (2011). */
template <typename RealScalar>
struct expm_action_theta;

template <>
struct expm_action_theta<float> {
  static double get(int i) {
    const double theta[11] = {1.3e-1, 1.0, 2.2, 3.6, 4.9, 6.3, 7.7, 9.1, 11.0, 12.0, 13.0};
    return theta[i];
  }
};

template <>
struct expm_action_theta<double> {
  static double get(int i) {
    const double theta[11] = {2.4e-3, 1.4e-1, 6.4e-1, 1.4, 2.4, 3.5, 4.7, 6.0, 7.2, 8.5, 9.9};
    return theta[i];
  }
};

template <typename MatrixType>
void expm_action_shift(MatrixType& m, const typename MatrixType::Scalar& mu, std::false_type /*dense*/) {
  m.diagonal().array() -= mu;
}

template <typename MatrixType>
void expm_action_shift(MatrixType& m, const typename MatrixType::Scalar& mu, std::true_type /*sparse*/) {
  MatrixType identity(m.rows(), m.cols());
  identity.setIdentity();
  m = MatrixType(m - mu * identity);
}

/* Lower bound of the 1-norm of m^p, by the iteration of Hager and Higham (as in
 * rcond_invmatrix_L1_norm_estimate, with products by m in place of solves).
 * N. J. Higham, ACM Trans. Math. Softw. 14(4), 1988; N. J. Higham and F. Tisseur,
 * SIAM J. Matrix Anal. Appl. 21(4), 2000, here with one vector.
 */
template <typename MatrixType>
typename MatrixType::RealScalar expm_action_norm_of_power(const MatrixType& m, int p, Index& products) {
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename MatrixType::RealScalar;
  using Vector = Matrix<Scalar, Dynamic, 1>;

  const Index n = m.rows();
  const auto power = [&](Vector x) {
    for (int i = 0; i < p; ++i) x = (m * x).eval();
    products += p;
    return x;
  };
  const auto adjoint_power = [&](Vector x) {
    for (int i = 0; i < p; ++i) x = (m.adjoint() * x).eval();
    products += p;
    return x;
  };

  Vector x = Vector::Constant(n, Scalar(RealScalar(1) / RealScalar(n)));
  Vector y = power(x);
  RealScalar estimate = y.cwiseAbs().sum();
  if (n == 1) return estimate;

  Index previous = -1;
  for (int k = 0; k < 4; ++k) {
    Vector sign(n);
    for (Index i = 0; i < n; ++i) {
      const RealScalar a = numext::abs(y(i));
      sign(i) = a == RealScalar(0) ? Scalar(1) : Scalar(y(i) / a);
    }
    const Vector z = adjoint_power(sign);
    Index j;
    z.cwiseAbs().maxCoeff(&j);
    if (j == previous) break;
    previous = j;
    y = power(Vector::Unit(n, j));
    const RealScalar next = y.cwiseAbs().sum();
    if (!(next > estimate)) break;
    estimate = next;
  }

  Vector alternate(n);
  for (Index i = 0; i < n; ++i) {
    const RealScalar v = RealScalar(1) + RealScalar(i) / RealScalar(n - 1);
    alternate(i) = Scalar(i % 2 == 0 ? v : -v);
  }
  const RealScalar other = RealScalar(2) * power(alternate).cwiseAbs().sum() / RealScalar(3 * n);
  return numext::maxi(estimate, other);
}

}  // namespace internal

/** \ingroup MatrixFunctions_Module
 *
 * \brief Action of the matrix exponential, \f$ \exp(tA) B \f$, without forming \f$ \exp(tA) \f$.
 *
 * \tparam MatrixType_  Type of the square matrix \c A: a dense \c Matrix or a \c SparseMatrix, with
 * \c float, \c double or the complex types made of them.
 *
 * Algorithm 3.2 of A. H. Al-Mohy and N. J. Higham, "Computing the action of the matrix exponential,
 * with an application to exponential integrators", SIAM J. Sci. Comput. 33(2), 2011, without
 * balancing. \c A is only used in products with vectors.
 *
 * Example: the heat equation on five points.
 * \include MatrixExponentialAction.cpp
 * Output: \verbinclude MatrixExponentialAction.out
 */
template <typename MatrixType_>
class MatrixExponentialAction {
 public:
  using MatrixType = typename MatrixType_::PlainObject;
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename MatrixType::RealScalar;

  MatrixExponentialAction() = default;

  explicit MatrixExponentialAction(const MatrixType_& A) { compute(A); }

  /** Stores the shifted matrix \f$ A - \mu I \f$ with \f$ \mu = \mathrm{trace}(A)/n \f$. */
  MatrixExponentialAction& compute(const MatrixType_& A) {
    eigen_assert(A.rows() == A.cols());
    m_shifted = A;
    m_mu = A.rows() == 0 ? Scalar(0) : Scalar(Scalar(m_shifted.diagonal().sum()) / RealScalar(A.rows()));
    internal::expm_action_shift(m_shifted, m_mu, std::is_base_of<SparseMatrixBase<MatrixType>, MatrixType>());
    using RealVector = Matrix<RealScalar, Dynamic, 1>;
    m_norm = A.rows() == 0 ? RealScalar(0)
                           : RealVector(m_shifted.cwiseAbs().transpose() * RealVector::Ones(A.rows())).maxCoeff();
    m_haveAlpha = false;
    m_estimationProducts = 0;
    m_initialized = true;
    return *this;
  }

  /** \returns an approximation of \f$ \exp(tA) B \f$. Check info() after the call. */
  template <typename Rhs>
  Matrix<Scalar, Dynamic, Rhs::ColsAtCompileTime> apply(const MatrixBase<Rhs>& B, const Scalar& t = Scalar(1)) const {
    using Result = Matrix<Scalar, Dynamic, Rhs::ColsAtCompileTime>;
    eigen_assert(m_initialized && "MatrixExponentialAction is not initialized.");
    eigen_assert(B.rows() == m_shifted.rows());

    Result term = B;
    Result sum = term;
    m_products = 0;
    m_degree = 0;
    m_steps = 1;
    m_info = Success;
    if (term.size() == 0) return sum;

    selectParameters(numext::abs(t), term.cols());
    if (m_info != Success) return sum;

    const RealScalar tol = NumTraits<RealScalar>::epsilon() / RealScalar(2);
    const auto infNorm = [](const Result& x) { return x.cwiseAbs().rowwise().sum().maxCoeff(); };
    const Scalar eta = numext::exp(Scalar(t * m_mu / RealScalar(m_steps)));

    for (Index i = 0; i < m_steps; ++i) {
      RealScalar previous = infNorm(term);
      for (Index j = 1; j <= m_degree; ++j) {
        const Scalar factor = t / (RealScalar(m_steps) * RealScalar(j));
        term = (factor * (m_shifted * term)).eval();
        ++m_products;
        const RealScalar current = infNorm(term);
        sum += term;
        if (previous + current <= tol * infNorm(sum)) break;
        previous = current;
      }
      sum *= eta;
      term = sum;
    }
    if (!sum.allFinite()) m_info = NumericalIssue;
    return sum;
  }

  /** \returns \c Success, or \c NumericalIssue if the result is not finite or too many steps are needed. */
  ComputationInfo info() const { return m_info; }
  /** \returns the degree of the Taylor polynomial of the last apply(). */
  Index degree() const { return m_degree; }
  /** \returns the number of time steps of the last apply(). */
  Index steps() const { return m_steps; }
  /** \returns the matrix-vector products (block products count once) of the Taylor series of the last apply(). */
  Index products() const { return m_products; }
  /** \returns the products used since compute() to estimate the norms of the powers of the shifted matrix. */
  Index estimationProducts() const { return m_estimationProducts; }

 private:
  void selectParameters(RealScalar abs_t, Index columns) const {
    using Theta = internal::expm_action_theta<RealScalar>;
    const double size = double(abs_t) * double(m_norm);
    if (!(size > 0)) {
      if (!(size == 0)) m_info = NumericalIssue;
      return;
    }

    const int pmax = 8, mmax = 55;
    // Condition (3.13): below this norm the estimates cost more than they can save.
    const bool normIsEnough = size <= 2.0 / double(columns) * Theta::get(10) / mmax * pmax * (pmax + 3);
    if (!normIsEnough && !m_haveAlpha) {
      double d[10];
      for (int p = 2; p <= pmax + 1; ++p) {
        const RealScalar norm = internal::expm_action_norm_of_power(m_shifted, p, m_estimationProducts);
        d[p] = std::pow(double(norm), 1.0 / p);
      }
      for (int p = 2; p <= pmax; ++p) m_alpha[p] = numext::maxi(d[p], d[p + 1]);
      m_haveAlpha = true;
    }

    double best = std::numeric_limits<double>::infinity();
    const auto consider = [&](int m, double norm) {
      const double s = numext::maxi(std::ceil(norm / Theta::get(m / 5 - 1)), 1.0);
      if (double(m) * s < best) {
        best = double(m) * s;
        m_degree = m;
        m_steps = s < 1e9 ? Index(s) : Index(0);
      }
    };
    for (int m = 5; m <= mmax; m += 5) {
      // The norm of A itself is also a bound for every m.
      consider(m, size);
      if (normIsEnough) continue;
      for (int p = 2; p <= pmax; ++p)
        if (m >= p * (p - 1) - 1) consider(m, double(abs_t) * m_alpha[p]);
    }
    if (m_steps == 0 || !(best < std::numeric_limits<double>::infinity())) m_info = NumericalIssue;
  }

  MatrixType m_shifted;
  Scalar m_mu = Scalar(0);
  RealScalar m_norm = RealScalar(0);
  bool m_initialized = false;
  mutable bool m_haveAlpha = false;
  mutable double m_alpha[9] = {};
  mutable Index m_degree = 0, m_steps = 1, m_products = 0, m_estimationProducts = 0;
  mutable ComputationInfo m_info = Success;
};

}  // namespace Eigen

#endif  // EIGEN_MATRIX_EXPONENTIAL_ACTION_H
