// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2026 Salvatore Pennacchio
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#include "main.h"
#include <contrib/Eigen/MatrixFunctions>

template <typename Scalar>
void check_action(Index n, Index columns) {
  using Real = typename NumTraits<Scalar>::Real;
  using Dense = Matrix<Scalar, Dynamic, Dynamic>;

  Dense A = Dense::Random(n, n);
  const Dense B = Dense::Random(n, columns);
  const Scalar t = internal::random<Scalar>();
  const Dense expected = Dense(Scalar(t) * A).exp() * B;
  const Real tol = Real(2000) * NumTraits<Real>::epsilon();

  MatrixExponentialAction<Dense> dense(A);
  const Dense x = dense.apply(B, t);
  VERIFY(dense.info() == Success);
  VERIFY((x - expected).norm() <= tol * expected.norm());

  const SparseMatrix<Scalar> S = A.sparseView();
  MatrixExponentialAction<SparseMatrix<Scalar>> sparse(S);
  const Dense y = sparse.apply(B, t);
  VERIFY(sparse.info() == Success);
  VERIFY((y - expected).norm() <= tol * expected.norm());
}

template <typename Scalar>
void check_nonnormal() {
  using Real = typename NumTraits<Scalar>::Real;
  using Mat = Matrix<Scalar, 2, 2>;
  using Vec = Matrix<Scalar, 2, 1>;
  using Dyn = Matrix<Scalar, Dynamic, Dynamic>;

  const Real a = Real(10000), t = Real(10);
  Dyn A(2, 2);
  A << Scalar(1), Scalar(a), Scalar(0), Scalar(-1);
  Mat E;
  E << Scalar(std::exp(t)), Scalar(a * std::sinh(t)), Scalar(0), Scalar(std::exp(-t));
  const Vec b = Vec::Ones();
  const Vec expected = E * b;

  MatrixExponentialAction<Dyn> action(A);
  const Vec x = action.apply(b, Scalar(t));
  VERIFY(action.info() == Success);
  VERIFY((x - expected).norm() <= Real(2000) * NumTraits<Real>::epsilon() * expected.norm());
  // The norm of A alone would ask for about 1e4 steps.
  VERIFY(action.products() < 1000);
}

void check_reuse() {
  MatrixXd A(2, 2);
  A << 1.0, 10000.0, 0.0, -1.0;
  const VectorXd b = VectorXd::Ones(2);
  MatrixExponentialAction<MatrixXd> action(A);
  action.apply(b, 10.0);
  const Index first = action.estimationProducts();
  VERIFY(first > 0);
  action.apply(b, 10.0);
  VERIFY_IS_EQUAL(action.estimationProducts(), first);
  action.compute(A);
  VERIFY_IS_EQUAL(action.estimationProducts(), Index(0));
  action.apply(b, 10.0);
  VERIFY_IS_EQUAL(action.estimationProducts(), first);
}

void check_edges() {
  const MatrixXd Z = MatrixXd::Zero(3, 3);
  const VectorXd b = VectorXd::Random(3);
  MatrixExponentialAction<MatrixXd> zero(Z);
  VERIFY_IS_APPROX(zero.apply(b), b);
  MatrixXd one(1, 1);
  one(0, 0) = 2.0;
  MatrixExponentialAction<MatrixXd> scalar(one);
  VERIFY_IS_APPROX(scalar.apply(VectorXd::Ones(1), 0.5)(0), std::exp(1.0));
}

EIGEN_DECLARE_TEST(matrix_exponential_action) {
  CALL_SUBTEST_1(check_action<double>(internal::random<Index>(2, 40), 1));
  CALL_SUBTEST_1(check_action<double>(internal::random<Index>(2, 40), 3));
  CALL_SUBTEST_2(check_action<float>(internal::random<Index>(2, 20), 1));
  CALL_SUBTEST_3(check_action<std::complex<double>>(internal::random<Index>(2, 30), 2));
  CALL_SUBTEST_4(check_action<std::complex<float>>(internal::random<Index>(2, 20), 1));
  CALL_SUBTEST_1(check_nonnormal<double>());
  CALL_SUBTEST_3(check_nonnormal<std::complex<double>>());
  CALL_SUBTEST_1(check_edges());
  CALL_SUBTEST_1(check_reuse());
}
