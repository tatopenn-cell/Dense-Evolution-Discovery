// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2026 Salvatore Pennacchio
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#include <contrib/Eigen/MatrixFunctions>
#include <iostream>

using namespace Eigen;

int main() {
  const int n = 5;
  SparseMatrix<double> A(n, n);
  for (int i = 0; i < n; ++i) {
    A.insert(i, i) = -2.0;
    if (i > 0) A.insert(i, i - 1) = 1.0;
    if (i + 1 < n) A.insert(i, i + 1) = 1.0;
  }
  const VectorXd b = VectorXd::Unit(n, n / 2);

  MatrixExponentialAction<SparseMatrix<double>> action(A);
  const VectorXd x = action.apply(b, 0.5);
  std::cout << "exp(0.5 A) b:\n" << x << "\n";
  std::cout << "matrix-vector products: " << action.products() << "\n";
}
