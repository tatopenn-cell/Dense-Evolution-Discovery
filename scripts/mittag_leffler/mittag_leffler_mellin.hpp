#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>

#include "mellin_lgamma.hpp"

namespace mittag {

inline double log_cosh_pi(double y) {
  static constexpr double pi = 3.14159265358979323846264338327950288;
  static constexpr double ln2 = 0.69314718055994530941723212145817657;
  const double ay = std::abs(pi * y);
  if (ay > 20.0) {
    return ay - ln2;
  }
  return std::log(std::cosh(ay));
}

inline std::complex<double> mittag_leffler_neg(std::complex<double> z,
                                               double alpha,
                                               std::complex<double> beta,
                                               int n = 0) {
  static constexpr double pi = 3.14159265358979323846264338327950288;
  static constexpr double log_pi = 1.14472988584940017414342735135305871;

  if (std::abs(z) == 0.0) {
    return std::exp(-mellin::lgamma(beta));
  }

  const std::complex<double> log_z = std::log(z);
  const double decay = pi * (1.0 - 0.5 * alpha) - std::abs(log_z.imag());
  if (!(alpha > 0.0 && decay >= 0.15) || n < 0) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    return {nan, nan};
  }

  std::complex<double> residues(0.0, 0.0);
  const std::complex<double> neg_z = -z;
  std::complex<double> z_pow(1.0, 0.0);
  for (int k = 0; k < n; ++k) {
    residues += z_pow * std::exp(-mellin::lgamma(beta + alpha * static_cast<double>(k)));
    z_pow *= neg_z;
  }

  const double c = static_cast<double>(n) - 0.5;
  const double ymax = 42.0 / decay;

  const double freq = std::max(pi, std::abs(log_z.real()));
  const int n_steps = std::max(2048, static_cast<int>(std::ceil(ymax * freq * 12.0)));
  const double dy = (2.0 * ymax) / static_cast<double>(n_steps);

  std::complex<double> integral_sum(0.0, 0.0);
  for (int j = 0; j <= n_steps; ++j) {
    const double y = -ymax + static_cast<double>(j) * dy;
    const std::complex<double> u(c, y);
    const std::complex<double> log_ker =
        log_pi - log_cosh_pi(y) + u * log_z - mellin::lgamma(beta + alpha * u);

    const double weight = (j == 0 || j == n_steps) ? 0.5 : 1.0;
    integral_sum += weight * std::exp(log_ker);
  }

  const double sign = (n % 2 == 0) ? -1.0 : 1.0;
  const std::complex<double> contour_val = sign * integral_sum * (dy / (2.0 * pi));

  return residues - contour_val;
}

}
