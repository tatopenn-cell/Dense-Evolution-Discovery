#pragma once

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>

namespace mellin {

inline std::complex<double> log_sin_pi(std::complex<double> z) {
  static constexpr double pi = 3.14159265358979323846264338327950288;
  const std::complex<double> i(0.0, 1.0);
  const double s = z.imag() >= 0.0 ? 1.0 : -1.0;
  const double x = z.real() - 2.0 * std::round(0.5 * z.real());
  const std::complex<double> w(x, z.imag());
  return -s * i * pi * w + std::log(0.5 * s * i) + std::log(1.0 - std::exp(2.0 * s * i * pi * w));
}

inline std::complex<double> lgamma(std::complex<double> z) {
  static constexpr double pi = 3.14159265358979323846264338327950288;
  static constexpr double log_sqrt_2pi = 0.91893853320467274178032973640561764;
  static constexpr std::array<double, 9> p = {
      0.99999999999980993,  676.5203681218851,     -1259.1392167224028,
      771.32342877765313,   -176.61502916214059,   12.507343278686905,
      -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7};

  if (z.real() < 0.5) {
    return std::log(pi) - log_sin_pi(z) - lgamma(1.0 - z);
  }

  z -= 1.0;
  std::complex<double> x = p[0];
  for (std::size_t k = 1; k < p.size(); ++k) {
    x += p[k] / (z + static_cast<double>(k));
  }
  const std::complex<double> t = z + 7.5;
  return log_sqrt_2pi + (z + 0.5) * std::log(t) - t + std::log(x);
}

}
