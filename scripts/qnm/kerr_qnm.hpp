#pragma once

#include <cmath>
#include <complex>
#include <cstdlib>
#include <limits>

namespace qnm {

using cplx = std::complex<double>;

struct mode {
  cplx omega;
  cplx separation;
  bool converged;
};

inline constexpr int spin_weight = -2;
inline constexpr int angular_depth = 80;

template <class Alpha, class Beta, class Gamma>
cplx fraction(Alpha alpha, Beta beta, Gamma gamma, int depth, int inversion) noexcept {
  cplx tail = beta(depth);
  for (int n = depth - 1; n > inversion; --n) tail = beta(n) - alpha(n) * gamma(n + 1) / tail;
  cplx head = beta(0);
  for (int n = 1; n <= inversion; ++n) head = beta(n) - alpha(n - 1) * gamma(n) / head;
  return head - alpha(inversion) * gamma(inversion + 1) / tail;
}

inline cplx angular(cplx sep, cplx omega, double a, int m) noexcept {
  const int s = spin_weight;
  const double k1 = 0.5 * std::abs(m - s), k2 = 0.5 * std::abs(m + s);
  const cplx c = a * omega;
  return fraction(
      [&](int n) { return cplx(-2.0 * (n + 1) * (n + 2 * k1 + 1)); },
      [&](int n) {
        const double d = n;
        return d * (d - 1) + 2.0 * d * (k1 + k2 + 1 - 2.0 * c) - (2.0 * c * (2 * k1 + s + 1) - (k1 + k2) * (k1 + k2 + 1)) -
               (c * c + static_cast<double>(s * (s + 1)) + sep);
      },
      [&](int n) { return 2.0 * c * (n + k1 + k2 + s); }, angular_depth, 0);
}

inline cplx radial(cplx w, cplx sep, double a, int m, int depth) noexcept {
  const double s = spin_weight;
  const cplx i(0.0, 1.0);
  const double b = std::sqrt(1.0 - 4.0 * a * a);
  const cplx t = 0.5 * w - a * m;
  const cplx c0 = 1.0 - s - i * w - 2.0 * i * t / b;
  const cplx c1 = -4.0 + 2.0 * i * w * (2.0 + b) + 4.0 * i * t / b;
  const cplx c2 = s + 3.0 - 3.0 * i * w - 2.0 * i * t / b;
  const cplx c3 = w * w * (4.0 + 2.0 * b - a * a) - 2.0 * a * m * w - s - 1.0 + (2.0 + b) * i * w - sep + (4.0 * w + 2.0 * i) * t / b;
  const cplx c4 = s + 1.0 - 2.0 * w * w - (2.0 * s + 3.0) * i * w - (4.0 * w + 2.0 * i) * t / b;
  return fraction(
      [&](int n) { const double d = n; return d * d + (c0 + 1.0) * d + c0; },
      [&](int n) { const double d = n; return -2.0 * d * d + (c1 + 2.0) * d + c3; },
      [&](int n) { const double d = n; return d * d + (c2 - 3.0) * d + c4 - c2 + 2.0; }, depth, 0);
}

template <class F>
bool secant(F f, cplx& x, double tol) noexcept {
  cplx x0 = x, x1 = x + 1e-6 * (1.0 + std::abs(x));
  cplx f0 = f(x0), f1 = f(x1);
  for (int k = 0; k < 60; ++k) {
    if (f1 == 0.0 || std::abs(x1 - x0) < tol) {
      x = x1;
      return true;
    }
    const cplx x2 = x1 - f1 * (x1 - x0) / (f1 - f0);
    if (!std::isfinite(x2.real()) || !std::isfinite(x2.imag())) return false;
    x0 = x1;
    f0 = f1;
    x1 = x2;
    if (std::abs(x1 - x0) < tol) {
      x = x1;
      return true;
    }
    f1 = f(x1);
  }
  return false;
}

inline mode solve(double a, int m, cplx w, cplx sep, int depth) noexcept {
  bool inner = true;
  const bool outer = secant(
      [&](cplx x) {
        inner = secant([&](cplx y) { return angular(y, x, a, m); }, sep, 1e-12) && inner;
        return radial(x, sep, a, m, depth);
      },
      w, 1e-11);
  inner = secant([&](cplx y) { return angular(y, w, a, m); }, sep, 1e-12) && inner;
  return {w, sep, outer && inner};
}

inline mode fundamental_l2(double a_over_m, int m, int depth = 600) noexcept {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const mode bad{{nan, nan}, {nan, nan}, false};
  if (!(a_over_m >= 0.0 && a_over_m <= 0.98) || m < -2 || m > 2 || depth < 2) return bad;
  cplx w(0.74734337, -0.17792463), sep(4.0, 0.0), w_old = w, sep_old = sep;
  const int steps = static_cast<int>(std::ceil(a_over_m / 0.02 - 1e-9));
  mode out{w, sep, false};
  for (int k = 0; k <= steps; ++k) {
    const double a = steps == 0 ? 0.0 : 0.5 * a_over_m * k / steps;
    const cplx wg = k > 1 ? 2.0 * w - w_old : w, sg = k > 1 ? 2.0 * sep - sep_old : sep;
    w_old = w;
    sep_old = sep;
    out = solve(a, m, wg, sg, depth);
    if (!out.converged) return bad;
    w = out.omega;
    sep = out.separation;
  }
  return {0.5 * w, sep, true};
}

}
