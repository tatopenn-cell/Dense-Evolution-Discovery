#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>

namespace heun {
namespace confluent {

using cplx = std::complex<double>;

struct params {
  cplx q, alpha, gamma, delta, epsilon;
};

struct state {
  cplx y, dy;
};

struct checked {
  cplx value;
  double error;
};

inline constexpr int order = 48;
inline constexpr double safety = 10.0;
inline constexpr double floor_error = 1e-15;
inline constexpr double good_error = 1e-13;

inline cplx nan_value() noexcept {
  const double n = std::numeric_limits<double>::quiet_NaN();
  return {n, n};
}

inline state series(const params& p, cplx z) noexcept {
  const cplx q = p.q, al = p.alpha, ga = p.gamma, de = p.delta, ep = p.epsilon;
  cplx c0 = 0.0, c1 = 1.0, y = 1.0, dy = 0.0, zp = 1.0;
  int small = 0;
  for (int k = 0; k < 4000; ++k) {
    const double n = k;
    const cplx c2 = ((n * (n - 1.0 + ga + de - ep) - q) * c1 + (ep * (n - 1.0) + al) * c0) / ((n + 1.0) * (n + ga));
    const cplx d = (n + 1.0) * c2 * zp;
    zp *= z;
    const cplx t = c2 * zp;
    y += t;
    dy += d;
    const bool done = std::abs(t) <= 1e-17 * std::abs(y) && std::abs(d) <= 1e-17 * std::max(std::abs(dy), std::abs(y));
    small = done ? small + 1 : 0;
    if (small == 3) return {y, dy};
    c0 = c1;
    c1 = c2;
  }
  return {nan_value(), nan_value()};
}

inline state taylor_step(const params& p, cplx z, const state& s, cplx h, int terms) noexcept {
  const cplx q = p.q, al = p.alpha, ga = p.gamma, de = p.delta, ep = p.epsilon;
  const cplx p0 = z * (z - 1.0), p1 = 2.0 * z - 1.0;
  const cplx q0 = ep * z * z + (ga + de - ep) * z - ga;
  const cplx q1 = 2.0 * ep * z + ga + de - ep, q2 = ep;
  const cplx r0 = al * z - q, r1 = al;
  std::array<cplx, order + 1> c{};
  c[0] = s.y;
  c[1] = s.dy;
  for (int m = 0; m < terms - 1; ++m) {
    const double n = m;
    cplx acc = (n * (n - 1.0) + n * q1 + r0) * c[m] + (n + 1.0) * (n * p1 + q0) * c[m + 1];
    if (m >= 1) acc += ((n - 1.0) * q2 + r1) * c[m - 1];
    c[m + 2] = -acc / (p0 * (n + 2.0) * (n + 1.0));
  }
  cplx u = c[terms], du = static_cast<double>(terms) * c[terms];
  for (int m = terms - 1; m >= 0; --m) {
    u = u * h + c[m];
    if (m >= 1) du = du * h + static_cast<double>(m) * c[m];
  }
  return {u, du};
}

struct route {
  std::array<cplx, 4> point{};
  int size = 0;
};

inline route path(cplx z) noexcept {
  const cplx u = z / std::abs(z);
  const double rho = 0.3 * std::min(1.0, std::abs(z - 1.0));
  const double t = u.real();
  const cplx gap = t * u - 1.0;
  const double d = std::abs(gap);
  route out;
  if (t > 0.0 && t < std::abs(z) && d > 0.0 && d < rho) {
    out.point[out.size++] = 1.0 - rho * u;
    out.point[out.size++] = 1.0 + rho * gap / d;
    out.point[out.size++] = 1.0 + rho * u;
  }
  out.point[out.size++] = z;
  return out;
}

inline cplx value(const params& p, cplx z, int max_steps = 5000, int terms = order, double pace = 0.22, double start = 0.45, double cap = 4.0) noexcept {
  const cplx ga = p.gamma;
  if (ga.imag() == 0.0 && ga.real() <= 0.0 && ga.real() == std::floor(ga.real())) return nan_value();
  if (start == 0.45 && std::abs(z) <= 0.55) return series(p, z).y;
  if (z == 0.0) return 1.0;
  const cplx u = z / std::abs(z);
  if (!(std::abs(z - 1.0) > 1e-9) || (u.real() > 0.0 && u.real() < std::abs(z) && std::abs(u.real() * u - 1.0) <= 1e-9)) return nan_value();
  cplx w = std::min(start, 0.8 * std::abs(z)) * u;
  state s = series(p, w);
  const double longest = cap / std::max({1.0, std::abs(p.epsilon), std::sqrt(std::abs(p.alpha)), std::sqrt(std::abs(p.q))});
  const route way = path(z);
  int steps = 0;
  for (int k = 0; k < way.size; ++k) {
    const cplx end = way.point[k];
    while (std::abs(end - w) > 1e-14 * std::abs(z)) {
      if (steps++ == max_steps) return nan_value();
      const cplx rest = end - w;
      const double size = std::abs(rest);
      const double reach = std::min(pace * std::min(std::abs(w), std::abs(w - 1.0)), longest);
      const cplx step = size <= reach ? rest : rest * (reach / size);
      s = taylor_step(p, w, s, step, terms);
      w += step;
    }
  }
  return s.y;
}

inline checked value_checked(const params& p, cplx z) noexcept {
  const cplx u = value(p, z);
  const cplx v = value(p, z, 5000, 40, 0.17, 0.35, 3.0);
  double error = safety * std::abs(u - v) / std::abs(u) + floor_error;
  if (!(error >= 0.0)) error = std::numeric_limits<double>::infinity();
  return {u, error};
}

inline checked value_auto(const params& p, cplx z) noexcept {
  const checked first = value_checked(p, z);
  if (first.error <= good_error) return first;
  const params other{p.q - p.epsilon * p.gamma, p.alpha - p.epsilon * (p.gamma + p.delta), p.gamma, p.delta, -p.epsilon};
  checked second = value_checked(other, z);
  second.error += 2e-16 * std::abs(p.epsilon * z);
  const cplx x = -p.epsilon * z;
  if (!(second.error < first.error) || x.real() > 700.0) return first;
  return {std::exp(x) * second.value, second.error};
}

}
}
