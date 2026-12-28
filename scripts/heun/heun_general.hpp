#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>

namespace heun {

using cplx = std::complex<double>;

struct params {
  cplx a, q, alpha, beta, gamma, delta;
};

struct state {
  cplx y, dy;
};

struct checked {
  cplx value;
  double error;
};

inline constexpr double safety = 10.0;
inline constexpr double floor_error = 1e-15;

inline constexpr int order = 48;

inline cplx nan_value() noexcept {
  const double n = std::numeric_limits<double>::quiet_NaN();
  return {n, n};
}

inline state series(const params& p, cplx z) noexcept {
  const cplx a = p.a, al = p.alpha, be = p.beta, ga = p.gamma, de = p.delta;
  const cplx eps = al + be - ga - de + 1.0;
  cplx c0 = 0.0, c1 = 1.0, y = 1.0, dy = 0.0, zp = 1.0;
  int small = 0;
  for (int k = 0; k < 2000; ++k) {
    const double n = k;
    const cplx num = (n * ((a + 1.0) * (n - 1.0 + ga) + de * a + eps) + p.q) * c1 - (n - 1.0 + al) * (n - 1.0 + be) * c0;
    const cplx c2 = num / (a * (n + 1.0) * (n + ga));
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
  const cplx a = p.a, al = p.alpha, be = p.beta, ga = p.gamma, de = p.delta;
  const cplx eps = al + be - ga - de + 1.0;
  const cplx p0 = z * (z - 1.0) * (z - a);
  const cplx p1 = 3.0 * z * z - 2.0 * (1.0 + a) * z + a;
  const cplx p2 = 3.0 * z - (1.0 + a);
  const cplx s2 = al + be + 1.0, s1 = -(ga * (1.0 + a) + de * a + eps), s0 = ga * a;
  const cplx q0 = s2 * z * z + s1 * z + s0, q1 = 2.0 * s2 * z + s1, q2 = s2;
  const cplx r0 = al * be * z - p.q, r1 = al * be;
  std::array<cplx, order + 1> c{};
  c[0] = s.y;
  c[1] = s.dy;
  for (int m = 0; m < terms - 1; ++m) {
    const double n = m;
    cplx acc = (r0 + n * q1 + n * (n - 1.0) * p2) * c[m] + (n + 1.0) * (q0 + n * p1) * c[m + 1];
    if (m >= 1) acc += (r1 + (n - 1.0) * q2 + (n - 1.0) * (n - 2.0)) * c[m - 1];
    c[m + 2] = -acc / (p0 * (n + 2.0) * (n + 1.0));
  }
  cplx u = c[terms], du = static_cast<double>(terms) * c[terms];
  for (int m = terms - 1; m >= 0; --m) {
    u = u * h + c[m];
    if (m >= 1) du = du * h + static_cast<double>(m) * c[m];
  }
  return {u, du};
}

inline double segment_distance(cplx s, cplx z) noexcept {
  const double t = std::min(1.0, std::max(0.0, (s * std::conj(z)).real() / std::norm(z)));
  return std::abs(s - t * z);
}

struct route {
  std::array<cplx, 7> point{};
  int size = 0;
};

inline route path(cplx a, cplx z) noexcept {
  const cplx u = z / std::abs(z);
  const cplx one = 1.0;
  std::array<cplx, 2> sing{one, a};
  if ((a * std::conj(u)).real() < u.real()) sing = {a, one};
  route out;
  for (int k = 0; k < (a == one ? 1 : 2); ++k) {
    const cplx s = sing[k];
    double reach = std::abs(z - s);
    for (const cplx o : {cplx(0.0), one, a}) {
      if (o != s) reach = std::min(reach, std::abs(s - o));
    }
    const double rho = 0.3 * reach;
    const double t = (s * std::conj(u)).real();
    const cplx gap = t * u - s;
    const double d = std::abs(gap);
    if (t > 0.0 && t < std::abs(z) && d > 0.0 && d < rho) {
      out.point[out.size++] = s - rho * u;
      out.point[out.size++] = s + rho * gap / d;
      out.point[out.size++] = s + rho * u;
    }
  }
  out.point[out.size++] = z;
  return out;
}

inline cplx heun_general(const params& p, cplx z, int max_steps = 5000, int terms = order, double pace = 0.22, double start = 0.45) noexcept {
  const cplx a = p.a, ga = p.gamma;
  if (a == 0.0 || (ga.imag() == 0.0 && ga.real() <= 0.0 && ga.real() == std::floor(ga.real()))) return nan_value();
  const double r = std::min(1.0, std::abs(a));
  if (start == 0.45 && std::abs(z) <= 0.55 * r) return series(p, z).y;
  for (const cplx sing : {cplx(1.0), a}) {
    if (!(segment_distance(sing, z) > 1e-9 * std::max(1.0, std::abs(sing)))) return nan_value();
  }
  if (z == 0.0) return 1.0;
  cplx w = std::min(start * r, 0.8 * std::abs(z)) * z / std::abs(z);
  state s = series(p, w);
  const route way = path(a, z);
  int steps = 0;
  for (int k = 0; k < way.size; ++k) {
    const cplx end = way.point[k];
    while (std::abs(end - w) > 1e-14 * std::abs(z)) {
      if (steps++ == max_steps) return nan_value();
      const cplx rest = end - w;
      const double size = std::abs(rest);
      const double reach = pace * std::min({std::abs(w), std::abs(w - 1.0), std::abs(w - a)});
      const cplx step = size <= reach ? rest : rest * (reach / size);
      s = taylor_step(p, w, s, step, terms);
      w += step;
    }
  }
  return s.y;
}

inline checked heun_general_checked(const params& p, cplx z) noexcept {
  const cplx u = heun_general(p, z);
  const cplx v = heun_general(p, z, 5000, 40, 0.17, 0.35);
  double error = safety * std::abs(u - v) / std::abs(u) + floor_error;
  if (!(error >= 0.0)) error = std::numeric_limits<double>::infinity();
  return {u, error};
}

}
