#include <boost/math/special_functions/next.hpp>
#include <cstdio>
#include <iostream>
#include "../hyp2f1_ariadne_387/hyp2f1_boost.hpp"

using C = std::complex<double>;

bool direct(double a, double b, double c, C z, C& v, double& kappa) {
  try {
    v = ariadne387::generic::hyp2f1(a, b, c, z, boost::math::policies::policy<>(), &kappa);
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

bool descent(double a, double b, double c, C z, C& v) {
  const double u = c - b;
  const C x = z / (z - 1.0);
  const int m = static_cast<int>(std::floor(-c));
  double cc = c + m;
  C hi, lo;
  double khi, klo;
  if (!direct(a, u, cc + 1, x, hi, khi) || !direct(a, u, cc, x, lo, klo)) return false;
  C ehi = hi * (2.2e-16 * khi), elo = lo * (-2.9e-16 * klo);
  for (int i = 0; i < m; ++i) {
    const C d = cc * (cc - 1) * (x - 1.0);
    const C p = cc * (cc - 1 - (2 * cc - a - u - 1) * x) / d;
    const C q = (cc - a) * (cc - u) * x / d;
    const C next = -(p * lo + q * hi);
    const C enext = -(p * elo + q * ehi) + 2.2e-16 * (std::abs(p * lo) + std::abs(q * hi)) * std::polar(1.0, 2.4 * i);
    hi = lo;
    lo = next;
    ehi = elo;
    elo = enext;
    cc -= 1;
  }
  v = lo * std::pow(1.0 - z, -a);
  return std::isfinite(std::abs(v)) && std::abs(elo) <= 1e-12 * std::abs(lo);
}

C loggamma(C s) {
  const double pi = 3.141592653589793;
  if (s.real() < 0.5) {
    const double side = s.imag() >= 0 ? 1.0 : -1.0;
    const C r(s.real() - 2 * std::floor(s.real() / 2 + 0.5), s.imag());
    const C turn = C(0, side * pi) * r;
    const C sine = std::log(1.0 - std::exp(2.0 * turn)) - turn + std::log(C(0, side * 0.5));
    return std::log(pi) - sine - loggamma(1.0 - s);
  }
  C shift = 0;
  while (s.real() < 12) {
    shift -= std::log(s);
    s += 1.0;
  }
  const C y = 1.0 / (s * s);
  const C tail = (1.0 / 12 - y * (1.0 / 360 - y * (1.0 / 1260 - y * (1.0 / 1680 - y * (1.0 / 1188 - y * (691.0 / 360360)))))) / s;
  return shift + (s - 0.5) * std::log(s) - s + 0.9189385332046728 + tail;
}

// Mellin-Barnes integral of 2F1(a, c - b; c; z / (z - 1)) on a vertical line, plus the residues it has crossed.
// A value is returned when two different lines give it.
bool barnes(double a, double b, double c, C z, C& v) {
  const double u = c - b, step = 0.06;
  const C x = z / (z - 1.0), lx = std::log(-x);
  if (std::abs(lx.imag()) > 2.8 || a <= 0 || u <= 0) return false;
  const C front = loggamma(c) - loggamma(a) - loggamma(u) - a * std::log(1.0 - z);
  const auto f = [&](C s) { return loggamma(a + s) + loggamma(u + s) + loggamma(-s) - loggamma(c + s) + s * lx; };
  int lines = 0;
  C first = 0;
  for (double sigma = 0.5; sigma < 400; sigma += 3) {
    double top = -1e300, low = 0, high = 0;
    double level[801];
    for (int i = 0; i <= 800; ++i) {
      level[i] = f(C(sigma, i - 400.0)).real();
      top = std::fmax(top, level[i]);
    }
    for (int i = 0; i <= 800; ++i)
      if (level[i] > top - 40) {
        low = std::fmin(low, i - 401.0);
        high = std::fmax(high, i - 399.0);
      }
    const int n = static_cast<int>((high - low) / step) + 1;
    C fine = 0, coarse = 0, poles = 0;
    double magnitudes = 0, size = 1;
    bool finite = true;
    for (int i = 0; i <= n; ++i) {
      const C exponent = f(C(sigma, low + i * step)) + front;
      if (exponent.real() > 600) finite = false;
      const C w = std::exp(exponent) * (step / 6.283185307179586);
      fine += w;
      if (i % 2 == 0) coarse += 2.0 * w;
      magnitudes += std::abs(w);
    }
    for (int k = 0; k <= static_cast<int>(sigma); ++k) {
      const C parts[4] = {loggamma(a + k), loggamma(u + k), loggamma(c + k), loggamma(k + 1.0)};
      const C exponent = parts[0] + parts[1] - parts[2] - parts[3] + static_cast<double>(k) * std::log(x) + front;
      if (exponent.real() > 600) finite = false;
      const C r = std::exp(exponent);
      poles += r;
      magnitudes += std::abs(r);
      size = std::fmax(size, std::abs(parts[2]));
    }
    const C total = fine + poles;
    if (!finite || !(std::abs(total) > 0)) continue;
    const double kappa = magnitudes / std::abs(total);
    size = std::fmax(size, std::abs(front));
    if (std::abs(coarse - fine) > 1e-11 * std::abs(total) || kappa * size * 2.2e-16 > 1e-11) continue;
    if (lines++ && std::abs(total - first) <= 1e-11 * std::abs(total)) {
      v = total;
      return true;
    }
    first = total;
    if (lines > 4) break;
  }
  return false;
}

int main() {
  double a, b, c, x, y;
  std::cout.precision(17);
  while (std::cin >> a >> b >> c >> x >> y) {
    const C z(x, y);
    C v;
    double kappa;
    if (direct(a, b, c, z, v, kappa))
      std::cout << "series " << v.real() << ' ' << v.imag() << '\n';
    else if (descent(a, b, c, z, v))
      std::cout << "descent " << v.real() << ' ' << v.imag() << '\n';
    else if (barnes(a, b, c, z, v))
      std::cout << "barnes " << v.real() << ' ' << v.imag() << '\n';
    else
      std::cout << "rejected 0 0\n";
  }
}
