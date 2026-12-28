#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <vector>

#include "mellin_lgamma.hpp"

namespace special_mellin {

struct FoxParam {
  std::complex<double> val;
  double weight;
};

inline std::complex<double> fox_h(std::complex<double> z, int m, int n,
                                  const std::vector<FoxParam>& a,
                                  const std::vector<FoxParam>& b) {
  static constexpr double pi = 3.14159265358979323846264338327950288;
  static constexpr double inf = std::numeric_limits<double>::infinity();
  static constexpr double y_limit = 4000.0;
  static constexpr double drop = 40.0;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const std::complex<double> bad(nan, nan);

  const int p = static_cast<int>(a.size());
  const int q = static_cast<int>(b.size());
  if (m < 0 || m > q || n < 0 || n > p || std::abs(z) == 0.0) return bad;

  double delta = 0.0, left = -inf, right = inf, far = 0.0;
  for (int j = 0; j < q; ++j) {
    if (!(b[j].weight > 0.0)) return bad;
    delta += j < m ? b[j].weight : -b[j].weight;
    far = std::max(far, std::abs(b[j].val.imag()) / b[j].weight);
    if (j < m) left = std::max(left, -b[j].val.real() / b[j].weight);
  }
  for (int i = 0; i < p; ++i) {
    if (!(a[i].weight > 0.0)) return bad;
    delta += i < n ? a[i].weight : -a[i].weight;
    far = std::max(far, std::abs(a[i].val.imag()) / a[i].weight);
    if (i < n) right = std::min(right, (1.0 - a[i].val.real()) / a[i].weight);
  }

  const std::complex<double> lz = std::log(z);
  if (!(delta > 0.0 && std::abs(lz.imag()) < 0.5 * pi * delta)) return bad;

  if (!std::isfinite(left)) left = right - 2.0;
  if (!std::isfinite(right)) right = left + 2.0;
  if (!(left < right)) return bad;
  const double c = 0.5 * (left + right);

  const auto kernel = [&](double y) {
    const std::complex<double> u(c, y);
    std::complex<double> s = -u * lz;
    for (int j = 0; j < q; ++j) {
      if (j < m) s += mellin::lgamma(b[j].val + b[j].weight * u);
      else s -= mellin::lgamma(1.0 - b[j].val - b[j].weight * u);
    }
    for (int i = 0; i < p; ++i) {
      if (i < n) s += mellin::lgamma(1.0 - a[i].val - a[i].weight * u);
      else s -= mellin::lgamma(a[i].val + a[i].weight * u);
    }
    return s;
  };

  double span = far + 32.0, lo = 0.0, hi = 0.0;
  for (;; span *= 2.0) {
    if (!(span <= y_limit)) return bad;
    const int count = static_cast<int>(std::ceil(4.0 * span)) + 1;
    const double step = 2.0 * span / (count - 1);
    std::vector<double> size(count);
    double top = -inf;
    for (int k = 0; k < count; ++k) {
      size[k] = kernel(-span + k * step).real();
      top = std::max(top, size[k]);
    }
    if (size.front() < top - drop && size.back() < top - drop) {
      int first = 0, last = count - 1;
      while (size[first] < top - drop) ++first;
      while (size[last] < top - drop) --last;
      lo = -span + (first - 1) * step;
      hi = -span + (last + 1) * step;
      break;
    }
  }

  int steps = static_cast<int>(std::ceil((hi - lo) * 4.0));
  double h = (hi - lo) / steps;
  std::complex<double> sum = 0.5 * (std::exp(kernel(lo)) + std::exp(kernel(hi)));
  double scale = std::abs(sum);
  for (int k = 1; k < steps; ++k) {
    const std::complex<double> f = std::exp(kernel(lo + k * h));
    sum += f;
    scale += std::abs(f);
  }
  while (steps <= (1 << 19)) {
    std::complex<double> mid = 0.0;
    double mid_scale = 0.0;
    for (int k = 0; k < steps; ++k) {
      const std::complex<double> f = std::exp(kernel(lo + (k + 0.5) * h));
      mid += f;
      mid_scale += std::abs(f);
    }
    const std::complex<double> old = sum * h;
    sum += mid;
    scale += mid_scale;
    h *= 0.5;
    steps *= 2;
    if (std::abs(sum * h - old) <= 1e-12 * scale * h) return sum * h / (2.0 * pi);
  }
  return bad;
}

inline std::complex<double> meijer_g(std::complex<double> z, int m, int n,
                                     const std::vector<std::complex<double>>& a,
                                     const std::vector<std::complex<double>>& b) {
  std::vector<FoxParam> s, t;
  for (const auto& v : a) s.push_back({v, 1.0});
  for (const auto& v : b) t.push_back({v, 1.0});
  return fox_h(z, m, n, s, t);
}

}
