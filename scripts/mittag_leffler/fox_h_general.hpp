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

namespace detail {

struct Pole {
  std::complex<double> at;
  bool left;
};

template <class F>
bool circle_integral(const F& log_f, std::complex<double> center, double radius, std::complex<double>& out) {
  static constexpr double pi = 3.14159265358979323846264338327950288;
  std::complex<double> sum = 0.0;
  double scale = 0.0;
  const auto add = [&](double t) {
    const std::complex<double> w = std::polar(radius, t);
    const std::complex<double> f = std::exp(log_f(center + w)) * w;
    sum += f;
    scale += std::abs(f);
  };
  int count = 32;
  for (int k = 0; k < count; ++k) add(2.0 * pi * k / count);
  while (count <= (1 << 12)) {
    const std::complex<double> old = sum / static_cast<double>(count);
    for (int k = 0; k < count; ++k) add(2.0 * pi * (k + 0.5) / count);
    count *= 2;
    out = sum / static_cast<double>(count);
    if (std::abs(out - old) <= 1e-12 * scale / count) return true;
  }
  return false;
}

inline bool place_line(const std::vector<Pole>& poles, double first, double last, double margin, double& c) {
  std::vector<double> x = {first - margin, last + margin};
  for (const auto& e : poles) {
    if (e.at.real() >= first && e.at.real() <= last) x.push_back(e.at.real());
  }
  std::sort(x.begin(), x.end());
  int best_wrong = -1;
  double best_gap = 0.0;
  const auto consider = [&](double at) {
    int wrong = 0;
    double gap = margin;
    for (const auto& e : poles) {
      if (e.left ? e.at.real() > at : e.at.real() < at) ++wrong;
      gap = std::min(gap, std::abs(e.at.real() - at));
    }
    const bool clear = gap >= 0.2 * margin, best_clear = best_gap >= 0.2 * margin;
    if (best_wrong < 0 || (clear && !best_clear) || (clear == best_clear && (wrong < best_wrong || (wrong == best_wrong && gap > best_gap)))) {
      best_wrong = wrong;
      best_gap = gap;
      c = at;
    }
  };
  consider(x.front());
  consider(x.back());
  for (std::size_t k = 0; k + 1 < x.size(); ++k) consider(0.5 * (x[k] + x[k + 1]));
  return best_gap > 1e-6;
}

template <class F>
bool wrong_side(const std::vector<Pole>& poles, const F& log_f, double c, double spacing,
                std::complex<double>& total, double& size) {
  std::vector<char> done(poles.size(), 0);
  for (std::size_t i = 0; i < poles.size(); ++i) {
    const bool left = poles[i].left;
    const auto wrong = [&](std::size_t k) { return left ? poles[k].at.real() > c : poles[k].at.real() < c; };
    if (done[i] || !wrong(i)) continue;
    std::vector<std::size_t> group = {i};
    done[i] = 1;
    for (std::size_t g = 0; g < group.size(); ++g) {
      for (std::size_t k = 0; k < poles.size(); ++k) {
        if (!done[k] && poles[k].left == left && wrong(k) && std::abs(poles[k].at - poles[group[g]].at) < 0.25 * spacing) {
          done[k] = 1;
          group.push_back(k);
        }
      }
    }
    std::complex<double> center = 0.0;
    for (const auto k : group) center += poles[k].at;
    center /= static_cast<double>(group.size());
    double spread = 0.0;
    for (const auto k : group) spread = std::max(spread, std::abs(poles[k].at - center));
    double nearest = spread + spacing;
    for (std::size_t k = 0; k < poles.size(); ++k) {
      if (std::find(group.begin(), group.end(), k) == group.end()) nearest = std::min(nearest, std::abs(poles[k].at - center));
    }
    if (!(nearest - spread > 1e-3 * spacing)) return false;
    std::complex<double> res;
    if (!circle_integral(log_f, center, 0.5 * (spread + nearest), res)) return false;
    total += left ? res : -res;
    size += std::abs(res);
  }
  return true;
}

}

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

  double delta = 0.0, left = -inf, right = inf, far = 0.0, heaviest = 0.0;
  for (int j = 0; j < q; ++j) {
    if (!(b[j].weight > 0.0)) return bad;
    delta += j < m ? b[j].weight : -b[j].weight;
    far = std::max(far, std::abs(b[j].val.imag()) / b[j].weight);
    heaviest = std::max(heaviest, b[j].weight);
    if (j < m) left = std::max(left, -b[j].val.real() / b[j].weight);
  }
  for (int i = 0; i < p; ++i) {
    if (!(a[i].weight > 0.0)) return bad;
    delta += i < n ? a[i].weight : -a[i].weight;
    far = std::max(far, std::abs(a[i].val.imag()) / a[i].weight);
    heaviest = std::max(heaviest, a[i].weight);
    if (i < n) right = std::min(right, (1.0 - a[i].val.real()) / a[i].weight);
  }

  const std::complex<double> lz = std::log(z);
  if (!(delta > 0.0 && std::abs(lz.imag()) < 0.5 * pi * delta)) return bad;

  if (!std::isfinite(left)) left = right - 2.0;
  if (!std::isfinite(right)) right = left + 2.0;
  const bool crossed = !(left < right);
  double c = 0.5 * (left + right);
  const double spacing = 1.0 / std::max(1.0, heaviest);
  std::vector<detail::Pole> poles;
  if (crossed) {
    const double first = right, last = left;
    const auto add = [&](std::complex<double> start, double step, bool is_left) {
      for (int k = 0; k < 400; ++k) {
        const std::complex<double> at = start + (is_left ? -step : step) * k;
        if (is_left ? at.real() < first - 2.0 : at.real() > last + 2.0) return true;
        poles.push_back({at, is_left});
      }
      return false;
    };
    for (int j = 0; j < m; ++j) {
      if (!add(-b[j].val / b[j].weight, 1.0 / b[j].weight, true)) return bad;
    }
    for (int i = 0; i < n; ++i) {
      if (!add((1.0 - a[i].val) / a[i].weight, 1.0 / a[i].weight, false)) return bad;
    }
    for (const auto& l : poles) {
      for (const auto& r : poles) {
        if (l.left && !r.left && std::abs(l.at - r.at) < 1e-3 * spacing) return bad;
      }
    }
    if (!detail::place_line(poles, first, last, 0.5 * spacing, c)) return bad;
  }

  const auto log_f = [&](std::complex<double> u) {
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
  const auto kernel = [&](double y) { return log_f(std::complex<double>(c, y)); };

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
    if (std::abs(sum * h - old) <= 1e-12 * scale * h) {
      const std::complex<double> line = sum * h / (2.0 * pi);
      if (!crossed) return line;
      std::complex<double> residues = 0.0;
      double size = std::abs(line);
      if (!detail::wrong_side(poles, log_f, c, spacing, residues, size)) return bad;
      const std::complex<double> value = line + residues;
      if (!(std::abs(value) > 1e-6 * size)) return bad;
      return value;
    }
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
