#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <vector>

#include "../mittag_leffler/fox_h_general.hpp"

namespace special_mellin {

class FoxTable {
 public:
  static constexpr double pi = 3.14159265358979323846264338327950288;
  static constexpr double h = 1.0 / 16;
  static constexpr double margin = 0.15;

  FoxTable(int m, int n, const std::vector<FoxParam>& a, const std::vector<FoxParam>& b) {
    const int p = static_cast<int>(a.size()), q = static_cast<int>(b.size());
    double left = -std::numeric_limits<double>::infinity(), right = -left, far = 0.0;
    for (int j = 0; j < q; ++j) {
      delta_ += j < m ? b[j].weight : -b[j].weight;
      far = std::max(far, std::abs(b[j].val.imag()) / b[j].weight);
      if (j < m) left = std::max(left, -b[j].val.real() / b[j].weight);
    }
    for (int i = 0; i < p; ++i) {
      delta_ += i < n ? a[i].weight : -a[i].weight;
      far = std::max(far, std::abs(a[i].val.imag()) / a[i].weight);
      if (i < n) right = std::min(right, (1.0 - a[i].val.real()) / a[i].weight);
    }
    if (!std::isfinite(left)) left = right - 2.0;
    if (!std::isfinite(right)) right = left + 2.0;
    if (!(delta_ > 0.0 && left < right)) return;
    c_ = 0.5 * (left + right);
    far_ = far;
    top_ = static_cast<int>(std::ceil((42.0 / margin + far) / h));
    weight_.resize(2 * top_ + 1);
    for (int k = -top_; k <= top_; ++k) {
      const std::complex<double> u(c_, k * h);
      std::complex<double> s = 0.5 * pi * delta_ * std::abs(k * h);
      for (int j = 0; j < q; ++j) {
        if (j < m) s += mellin::lgamma(b[j].val + b[j].weight * u);
        else s -= mellin::lgamma(1.0 - b[j].val - b[j].weight * u);
      }
      for (int i = 0; i < p; ++i) {
        if (i < n) s += mellin::lgamma(1.0 - a[i].val - a[i].weight * u);
        else s -= mellin::lgamma(a[i].val + a[i].weight * u);
      }
      weight_[k + top_] = std::exp(s);
    }
  }

  bool usable() const { return !weight_.empty(); }

  std::complex<double> operator()(std::complex<double> z) const {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    if (!usable() || std::abs(z) == 0.0) return {nan, nan};
    const std::complex<double> lz = std::log(z), i(0.0, 1.0);
    const double decay = 0.5 * pi * delta_ - std::abs(lz.imag());
    if (!(decay >= margin)) return {nan, nan};
    const int count = std::min(top_, static_cast<int>(std::ceil((42.0 / decay + far_) / h)));
    const std::complex<double> up = std::exp(-h * (i * lz + 0.5 * pi * delta_));
    const std::complex<double> down = std::exp(-h * (-i * lz + 0.5 * pi * delta_));
    std::complex<double> part[2] = {weight_[top_], 0.0}, p = 1.0, q = 1.0;
    double scale = std::abs(weight_[top_]);
    for (int k = 1; k <= count; ++k) {
      p *= up;
      q *= down;
      const std::complex<double> f = weight_[top_ + k] * p + weight_[top_ - k] * q;
      part[k & 1] += f;
      scale += std::abs(f.real()) + std::abs(f.imag());
    }
    if (!(std::abs(part[0] - part[1]) <= 1e-7 * scale)) return {nan, nan};
    return std::exp(-c_ * lz) * (part[0] + part[1]) * (h / (2.0 * pi));
  }

 private:
  std::vector<std::complex<double>> weight_;
  double delta_ = 0.0, c_ = 0.0, far_ = 0.0;
  int top_ = 0;
};

}
