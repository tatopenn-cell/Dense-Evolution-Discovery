#pragma once

#include <array>
#include <limits>

namespace painleve2 {

struct value {
  double y;
  double dy;
};

inline constexpr int order = 24;
inline constexpr int reach = 10;

inline constexpr std::array<value, 2 * reach + 1> anchors{{
    {2.2357871694464087, -0.11187399837995525},
    {2.120954268466329, -0.11795361827010245},
    {1.9995071978114654, -0.1251557664781778},
    {1.8701372759107147, -0.1338819675687076},
    {1.7310249588317788, -0.1447782842572886},
    {1.579487087847008, -0.1589913778691818},
    {1.411176929362394, -0.17890232996761865},
    {1.2179531462532538, -0.21022824898163311},
    {0.9833913497278054, -0.2631093114161744},
    {0.6880603646051181, -0.3231946136691825},
    {0.3670615515480784, -0.29537210544755005},
    {0.13564354350447158, -0.16055871475984101},
    {0.03492814926459572, -0.05311008678789598},
    {0.006591159404919759, -0.011913090649543762},
    {0.0009515638989306587, -0.0019586412549620924},
    {0.0001083444281942045, -0.0002474138912769155},
    {9.947694360291132e-06, -2.4765200397326338e-05},
    {7.49212886399731e-07, -2.008150894738908e-06},
    {4.692207616099232e-08, -1.3414392979067867e-07},
    {2.47116843087249e-09, -7.480641389658946e-09},
    {1.1047532552898686e-10, -3.5206336767389237e-10},
}};

constexpr value taylor_step(double z, value start, double h) noexcept {
  std::array<double, order + 1> d{};
  std::array<double, order + 1> square{};
  d[0] = start.y;
  d[1] = start.dy;
  for (int m = 0; m < order - 1; ++m) {
    double s = 0.0;
    for (int j = 0; j <= m; ++j) s += d[j] * d[m - j];
    square[m] = s;
    double cube = 0.0;
    for (int j = 0; j <= m; ++j) cube += square[j] * d[m - j];
    d[m + 2] = (2.0 * cube + z * d[m] + (m > 0 ? d[m - 1] : 0.0)) / ((m + 2) * (m + 1));
  }
  value out{d[order], order * d[order]};
  for (int k = order - 1; k >= 0; --k) {
    out.y = out.y * h + d[k];
    if (k > 0) out.dy = out.dy * h + k * d[k];
  }
  return out;
}

constexpr value hastings_mcleod(double z) noexcept {
  if (!(z >= -reach && z <= reach)) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    return {nan, nan};
  }
  const int n = static_cast<int>(z >= 0.0 ? z + 0.5 : z - 0.5);
  const value start = anchors[n + reach];
  return z == n ? start : taylor_step(n, start, z - n);
}

}
