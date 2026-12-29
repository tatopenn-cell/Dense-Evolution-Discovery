import csv
import os

here = os.path.dirname(os.path.abspath(__file__))

TOP = """#pragma once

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
"""

BOTTOM = """}};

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
"""


def main():
    with open(os.path.join(here, "painleve2_anchors.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    body = "".join(f"    {{{float(r['y'])!r}, {float(r['dy'])!r}}},\n" for r in rows)
    with open(os.path.join(here, "painleve2.hpp"), "w", encoding="utf-8", newline="\n") as f:
        f.write(TOP + body + BOTTOM)


if __name__ == "__main__":
    main()
