#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "modified_clenshaw.hpp"

using cplx = std::complex<double>;

int main(int argc, char** argv) {
  if (argc != 6) return 1;
  const int n = std::atoi(argv[1]), points = std::atoi(argv[2]);
  const double half = std::atof(argv[3]);
  const bool classic = std::atoi(argv[4]) != 0;
  const double quarter_log_pi = 0.25 * std::log(3.14159265358979323846);

  std::vector<cplx> packets(n + 1);
  const cplx centres[3] = {{30.0, 0.0}, {-30.0, 0.0}, {0.0, 21.0}};
  for (const cplx& a : centres) {
    for (int k = 0; k <= n; ++k) {
      const cplx ln = static_cast<double>(k) * std::log(a) - 0.5 * std::lgamma(k + 1.0) - 0.5 * std::norm(a);
      packets[k] += std::exp(ln) / std::sqrt(3.0);
    }
  }
  const auto alpha = [](double x) { return [x](int k) { return cplx(x * std::sqrt(2.0 / (k + 1.0))); }; };
  const auto beta = [](int k) { return cplx(-std::sqrt(k / (k + 1.0))); };

  std::FILE* out = std::fopen(argv[5], "wb");
  std::vector<cplx> c(n + 1);
  std::vector<double> row(points);
  double t;
  while (std::scanf("%lf", &t) == 1) {
    for (int k = 0; k <= n; ++k) c[k] = packets[k] * std::polar(1.0, -(k + 0.5) * t);
    for (int i = 0; i < points; ++i) {
      const double x = -half + (i + 0.5) * 2.0 * half / points;
      cplx v;
      if (classic) {
        cplx u1(0.0), u2(0.0);
        for (int k = n; k >= 1; --k) {
          const cplx u0 = c[k] + alpha(x)(k) * u1 + beta(k + 1) * u2;
          u2 = u1;
          u1 = u0;
        }
        const double p0 = std::exp(-0.5 * x * x - quarter_log_pi);
        v = c[0] * p0 + u1 * (std::sqrt(2.0) * x * p0) + beta(1) * u2 * p0;
      } else {
        const cplx ln0(-0.5 * x * x - quarter_log_pi, 0.0);
        const cplx ln1 = ln0 + std::log(cplx(std::sqrt(2.0) * x, 0.0));
        v = boost::math::modified_clenshaw_log(c, alpha(x), beta, ln0, ln1);
      }
      row[i] = std::norm(v);
    }
    std::fwrite(row.data(), sizeof(double), row.size(), out);
  }
  std::fclose(out);
}
