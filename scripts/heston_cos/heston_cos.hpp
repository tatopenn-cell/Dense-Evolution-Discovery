#ifndef HESTON_COS_HPP
#define HESTON_COS_HPP

#include <cmath>
#include <complex>
#include <cstddef>

namespace heston {

struct model
{
   double spot, rate, dividend, kappa, theta, sigma, rho, v0;
};

inline std::complex<double> log_cf(const model& m, double maturity, double w)
{
   const std::complex<double> i(0, 1);
   const std::complex<double> beta = m.kappa - i * m.rho * m.sigma * w;
   const std::complex<double> quad = w * w + i * w;
   const std::complex<double> d = std::sqrt(beta * beta + quad * m.sigma * m.sigma);
   const std::complex<double> low = -quad / (beta + d);
   const std::complex<double> g = low * m.sigma * m.sigma / (beta + d);
   const std::complex<double> e = std::exp(-d * maturity);
   const std::complex<double> big_d = low * (1.0 - e) / (1.0 - g * e);
   const std::complex<double> big_c = m.kappa * m.theta * (low * maturity - 2.0 * std::log((1.0 - g * e) / (1.0 - g)) / (m.sigma * m.sigma));
   return i * w * (m.rate - m.dividend) * maturity + big_c + big_d * m.v0;
}

inline void price(const model& m, double maturity, const double* strikes, std::size_t count, int terms, bool call, double* out, double range)
{
   const double pi = 3.14159265358979323846;
   const double decay = std::exp(-m.kappa * maturity);
   const double c1 = (m.rate - m.dividend) * maturity + (1 - decay) * (m.theta - m.v0) / (2 * m.kappa) - 0.5 * m.theta * maturity;
   const double step = 1e-3;
   const double c2 = std::abs(2 * log_cf(m, maturity, step).real()) / (step * step);
   const double half = range * std::sqrt(c2), width = 2 * half;
   for (std::size_t j = 0; j < count; ++j) out[j] = 0;
   for (int k = 0; k < terms; ++k)
   {
      const double u = k * pi / width;
      const std::complex<double> phase = std::exp(log_cf(m, maturity, u) + std::complex<double>(0, u * (half - c1)));
      const double weight = (k == 0 ? 0.5 : 1.0) * phase.real() * 2 / width;
      for (std::size_t j = 0; j < count; ++j)
      {
         const double a = std::log(m.spot / strikes[j]) + c1 - half;
         const double d = std::fmin(0.0, a + width);
         if (d <= a) continue;
         const double angle = u * (d - a);
         const double chi = (std::cos(angle) * std::exp(d) - std::exp(a) + u * std::sin(angle) * std::exp(d)) / (1 + u * u);
         const double psi = k == 0 ? d - a : std::sin(angle) / u;
         out[j] += weight * strikes[j] * (psi - chi);
      }
   }
   const double discount = std::exp(-m.rate * maturity);
   for (std::size_t j = 0; j < count; ++j)
   {
      out[j] *= discount;
      if (call) out[j] += m.spot * std::exp(-m.dividend * maturity) - strikes[j] * discount;
   }
}

}

#endif
