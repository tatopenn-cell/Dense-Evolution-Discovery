#ifndef EXPMV_HPP
#define EXPMV_HPP

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace expmv {

template <class T>
struct basic_csr
{
   std::size_t n;
   std::vector<std::size_t> row, col;
   std::vector<T> value;
};

using csr = basic_csr<double>;

struct info
{
   std::size_t degree, steps, products, estimate_products;
};

inline double conjugate(double x) { return x; }
inline std::complex<double> conjugate(std::complex<double> x) { return std::conj(x); }

template <class T>
double norm_inf(const std::vector<T>& x)
{
   double m = 0;
   for (const T& v : x) m = std::max(m, std::abs(v));
   return m;
}

template <class T>
double norm_1(const std::vector<T>& x)
{
   double s = 0;
   for (const T& v : x) s += std::abs(v);
   return s;
}

template <class T>
void multiply(const basic_csr<T>& a, T mu, const std::vector<T>& x, std::vector<T>& y)
{
   for (std::size_t r = 0; r < a.n; ++r)
   {
      T sum = -mu * x[r];
      for (std::size_t k = a.row[r]; k < a.row[r + 1]; ++k) sum += a.value[k] * x[a.col[k]];
      y[r] = sum;
   }
}

template <class T>
void multiply_adjoint(const basic_csr<T>& a, T mu, const std::vector<T>& x, std::vector<T>& y)
{
   for (std::size_t r = 0; r < a.n; ++r) y[r] = -conjugate(mu) * x[r];
   for (std::size_t r = 0; r < a.n; ++r)
      for (std::size_t k = a.row[r]; k < a.row[r + 1]; ++k) y[a.col[k]] += conjugate(a.value[k]) * x[r];
}

template <class T>
double norm_of_power(const basic_csr<T>& a, T mu, int p, std::size_t& products)
{
   const std::size_t n = a.n;
   std::vector<T> next(n);
   const auto power = [&](std::vector<T> x, bool adjoint) {
      for (int i = 0; i < p; ++i)
      {
         if (adjoint) multiply_adjoint(a, mu, x, next);
         else multiply(a, mu, x, next);
         x.swap(next);
         ++products;
      }
      return x;
   };
   std::vector<T> y = power(std::vector<T>(n, T(1.0 / static_cast<double>(n))), false);
   double estimate = norm_1(y);
   if (n == 1) return estimate;
   std::size_t previous = n;
   for (int k = 0; k < 4; ++k)
   {
      std::vector<T> sign(n);
      for (std::size_t i = 0; i < n; ++i) sign[i] = std::abs(y[i]) == 0 ? T(1) : y[i] / std::abs(y[i]);
      const std::vector<T> z = power(sign, true);
      std::size_t j = 0;
      for (std::size_t i = 1; i < n; ++i)
         if (std::abs(z[i]) > std::abs(z[j])) j = i;
      if (j == previous) break;
      previous = j;
      std::vector<T> e(n, T(0));
      e[j] = T(1);
      y = power(e, false);
      const double larger = norm_1(y);
      if (!(larger > estimate)) break;
      estimate = larger;
   }
   std::vector<T> alternate(n);
   for (std::size_t i = 0; i < n; ++i)
   {
      const double v = 1.0 + static_cast<double>(i) / static_cast<double>(n - 1);
      alternate[i] = T(i % 2 == 0 ? v : -v);
   }
   return std::max(estimate, 2 * norm_1(power(alternate, false)) / (3 * static_cast<double>(n)));
}

template <class T>
std::vector<T> action(const basic_csr<T>& a, T t, std::vector<T> b, info* used = nullptr, bool estimate = true)
{
   const double theta[] = {2.4e-3, 1.4e-1, 6.4e-1, 1.4, 2.4, 3.5, 4.7, 6.0, 7.2, 8.5, 9.9};
   const int pmax = 8, mmax = 55;
   const double tol = std::numeric_limits<double>::epsilon() / 2;
   T mu(0);
   for (std::size_t i = 0; i < a.n; ++i)
      for (std::size_t k = a.row[i]; k < a.row[i + 1]; ++k)
         if (a.col[k] == i) mu += a.value[k];
   mu /= static_cast<double>(a.n);
   std::vector<double> column(a.n, 0);
   std::vector<T> diagonal(a.n, T(0));
   for (std::size_t i = 0; i < a.n; ++i)
      for (std::size_t k = a.row[i]; k < a.row[i + 1]; ++k)
      {
         if (a.col[k] == i) diagonal[i] += a.value[k];
         else column[a.col[k]] += std::abs(a.value[k]);
      }
   for (std::size_t j = 0; j < a.n; ++j) column[j] += std::abs(diagonal[j] - mu);
   const double size = std::abs(t) * norm_inf(column);
   std::size_t degree = 0, steps = 1, estimate_products = 0;
   if (size > 0)
   {
      const bool norm_is_enough = !estimate || size <= 2 * theta[10] / mmax * pmax * (pmax + 3);
      double alpha[pmax + 1] = {};
      if (!norm_is_enough)
      {
         double d[pmax + 2] = {};
         for (int p = 2; p <= pmax + 1; ++p) d[p] = std::pow(norm_of_power(a, mu, p, estimate_products), 1.0 / p);
         for (int p = 2; p <= pmax; ++p) alpha[p] = std::max(d[p], d[p + 1]);
      }
      double best = std::numeric_limits<double>::infinity(), chosen = 0;
      const auto consider = [&](int m, double norm) {
         const double s = std::max(std::ceil(norm / theta[m / 5 - 1]), 1.0);
         if (m * s < best)
         {
            best = m * s;
            degree = static_cast<std::size_t>(m);
            chosen = s;
         }
      };
      for (int m = 5; m <= mmax; m += 5)
      {
         consider(m, size);
         for (int p = 2; !norm_is_enough && p <= pmax; ++p)
            if (m >= p * (p - 1) - 1) consider(m, std::abs(t) * alpha[p]);
      }
      if (!(chosen >= 1 && chosen < 1e9)) throw std::overflow_error("expmv: t times the norm of the matrix is too large");
      steps = static_cast<std::size_t>(chosen);
   }
   std::vector<T> f = b, next(a.n);
   const T eta = std::exp(t * mu / static_cast<double>(steps));
   std::size_t products = 0;
   for (std::size_t i = 0; i < steps; ++i)
   {
      double previous = norm_inf(b);
      for (std::size_t j = 1; j <= degree; ++j)
      {
         const T factor = t / (static_cast<double>(steps) * static_cast<double>(j));
         multiply(a, mu, b, next);
         for (T& v : next) v *= factor;
         ++products;
         b.swap(next);
         const double current = norm_inf(b);
         for (std::size_t r = 0; r < a.n; ++r) f[r] += b[r];
         if (previous + current <= tol * norm_inf(f)) break;
         previous = current;
      }
      for (std::size_t r = 0; r < a.n; ++r) f[r] *= eta;
      b = f;
   }
   if (used) *used = {degree, steps, products, estimate_products};
   return f;
}

}

#endif
