#ifndef EXPMV_HPP
#define EXPMV_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace expmv {

struct csr
{
   std::size_t n;
   std::vector<std::size_t> row, col;
   std::vector<double> value;
};

struct info
{
   std::size_t degree, steps, products;
};

inline double norm_inf(const std::vector<double>& x)
{
   double m = 0;
   for (const double v : x) m = std::max(m, std::abs(v));
   return m;
}

inline std::vector<double> action(const csr& a, double t, std::vector<double> b, info* used = nullptr)
{
   const double theta[] = {2.4e-3, 1.4e-1, 6.4e-1, 1.4, 2.4, 3.5, 4.7, 6.0, 7.2, 8.5, 9.9};
   const double tol = std::numeric_limits<double>::epsilon() / 2;
   double mu = 0;
   for (std::size_t i = 0; i < a.n; ++i)
      for (std::size_t k = a.row[i]; k < a.row[i + 1]; ++k)
         if (a.col[k] == i) mu += a.value[k];
   mu /= static_cast<double>(a.n);
   std::vector<double> column(a.n, 0), diagonal(a.n, 0);
   for (std::size_t i = 0; i < a.n; ++i)
      for (std::size_t k = a.row[i]; k < a.row[i + 1]; ++k)
      {
         if (a.col[k] == i) diagonal[i] += a.value[k];
         else column[a.col[k]] += std::abs(a.value[k]);
      }
   for (std::size_t j = 0; j < a.n; ++j) column[j] += std::abs(diagonal[j] - mu);
   const double size = std::abs(t) * norm_inf(column);
   std::size_t degree = 0, steps = 1;
   if (size > 0)
   {
      double best = std::numeric_limits<double>::infinity();
      for (std::size_t i = 0; i < sizeof(theta) / sizeof(theta[0]); ++i)
      {
         const std::size_t m = 5 * (i + 1);
         const double s = std::ceil(size / theta[i]);
         if (static_cast<double>(m) * s < best)
         {
            best = static_cast<double>(m) * s;
            degree = m;
            if (!(s < 1e9)) throw std::overflow_error("expmv: t times the norm of the matrix is too large");
            steps = static_cast<std::size_t>(s);
         }
      }
   }
   std::vector<double> f = b, next(a.n);
   const double eta = std::exp(t * mu / static_cast<double>(steps));
   std::size_t products = 0;
   for (std::size_t i = 0; i < steps; ++i)
   {
      double previous = norm_inf(b);
      for (std::size_t j = 1; j <= degree; ++j)
      {
         const double factor = t / (static_cast<double>(steps) * static_cast<double>(j));
         for (std::size_t r = 0; r < a.n; ++r)
         {
            double sum = -mu * b[r];
            for (std::size_t k = a.row[r]; k < a.row[r + 1]; ++k) sum += a.value[k] * b[a.col[k]];
            next[r] = factor * sum;
         }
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
   if (used) *used = {degree, steps, products};
   return f;
}

}

#endif
