#include <cstdio>
#include <string>

#include "expmv.hpp"

static bool read(double& v) { return std::scanf("%lf", &v) == 1; }

static bool read(std::complex<double>& v)
{
   double x, y;
   if (std::scanf("%lf %lf", &x, &y) != 2) return false;
   v = {x, y};
   return true;
}

static void write(double v) { std::printf("%.17g ", v); }
static void write(std::complex<double> v) { std::printf("%.17g %.17g ", v.real(), v.imag()); }

template <class T>
static int run(bool estimate)
{
   std::size_t n;
   double time;
   while (std::scanf("%zu %lf", &n, &time) == 2)
   {
      expmv::basic_csr<T> a{n, {0}, {}, {}};
      for (std::size_t i = 0; i < n; ++i)
      {
         for (std::size_t j = 0; j < n; ++j)
         {
            T v;
            if (!read(v)) return 1;
            if (v != T(0))
            {
               a.col.push_back(j);
               a.value.push_back(v);
            }
         }
         a.row.push_back(a.col.size());
      }
      std::vector<T> b(n);
      for (T& v : b)
         if (!read(v)) return 1;
      expmv::info used{};
      const auto x = expmv::action(a, T(time), b, &used, estimate);
      for (const T& v : x) write(v);
      std::printf("%zu %zu %zu %zu\n", used.degree, used.steps, used.products, used.estimate_products);
   }
   return 0;
}

int main(int argc, char** argv)
{
   const bool estimate = argc < 2 || std::string(argv[1]) != "norm-only";
   return argc > 2 ? run<std::complex<double>>(estimate) : run<double>(estimate);
}
