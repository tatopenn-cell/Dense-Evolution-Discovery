#ifndef HYP2F1_RING_HPP
#define HYP2F1_RING_HPP

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>

#include <boost/math/policies/error_handling.hpp>
#include <boost/math/special_functions/gamma.hpp>

namespace hyp2f1_ring {

enum class route { series_z, euler, one_minus_z, one_over_z, none };

namespace detail {

template <class T>
struct cpx
{
   T re, im;
};

template <class T> cpx<T> operator+(const cpx<T>& x, const cpx<T>& y) { return { T(x.re + y.re), T(x.im + y.im) }; }
template <class T> cpx<T> operator*(const cpx<T>& x, const cpx<T>& y) { return { T(x.re * y.re - x.im * y.im), T(x.re * y.im + x.im * y.re) }; }
template <class T> T size(const cpx<T>& x)
{
   using std::fabs; using std::isfinite; using std::sqrt;
   const T u = fabs(x.re), v = fabs(x.im);
   const T m = u < v ? v : u;
   if (m == 0 || !isfinite(m)) { return m; }
   const T p = u / m, q = v / m;
   return T(m * sqrt(T(p * p + q * q)));
}

template <class T>
cpx<T> power(const cpx<T>& base, const T& e)
{
   using std::atan2; using std::cos; using std::exp; using std::log; using std::sin;
   const T m = exp(T(e * log(size(base))));
   const T w = e * atan2(base.im, base.re);
   return { T(m * cos(w)), T(m * sin(w)) };
}

template <class T>
struct part
{
   cpx<T> value;
   T      weight;
   bool   ok;
};

template <class T>
part<T> series(const T& a, const T& b, const T& c, const cpx<T>& x)
{
   using std::fabs;
   const T eps = std::numeric_limits<T>::epsilon();
   const T r = size(x);
   cpx<T> term { T(1), T(0) }, sum = term;
   T magnitude = 1, weight = 1;
   const T big = 2 * std::max({ T(fabs(a)), T(fabs(b)), T(fabs(c)) }) + 20;
   for (int k = 0; k < 100000; ++k)
   {
      const T f = (a + k) * (b + k) / ((c + k) * (k + 1));
      term = term * cpx<T> { T(f * x.re), T(f * x.im) };
      magnitude *= fabs(f) * r;
      sum = sum + term;
      weight += magnitude;
      if (magnitude == 0 || (k > big && magnitude < eps * weight)) { return { sum, weight, true }; }
   }
   return { sum, weight, false };
}

template <class T>
bool is_pole(const T& x)
{
   using std::floor;
   return x <= 0 && x == floor(x);
}

template <class T>
part<T> term(const T (&top)[2], const T (&bottom)[2], const cpx<T>& pw, const part<T>& s)
{
   using std::exp; using std::fabs;
   int sign = 1, one = 1;
   T lg = 0, loss = 1;
   for (const T& x : top)
   {
      const T v = boost::math::lgamma(x, &one);
      lg += v; loss += fabs(v); sign *= one;
   }
   for (const T& x : bottom)
   {
      const T v = boost::math::lgamma(x, &one);
      lg -= v; loss += fabs(v); sign *= one;
   }
   const T f = sign * exp(lg);
   const cpx<T> k { T(f * pw.re), T(f * pw.im) };
   const bool kept = size(k) >= std::numeric_limits<T>::min();
   return { k * s.value, T(size(k) * s.weight * loss), s.ok && kept };
}

template <class T>
part<T> evaluate(route how, const T& a, const T& b, const T& c, const cpx<T>& z)
{
   using std::floor;
   const cpx<T> w { T(1 - z.re), T(-z.im) };
   const part<T> no { { T(0), T(0) }, T(0), false };

   if (how == route::series_z)
   {
      if (!(size(z) < 1)) { return no; }
      return series(a, b, c, z);
   }
   if (how == route::euler)
   {
      if (!(size(z) < 1)) { return no; }
      const part<T> s = series(T(c - a), T(c - b), c, z);
      const cpx<T> p = power(w, T(c - a - b));
      return { p * s.value, T(size(p) * s.weight), s.ok };
   }
   if (how == route::one_minus_z)
   {
      const T d = c - a - b;
      if (!(size(w) < 1) || d == floor(d) || is_pole(a) || is_pole(b) || is_pole(T(c - a)) || is_pole(T(c - b))) { return no; }
      const part<T> first = term<T>({ c, d }, { T(c - a), T(c - b) }, { T(1), T(0) }, series(a, b, T(1 - d), w));
      const part<T> second = term<T>({ c, T(-d) }, { a, b }, power(w, d), series(T(c - a), T(c - b), T(1 + d), w));
      return { first.value + second.value, T(first.weight + second.weight), first.ok && second.ok };
   }
   const T d = b - a;
   if (!(size(z) > 1) || d == floor(d) || is_pole(a) || is_pole(b) || is_pole(T(c - a)) || is_pole(T(c - b))) { return no; }
   const T n2 = z.re * z.re + z.im * z.im;
   const cpx<T> inv { T(z.re / n2), T(-z.im / n2) };
   const cpx<T> minus { T(-z.re), T(-z.im) };
   const part<T> first = term<T>({ c, d }, { b, T(c - a) }, power(minus, T(-a)), series(a, T(a - c + 1), T(1 - d), inv));
   const part<T> second = term<T>({ c, T(-d) }, { a, T(c - b) }, power(minus, T(-b)), series(b, T(b - c + 1), T(1 + d), inv));
   return { first.value + second.value, T(first.weight + second.weight), first.ok && second.ok };
}

template <class T>
bool accept(const part<T>& p, const T& limit)
{
   using std::isfinite;
   if (!p.ok) { return false; }
   const T m = size(p.value);
   return isfinite(m) && m > 0 && p.weight < limit * m;
}

}

template <class Complex, class Real, class Policy>
Complex hyp2f1(const Real& a, const Real& b, const Real& c, const Complex& z, const Policy& pol, route* used = nullptr)
{
   using std::isfinite; using std::pow;
   static const char* function = "hyp2f1_ring::hyp2f1<%1%>";

   const detail::cpx<Real> x { Real(z.real()), Real(z.imag()) };
   const route order[4] = { route::series_z, route::euler, route::one_minus_z, route::one_over_z };
   detail::part<Real> best { { Real(0), Real(0) }, Real(0), false };
   route how = route::none;
   if (!detail::is_pole(c))
   {
      for (const route r : order)
      {
         const detail::part<Real> p = detail::evaluate(r, a, b, c, x);
         if (p.ok && isfinite(p.weight) && (how == route::none || p.weight < best.weight))
         {
            best = p;
            how = r;
         }
      }
   }

   const Real eps = std::numeric_limits<Real>::epsilon();
   const Real floor_limit = pow(eps, Real(-0.25));
   const Real wide_limit = Real(1e-18) / eps;
   if (used) { *used = how; }
   if (how == route::none || !detail::accept(best, floor_limit < wide_limit ? wide_limit : floor_limit))
   {
      if (used) { *used = route::none; }
      const Real nan = std::numeric_limits<Real>::quiet_NaN();
      const Real r = boost::math::policies::raise_evaluation_error<Real>(function, "No formula is accurate enough at this point, real part of z = %1%: use a type with more digits", Real(z.real()), pol);
      static_cast<void>(r);
      return Complex(nan, nan);
   }
   return Complex(best.value.re, best.value.im);
}

template <class Complex, class Real>
Complex hyp2f1(const Real& a, const Real& b, const Real& c, const Complex& z)
{
   return hyp2f1(a, b, c, z, boost::math::policies::policy<>());
}

}

#endif
