#ifndef HYP2F1_463_BOOST_HPP
#define HYP2F1_463_BOOST_HPP

#include <algorithm>
#include <limits>

#include <boost/math/constants/constants.hpp>
#include <boost/math/policies/error_handling.hpp>
#include <boost/math/special_functions/digamma.hpp>
#include <boost/math/special_functions/gamma.hpp>

namespace hyp2f1_463 {

template <class C>
struct result {
   using T = typename C::value_type;
   C value;
   T kappa;
   int formula;
};

namespace detail {

template <class T>
bool is_integer(const T& x)
{
   using std::abs; using std::round;
   return abs(x - round(x)) <= 45 * std::numeric_limits<T>::epsilon() * (std::max)(T(1), T(abs(x)));
}

template <class T>
bool is_nonpositive_integer(const T& x)
{
   return x <= T(0.5) && is_integer(x);
}

template <class C>
C lg(const typename C::value_type& x)
{
   using T = typename C::value_type;
   int sign = 1;
   const T v = boost::math::lgamma(x, &sign);
   return C(v, sign < 0 ? boost::math::constants::pi<T>() : T(0));
}

template <class C>
struct sum {
   using T = typename C::value_type;
   C s = C(0);
   T total = 0;
   void add(const C& t) { using std::abs; s += t; total += abs(t); }
   T kappa() const
   {
      using std::abs;
      const T m = abs(s);
      return m > 0 && m <= (std::numeric_limits<T>::max)() ? T(total / m) : (std::numeric_limits<T>::max)();
   }
};

template <class T>
int max_terms()
{
   return std::numeric_limits<T>::digits > 64 ? 60000 : 4000;
}

template <class C>
bool small_term(const C& u, const C& s)
{
   using std::abs;
   using T = typename C::value_type;
   return abs(u) <= std::numeric_limits<T>::epsilon() / 16 * abs(s);
}

template <class C>
bool finite(const C& v)
{
   using std::abs;
   using T = typename C::value_type;
   return abs(v) <= (std::numeric_limits<T>::max)();
}

template <class C>
bool inverse_z(const typename C::value_type& a, int m, const typename C::value_type& c, const C& z, sum<C>& out)
{
   using std::exp; using std::log; using std::round;
   using T = typename C::value_type;
   const C lm = log(C(-z)), iz = C(1) / z;
   if (m > 0 && !is_nonpositive_integer(T(c - a)))
   {
      C lt = lg<C>(c) + lg<C>(T(m)) - lg<C>(T(a + m)) - lg<C>(T(c - a)) - lm * a;
      out.add(exp(lt));
      for (int k = 0; k < m - 1; ++k)
      {
         lt += log(C(iz * T((a + k) * (a - c + 1 + k) / (T(k + 1) * T(1 - m + k)))));
         out.add(exp(lt));
      }
   }
   const T cam = c - a - m;
   sum<C> tail;
   bool converged = false;
   if (!is_nonpositive_integer(cam))
   {
      C lc = lg<C>(c) - lg<C>(a) - lg<C>(cam) - lg<C>(T(m + 1)) - lm * T(a + m);
      C br = C(boost::math::digamma(T(1 + m)) + boost::math::digamma(T(1)) - boost::math::digamma(T(a + m)) - boost::math::digamma(cam)) + lm;
      for (int k = 0; k < max_terms<T>(); ++k)
      {
         const C u = exp(lc) * br;
         tail.add(u);
         if (k > 15 && small_term(u, tail.s))
         {
            converged = true;
            break;
         }
         lc += log(C(iz * T((a + m + k) * (a + m - c + 1 + k) / (T(k + 1) * T(m + k + 1)))));
         br += C(T(T(1) / (m + k + 1) + T(1) / (k + 1) - T(1) / (a + m + k) + T(1) / (cam - k - 1)));
      }
   }
   else
   {
      const int n = static_cast<int>(round(T(-cam)));
      C lc = lg<C>(c) - lg<C>(a) + lg<C>(T(n + 1)) - lg<C>(T(m + 1)) - lm * T(a + m);
      for (int k = 0; k < max_terms<T>(); ++k)
      {
         C u = exp(lc);
         if ((n + k) % 2) u = -u;
         tail.add(u);
         if (k > 15 && small_term(u, tail.s))
         {
            converged = true;
            break;
         }
         lc += log(C(-iz * T((a + m + k) * T(n + k + 1) / (T(k + 1) * T(m + k + 1)))));
      }
   }
   out.s += m % 2 ? C(-tail.s) : tail.s;
   out.total += tail.total;
   return converged;
}

template <class C>
bool inverse_one_minus_z(const typename C::value_type& a, int m, const typename C::value_type& c, const C& z, sum<C>& out)
{
   using std::exp; using std::log;
   using T = typename C::value_type;
   const C l1 = log(C(C(1) - z)), down = C(1) / C(z - T(1)), up = C(1) / C(C(1) - z);
   if (m > 0)
   {
      C lt = lg<C>(c) + lg<C>(T(m)) - lg<C>(T(a + m)) - lg<C>(T(c - a)) - l1 * a;
      out.add(exp(lt));
      for (int k = 0; k < m - 1; ++k)
      {
         lt += log(C(down * T((a + k) * (c - a - m + k) / (T(k + 1) * T(m - k - 1)))));
         out.add(exp(lt));
      }
   }
   const T cam = c - a - m;
   C lc = lg<C>(c) - lg<C>(a) - lg<C>(cam) - lg<C>(T(m + 1)) - l1 * T(a + m);
   C br = l1 + C(boost::math::digamma(T(1)) + boost::math::digamma(T(1 + m)) - boost::math::digamma(T(a + m)) - boost::math::digamma(T(c - a)));
   sum<C> tail;
   bool converged = false;
   for (int k = 0; k < max_terms<T>(); ++k)
   {
      C u = exp(lc) * br;
      if (m % 2) u = -u;
      tail.add(u);
      if (k > 15 && small_term(u, tail.s))
      {
         converged = true;
         break;
      }
      lc += log(C(up * T((a + m + k) * (c - a + k) / (T(k + 1) * T(m + k + 1)))));
      br += C(T(T(1) / (k + 1) + T(1) / (m + k + 1) - T(1) / (a + m + k) - T(1) / (c - a + k)));
   }
   out.s += tail.s;
   out.total += tail.total;
   return converged;
}

}

template <class T>
T kappa_limit()
{
   using std::pow;
   const T eps = std::numeric_limits<T>::epsilon();
   return (std::max)(T(pow(eps, T(-0.25))), T(T(1e-16) / eps));
}

template <class C>
result<C> evaluate(typename C::value_type a, int m, typename C::value_type c, const C& z)
{
   using std::abs; using std::pow; using std::round;
   using T = typename C::value_type;
   result<C> out{C(0), (std::numeric_limits<T>::max)(), 0};
   if (m < 0)
   {
      a += m;
      m = -m;
   }
   const T b = a + m;
   if (!(abs(z) > 1) || detail::is_nonpositive_integer(c)) return out;
   const T limit = kappa_limit<T>();
   if (detail::is_nonpositive_integer(T(c - a)))
   {
      const int n = static_cast<int>(round(T(a - c)));
      detail::sum<C> poly;
      C t(1);
      for (int k = 0; k <= n; ++k)
      {
         poly.add(t);
         if (k < n) t *= z * T((c - a + k) * (c - a - m + k) / ((c + k) * T(k + 1)));
      }
      const C value = pow(C(C(1) - z), C(T(c - a - b))) * poly.s;
      if (poly.kappa() < limit && detail::finite(value)) out = {value, poly.kappa(), 3};
      return out;
   }
   if (detail::is_nonpositive_integer(a) || detail::is_nonpositive_integer(b)) return out;
   const T cam = c - a - m;
   const bool second_applies = abs(C(C(1) - z)) > 1 && !detail::is_integer(cam) && !detail::is_integer(T(c - a));
   detail::sum<C> first, second;
   const bool ok1 = detail::inverse_z(a, m, c, z, first) && detail::finite(first.s) && first.kappa() < limit;
   const bool ok2 = second_applies && detail::inverse_one_minus_z(a, m, c, z, second) && detail::finite(second.s) && second.kappa() < limit;
   if (ok1 && ok2)
   {
      if (abs(C(first.s - second.s)) <= T(1e-6) * (std::max)(T(abs(first.s)), T(abs(second.s))))
      {
         if (first.kappa() <= second.kappa()) out = {first.s, first.kappa(), 1};
         else out = {second.s, second.kappa(), 2};
      }
   }
   else if (ok1)
   {
      out = {first.s, first.kappa(), 1};
   }
   return out;
}

template <class C, class Policy>
C hyp2f1(const typename C::value_type& a, int m, const typename C::value_type& c, const C& z, const Policy& pol)
{
   const result<C> r = evaluate<C>(a, m, c, z);
   if (r.formula) return r.value;
   using T = typename C::value_type;
   return C(boost::math::policies::raise_evaluation_error<T>("hyp2f1_463::hyp2f1<%1%>", "No expansion has a cancellation index below the limit (%1%): use a type with more digits.", kappa_limit<T>(), pol));
}

template <class C>
C hyp2f1(const typename C::value_type& a, int m, const typename C::value_type& c, const C& z)
{
   return hyp2f1(a, m, c, z, boost::math::policies::policy<>());
}

}

#endif
