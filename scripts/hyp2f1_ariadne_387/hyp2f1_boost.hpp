// Copyright Salvatore Pennacchio 2026.
// Use, modification and distribution are subject to the
// Boost Software License, Version 1.0. (See accompanying file
// LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
//
// 2F1(a, b; c; z) for real a, b, c and complex z, in the precision of z, without double-word arithmetic.
// Every way of computing returns the cancellation index kappa; when the best one still has
// kappa * epsilon above the tolerance of the type, policies::raise_evaluation_error is called.

#ifndef ARIADNE_HYP2F1_BOOST_HPP
#define ARIADNE_HYP2F1_BOOST_HPP

#include <boost/math/constants/constants.hpp>
#include <boost/math/policies/error_handling.hpp>
#include <boost/math/special_functions/digamma.hpp>
#include <boost/math/special_functions/gamma.hpp>

#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

namespace ariadne387 { namespace generic {

template <class Complex>
struct real_of {
  using type = typename std::decay<decltype(std::declval<Complex>().real())>::type;
};

namespace detail {

template <class Complex>
struct form {
  using T = typename real_of<Complex>::type;
  Complex value{T(0)};
  T kappa{0};
  bool ok{false};
};

template <class T>
T eps() {
  return std::numeric_limits<T>::epsilon();
}

template <class T>
bool near_integer(const T& x) {
  using std::abs;
  using std::floor;
  return abs(x - floor(x + T(0.5))) <= T(8) * eps<T>() * (T(1) + abs(x));
}

template <class T>
bool pole(const T& x) {
  return x <= T(0) && near_integer(x);
}

// The stopping rule: not before the parameter horizon, then 5 small and strictly decreasing terms.
template <class T>
struct stop_rule {
  std::intmax_t horizon;
  T previous{-1};
  int streak{0};
  explicit stop_rule(const T& largest) : horizon(0) {
    using std::ceil;
    horizon = static_cast<std::intmax_t>(static_cast<double>(ceil(largest))) + 1;
  }
  bool done(std::intmax_t n, const T& term, const T& sum, const T& magnitudes) {
    const T tolerance = T(4) * eps<T>();
    if (term == T(0)) return true;
    const bool small = n >= horizon && term <= tolerance * sum && term <= tolerance * magnitudes && (previous < T(0) || term < previous);
    previous = term;
    streak = small ? streak + 1 : 0;
    return streak >= 5;
  }
};

template <class Complex, class Policy>
form<Complex> series(const typename real_of<Complex>::type& p, const typename real_of<Complex>::type& q,
                     const typename real_of<Complex>::type& r, const Complex& w, const Policy&) {
  using T = typename real_of<Complex>::type;
  using std::abs;
  form<Complex> out;
  Complex term{T(1)}, sum{T(1)};
  T magnitudes(1);
  T largest = abs(p) > abs(q) ? T(abs(p)) : T(abs(q));
  if (abs(r) > largest) largest = abs(r);
  stop_rule<T> rule(largest);
  const std::intmax_t limit = static_cast<std::intmax_t>(boost::math::policies::get_max_series_iterations<Policy>());
  for (std::intmax_t n = 0; n < limit; ++n) {
    const T k(static_cast<double>(n));
    term *= w;
    term *= T((p + k) * (q + k) / ((r + k) * (k + T(1))));
    sum += term;
    const T size = abs(term);
    magnitudes += size;
    if (rule.done(n, size, T(abs(sum)), magnitudes)) {
      out.ok = abs(sum) > T(0);
      out.value = sum;
      if (out.ok) out.kappa = magnitudes / T(abs(sum));
      return out;
    }
  }
  return out;
}

// sign * exp(sum of log Gamma(num) - sum of log Gamma(den)) as logarithm and sign; a pole below gives sign 0.
template <class T, class Policy>
bool gamma_ratio(const T (&num)[2], int nn, const T (&den)[3], int nd, T& logarithm, int& sign, const Policy& pol) {
  logarithm = T(0);
  sign = 1;
  for (int i = 0; i < nn; ++i) {
    if (pole(num[i])) return false;
    int s = 1;
    logarithm += boost::math::lgamma(num[i], &s, pol);
    sign *= s;
  }
  for (int i = 0; i < nd; ++i) {
    if (pole(den[i])) {
      sign = 0;
      return true;
    }
    int s = 1;
    logarithm -= boost::math::lgamma(den[i], &s, pol);
    sign *= s;
  }
  return true;
}

// log(-z) and log(1 - z); on the cut the value is the limit from below, as in DLMF for the principal branch.
template <class Complex>
Complex log_minus(const Complex& v) {
  using T = typename real_of<Complex>::type;
  using std::abs;
  using std::log;
  if (v.imag() == T(0) && v.real() > T(0)) return Complex(T(log(v.real())), boost::math::constants::pi<T>());
  return log(Complex(T(-v.real()), T(-v.imag())));
}

// Adds prefactor * series, keeping the sum of the magnitudes in kappa until the end.
template <class Complex>
void add_term(form<Complex>& total, const Complex& prefactor, const form<Complex>& s) {
  using std::abs;
  total.value += prefactor * s.value;
  total.kappa += abs(prefactor) * abs(s.value) * s.kappa;
}

template <class Complex>
void close(form<Complex>& total) {
  using T = typename real_of<Complex>::type;
  using std::abs;
  total.ok = total.ok && abs(total.value) > T(0);
  if (total.ok) total.kappa /= T(abs(total.value));
}

// DLMF 15.8.8, a - b = m >= 0 an integer.
template <class Complex, class Policy>
form<Complex> logarithmic(typename real_of<Complex>::type a, typename real_of<Complex>::type b,
                          const typename real_of<Complex>::type& c, const Complex& z, const Policy& pol) {
  using T = typename real_of<Complex>::type;
  using std::abs;
  using std::exp;
  using std::floor;
  form<Complex> out;
  if (b > a) std::swap(a, b);
  const std::intmax_t m = static_cast<std::intmax_t>(static_cast<double>(floor(a - b + T(0.5))));
  if (near_integer(T(c - a))) return out;
  const Complex inverse = Complex(T(1)) / z, lz = log_minus(z);
  T lg;
  int sign;
  if (m >= 1) {
    const T num[2] = {c, T(static_cast<double>(m))};
    const T den[3] = {T(b + T(static_cast<double>(m))), T(c - b), T(1)};
    if (!gamma_ratio(num, 2, den, 3, lg, sign, pol)) return out;
    Complex term{T(1)}, sum{T(1)};
    T magnitudes(1);
    for (std::intmax_t k = 0; k < m - 1; ++k) {
      const T n(static_cast<double>(k));
      term *= inverse;
      term *= T((b + n) * (b - c + T(1) + n) / ((T(1) - T(static_cast<double>(m)) + n) * (n + T(1))));
      sum += term;
      magnitudes += abs(term);
    }
    if (sign != 0) {
      const Complex prefactor = Complex(T(sign)) * exp(Complex(lg) - Complex(b) * lz);
      out.value += prefactor * sum;
      out.kappa += abs(prefactor) * magnitudes;
    }
  }
  const T mt(static_cast<double>(m));
  const T num[2] = {c, T(1)};
  const T den[3] = {b, T(c - b - mt), T(mt + T(1))};
  if (!gamma_ratio(num, 1, den, 3, lg, sign, pol)) return out;
  if (m % 2 != 0) sign = -sign;
  using boost::math::digamma;
  const auto h = [&](const T& k) {
    return Complex(T(digamma(T(mt + k + T(1)), pol) + digamma(T(k + T(1)), pol) - digamma(T(b + mt + k), pol) -
                     digamma(T(c - b - mt - k), pol))) + lz;
  };
  Complex power{T(1)}, sum = h(T(0));
  T magnitudes = abs(sum);
  T largest = abs(b + mt) > abs(b - c + mt + T(1)) ? T(abs(b + mt)) : T(abs(b - c + mt + T(1)));
  if (mt + T(1) > largest) largest = mt + T(1);
  stop_rule<T> rule(largest);
  const std::intmax_t limit = static_cast<std::intmax_t>(boost::math::policies::get_max_series_iterations<Policy>());
  for (std::intmax_t k = 0; k < limit; ++k) {
    const T n(static_cast<double>(k));
    power *= inverse;
    power *= T((b + mt + n) * (b - c + mt + T(1) + n) / ((mt + T(1) + n) * (n + T(1))));
    const Complex term = power * h(T(n + T(1)));
    sum += term;
    magnitudes += abs(term);
    if (rule.done(k, T(abs(term)), T(abs(sum)), magnitudes)) {
      const Complex prefactor = Complex(T(sign)) * exp(Complex(lg) - Complex(T(b + mt)) * lz);
      out.value += prefactor * sum;
      out.kappa += abs(prefactor) * magnitudes;
      out.ok = true;
      close(out);
      return out;
    }
  }
  return out;
}

// DLMF 15.8.2, or 15.8.8 when a - b is an integer.
template <class Complex, class Policy>
form<Complex> inverse_z(const typename real_of<Complex>::type& a, const typename real_of<Complex>::type& b,
                        const typename real_of<Complex>::type& c, const Complex& z, const Policy& pol) {
  using T = typename real_of<Complex>::type;
  using std::exp;
  if (near_integer(T(a - b))) return logarithmic(a, b, c, z, pol);
  form<Complex> out;
  out.ok = true;
  const Complex w = Complex(T(1)) / z, lz = log_minus(z);
  for (int side = 0; side < 2; ++side) {
    const T p = side == 0 ? a : b, q = side == 0 ? b : a;
    const T num[2] = {c, T(q - p)};
    const T den[3] = {q, T(c - p), T(1)};
    T lg;
    int sign;
    if (!gamma_ratio(num, 2, den, 3, lg, sign, pol)) return form<Complex>{};
    if (sign == 0) continue;
    const form<Complex> s = series(p, T(p - c + T(1)), T(p - q + T(1)), w, pol);
    if (!s.ok) return form<Complex>{};
    add_term(out, Complex(Complex(T(sign)) * exp(Complex(lg) - Complex(p) * lz)), s);
  }
  close(out);
  return out;
}

// DLMF 15.8.4, c - a - b not an integer.
template <class Complex, class Policy>
form<Complex> one_minus_z(const typename real_of<Complex>::type& a, const typename real_of<Complex>::type& b,
                          const typename real_of<Complex>::type& c, const Complex& z, const Policy& pol) {
  using T = typename real_of<Complex>::type;
  using std::exp;
  const T d = c - a - b;
  form<Complex> out;
  if (near_integer(d)) return out;
  out.ok = true;
  const Complex w = Complex(T(1)) - z, lw = log_minus(Complex(T(z.real() - T(1)), z.imag()));
  for (int side = 0; side < 2; ++side) {
    const T num[2] = {c, side == 0 ? d : T(-d)};
    const T den[3] = {side == 0 ? T(c - a) : a, side == 0 ? T(c - b) : b, T(1)};
    T lg;
    int sign;
    if (!gamma_ratio(num, 2, den, 3, lg, sign, pol)) return form<Complex>{};
    if (sign == 0) continue;
    const form<Complex> s = side == 0 ? series(a, b, T(T(1) - d), w, pol) : series(T(c - a), T(c - b), T(T(1) + d), w, pol);
    if (!s.ok) return form<Complex>{};
    const Complex exponent = side == 0 ? Complex(lg) : Complex(Complex(lg) + Complex(d) * lw);
    add_term(out, Complex(Complex(T(sign)) * exp(exponent)), s);
  }
  close(out);
  return out;
}

// Pfaff: (1 - z)^(-a) 2F1(a, c - b; c; z / (z - 1)).
template <class Complex, class Policy>
form<Complex> pfaff(const typename real_of<Complex>::type& a, const typename real_of<Complex>::type& b,
                    const typename real_of<Complex>::type& c, const Complex& z, const Policy& pol) {
  using T = typename real_of<Complex>::type;
  using std::exp;
  form<Complex> s = series(a, T(c - b), c, Complex(z / (z - Complex(T(1)))), pol);
  if (s.ok) s.value *= exp(Complex(Complex(T(-a)) * log_minus(Complex(T(z.real() - T(1)), z.imag()))));
  return s;
}

// Taylor steps of the hypergeometric equation from a point of the given radius, away from z = 1.
template <class Complex, class Policy>
form<Complex> continuation(const typename real_of<Complex>::type& a, const typename real_of<Complex>::type& b,
                           const typename real_of<Complex>::type& c, const Complex& z,
                           const typename real_of<Complex>::type& radius, const Policy& pol) {
  using T = typename real_of<Complex>::type;
  using std::abs;
  form<Complex> out;
  const T size = abs(z);
  const bool near_the_cut = z.real() > T(0) && abs(z.imag()) < z.real() / T(2);
  const T side = z.imag() > T(0) ? T(1) : T(-1);
  const Complex start = near_the_cut ? Complex(radius, T(0)) : Complex(z * T(radius / size));
  const Complex way = near_the_cut ? Complex(T(1), T(side * T(0.6))) : z;
  const form<Complex> first = series(a, b, c, start, pol);
  const form<Complex> slope = series(T(a + T(1)), T(b + T(1)), T(c + T(1)), start, pol);
  if (!first.ok || !slope.ok) return out;
  Complex y = first.value, dy = slope.value * T(a * b / c), here = start;
  T worst = first.kappa > slope.kappa ? first.kappa : slope.kappa;
  const Complex targets[2] = {way, z};
  const T largest = abs(a) > abs(b) ? T(abs(a)) : T(abs(b));
  for (int leg = 0; leg < 2; ++leg) {
    for (int step = 0; here != targets[leg]; ++step) {
      if (step > 4000) return out;
      const Complex rest = targets[leg] - here;
      const T to_zero = abs(here), to_one = abs(Complex(Complex(T(1)) - here));
      T reach = (to_zero < to_one ? to_zero : to_one) * radius;
      const T slow = T(8) / (T(1) + largest);
      if (slow < reach) reach = slow;
      const bool last = abs(rest) <= reach;
      const Complex h = last ? rest : Complex(rest * T(reach / abs(rest)));
      const Complex p0 = here * (Complex(T(1)) - here);
      const Complex p1 = Complex(T(1)) - here * T(2);
      const Complex q0 = Complex(c) - here * T(a + b + T(1));
      Complex d0 = y, d1 = dy, power = h;
      Complex value = y + dy * h, derivative = dy;
      T magnitudes = abs(y) + abs(dy) * abs(h);
      int small = 0, n = 0;
      for (; n < 2000 && small < 4; ++n) {
        const T k(static_cast<double>(n));
        const Complex d2 = (d0 * T((k + a) * (k + b)) - (p1 * k + q0) * d1 * T(k + T(1))) / (p0 * T((k + T(2)) * (k + T(1))));
        derivative += d2 * power * T(k + T(2));
        power *= h;
        const Complex term = d2 * power;
        value += term;
        magnitudes += abs(term);
        small = abs(term) <= eps<T>() * abs(value) ? small + 1 : 0;
        d0 = d1;
        d1 = d2;
      }
      if (small < 4 || !(abs(value) > T(0))) return out;
      if (magnitudes / abs(value) > worst) worst = magnitudes / abs(value);
      y = value;
      dy = derivative;
      here = last ? targets[leg] : Complex(here + h);
    }
  }
  out.value = y;
  out.kappa = worst;
  out.ok = true;
  return out;
}

// The steps do not see how an error grows along the path, so two different paths are compared.
template <class Complex, class Policy>
form<Complex> two_paths(const typename real_of<Complex>::type& a, const typename real_of<Complex>::type& b,
                        const typename real_of<Complex>::type& c, const Complex& z, const Policy& pol) {
  using T = typename real_of<Complex>::type;
  using std::abs;
  form<Complex> first = continuation(a, b, c, z, T(0.5), pol);
  if (!first.ok) return first;
  const form<Complex> second = continuation(a, b, c, z, T(0.375), pol);
  if (!second.ok || !(abs(first.value) > T(0))) return form<Complex>{};
  const T apart = T(T(abs(Complex(first.value - second.value))) / T(abs(first.value))) * T(T(16) / eps<T>());
  if (apart > first.kappa) first.kappa = apart;
  return first;
}

template <class Complex>
void keep(form<Complex>& best, const form<Complex>& other) {
  if (other.ok && (!best.ok || other.kappa < best.kappa)) best = other;
}

}  // namespace detail

template <class Complex, class Policy>
Complex hyp2f1(typename real_of<Complex>::type a, typename real_of<Complex>::type b, typename real_of<Complex>::type c,
               const Complex& z, const Policy& pol, typename real_of<Complex>::type* index = nullptr) {
  using T = typename real_of<Complex>::type;
  using std::abs;
  using std::exp;
  using std::sqrt;
  static const char* function = "ariadne387::hyp2f1<%1%>(a, b, c, z)";
  const T nan = std::numeric_limits<T>::quiet_NaN();
  if (detail::pole(c) || (z.imag() == T(0) && z.real() == T(1))) {
    boost::math::policies::raise_domain_error<T>(function, "c is a pole or z is 1, at c = %1%", c, pol);
    return Complex(nan, nan);
  }
  const T enough(100);
  detail::form<Complex> best;
  if (abs(z) >= T(1.1)) {
    best = detail::inverse_z(a, b, c, z, pol);
    if (!best.ok || best.kappa > enough) {
      detail::form<Complex> other = detail::inverse_z(T(c - a), T(c - b), c, z, pol);
      if (other.ok) other.value *= exp(Complex(Complex(T(c - a - b)) * detail::log_minus(Complex(T(z.real() - T(1)), z.imag()))));
      detail::keep(best, other);
    }
  } else {
    const T direct = abs(z);
    const T shifted = z.real() < T(1) || z.imag() != T(0) ? T(abs(Complex(z / (z - Complex(T(1)))))) : T(2);
    const T mirrored = abs(Complex(Complex(T(1)) - z));
    const bool on_cut = z.imag() == T(0) && z.real() > T(1);
    if (direct <= shifted && direct <= mirrored && direct <= T(0.9)) {
      best = detail::series(a, b, c, z, pol);
    } else if (!on_cut && shifted <= mirrored && shifted <= T(0.9)) {
      best = detail::pfaff(a, b, c, z, pol);
      if (!best.ok || best.kappa > enough) detail::keep(best, detail::pfaff(b, a, c, z, pol));
    } else if (mirrored <= T(0.9)) {
      best = detail::one_minus_z(a, b, c, z, pol);
    }
  }
  if ((!best.ok || best.kappa > enough) && abs(z) < T(1.1)) detail::keep(best, detail::two_paths(a, b, c, z, pol));
  const T limit = sqrt(detail::eps<T>()) / T(64);
  if (!best.ok || !(best.kappa * detail::eps<T>() <= limit)) {
    boost::math::policies::raise_evaluation_error<T>(function, "the cancellation is too large for this type, kappa = %1%",
                                                     best.ok ? best.kappa : std::numeric_limits<T>::infinity(), pol);
    return Complex(nan, nan);
  }
  if (index) *index = best.kappa;
  return best.value;
}

template <class Complex>
Complex hyp2f1(typename real_of<Complex>::type a, typename real_of<Complex>::type b, typename real_of<Complex>::type c,
               const Complex& z) {
  return hyp2f1(a, b, c, z, boost::math::policies::policy<>());
}

}}  // namespace ariadne387::generic

#endif
