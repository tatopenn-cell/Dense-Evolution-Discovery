// Copyright Salvatore Pennacchio 2026.
// Use, modification and distribution are subject to the
// Boost Software License, Version 1.0. (See accompanying file
// LICENSE_1_0.txt or copy at http://boost.org)
//
// One Bernoulli number B_2m, with no table and no cache. C++17, no dependency.
//
//   bernoulli_single::exact(m)      the fraction, as two decimal strings.
//   bernoulli_single::value<T>(m)   the value in the floating-point type T.
//
// exact: the denominator from von Staudt-Clausen, the numerator from Voronoi's
// congruence modulo primes above 2m + 1 and the Chinese remainder theorem.
//
// value: B_2m = (-1)^(m+1) 2 (2m)! / (2 pi)^(2m) zeta(2m). The product has 2m
// factors, so a few of the last digits of T are lost as m grows. If the value
// is too large for T the result is what T gives on overflow.

#ifndef BERNOULLI_SINGLE_HPP
#define BERNOULLI_SINGLE_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

namespace bernoulli_single {

struct fraction
{
   std::string numerator;
   std::string denominator;
};

namespace detail {

using u32 = std::uint32_t;
using u64 = std::uint64_t;
using big = std::vector<u32>;

inline void mul_add(big& x, u32 mul, u32 add)
{
   u64 carry = add;
   for (u32& limb : x)
   {
      const u64 cur = static_cast<u64>(limb) * mul + carry;
      limb = static_cast<u32>(cur);
      carry = cur >> 32;
   }
   if (carry)
      x.push_back(static_cast<u32>(carry));
}

inline u32 mod(const big& x, u32 p)
{
   u64 rem = 0;
   for (std::size_t i = x.size(); i > 0; --i)
      rem = ((rem << 32) | x[i - 1]) % p;
   return static_cast<u32>(rem);
}

inline void add_scaled(big& x, const big& y, u32 k)
{
   if (x.size() < y.size())
      x.resize(y.size(), 0);
   u64 carry = 0;
   for (std::size_t i = 0; i < x.size(); ++i)
   {
      const u64 yi = i < y.size() ? y[i] : 0;
      const u64 cur = yi * k + x[i] + carry;
      x[i] = static_cast<u32>(cur);
      carry = cur >> 32;
   }
   if (carry)
      x.push_back(static_cast<u32>(carry));
}

inline std::string decimal(big x)
{
   std::string s;
   while (!x.empty())
   {
      u64 rem = 0;
      for (std::size_t i = x.size(); i > 0; --i)
      {
         const u64 cur = (rem << 32) | x[i - 1];
         x[i - 1] = static_cast<u32>(cur / 1000000000u);
         rem = cur % 1000000000u;
      }
      while (!x.empty() && x.back() == 0)
         x.pop_back();
      std::string chunk = std::to_string(rem);
      if (!x.empty())
         chunk.insert(0, 9 - chunk.size(), '0');
      s.insert(0, chunk);
   }
   return s.empty() ? "0" : s;
}

inline u32 pow_mod(u64 b, u64 e, u32 p)
{
   u64 r = 1;
   for (b %= p; e; e >>= 1, b = b * b % p)
      if (e & 1)
         r = r * b % p;
   return static_cast<u32>(r);
}

inline bool is_prime(u64 n)
{
   if (n < 4)
      return n > 1;
   if (n % 2 == 0)
      return false;
   for (u64 d = 3; d * d <= n; d += 2)
      if (n % d == 0)
         return false;
   return true;
}

inline u32 primitive_root(u32 p)
{
   std::vector<u32> factors;
   u32 x = p - 1;
   for (u32 d = 2; d <= x / d; ++d)
      if (x % d == 0)
      {
         factors.push_back(d);
         while (x % d == 0)
            x /= d;
      }
   if (x > 1)
      factors.push_back(x);
   u32 g = 2;
   while (std::any_of(factors.begin(), factors.end(), [&](u32 q) { return pow_mod(g, (p - 1) / q, p) == 1; }))
      ++g;
   return g;
}

inline std::vector<u32> denominator_primes(u64 m)
{
   std::vector<u32> out;
   for (u64 d = 1; d * d <= 2 * m; ++d)
      if (2 * m % d == 0)
      {
         if (is_prime(d + 1))
            out.push_back(static_cast<u32>(d + 1));
         if (d * d != 2 * m && is_prime(2 * m / d + 1))
            out.push_back(static_cast<u32>(2 * m / d + 1));
      }
   return out;
}

// |B_2m| D modulo p. The sum of k^(2m-1) floor(k b / p) is taken in the order
// k = g^i, so that each term costs two multiplications instead of a power.
inline u32 residue(u64 m, u32 p, const std::vector<u32>& den)
{
   u32 b = 2;
   while (pow_mod(b, 2 * m, p) == 1)
      ++b;
   const u64 g = primitive_root(p);
   const u64 ratio = pow_mod(g, 2 * m - 1, p);
   u64 k = 1, power = 1, sum = 0;
   for (u32 i = 1; i < p; ++i)
   {
      sum = (sum + power * (k * b / p)) % p;
      k = k * g % p;
      power = power * ratio % p;
   }
   u64 r = 2 * m % p * pow_mod(b, 2 * m - 1, p) % p;
   for (u32 q : den)
      r = r * q % p;
   r = r * sum % p;
   r = r * pow_mod((pow_mod(b, 2 * m, p) + p - 1) % p, p - 2, p) % p;
   return static_cast<u32>((m % 2 == 0 && r) ? p - r : r);
}

} // namespace detail

inline fraction exact(std::uint64_t m, unsigned threads = 1)
{
   using namespace detail;
   if (m == 0)
      return { "1", "1" };
   const std::vector<u32> den = denominator_primes(m);
   big d { 1 };
   double log2_den = 0;
   for (u32 q : den)
   {
      mul_add(d, q, 0);
      log2_den += std::log2(static_cast<double>(q));
   }
   const double n = 2.0 * static_cast<double>(m);
   const double needed = (std::lgamma(n + 1) - n * std::log(2 * 3.14159265358979323846) + 2) / std::log(2.0) + log2_den + 64;
   std::vector<u32> primes;
   double bits = 0;
   for (u64 p = 2 * m + 3; bits < needed; p += 2)
      if (is_prime(p))
      {
         primes.push_back(static_cast<u32>(p));
         bits += std::log2(static_cast<double>(p));
      }
   std::vector<u32> res(primes.size());
   const std::size_t step = threads > 1 ? threads : 1;
   const auto work = [&](std::size_t first) {
      for (std::size_t i = first; i < primes.size(); i += step)
         res[i] = residue(m, primes[i], den);
   };
   std::vector<std::thread> pool;
   for (std::size_t t = 1; t < step; ++t)
      pool.emplace_back(work, t);
   work(0);
   for (std::thread& t : pool)
      t.join();

   big num, product { 1 };
   for (std::size_t i = 0; i < primes.size(); ++i)
   {
      const u32 p = primes[i];
      const u64 diff = (static_cast<u64>(res[i]) + p - mod(num, p)) % p;
      add_scaled(num, product, static_cast<u32>(diff * pow_mod(mod(product, p), p - 2, p) % p));
      mul_add(product, p, 0);
   }
   return { (m % 2 == 0 ? "-" : "") + decimal(num), decimal(d) };
}

template <class T>
T value(std::uint64_t m)
{
   using std::acos;
   using std::pow;
   if (m == 0)
      return T(1);
   if (m < 32)
   {
      const fraction f = exact(m);
      T num(0), den(0);
      for (char c : f.numerator)
         if (c != '-')
            num = num * 10 + (c - '0');
      for (char c : f.denominator)
         den = den * 10 + (c - '0');
      const T q = num / den;
      return f.numerator[0] == '-' ? T(-q) : q;
   }
   const int n = static_cast<int>(2 * m);
   T zeta(1);
   for (int k = 2;; ++k)
   {
      const T next = zeta + pow(T(1) / k, n);
      if (next == zeta)
         break;
      zeta = next;
   }
   const T two_pi = 2 * acos(T(-1));
   T r = 2 * zeta;
   for (int k = 1; k <= n; ++k)
      r *= k / two_pi;
   return m % 2 == 0 ? T(-r) : r;
}

} // namespace bernoulli_single

#endif
