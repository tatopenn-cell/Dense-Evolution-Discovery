// Copyright Salvatore Pennacchio 2026.
// Use, modification and distribution are subject to the
// Boost Software License, Version 1.0. (See accompanying file
// LICENSE_1_0.txt or copy at http://boost.org)

// Exact single Bernoulli number B_{2m} = N / D via Von Staudt-Clausen,
// Voronoi's congruence modulo primes p > 2m + 1, and incremental Chinese
// Remainder Theorem (Garner's algorithm) in 64/128-bit hardware arithmetic.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

using u64 = uint64_t;
using u128 = __uint128_t;

inline u64 mul_mod(u64 a, u64 b, u64 m)
{
   return static_cast<u64>((static_cast<u128>(a) * b) % m);
}

u64 pow_mod(u64 base, u64 exp, u64 mod)
{
   u64 res = 1;
   base %= mod;
   while (exp > 0)
   {
      if (exp & 1)
         res = mul_mod(res, base, mod);
      base = mul_mod(base, base, mod);
      exp >>= 1;
   }
   return res;
}

u64 inv_mod(u64 a, u64 p)
{
   return pow_mod(a, p - 2, p); // p is prime
}

bool is_prime(u64 n)
{
   if (n < 2)
      return false;
   if (n % 2 == 0)
      return n == 2;
   for (u64 d = 3; d * d <= n; d += 2)
   {
      if (n % d == 0)
         return false;
   }
   return true;
}

// Step 2: Signed numerator N mod p via Voronoi's congruence
// (b^(2m) - 1) N = 2m * b^(2m - 1) * D * sum_{k=1}^{p-1} k^(2m - 1) floor(k * b / p) (mod p)
u64 bernoulli_num_mod_p_voronoi(u64 m, u64 p, u64 D_mod_p)
{
   const u64 two_m = 2 * m;
   const u64 exp = two_m - 1;

   // Smallest b >= 2 coprime to p such that b^(2m) != 1 (mod p)
   u64 b = 2;
   u64 b_2m_minus_1 = 0;
   while (true)
   {
      if (b % p != 0)
      {
         const u64 b2m = pow_mod(b, two_m, p);
         if (b2m != 1)
         {
            b_2m_minus_1 = (b2m > 1) ? (b2m - 1) : (p - 1);
            break;
         }
      }
      ++b;
   }

   u64 sum = 0;
   for (u64 k = 1; k < p; ++k)
   {
      const u64 q = (k * b) / p;
      if (q > 0)
      {
         const u64 kp = pow_mod(k, exp, p);
         sum = (sum + mul_mod(kp, q % p, p)) % p;
      }
   }

   const u64 b_2m_1 = pow_mod(b, exp, p);
   u64 rhs = mul_mod(two_m % p, b_2m_1, p);
   rhs = mul_mod(rhs, D_mod_p, p);
   rhs = mul_mod(rhs, sum, p);

   return mul_mod(rhs, inv_mod(b_2m_minus_1, p), p);
}

// Minimal little-endian base-2^64 big integer for the final CRT reconstruction
struct BigInt
{
   std::vector<u64> d;
   explicit BigInt(u64 v = 0)
   {
      if (v)
         d.push_back(v);
   }

   void mul_add(u64 mul, u64 add)
   {
      u128 carry = add;
      for (size_t i = 0; i < d.size(); ++i)
      {
         const u128 cur = static_cast<u128>(d[i]) * mul + carry;
         d[i] = static_cast<u64>(cur);
         carry = cur >> 64;
      }
      if (carry > 0)
         d.push_back(static_cast<u64>(carry));
   }

   u64 mod_u64(u64 m) const
   {
      u128 rem = 0;
      for (size_t i = d.size(); i > 0; --i)
      {
         rem = ((rem << 64) | d[i - 1]) % m;
      }
      return static_cast<u64>(rem);
   }

   std::string to_dec() const
   {
      if (d.empty())
         return "0";
      BigInt tmp = *this;
      std::string s;
      while (!tmp.d.empty())
      {
         u128 rem = 0;
         for (size_t i = tmp.d.size(); i > 0; --i)
         {
            const u128 cur = (rem << 64) | tmp.d[i - 1];
            tmp.d[i - 1] = static_cast<u64>(cur / 1000000000ULL);
            rem = cur % 1000000000ULL;
         }
         while (!tmp.d.empty() && tmp.d.back() == 0)
            tmp.d.pop_back();
         std::string chunk = std::to_string(static_cast<u64>(rem));
         if (!tmp.d.empty())
            chunk = std::string(9 - chunk.size(), '0') + chunk;
         s = chunk + s;
      }
      return s;
   }
};

// Step 1: Exact denominator D from the Von Staudt-Clausen theorem.
// D does not fit 64 bits from m = 270, so it is kept as a big integer.
BigInt von_staudt_clausen_den(u64 m, double& log2_den)
{
   const u64 two_m = 2 * m;
   BigInt D(1);
   log2_den = 0;
   for (u64 d = 1; d <= two_m; ++d)
   {
      if (two_m % d == 0 && is_prime(d + 1))
      {
         D.mul_add(d + 1, 0);
         log2_den += std::log2(static_cast<double>(d + 1));
      }
   }
   return D;
}

// Step 3: Exact reconstruction of |N| via incremental CRT (Garner's algorithm)
void compute_bernoulli_crt(u64 m, bool print_number = false)
{
   constexpr double pi = 3.14159265358979323846;
   const auto t0 = std::chrono::high_resolution_clock::now();

   double log2_den = 0;
   const BigInt D = von_staudt_clausen_den(m, log2_den);

   // Bit-length upper bound: log2(2 * (2m)! / (2*pi)^(2m) * D * e^2) + 64
   const double two_m = 2.0 * m;
   const double log2_bound = (std::lgamma(two_m + 1.0) - two_m * std::log(2.0 * pi) + 2.0) / std::log(2.0) + log2_den + 64.0;

   BigInt N_acc(0);
   BigInt M_prod(1);
   double acc_bits = 0.0;
   u64 p = 2 * m + 2;
   if (p % 2 == 0)
      ++p;
   size_t prime_count = 0;

   while (acc_bits < log2_bound)
   {
      if (is_prime(p))
      {
         u64 n_mod_p = bernoulli_num_mod_p_voronoi(m, p, D.mod_u64(p));
         // B_{2m} < 0 for even m >= 2, so |N| = -N (mod p)
         if (m % 2 == 0 && n_mod_p != 0)
            n_mod_p = p - n_mod_p;

         const u64 cur_mod = N_acc.mod_u64(p);
         const u64 diff = (n_mod_p >= cur_mod) ? (n_mod_p - cur_mod) : (p - cur_mod + n_mod_p);
         const u64 m_inv = inv_mod(M_prod.mod_u64(p), p);
         const u64 k_step = mul_mod(diff, m_inv, p);

         u128 carry = 0;
         const size_t max_sz = (std::max)(N_acc.d.size(), M_prod.d.size());
         N_acc.d.resize(max_sz, 0);
         for (size_t i = 0; i < max_sz; ++i)
         {
            const u128 mp_val = (i < M_prod.d.size()) ? M_prod.d[i] : 0;
            const u128 cur = static_cast<u128>(N_acc.d[i]) + mp_val * k_step + carry;
            N_acc.d[i] = static_cast<u64>(cur);
            carry = cur >> 64;
         }
         if (carry > 0)
            N_acc.d.push_back(static_cast<u64>(carry));

         M_prod.mul_add(p, 0);
         acc_bits += std::log2(static_cast<double>(p));
         ++prime_count;
      }
      p += 2;
   }

   const auto t1 = std::chrono::high_resolution_clock::now();
   const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

   const std::string num_str = N_acc.to_dec();
   if (print_number)
   {
      std::cout << "RESULT " << m << " " << num_str << " " << D.to_dec() << "\n";
      return;
   }
   std::cout << "m=" << m
             << "  time=" << std::fixed << std::setprecision(2) << elapsed_ms << " ms"
             << "  primes=" << prime_count
             << "  digits=" << num_str.size()
             << "  D=" << D.to_dec() << "\n";
}

// Peak resident memory of the process so far, in KB (the peak is cumulative: one value of m per process).
static size_t peak_kb()
{
#ifdef _WIN32
   PROCESS_MEMORY_COUNTERS c;
   GetProcessMemoryInfo(GetCurrentProcess(), &c, sizeof(c));
   return c.PeakWorkingSetSize / 1024;
#else
   rusage r;
   getrusage(RUSAGE_SELF, &r);
   return static_cast<size_t>(r.ru_maxrss);
#endif
}

// bernoulli_crt_64              the four timings of the note (m = 100, 250, 500, 1000)
// bernoulli_crt_64 --print m..  prints "RESULT m |N| D" for each m (|N| and D exact; B_2m = sign * N / D), to compare with sympy
// bernoulli_crt_64 --mem m      one m: the time, and the growth of the peak working set of the process
int main(int argc, char** argv)
{
   if (argc > 2 && std::string(argv[1]) == "--print")
   {
      for (int i = 2; i < argc; ++i)
         compute_bernoulli_crt(std::stoull(argv[i]), true);
      return 0;
   }
   if (argc > 2 && std::string(argv[1]) == "--mem")
   {
      const size_t p0 = peak_kb();
      compute_bernoulli_crt(std::stoull(argv[2]));
      std::cout << "peak working set grew by " << peak_kb() - p0 << " KB\n";
      return 0;
   }
   for (u64 m : {100ULL, 250ULL, 500ULL, 1000ULL})
   {
      compute_bernoulli_crt(m);
   }
   return 0;
}
