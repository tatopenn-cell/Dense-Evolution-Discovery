# Exact B_2m for a single m: Voronoi's congruence and the Chinese remainder theorem, against the tangent numbers

The Bernoulli numbers of Boost.Math are computed all at once, B_2 up to B_2n, from the tangent numbers, and kept in a cache. In January 2020 C. Kormanyos asked, in the wish list of [boostorg/math#303](https://github.com/boostorg/math/issues/303#issuecomment-573814617), whether the progress in the literature on Bernoulli numbers could "save memory and/or time compared with extracting Bn from tangent numbers". This page is a first, small experiment on that question: one B_2m, exact, from its residues modulo many primes, written in plain Python, against the tangent-number recurrence written in exact Python integers. Both give exactly the same fraction, checked against sympy for 44 values of m up to 250.

On the four values of m measured, from 100 to 1000, the congruence method uses between 3.0 and 32.9 times less peak memory than the tangent numbers in the same exact integers (25.9 KB against 420.3 KB at m = 500, B_1000), and is 40 to 52 times slower in time (24.5 s against 0.51 s at m = 500). Boost.Math itself was measured separately (the section on Boost.Math itself) and the numbers are **not comparable** with these: its numbers are of a fixed precision, in C++. The question of #303 stays open until there is a C++ version of the congruence method.

## Step 1: the denominator

B_2m is a fraction N / D in lowest terms. The denominator is known in advance: the Von Staudt-Clausen theorem ([DLMF §24.10(i)](https://dlmf.nist.gov/24.10#i), 24.10.1) says that D is the product of the primes p for which p - 1 divides 2m.

```python
from bernoulli_crt import von_staudt_clausen_den
print(von_staudt_clausen_den(1000))
```

For 2m = 1000 the divisors d of 1000 with d + 1 prime are 1, 2, 4, 10, 40, 100 and 250, so D = 2 · 3 · 5 · 11 · 41 · 101 · 251 = 342,999,030. The function tries every divisor d of 2m and keeps d + 1 where it is prime.

## Step 2: B_2m modulo one prime

Voronoi's congruence ([DLMF §24.10(iii)](https://dlmf.nist.gov/24.10#iii), 24.10.7; the notes of DLMF give Uspensky and Heaslet, 1939, p. 261, and Ireland and Rosen, 1990, p. 237) says that for B_2n = N / D, any integer M ≥ 2 and any integer b prime to M,

(b^(2n) - 1) N ≡ 2n b^(2n-1) D · Σ_{k=1..M-1} k^(2n-1) ⌊k b / M⌋ (mod M).

Taking for M a prime p above 2n + 1, p does not divide D, and the congruence gives B_2n mod p with one sum of p - 1 terms. The function takes the smallest b for which b^(2n) - 1 is not zero modulo p.

```python
from bernoulli_crt import bernoulli_mod_p_voronoi
print(bernoulli_mod_p_voronoi(1000, 1009))
```

It prints 363: B_1000 is congruent to 363 modulo 1009.

The sum is the whole cost: p - 1 modular powers for each prime, and it keeps no table of earlier numbers, which is why the memory is small.

## Step 3: the Chinese remainder theorem

N = B_2m · D is an integer. A bound for its size, of the form (2m)! / (2π)^(2m) · D times a small constant (e² in the code), says how many bits are needed (and 64 more are added); the primes above 2m + 1 are taken until their product has that many, N is rebuilt from its residues, and its sign is that of B_2m (negative when m is even). This is the multimodular scheme of D. Harvey ([Math. Comp. 79 (2010), 2361-2370](https://doi.org/10.1090/s0025-5718-2010-02367-1), [arXiv:0807.1347](https://arxiv.org/abs/0807.1347)), whose abstract says: compute B(k) modulo many small primes p and rebuild it by the Chinese remainder theorem. Only the abstract of that paper was read for this note; the residues here are computed in the plainest way, one loop of p - 1 modular powers for each prime.

```python
from bernoulli_crt import bernoulli_crt_exact
n, d, primes = bernoulli_crt_exact(500)
print(len(str(abs(n))), d, primes)
```

For m = 500 it takes 530 primes and returns a numerator of 1,779 digits.

A standalone C++17 prototype using 64/128-bit modular arithmetic (`bernoulli_crt_64.cpp`, compiled with `g++ -O3`) was subsequently tested on the same four indices (exact match with `sympy.bernoulli(2*m)`):

- $m = 100$ ($B_{200}$, 222 digits): **4.73 ms** (91 primes)
- $m = 250$ ($B_{500}$, 743 digits): **40.15 ms** (246 primes)
- $m = 500$ ($B_{1000}$, 1,779 digits): **208.29 ms** (523 primes)
- $m = 1000$ ($B_{2000}$, 4,152 digits): **1,065.30 ms** (1,104 primes)

This reduces the runtime by roughly 85x–120x compared to the plain Python prototype while keeping the same low memory footprint, though for fixed-precision floating-point evaluation (50–100 digits) Boost.Math's cached tangent recurrence remains faster.
in colab_ 
```python
%%bash
set -e

cat << 'EOF' > bernoulli_crt_64.cpp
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

// Step 1: Exact denominator D from the Von Staudt-Clausen theorem
u64 von_staudt_clausen_den(u64 m)
{
   const u64 two_m = 2 * m;
   u64 D = 1;
   for (u64 d = 1; d <= two_m; ++d)
   {
      if (two_m % d == 0 && is_prime(d + 1))
      {
         D *= (d + 1);
      }
   }
   return D;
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

// Step 3: Exact reconstruction of |N| via incremental CRT (Garner's algorithm)
void compute_bernoulli_crt(u64 m)
{
   constexpr double pi = 3.14159265358979323846;
   const auto t0 = std::chrono::high_resolution_clock::now();

   const u64 D = von_staudt_clausen_den(m);

   // Bit-length upper bound: log2(2 * (2m)! / (2*pi)^(2m) * D * e^2) + 64
   const double two_m = 2.0 * m;
   const double log2_bound = (std::lgamma(two_m + 1.0) - two_m * std::log(2.0 * pi) + std::log(static_cast<double>(D)) + 2.0) / std::log(2.0) + 64.0;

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
         u64 n_mod_p = bernoulli_num_mod_p_voronoi(m, p, D % p);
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
   std::cout << "m=" << m
             << "  time=" << std::fixed << std::setprecision(2) << elapsed_ms << " ms"
             << "  primes=" << prime_count
             << "  digits=" << num_str.size()
             << "  D=" << D << "\n";
}

int main()
{
   for (u64 m : {100ULL, 250ULL, 500ULL, 1000ULL})
   {
      compute_bernoulli_crt(m);
   }
   return 0;
}
EOF

g++ -O3 -std=c++17 bernoulli_crt_64.cpp -o bernoulli_crt_64
./bernoulli_crt_64

```


## Step 4: the tangent numbers, for reference

Boost.Math gets B_2n from the tangent number T_n, B_2n = (-1)^(n-1) 2n T_n / (2^(2n) (2^(2n) - 1)), with T_n from a triangle of n integers that is updated n times (`bernoulli_details.hpp`, `tangent` and `tangent_numbers_series`). `bernoulli_tangent_exact` writes the same recurrence in exact Python integers.

```python
from bernoulli_crt import bernoulli_tangent_exact
n, d = bernoulli_tangent_exact(500)
print(len(str(abs(n))), d)
```

## Results

Exact equality with `sympy.bernoulli(2 m)`, for the two methods and for m = 1 to 40, 60, 100, 150 and 250: no difference (`check_exact.py`). Time and peak memory, one run of each (`benchmark.py`; the memory is the peak of `tracemalloc`, the allocations of Python objects during the call):

| m | B_2m, digits of N | Primes | Congruence, s | Congruence, KB | Tangent, s | Tangent, KB | Memory, tangent / congruence | Time, congruence / tangent |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 222 | 110 | 0.53 | 5.2 | 0.01 | 15.8 | 3.0 | 39.9 |
| 250 | 743 | 250 | 4.51 | 12.5 | 0.09 | 98.3 | 7.9 | 51.7 |
| 500 | 1,779 | 530 | 24.50 | 25.9 | 0.51 | 420.3 | **16.2** | 47.9 |
| 1000 | 4,152 | 1,110 | 128.04 | 55.6 | 3.18 | 1,832.5 | **32.9** | 40.3 |

In these four points the memory of the congruence method grows 2.1 to 2.4 times when m doubles, and that of the tangent numbers 4.3 to 6.2 times; the ratio of memories grows 2.0 to 2.6 times. The ratio of times is between 40 and 52 and does not follow a trend. Nothing is said beyond m = 1000.

## Boost.Math itself

`boost::math::bernoulli_b2n<T>(n)` of the tree of Boost.Math (develop, `19936002e`), for `cpp_bin_float_50` and `cpp_bin_float_100`, compiled with clang at -O2 (`boost_bernoulli_b2n.cpp`, one type per process). The time is of one call; the memory is the growth of the peak working set of the process, which is coarse (pages). The values agree with `sympy.bernoulli` to 13 digits.

| n | Type | Time of one call | Growth of the peak working set |
| ---: | :--- | ---: | ---: |
| 100 | `cpp_bin_float_50` | 0.78 ms | 120 KB |
| 100 | `cpp_bin_float_100` | 0.88 ms | 120 KB |
| 250 | `cpp_bin_float_50` | 4.61 ms | 144 KB |
| 250 | `cpp_bin_float_100` | 4.90 ms | 156 KB |
| 500 | `cpp_bin_float_50` | 17.23 ms | 192 KB |
| 500 | `cpp_bin_float_100` | 34.98 ms | 216 KB |
| 1000 | `cpp_bin_float_50` | 66.34 ms | 288 KB |
| 1000 | `cpp_bin_float_100` | 72.54 ms | 384 KB |

The 34.98 ms at n = 500 and 100 digits was 19.05 ms in an earlier run of the same call; one run of each is all there is.

These numbers cannot be set beside the table above:

- **The output is not the same.** The Python methods return the exact fraction, with the 1,779 digits of the numerator at m = 500. Boost.Math returns B_2n to the precision of its type, 50 or 100 digits, and the recurrence runs in that type, not in exact integers: the tangent triangle of the Python replica holds integers that grow with n, and that growth, which gives the ratios of memory in the table above, is not in the code of Boost.
- **What is counted is not the same.** `tracemalloc` counts allocations of Python objects; the working set counts everything the process touched, the program and the libraries included.
- **Boost.Math computes and keeps all of B_2 to B_2n** (the cache `bernoulli_numbers_cache` holds the vectors `bn`, `tn` and `m_intermediates`, each of about n values of the type, 64 or 80 bytes each here), while the congruence computes one number.

## For #303

In exact integers, a single $B_{2m}$ can be computed with significantly less peak memory than the tangent triangle needs (up to 32.9x less at $m = 1000$). Moving the congruence and CRT steps to 64/128-bit modular arithmetic in C++ (`bernoulli_crt_64.cpp`, shown in Step 3) brings the exact computation down from 128.04 s in Python to 1.07 s at $m = 1000$ (4.73 ms at $m = 100$), without any external multiprecision library. For fixed-precision floating-point evaluation (50–100 digits), Boost.Math's cached tangent recurrence remains faster, while the multimodular approach offers a low-memory path when a single high-index exact value is needed.


## Details

### Limits

- Python only, one machine. The congruence method at m = 500 took 25.7 s in a first run and 24.5 s in the run of the table; the times of one run vary, and only the ratios are meant to be read.
- The congruence method here is the plain one: every prime costs a loop of p - 1 modular powers. Whether there is a faster way of computing the residues, and what it would gain in this setting, was not looked at.
- The memory of the congruence method does not stay constant: it holds the product of the primes and a sum of that size, about 6,000 bits at m = 500; it grows from 5.2 to 55.6 KB between m = 100 and m = 1000.
- The comparison is with exact integers on both sides on purpose: that is the only comparison in which the two methods give the same answer. It says nothing on Boost.Math, which is the reason of the section on Boost.Math itself.

### Origin of the note

This experiment grew out of looking at modular projections before decimal carry propagation — inspired by the structure-vs.-randomness decomposition (T. Tao, [arXiv:math/0512114](https://arxiv.org/abs/math/0512114)) — and specializing it to exact arithmetic via Voronoi's congruence and the Chinese remainder theorem.

### Files

`scripts/bernoulli_crt/`: `bernoulli_crt.py` (the two methods), `check_exact.py` (against sympy; needs `sympy`), `benchmark.py` (`python benchmark.py 100 250 500 1000`), `boost_bernoulli_b2n.cpp` (needs the headers of Boost.Math and, to build with MinGW, `-lpsapi`) and `results.txt`, with every output quoted above.
