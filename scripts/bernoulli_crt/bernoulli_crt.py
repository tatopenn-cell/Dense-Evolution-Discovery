"""B_{2m} for a single m by Voronoi's congruence modulo many primes and the Chinese remainder theorem, and the same number by the
tangent-number recurrence of boost/math/special_functions/detail/bernoulli_details.hpp written with exact Python integers.

Voronoi's congruence (DLMF 24.10.7): for B_{2n} = N_{2n} / D_{2n} in lowest terms, M >= 2 and b prime to M,
    (b^{2n} - 1) N_{2n} = 2n b^{2n-1} D_{2n} sum_{k=1}^{M-1} k^{2n-1} floor(k b / M)   (mod M).
The denominator D_{2n} is the product of the primes p with (p - 1) | 2n (Von Staudt-Clausen, DLMF 24.10.1). Taking M = p a prime above
2n + 1, p does not divide D_{2n} and the congruence gives B_{2n} mod p. The multimodular scheme with the Chinese remainder theorem is
that of D. Harvey, Math. Comp. 79 (2010), 2361-2370, arXiv:0807.1347; this file is the plain version of it with no fast transform.
"""
import math


def is_prime(n):
    if n < 2:
        return False
    for d in range(2, math.isqrt(n) + 1):
        if n % d == 0:
            return False
    return True


def get_primes_above(start, count):
    res, cur = [], start
    while len(res) < count:
        if is_prime(cur):
            res.append(cur)
        cur += 1
    return res


def von_staudt_clausen_den(two_m):
    den = 1
    for d in range(1, two_m + 1):
        if two_m % d == 0 and is_prime(d + 1):
            den *= d + 1
    return den


def bernoulli_mod_p_voronoi(two_m, p):
    a = 2
    while pow(a, two_m, p) == 1:
        a += 1
        if a >= p:
            return None
    exp_red = (two_m - 1) % (p - 1)
    acc = 0
    for k in range(1, p):
        q = (a * k) // p
        if q:
            acc = (acc + pow(k, exp_red, p) * q) % p
    lhs_factor = (pow(a, two_m, p) - 1) % p
    inv_lhs = pow(lhs_factor, -1, p)
    a_pow = pow(a, exp_red, p)
    return (two_m % p) * a_pow % p * acc % p * inv_lhs % p


def bernoulli_crt_exact(m):
    """Returns (N, D, number of primes) with B_{2m} = N / D in lowest terms."""
    two_m = 2 * m
    D = von_staudt_clausen_den(two_m)
    log2_num = (math.lgamma(two_m + 1) - two_m * math.log(2.0 * math.pi) + math.log(D) + 2.0) / math.log(2.0)
    bits_needed = int(log2_num) + 64
    primes = get_primes_above(two_m + 5, 10)
    while math.prod(primes).bit_length() < bits_needed:
        primes.extend(get_primes_above(primes[-1] + 1, 20))
    M_prod = math.prod(primes)
    num_mod = 0
    for p in primes:
        b_mod = bernoulli_mod_p_voronoi(two_m, p)
        n_mod = (b_mod * (D % p)) % p
        m_i = M_prod // p
        inv_i = pow(m_i, -1, p)
        num_mod = (num_mod + n_mod * m_i * inv_i) % M_prod
    N = (num_mod - M_prod) if (m % 2 == 0) else num_mod
    return N, D, len(primes)


def bernoulli_tangent_exact(m):
    """Returns (N, D) with B_{2m} = N / D in lowest terms, from the tangent numbers T_m by the recurrence of Boost.Math, in exact integers:
    B_{2m} = (-1)^(m-1) 2m T_m / (2^{2m} (2^{2m} - 1))."""
    intermediates = [0] * (m + 1)
    intermediates[1] = 1
    for i in range(2, m + 1):
        intermediates[1] *= i - 1
        for j in range(2, i + 1):
            intermediates[j] = intermediates[j] * (i - j) + intermediates[j - 1] * (i - j + 2)
    T_m = intermediates[m]
    num = (2 * m) * T_m * (1 if m % 2 == 1 else -1)
    den = (1 << (2 * m)) * ((1 << (2 * m)) - 1)
    g = math.gcd(abs(num), den)
    return num // g, den // g
