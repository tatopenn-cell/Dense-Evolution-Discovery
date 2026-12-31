// Copyright Salvatore Pennacchio 2026.
// Use, modification and distribution are subject to the
// Boost Software License, Version 1.0. (See accompanying file
// LICENSE_1_0.txt or copy at http://boost.org)

#ifndef BOOST_MATH_SPECIAL_MODIFIED_CLENSHAW_HPP
#define BOOST_MATH_SPECIAL_MODIFIED_CLENSHAW_HPP

#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>

namespace boost { namespace math {

namespace detail {
template <typename T>
inline double scalar_abs(const T& x) {
    using std::abs;
    return static_cast<double>(abs(x));
}
// x * 2^e, in steps that fit every floating type, for real, complex and multiprecision T
template <typename T>
inline T scale_pow2(T x, long long e) {
    while (e > 100) { x *= T(std::ldexp(1.0, 100)); e -= 100; }
    while (e < -100) { x *= T(std::ldexp(1.0, -100)); e += 100; }
    return x * T(std::ldexp(1.0, static_cast<int>(e)));
}

template <typename T>
inline int binary_exponent(const T& x) {
    int e = 0;
    std::frexp(scalar_abs(x), &e);
    return e;
}
// The backward recurrence with the state kept near 1 and its power of two in an integer: b_1, b_2 and c_0, all divided
// by 2^exponent.
template <typename T>
struct scaled_state { T b1, b2, c0; long long exponent; };

template <typename T, typename RandomAccessContainer, typename AlphaFn, typename BetaFn>
scaled_state<T> scaled_backward(const RandomAccessContainer& c, AlphaFn& alpha, BetaFn& beta) {
    const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(c.size()) - 1;
    T b1(0), b2(0);
    long long exponent = 0;
    // c[k] / 2^exponent; a coefficient much larger than the state raises the exponent first
    const auto scaled_coefficient = [&](const T& ck) {
        if (scalar_abs(ck) == 0.0) return T(0);
        const long long excess = binary_exponent(ck) - exponent;
        if (excess > 16) {
            b1 = scale_pow2(b1, -excess);
            b2 = scale_pow2(b2, -excess);
            exponent += excess;
        }
        return scale_pow2(ck, -exponent);
    };
    for (std::ptrdiff_t k = n; k >= 1; --k) {
        const int ik = static_cast<int>(k);
        const T ck = scaled_coefficient(static_cast<T>(c[k]));
        const T b0 = ck + alpha(ik) * b1 + beta(ik + 1) * b2;
        b2 = b1;
        b1 = b0;
        const double mag = scalar_abs(b1);
        if (mag > 65536.0 || (mag > 0.0 && mag < (1.0 / 65536.0))) {
            const int shift = binary_exponent(b1);
            b1 = scale_pow2(b1, -shift);
            b2 = scale_pow2(b2, -shift);
            exponent += shift;
        }
    }
    const T c0 = scaled_coefficient(static_cast<T>(c[0]));
    return {b1, b2, c0, exponent};
}
template <typename T>
struct real_of { typedef T type; };
template <typename U>
struct real_of<std::complex<U>> { typedef U type; };

// Where the backward recurrence of a minimal solution has to start: the recurrence is run forward from n until the
// dominant solution has grown by more than the precision of T. Returns -1 if it does not within max_steps.
template <typename T, typename AlphaFn, typename BetaFn>
int minimal_start(int n, AlphaFn& alpha, BetaFn& beta, int max_steps = 1000000) {
    const int needed = std::numeric_limits<typename real_of<T>::type>::digits + 8;
    T y0(0), y1(1);
    long long exponent = 0;
    for (int k = n + 1; k <= n + max_steps; ++k) {
        const T y2 = alpha(k) * y1 + beta(k) * y0;
        y0 = y1;
        y1 = y2;
        const int e = binary_exponent(y1);
        if (e > 16 || e < -16) {
            y0 = scale_pow2(y0, -e);
            y1 = scale_pow2(y1, -e);
            exponent += e;
        }
        if (exponent > needed) return k + 1;
    }
    return -1;
}
} // namespace detail

// Universal Modified Clenshaw recurrence for P_{k+1} = alpha(k)*P_k + beta(k)*P_{k-1}
// Combines:
//  1) Reinsch/Abel +1 difference splitting near alpha_k + beta_{k+1} ~ +1
//  2) Reinsch/Abel -1 sum splitting near alpha_k - beta_{k+1} ~ -1
//  3) Co-rotating dynamic renormalization (structure/residual splitting)
//     preventing overflow/underflow and mantissa loss on variable-growth recurrences.
template <typename T, typename RandomAccessContainer, typename AlphaFn, typename BetaFn>
T modified_clenshaw(const RandomAccessContainer& c, AlphaFn alpha, BetaFn beta, T p0, T p1) {
    const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(c.size()) - 1;
    if (n < 0) return T(0);
    if (n == 0) return static_cast<T>(c[0]) * p0;

    const T a_mid = alpha(static_cast<int>(n / 2 + 1));
    const T b_mid = beta(static_cast<int>(n / 2 + 2));
    const double near_pos1 = detail::scalar_abs(a_mid + b_mid - T(1));
    const double near_neg1 = detail::scalar_abs(a_mid - b_mid + T(1));

    // Regime A: Boundary alpha_k + beta_{k+1} ~ +1 (e.g., x -> +1)
    if (near_pos1 < 0.05 && detail::scalar_abs(a_mid - T(2)) < 0.1) {
        T d1(0), b1(0);
        for (std::ptrdiff_t k = n; k >= 1; --k) {
            const int ik = static_cast<int>(k);
            const T d0 = static_cast<T>(c[k]) + (alpha(ik) - T(1)) * b1 + beta(ik + 1) * (b1 - d1);
            b1 += d0;
            d1 = d0;
        }
        return static_cast<T>(c[0]) * p0 + b1 * p1 + beta(1) * (b1 - d1) * p0;
    }

    // Regime B: Alternating boundary alpha_k - beta_{k+1} ~ -1 (e.g., x -> -1)
    if (near_neg1 < 0.05 && detail::scalar_abs(a_mid + T(2)) < 0.1) {
        T s1(0), b1(0);
        for (std::ptrdiff_t k = n; k >= 1; --k) {
            const int ik = static_cast<int>(k);
            const T s0 = static_cast<T>(c[k]) + (alpha(ik) + T(1)) * b1 + beta(ik + 1) * (s1 - b1);
            b1 = s0 - b1;
            s1 = s0;
        }
        return static_cast<T>(c[0]) * p0 + b1 * p1 + beta(1) * (s1 - b1) * p0;
    }

    // Regime C: variable coefficients
    const auto st = detail::scaled_backward<T>(c, alpha, beta);
    const T tail = (st.b2 != T(0)) ? (beta(1) * st.b2 * p0) : T(0);
    return detail::scale_pow2(T(st.c0 * p0 + st.b1 * p1 + tail), st.exponent);
}

// The same sum from the logarithms of p0 and p1, for starting values outside the range of T: p0 = sign0 * exp(ln_p0) and
// p1 = sign1 * exp(ln_p1), with ln_p1 = -infinity for p1 = 0; for complex T the logarithms are complex.
template <typename T, typename RandomAccessContainer, typename AlphaFn, typename BetaFn>
T modified_clenshaw_log(const RandomAccessContainer& c, AlphaFn alpha, BetaFn beta, T ln_p0, T ln_p1, int sign0 = 1,
                        int sign1 = 1) {
    using std::exp;
    using std::log;
    using std::real;
    const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(c.size()) - 1;
    if (n < 0) return T(0);
    T u(0), v(0);
    long long exponent = 0;
    if (n == 0) {
        u = static_cast<T>(c[0]);
    } else {
        const auto st = detail::scaled_backward<T>(c, alpha, beta);
        u = st.c0 + ((st.b2 != T(0)) ? T(beta(1) * st.b2) : T(0));
        v = st.b1;
        exponent = st.exponent;
    }
    const auto r0 = real(ln_p0);
    const auto r1 = real(ln_p1);
    const auto top = r0 > r1 ? r0 : r1;
    if (top + 1 == top && top < 0) return T(0); // p0 = p1 = 0
    const T inner = T(sign0) * u * exp(T(ln_p0 - T(top))) + T(sign1) * v * exp(T(ln_p1 - T(top)));
    // inner * 2^exponent * exp(top), with the two large logarithms added before the exponential
    const T ln2 = log(T(2));
    const T t = T(top) + T(static_cast<double>(exponent)) * ln2;
    const long long j = std::llround(static_cast<double>(real(t)) / 0.69314718055994530942);
    return detail::scale_pow2(T(inner * exp(T(t - T(static_cast<double>(j)) * ln2))), j);
}


// Minimal-solution Modified Clenshaw (Miller's backward recurrence)
// For recurrences whose target sequence P_k is minimal (e.g. Bessel J_k(x) for k > x): the minimal state q_k and the
// partial sum are carried in one backward pass, from a start found from the recurrence itself, and the sum is
// normalized by p0 / q_0 or p1 / q_1, taking the larger of p0 and p1, so that a zero of p0 does no harm.
// Returns NaN if no start is found (the sequence has no dominant growth).
template <typename T, typename RandomAccessContainer, typename AlphaFn, typename BetaFn>
T modified_clenshaw_minimal(const RandomAccessContainer& c, AlphaFn alpha, BetaFn beta, T p0, T p1) {
    const int n = static_cast<int>(c.size()) - 1;
    if (n < 0) return T(0);
    if (n == 0) return static_cast<T>(c[0]) * p0;
    const int M = detail::minimal_start<T>(n, alpha, beta);
    if (M < 0) return T(std::numeric_limits<double>::quiet_NaN());
    T q1(0), q2(0), acc(0);
    for (int k = M; k >= 0; --k) {
        T q0 = (k == M) ? T(1) : T((q2 - alpha(k + 1) * q1) / beta(k + 1));
        if (k <= n) acc += static_cast<T>(c[k]) * q0;
        const int e = detail::binary_exponent(q0);
        if (e > 16) {
            q0 = detail::scale_pow2(q0, -e); q1 = detail::scale_pow2(q1, -e); acc = detail::scale_pow2(acc, -e);
        }
        q2 = q1; q1 = q0;
    }
    return detail::scalar_abs(p1) > detail::scalar_abs(p0) ? T(acc * (p1 / q2)) : T(acc * (p0 / q1));
}

// Boost.Math-style overload accepting a single functor k -> std::pair<T, T> (alpha_k, beta_k)
template <typename T, typename RandomAccessContainer, typename RecurrenceFn>
T modified_clenshaw(const RandomAccessContainer& c, RecurrenceFn rec, T p0, T p1) {
    return modified_clenshaw(c,
        [&rec](int k) { return rec(k).first; },
        [&rec](int k) { return rec(k).second; }, p0, p1);
}
}} // namespace boost::math
#endif
