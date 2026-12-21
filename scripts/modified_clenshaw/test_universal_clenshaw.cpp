// Copyright Salvatore Pennacchio 2026.
// Use, modification and distribution are subject to the
// Boost Software License, Version 1.0. (See accompanying file
// LICENSE_1_0.txt or copy at http://boost.org)

#include "modified_clenshaw.hpp"
#include <iomanip>
#include <iostream>
#include <vector>

template <typename T, typename Container, typename AlphaFn, typename BetaFn>
T clenshaw_classic(const Container& c, AlphaFn alpha, BetaFn beta, T p0, T p1) {
    const int n = static_cast<int>(c.size()) - 1;
    T b1(0), b2(0);
    for (int k = n; k >= 1; --k) {
        T b0 = static_cast<T>(c[k]) + alpha(k) * b1 + beta(k + 1) * b2;
        b2 = b1; b1 = b0;
    }
    return static_cast<T>(c[0]) * p0 + b1 * p1 + beta(1) * b2 * p0;
}

int main() {
    using boost::math::modified_clenshaw;
    std::cout << std::setprecision(17);
    const int N = 60;
    std::vector<double> c(N + 1);
    for (int k = 0; k <= N; ++k) c[k] = 1.0 / (k + 1.0);
    std::vector<long double> cld(c.begin(), c.end());

    // 1. Legendre P_k(x) near x = -1 + 1e-14 (classic vs modified)
    double x = -1.0 + 1e-14;
    long double xl = -1.0L + 1e-14L;
    auto leg_a = [x](int k) { return ((2.0 * k + 1.0) / (k + 1.0)) * x; };
    auto leg_b = [](int k)  { return -static_cast<double>(k) / (k + 1.0); };
    long double ref_leg = modified_clenshaw(cld, [xl](int k){ return ((2.0L*k+1.0L)/(k+1.0L))*xl; }, [](int k){ return -static_cast<long double>(k)/(k+1.0L); }, 1.0L, xl);
    double cls_leg = clenshaw_classic(c, leg_a, leg_b, 1.0, x);
    double mod_leg = modified_clenshaw(c, leg_a, leg_b, 1.0, x);
    std::cout << "Legendre x=-1+1e-14 | Classic rel err: " << std::abs((long double)cls_leg - ref_leg) / std::abs(ref_leg) << "\n";
    std::cout << "Legendre x=-1+1e-14 | Modified rel err: " << std::abs((long double)mod_leg - ref_leg) / std::abs(ref_leg) << "\n";

    // 2. Hermite H_k(x) at x = 3.5
    double xh = 3.5; long double xhl = 3.5L;
    long double ref_h = modified_clenshaw(cld, [xhl](int){ return 2.0L*xhl; }, [](int k){ return -2.0L*k; }, 1.0L, 2.0L*xhl);
    double mod_h = modified_clenshaw(c, [xh](int){ return 2.0*xh; }, [](int k){ return -2.0*k; }, 1.0, 2.0*xh);
    std::cout << "Hermite  x=3.5      | Modified rel err: " << std::abs((long double)mod_h - ref_h) / std::abs(ref_h) << "\n";

    // 3. Laguerre L_k(x) at x = 2.2
    double xlag = 2.2; long double xlagl = 2.2L;
    long double ref_l = modified_clenshaw(cld, [xlagl](int k){ return (2.0L*k+1.0L-xlagl)/(k+1.0L); }, [](int k){ return -static_cast<long double>(k)/(k+1.0L); }, 1.0L, 1.0L-xlagl);
    double mod_l = modified_clenshaw(c, [xlag](int k){ return (2.0*k+1.0-xlag)/(k+1.0); }, [](int k){ return -static_cast<double>(k)/(k+1.0); }, 1.0, 1.0-xlag);
    std::cout << "Laguerre x=2.2      | Modified rel err: " << std::abs((long double)mod_l - ref_l) / std::abs(ref_l) << "\n";

    // 4. Complex Chebyshev z = 0.8 + 0.4i
    using cd = std::complex<double>; using cld_t = std::complex<long double>;
    std::vector<cd> cc(c.begin(), c.end()); std::vector<cld_t> ccld(c.begin(), c.end());
    cd z(0.8, 0.4); cld_t zl(0.8L, 0.4L);
    cld_t ref_z = modified_clenshaw(ccld, [zl](int){ return cld_t(2.0L)*zl; }, [](int){ return cld_t(-1.0L); }, cld_t(1.0L), zl);
    cd mod_z = modified_clenshaw(cc, [z](int){ return cd(2.0)*z; }, [](int){ return cd(-1.0); }, cd(1.0), z);
    std::cout << "Complex  z=0.8+0.4i | Modified rel err: " << std::abs(cld_t(mod_z) - ref_z) / std::abs(ref_z) << "\n";
    return 0;
}
