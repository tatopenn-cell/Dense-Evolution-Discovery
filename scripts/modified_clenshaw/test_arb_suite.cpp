#include "modified_clenshaw.hpp"
#include "arb_reference.hpp"
#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

int main() {
    using boost::math::modified_clenshaw;
    std::cout << std::setprecision(17);
    const int N = 60;
    std::vector<double> c(N + 1);
    for (int k = 0; k <= N; ++k) c[k] = 1.0 / (k + 1.0);

    auto chk = [](const char* name, long double got, long double ref, long double tol) {
        long double err = std::abs(got - ref) / std::abs(ref);
        std::cout << name << " | rel err: " << err << "\n";
        assert(err < tol);
    };

    double xp = 1.0 - 1e-14, xm = -1.0 + 1e-14;
    chk("Chebyshev +1-1e-14", modified_clenshaw(c, [xp](int){ return 2.0*xp; }, [](int){ return -1.0; }, 1.0, xp), arb_ref::cheb_pos, 1e-14L);
    chk("Chebyshev -1+1e-14", modified_clenshaw(c, [xm](int){ return 2.0*xm; }, [](int){ return -1.0; }, 1.0, xm), arb_ref::cheb_neg, 1e-14L);
    chk("Legendre  -1+1e-14", modified_clenshaw(c, [xm](int k){ return ((2.0*k+1.0)/(k+1.0))*xm; }, [](int k){ return -double(k)/(k+1.0); }, 1.0, xm), arb_ref::leg_neg, 1e-14L);
    chk("Hermite   x=3.5   ", modified_clenshaw(c, [](int){ return 7.0; }, [](int k){ return -2.0*k; }, 1.0, 7.0), arb_ref::herm_35, 1e-14L);
    chk("Laguerre  x=2.2   ", modified_clenshaw(c, [](int k){ return (2.0*k-1.2)/(k+1.0); }, [](int k){ return -double(k)/(k+1.0); }, 1.0, -1.2), arb_ref::lag_22, 1e-14L);
    chk("Bessel J  x=4.5   ", boost::math::modified_clenshaw_minimal(c, [](int k){ return (2.0*k)/4.5; }, [](int){ return -1.0; }, std::cyl_bessel_j(0, 4.5)), arb_ref::bessel45, 1e-13L);

    using cd = std::complex<double>;
    std::vector<cd> cc(c.begin(), c.end());
    cd z(0.8, 0.4);
    cd got_z = modified_clenshaw(cc, [z](int){ return cd(2.0)*z; }, [](int){ return cd(-1.0); }, cd(1.0), z);
    long double err_z = std::abs(std::complex<long double>(got_z) - arb_ref::cheb_c) / std::abs(arb_ref::cheb_c);
    std::cout << "Complex   0.8+0.4i | rel err: " << err_z << "\n";
    assert(err_z < 1e-13L);
    std::cout << "ALL 7 ARB-CERTIFIED TESTS PASSED!\n";
    return 0;
}
