#include "modified_clenshaw.hpp"
#include "arb_reference.hpp"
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

    int failed = 0;
    auto chk = [&failed](const char* name, long double got, long double ref, long double tol) {
        long double err = std::abs(got - ref) / std::abs(ref);
        std::cout << name << " | rel err: " << static_cast<double>(err) << "\n";
        if (!(err < tol)) ++failed;
    };

    double xp = 1.0 - 1e-14, xm = -1.0 + 1e-14;
    chk("Chebyshev +1-1e-14", modified_clenshaw(c, [xp](int){ return 2.0*xp; }, [](int){ return -1.0; }, 1.0, xp), arb_ref::cheb_pos, 1e-14L);
    chk("Chebyshev -1+1e-14", modified_clenshaw(c, [xm](int){ return 2.0*xm; }, [](int){ return -1.0; }, 1.0, xm), arb_ref::cheb_neg, 1e-14L);
    chk("Legendre  -1+1e-14", modified_clenshaw(c, [xm](int k){ return ((2.0*k+1.0)/(k+1.0))*xm; }, [](int k){ return -double(k)/(k+1.0); }, 1.0, xm), arb_ref::leg_neg, 1e-14L);
    chk("Hermite   x=3.5   ", modified_clenshaw(c, [](int){ return 7.0; }, [](int k){ return -2.0*k; }, 1.0, 7.0), arb_ref::herm_35, 1e-14L);
    chk("Laguerre  x=2.2   ", modified_clenshaw(c, [](int k){ return (2.0*k-1.2)/(k+1.0); }, [](int k){ return -double(k)/(k+1.0); }, 1.0, -1.2), arb_ref::lag_22, 1e-14L);
    chk("Bessel J  x=4.5   ", boost::math::modified_clenshaw_minimal(c, [](int k){ return (2.0*k)/4.5; }, [](int){ return -1.0; }, -0.32054250898512142436, -0.23106043192337063401), arb_ref::bessel45, 1e-13L);
    chk("Bessel J  x=40    ", boost::math::modified_clenshaw_minimal(c, [](int k){ return (2.0*k)/40.0; }, [](int){ return -1.0; }, 0.0073668905842372895535, 0.12603831803758499921), arb_ref::bessel40, 1e-13L);
    chk("Bessel J  x=100   ", boost::math::modified_clenshaw_minimal(c, [](int k){ return (2.0*k)/100.0; }, [](int){ return -1.0; }, 0.019985850304223122424, -0.077145352014112158033), arb_ref::bessel100, 1e-13L);
    chk("Bessel J  zero J0 ", boost::math::modified_clenshaw_minimal(c, [](int k){ return (2.0*k)/2.404825557695773; }, [](int){ return -1.0; }, -6.1087652597367303971e-17, 0.51914749728946676274), arb_ref::bessel_zero, 1e-13L);

    using cd = std::complex<double>;
    std::vector<cd> cc(c.begin(), c.end());
    cd z(0.8, 0.4);
    cd got_z = modified_clenshaw(cc, [z](int){ return cd(2.0)*z; }, [](int){ return cd(-1.0); }, cd(1.0), z);
    long double err_z = std::abs(std::complex<long double>(got_z) - arb_ref::cheb_c) / std::abs(arb_ref::cheb_c);
    std::cout << "Complex   0.8+0.4i | rel err: " << static_cast<double>(err_z) << "\n";
    if (!(err_z < 1e-13L)) ++failed;
    std::cout << (failed ? "FAILED: " : "all tests passed, failures: ") << failed << "\n";
    return failed ? 1 : 0;
}
