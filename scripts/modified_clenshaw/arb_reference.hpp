// Certified 256-bit Arb ground-truth constants (python-flint)
#pragma once
#include <complex>
namespace arb_ref {
constexpr long double cheb_pos = 4.696263855556951674222L;
constexpr long double cheb_neg = 0.7012767246540005535920L;
constexpr long double leg_neg  = 0.7012767246541475663592L;
constexpr long double herm_35  = 2.411447085335843667461e+50L;
constexpr long double lag_22   = 0.3235243365628206297827L;
constexpr long double bessel45 = -0.1380302796038788577769L;
constexpr long double bessel40 = 0.07412428325986418931278238L;
constexpr long double bessel100 = -0.009702488367742973541334522L;
constexpr long double bessel_zero = 0.4694960029674060786101059L;
constexpr std::complex<long double> cheb_c(-883849816599.8275338005L, -94871404330.45001671375L);
}
