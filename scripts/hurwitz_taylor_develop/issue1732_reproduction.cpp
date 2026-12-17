// the code of boostorg/math#1732, with the output compared with arb afterwards; no complex_adaptor.hpp, no cpp_complex.hpp
#include <boost/math/special_functions/hurwitz_zeta.hpp>
#include <boost/multiprecision/cpp_bin_float.hpp>

#include <complex>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>

auto main() -> int
{
   {
      using mp_float_backend = boost::multiprecision::cpp_bin_float<110>;
      using mp_real          = boost::multiprecision::number<mp_float_backend, boost::multiprecision::et_off>;

      const mp_real s { mp_real { 1 } / 3 };
      const mp_real a { mp_real { 1 } };

      const mp_real hz = boost::math::hurwitz_zeta(s, a);

      std::stringstream strm { };

      strm << std::setprecision(static_cast<std::streamsize>(std::numeric_limits<mp_real>::digits10 * 0.9F)) << hz;

      std::cout << strm.str() << std::endl;
   }
}
