#include <boost/multiprecision/cpp_double_fp.hpp>

namespace mp = boost::multiprecision;

template <class F> constexpr bool check()
{
   using T = mp::number<mp::cpp_double_fp_backend<F>, mp::et_off>;
   T a(F(3)), b(F(7)), z(F(0));
   T c = a * b;
   c += a;
   c -= b;
   c /= a;
   const T q = abs(T(-c));
   return (c > z) && (q == c) && ((a * z) == z);
}

static_assert(check<float>(), "float");
static_assert(check<double>(), "double");
static_assert(check<long double>(), "long double");
int main() {}
