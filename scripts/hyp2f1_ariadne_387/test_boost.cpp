#include <boost/multiprecision/cpp_complex.hpp>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include "hyp2f1_boost.hpp"

template <class Complex>
void run() {
  using T = typename ariadne387::generic::real_of<Complex>::type;
  double a, b, c, x, y;
  std::cout << std::setprecision(std::numeric_limits<T>::max_digits10);
  while (std::cin >> a >> b >> c >> x >> y) {
    try {
      const Complex v = ariadne387::generic::hyp2f1(T(a), T(b), T(c), Complex(T(x), T(y)));
      if (sizeof(T) == sizeof(long double))
        std::cout << static_cast<double>(v.real()) << ' ' << static_cast<double>(v.imag()) << '\n';
      else
        std::cout << v.real() << ' ' << v.imag() << '\n';
    } catch (const boost::math::evaluation_error&) {
      std::cout << "rejected 0\n";
    } catch (const std::exception&) {
      std::cout << "error 0\n";
    }
  }
}

int main(int, char** argv) {
  if (std::strcmp(argv[1], "float") == 0) run<std::complex<float>>();
  if (std::strcmp(argv[1], "double") == 0) run<std::complex<double>>();
  if (std::strcmp(argv[1], "long") == 0) run<std::complex<long double>>();
  if (std::strcmp(argv[1], "mp50") == 0) run<boost::multiprecision::cpp_complex_50>();
}
