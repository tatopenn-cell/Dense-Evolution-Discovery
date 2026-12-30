#include <boost/multiprecision/cpp_double_fp.hpp>
#include <iostream>
#include <limits>
int main() {
  using dd = boost::multiprecision::cpp_double_double;
  const dd big = (std::numeric_limits<double>::max)(), one = 1, q = 0.25;
  std::cout << big * one << "\n" << big / big << "\n" << big / q << "\n";
}
