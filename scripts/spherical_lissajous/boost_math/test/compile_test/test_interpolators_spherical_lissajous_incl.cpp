//  Copyright Salvatore Pennacchio 2026.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
//
// Basic sanity check that header
// #includes all the files that it needs to.
//
#include <boost/math/interpolators/spherical_lissajous.hpp>
//
// Note this header includes no other headers, this is
// important if this test is to be meaningful:
//
#include "test_compile_result.hpp"

void compile_and_link_test()
{
   const auto nodes = boost::math::interpolators::spherical_lissajous_nodes<double>(5, 6);
   check_result<double>(nodes[0].theta);
   check_result<double>(nodes[0].x);
   std::vector<double> values(nodes.size(), 1.0);
   boost::math::interpolators::spherical_lissajous_interpolant<double> whole(5, 6, values);
   check_result<std::complex<double>>(whole(0.25, 0.5));
   check_result<std::complex<double>>(whole.integrate());
   check_result<unsigned>(whole.m1() + whole.m2());
   std::vector<float> fvalues(26, 1.0f);
   boost::math::interpolators::spherical_lissajous_interpolant<float> single(5, 6, fvalues);
   check_result<std::complex<float>>(single(0.25f, 0.5f));
}
