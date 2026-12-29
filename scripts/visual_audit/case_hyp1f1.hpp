#include <exception>

#include <boost/math/special_functions/hypergeometric_1F1.hpp>

inline int evaluate(double a, double z, double& re, double& im)
{
   using policy = boost::math::policies::policy<boost::math::policies::promote_double<false>>;
   try
   {
      re = boost::math::hypergeometric_1F1(a, B_VALUE, z, policy());
      im = 0;
      return 1;
   }
   catch (const std::exception&)
   {
      return 0;
   }
}
