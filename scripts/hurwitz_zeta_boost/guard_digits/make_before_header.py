import subprocess, sys
s = subprocess.run(["git", "show", "upstream/develop:include/boost/math/special_functions/hurwitz_zeta.hpp"], capture_output=True, cwd=sys.argv[1]).stdout.decode("utf-8")
for o, n in (("BOOST_MATH_NAMESPACE_BEGIN namespace detail {", "namespace boost { namespace math { namespace before_hz { namespace detail {"), ("BOOST_MATH_NAMESPACE_END", "}}}"), ("BOOST_MATH_SPECIAL_FUNCIONS_HURWITZ_ZETA_HPP", "BEFORE_HZ_DEVELOP_HPP")):
    assert o in s
    s = s.replace(o, n)
open(sys.argv[2], "w", encoding="utf-8", newline="").write(s)
