"""Both methods against sympy.bernoulli for the listed m (exact rational equality).    python check_exact.py"""
from sympy import Rational, bernoulli

from bernoulli_crt import bernoulli_crt_exact, bernoulli_tangent_exact

ms = list(range(1, 41)) + [60, 100, 150, 250]
wrong = []
for m in ms:
    ref = bernoulli(2 * m)
    n1, d1, _ = bernoulli_crt_exact(m)
    n2, d2 = bernoulli_tangent_exact(m)
    if Rational(n1, d1) != ref or Rational(n2, d2) != ref:
        wrong.append(m)
print("m checked:", ms)
print("B_2m of sympy equal to both methods for every m:", not wrong, "; wrong:", wrong)
