Checks of arXiv:2302.05928 (Navas-Palencia, the Lerch transcendent), 14 December 2026, mpmath at 30 to 40 digits, against `mpmath.lerchphi`.

- `check_prop_2_1_euler_maclaurin.py`: Proposition 2.1 (S + I + T), converges: 1e-9, 1e-16, 1e-27 for N, M = (5, 3), (10, 6), (20, 10).
- `check_prop_2_3_moments_and_taylor.py`: the moments (1/Gamma(s)) int t^(s-1) e^(-a t) (t - mu)^k dt against P_k(s) / a^(k+s) with P_k of equation (27) as printed
  (k! L_k^(-k-s)(-s)): the sign is wrong for odd k >= 3 (k = 3: +5+2i true, -5-2i printed); the Taylor coefficients of equation (32) are right.
- `check_prop_2_3_sum_with_sign_fixed.py`: the sum of Proposition 2.3 with P_k multiplied by (-1)^k: converges (1e-28 with K = 24); as printed it stops at 1e-6 to 1e-8.
The text was extracted from the PDF, so a misprint of the extraction cannot be excluded.
