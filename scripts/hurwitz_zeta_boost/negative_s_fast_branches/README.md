# Fast branches of hurwitz_zeta for Re s < 0 and a real

Measured on 2026-12-24 against Arb (700 to 900 bits), `double`, develop of boostorg/math (f9aa4f3 plus the float fix of #1750, the same code for `double`), clang -O2.
`proto.cpp` has the library call and two prototypes: **Taylor** (Nick's series in `a` about 1, `zeta(s, 1 + x) = sum_k (s)_k / k! (-x)^k zeta(s + k)`, with `zeta(s + k)` from the library) and **Fourier** (Hurwitz's formula, `zeta(s, a) = 2 Gamma(1 - s) (2 pi)^(s - 1) sum_n sin(2 pi n a + pi s / 2) n^(s - 1)` for `0 < a <= 1`, then the shift `zeta(s, a) = zeta(s, a - m) - sum_{j<m} (a - m + j)^(-s)`).
`./proto points_5851.txt points_5852.txt` (the `negative_real` points of `../gen_points.py`, seeds 5851 and 5852: Re s in [-30, 0), Im s in [-40, 40], a in [0.05, 50], 500 points) and `./proto points_big.txt` (300 points, Re s in [-30, -8], |Im s| up to 380, a in [0.02, 100], seed 6001).

| 500 points, Re s | Library: answered, median time | Taylor: within 4 eps kappa, median time | Fourier: answered, within 4 eps kappa, median time |
| ---: | ---: | ---: | ---: |
| [-30, -20) | 100 %, 98.6 us | 90.1 %, 80 us | 100 %, 100 %, 0.9 us |
| [-20, -10) | 100 %, 129 us | 90.4 %, 462 us | 100 %, 100 %, 2.1 us |
| [-10, -3) | 100 %, 202 us | 91.6 %, 452 us | 91.6 %, 100 %, 22 us |
| [-3, 0) | 100 %, 443 us | 87.0 %, 476 us | 0 % (n^(Re s - 1) converges too slowly) |

Large |Im s| (300 points, Re s in [-30, -8]): the library answers 62.9 % of the 140 points with |Im s| > 40, 83 % of them within 4 eps kappa (worst 416), median 397 us; the Fourier branch answers all 140, worst 2.2 eps kappa, median 1.7 us (for |Im s| <= 40: library 100 % and 100.35 us, Fourier 100 % and 1.9 us, worst 2.3).

Reading: Taylor with `zeta(s + k)` taken from the library is not faster (about 30 library calls) and less accurate; it can only win with real `s` (0.63 us in the earlier test of PR #1722) or with the values `zeta(s + k)` computed together. Hurwitz's formula is 60 to 110 times faster and as accurate where Re s <= -10, and it also answers the points that the library refuses at large |Im s|. It is for a real; for a complex the terms grow like exp(2 pi n |Im a|). The number of terms is about eps^(-1/(1 - Re s)), so the threshold in Re s depends on the digits of the type.
