# Hurwitz zeta of Boost.Math against Arb

- `gen_points.py SEED`: six sets of 250 points (moderate, negative Re s, large; real and complex a), rounded to float.
- `hz.cpp`: calls `boost::math::hurwitz_zeta` in float, double, long double, cpp_complex_quad, cpp_complex_50, cpp_complex_100 (Multiprecision values printed with `.str`).
- `hz_check.py SEED`: Arb at 700 bits, condition number kappa by central difference, error / (eps kappa); writes log10|zeta| to drop values outside the range of the type.
- `float_targeted_5860.py`: 2000 float points with Re s in [-36, -20] (the wrong answers of the paper, Section 5.1).
- `summary_5851_5852.txt`: the output behind Tables 2 and 3 of `docs/papers/hurwitz_lerch.md`.
