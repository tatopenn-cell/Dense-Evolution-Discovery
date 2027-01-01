# General map generator for ckormanyos/mandelbrot, steps 1 to 3

Step 1 of the plan in [ckormanyos/mandelbrot#213](https://github.com/ckormanyos/mandelbrot/issues/213): a generator class for a general escape-time map in double-precision complex arithmetic, with the map and the escape rule given as two callables.

- `step1.patch`: the change against commit 4a15826 of [ckormanyos/mandelbrot](https://github.com/ckormanyos/mandelbrot).
- `mandelbrot_generator_function.h`: the new class.
- `test_mandelbrot_function.cpp`: compares the new class with the trivial generator on z^2 + c, and checks a step that returns false.
- `step2.patch`: the second step, on top of the first one as merged in [ckormanyos/mandelbrot#215](https://github.com/ckormanyos/mandelbrot/pull/215).
- `mandelbrot_function_exp.h`: the map `exp(z) + c` and its escape rule, `Re z > 50`.
- `step3.patch`: the third step, on top of the second one as merged in [ckormanyos/mandelbrot#216](https://github.com/ckormanyos/mandelbrot/pull/216).
- `mandelbrot_function_mittag_leffler.h`: the map `E_alpha(z) + c` for 0 < alpha <= 1, where E_alpha is the Mittag-Leffler function, and its escape rule.
- `mittag_leffler_check.py` and `mittag_leffler_accuracy.csv`: the errors of E_alpha against ball arithmetic.
- `result.txt`: output of the test, built with zig/clang, C++20, -O3 -march=native, 256x256 pixels, 512 iterations, Boost 1.86.

For `exp(z) + c` the test uses the real axis, where the answer is known: the map has a fixed point exactly if c <= -1, and then the orbit of 0 stays bounded; if c > -1 it escapes. It also checks that conjugate points give conjugate orbits. The escape rule is a rule of the picture, not a proof that an orbit never returns.

Steps 2 and 3 were built in C++20 and C++23 with zig/clang.

## Step 3: Mittag-Leffler

![Escape-time picture in grey of the map E_0.8(z) + c: a dark half disc on the right with fan shaped bands and a lace like boundary](../../docs/assets/mandelbrot_general_map/mittag_leffler_bw.png)

The map `E_0.8(z) + c` for c from -1.5 to 2.5 and from -2 to 2, at most 100 iterations, drawn by the new class through `generate_mandelbrot_image` with the black and white colours of the repository (`color_functions_bw`, histogram stretching). Black pixels outside the fractal have not escaped. The picture was drawn at 2048 x 2048 and reduced to 1024 x 1024. The program is `mittag_leffler_picture.cpp`, built in the repository as `build_all.sh` builds its test, with `-DPIXELS=2048 -DITERATIONS=100`, and run as `picture 0.8 0.5 0 2 out.jpg`.

E_alpha is computed with the power series, the asymptotic expansion or a Mellin-Barnes integral, chosen by |w|^(1/alpha) and by the argument of w. The gamma factors of the integral depend only on alpha, so they are computed once, in the constructor. The error is |v - t| / (1 + |t|), on 400 points for each alpha (see the script for the region):

| alpha | median | 99 % | largest | above 1e-8 |
|---|---:|---:|---:|---:|
| 0.3 | 1.1e-16 | 1.2e-12 | 1.7e-08 | 1 |
| 0.5 | 1.1e-16 | 7.5e-12 | 2.8e-10 | 0 |
| 0.8 | 1.1e-16 | 1.1e-11 | 3.5e-10 | 0 |
| 0.95 | 1.2e-16 | 4.8e-11 | 8.2e-10 | 0 |

The test compares E_0.5 on the real axis with `exp(x^2) erfc(-x)` of the standard library, E_0.8 with six values from ball arithmetic, and checks the real axis and the conjugate symmetry as in step 2. Alpha below 0.3 was not checked.

The formulas and their limits are those of the [table for Mellin-Barnes integrals](https://tatopenn-cell.github.io/Dense-Evolution-Discovery/mellin_table/); the thresholds between them are not the same as in that prototype.

When the step returns false, the pixel is recorded as one that has not escaped.

Not tried: GCC, MSVC, clang-tidy, the full build_all.sh.

To run it, apply the patch to a clone of the repository and run build_all.sh, then test_mandelbrot_function.exe.
