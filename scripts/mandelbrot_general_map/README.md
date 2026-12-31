# General map generator for ckormanyos/mandelbrot, steps 1 and 2

Step 1 of the plan in [ckormanyos/mandelbrot#213](https://github.com/ckormanyos/mandelbrot/issues/213): a generator class for a general escape-time map in double-precision complex arithmetic, with the map and the escape rule given as two callables.

- `step1.patch`: the change against commit 4a15826 of [ckormanyos/mandelbrot](https://github.com/ckormanyos/mandelbrot).
- `mandelbrot_generator_function.h`: the new class.
- `test_mandelbrot_function.cpp`: compares the new class with the trivial generator on z^2 + c, and checks a step that returns false.
- `step2.patch`: the second step, on top of the first one as merged in [ckormanyos/mandelbrot#215](https://github.com/ckormanyos/mandelbrot/pull/215).
- `mandelbrot_function_exp.h`: the map `exp(z) + c` and its escape rule, `Re z > 50`.
- `result.txt`: output of the test, built with zig/clang, C++20, -O3 -march=native, 256x256 pixels, 512 iterations, Boost 1.86.

For `exp(z) + c` the test uses the real axis, where the answer is known: the map has a fixed point exactly if c <= -1, and then the orbit of 0 stays bounded; if c > -1 it escapes. It also checks that conjugate points give conjugate orbits. The escape rule is a rule of the picture, not a proof that an orbit never returns.

Step 2 was built in C++20 and C++23 with zig/clang.

When the step returns false, the pixel is recorded as one that has not escaped.

Not tried: GCC, MSVC, clang-tidy, the full build_all.sh.

To run it, apply the patch to a clone of the repository and run build_all.sh, then test_mandelbrot_function.exe.
