# General map generator for ckormanyos/mandelbrot, step 1

Step 1 of the plan in [ckormanyos/mandelbrot#213](https://github.com/ckormanyos/mandelbrot/issues/213): a generator class for a general escape-time map in double-precision complex arithmetic, with the map and the escape rule given as two callables.

- `step1.patch`: the change against commit 4a15826 of [ckormanyos/mandelbrot](https://github.com/ckormanyos/mandelbrot).
- `mandelbrot_generator_function.h`: the new class.
- `test_mandelbrot_function.cpp`: compares the new class with the trivial generator on z^2 + c, and checks a step that returns false.
- `result.txt`: output of the test, built with zig/clang, C++20, -O3 -march=native, 256x256 pixels, 512 iterations, Boost 1.86.

When the step returns false, the pixel is recorded as one that has not escaped.

Not tried: GCC, MSVC, clang-tidy, the full build_all.sh.

To run it, apply the patch to a clone of the repository and run build_all.sh, then test_mandelbrot_function.exe.
