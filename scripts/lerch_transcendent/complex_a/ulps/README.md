# ULPs heatmaps of lerch_phi

The error in ulps of `|Phi(z, s, a)|` in `double` on five slices of the arguments, made with `boost/math/tools/ulps_heatmap.hpp` of Boost.Math (60 x 40 pixels, a quarter of probes), against the same function in `cpp_complex_quad` (113 bits). The reference is the same code at higher precision, which was compared with Arb on 125 and 260 points; it is not independent of it.

- `ulps_lerch.cpp`: the program (a PNG encoder with stored deflate blocks, because lodepng is not linked). `./ulps_lerch 60 40 0` writes the five SVG files and prints the summary.
- `summary.txt`: its output on Kaggle (g++, Linux), commit `08f1c7f46` of the branch `lerch-phi`; 920 s.
- `kaggle_kernel.py`: the script of the Kaggle kernel `tatopenn/lerch-ulps-heatmaps` (version 2) that clones Boost, checks out the commit and runs the program.
- The SVG files: `docs/assets/lerch_transcendent/ulps/`.

The function works to a tolerance of about 1.0e-10 in `double`, which is about 4.5e5 ulps, not to a few ulps; the scale of the plots is logarithmic and clipped at 1e6.
