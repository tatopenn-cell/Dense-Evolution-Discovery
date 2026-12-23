# Real a: the samples of Table 7 of the paper page

Points are `id Re z Im z Re s Im s a`, the coordinates exactly floats. The programs call `detail::lerch_impl` of the header of `../` (branch `lerch-phi`, commit 08f1c7f46).

| File | Points | How it was made |
| --- | --- | --- |
| `typed_300.txt` | 300 | the points with a real `a` of `../../typed_points.txt` (six domains) |
| `near_cut_2500.txt` | 2500 | the first domain of the near-cut sample of the repository: abs(arg z) < 0.05, abs(z) in [0.8, 6] |
| `sample_6000.txt` | 6000 | abs(s) up to 100, abs(z) up to 100, a up to 100 |
| `float_3000_gen.py` | 3000 | `python float_3000_gen.py 2701` (seed 2701), six domains of 500; the values come from arb at 600 bits |

Run: `g++ -O2 -std=c++17 -I<boost> v.cpp -o v`, then `./v > out.txt` in a folder with the sample as `ver.txt`, and `python cnt.py SAMPLE.txt out.txt` (needs `python-flint`): for `float`, `double` and `long double` it prints the points in the range of the type, those answered, those above the tolerance and the worst error. For the `float` sample: `float_driver.cpp` and `python float_meas.py pts_2701.pkl`.
