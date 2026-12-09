# hyp2f1_ariadne_387

C++11 header-only version of the method of the page `docs/hyp2f1_ariadne_387.md`: complex 2F1(a, b; c; z) for abs(z) >= 1.1 through the 1/z transformation, choosing between the direct and the Euler form by the cancellation index, with a double-double fallback.

Files: `hyp2f1_ariadne_387.hpp` (the method), `main.cpp` (6 reference cases and a measurement of the random points), `points_387.csv` (Set A, 1000 points, and Set C, 200 points) and `points_3225.csv` (Set R, 300 points, and Set D, 200 points) with mpmath values at 80 digits.

```bash
g++ -O2 -std=c++11 -Wall -Wextra main.cpp -o test_387
./test_387 points_387.csv points_3225.csv
```

Do not use `-ffast-math`: the double-double sums need strict IEEE-754 arithmetic. The double-precision path uses `std::lgamma` and its own digamma; the double-double path has its own special functions. No other library is needed.
