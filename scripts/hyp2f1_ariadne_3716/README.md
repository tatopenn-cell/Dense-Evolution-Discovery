# hyp2f1_ariadne_3716

Python program of the page `docs/hyp2f1_ariadne_3716.md`: complex 2F1(a, b; c; z) for 0 < a <= 1, b < c < 0 and abs(z) in [0.9, 1). For abs(1 - z) > 0.98 it sums the Maclaurin series with the term update and the accumulator in double-double arithmetic. For abs(1 - z) <= 0.98 it uses the 1 - z transformation (DLMF 15.8.4) with mpmath at 34 digits; `connection="dd"` uses double-double only and is wrong on 11 to 15 percent of the random points.

Files: `hyp2f1_3716.py` (the method), `bench_3716.py` (4 cases of the issue and 2 random sets of 1000 points) and `plot_3716.py` (the figure of the page).

```bash
python bench_3716.py
python bench_3716.py dd
```
