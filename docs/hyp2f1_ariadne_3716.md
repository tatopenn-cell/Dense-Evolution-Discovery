# hyp2f1 for 0 < a <= 1, b < c < 0 and abs(z) in [0.9, 1)

The Gauss function 2F1(a, b; c; z) of SciPy and `xsf` loses every digit for 0 < a <= 1, b < c < 0 and abs(z) between 0.9 and 1, on almost the whole ring. This page shows the two causes and a method with two branches that gives full double precision on 2000 random points of this region. It follows [hyp2f1 for Re(z) < 0](hyp2f1_ariadne.md), which defines the cancellation index and the double-double arithmetic used here.

![Relative error of 2F1(0.25, -160.5; -150.5; z) on the ring 0.9 <= abs(z) <= 0.995: SciPy on the left, the two-branch method on the right](assets/hyp2f1_ariadne_3716/error_surface.png)

Both panels use the same 2400 points against mpmath at 100 digits. SciPy is wrong (relative error above 1e-10) on 2366 of them. The method has no wrong point and a maximum error of 2.2e-16. The dashed circle is abs(1 - z) = 0.98, where the method changes branch.

## Step 1: see the problem

Take the four cases of [xsf-rust#3716](https://github.com/jorenham/xsf-rust/issues/3716) and compare SciPy with a 100-digit reference computed from the exact binary64 inputs.

```python
import mpmath as mp
from scipy.special import hyp2f1

mp.mp.dps = 100
a, b, c, z = 0.5, -95.5, -95.25, 0.86 - 0.50j
print(hyp2f1(a, b, c, z))
print(complex(mp.hyp2f1(mp.mpf(a), mp.mpf(b), mp.mpf(c), mp.mpc(z))))
```

The two lines differ in the first digit: SciPy 1.15.3 has a relative error of 2.2 on this point and 3.5e15 on the fourth case, `(0.25, -160.5, -150.5, 0.80 - 0.55j)`.

## Step 2: the cancellation index

The cancellation index `kappa` is the sum of the magnitudes of all the terms divided by the magnitude of their sum. A sum computed with a relative precision `eps` has a relative error of about `kappa * eps`. In this region the terms of the Maclaurin series in z grow like the ratio (a + k)(b + k) / ((c + k)(k + 1)) until k is about abs(c), and only then decay, so `kappa` is large. The rule of SciPy stops before the terms start to decay and computes each term in double precision, so every step adds an error of `kappa` times 1.1e-16.

## Step 3: the direct series in double-double

For abs(1 - z) above 0.98 (about Re(z) < 0.5) the method sums the Maclaurin series with the term update and the accumulator both in double-double arithmetic (about 32 digits), and it stops only after k passes max(abs(a), abs(b), abs(c)) + 2 and five consecutive terms are below 1e-16 of the sum. Double-double gives an error of about `kappa` times 1e-32, and `kappa` here is at most 3e12 on the points of the benchmark.

```python
from hyp2f1_3716 import hyp2f1_3716

a, b, c, z = 0.44, -86.5, -82.1, -0.24 - 0.97j
print(hyp2f1_3716(a, b, c, z))
```

The result agrees with mpmath to 1.3e-16. The program is in [scripts/hyp2f1_ariadne_3716](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/tree/main/scripts/hyp2f1_ariadne_3716).

## Step 4: near z = 1 the direct series is not enough

For abs(1 - z) at most 0.98 the direct series has too large a `kappa`: used everywhere it is wrong on 58 of the 1000 points of seed 3716, with errors up to 1e26. There the method uses the 1 - z transformation (DLMF 15.8.4), a sum of two terms, each a ratio of gamma functions times a series in 1 - z that converges fast. Its two terms nearly cancel, and the series inside them have a large `kappa` too: for the fourth case the sum of the magnitudes of the first series is 4.9e42 and its value is 6e9, a `kappa` of about 1e33. That is more than double-double can hold (about 1e32).

The method therefore evaluates this branch with an arithmetic of adaptive precision (mpmath at 34 digits, with the binary64 inputs taken exactly). This is the only place where the program is not plain double-double. With both series and all gamma functions in double-double (`connection="dd"` in the program) the method is wrong on 112 of 1000 points (seed 3716) and 147 of 1000 (seed 9999), with errors up to 4e30.

## Results

Four cases of the issue, SciPy 1.15.3, against mpmath at 100 digits:

| Case `(a, b, c, z)` | SciPy relative error | Method relative error |
| :--- | :---: | :---: |
| `(0.44, -86.5, -82.1, -0.24-0.97j)` | 1.0e+00 | 1.3e-16 |
| `(0.50, -86.25, -82.25, -0.24-0.97j)` | 1.0e+00 | 0 |
| `(0.50, -95.5, -95.25, 0.86-0.50j)` | 2.2e+00 | 0 |
| `(0.25, -160.5, -150.5, 0.80-0.55j)` | 3.5e+15 | 0 |

Random points: 1000 per seed, a in [1e-3, 1], c in [-200, -5], b = c - u with u in [0.05, 50], abs(z) in [0.9, 0.995] with a random argument. A point is wrong when the relative error is above 1e-10.

| Method | Seed 3716 wrong | Seed 9999 wrong | Maximum error |
| :--- | :---: | :---: | :---: |
| SciPy 1.15.3 | 826 | 839 | above 1e15 |
| Direct series in double-double everywhere | 58 | - | 1.3e+26 |
| Two branches, both in double-double (`connection="dd"`) | 112 | 147 | 4.0e+30 |
| **Two branches, 34-digit adaptive precision for abs(1 - z) <= 0.98** | **0** | **0** | **2.2e-16** |

The direct series in double-double has no wrong point for abs(1 - z) > 0.98 in either seed. All the wrong points of the other two rows are in the branch abs(1 - z) <= 0.98.

## Details

### Limits

- Only 0 < a <= 1, b < c < 0 with c not near an integer and abs(z) in [0.9, 0.995]. The other regions of z are not touched.
- The sets are random (seeds 3716 and 9999): they show that the method works on these points, not on every input. Seed 9999 was run after the method was fixed.
- The branch abs(1 - z) <= 0.98 is not self-contained: it needs a library of adaptive precision such as mpmath or Arb. A version with fixed double-double fails, as shown above. A fixed precision of 128 bits or more was not tried.
- The Pfaff transformation z / (z - 1) was tried for abs(1 - z) > 0.98 and dropped: with c < 0 and c - b > 0 its series have a `kappa` between 1e23 and 1e33, and abs(z / (z - 1)) can be above 1.
- The reference uses the exact binary64 inputs. With the inputs rounded through their decimal text the 34 failures of the first version stayed the same, so they were not an effect of the reference.
- Reproduction: `python bench_3716.py` prints the table (needs `numpy`, `scipy`, `mpmath`); `python bench_3716.py dd` gives the fixed double-double row; `python plot_3716.py` draws the figure.
