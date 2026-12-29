# Interpolation points in four variables: stacks of Padua layers against QR-Fekete

![The 495 points of degree 8, drawn as nine cubes, one for each value of the fourth coordinate, with the Padua curves through the points](assets/padua_points_4d/points_n8.png)

A teaching note, and the measurements behind it. It continues [the note on the cube](padua_points_3d.md): which points of the hypercube [-1, 1]⁴ interpolate polynomials of total degree n, and how large is the Lebesgue constant of those points?

**Interpolation** means finding the polynomial that takes given values at given points. The **Lebesgue constant** says how much that process can amplify an error in the values: the smaller it is, the better the points. In four variables a polynomial of total degree n has N = C(n+4, 4) coefficients, so N points are needed: 15 for n = 2 and 495 for n = 8.

Two ways of choosing the points are compared:

- a **stack**: one three-variable stack of Padua curves (from the note on the cube) at each of n + 1 heights in the fourth variable;
- **QR-Fekete**: points picked from a grid by QR factorisation with column pivoting.

**Result in short.** The stack with rotations only has a Lebesgue constant of 283.7 at n = 8, against 123.1 for QR-Fekete: 2.3 times larger. Among the four stacks it is the best one for n = 4, 6 and 8.

The module is `scripts/padua_points/padua4d_stack.py`; run the examples from that folder.

## Step 1: the points

The layer i has degree n - i and sits at the height w_i of the fourth variable, where the heights are a Leja sequence: each new one is as far as possible, in product of distances, from the ones before. Inside a layer, the two-variable Padua sets are turned by a quarter of a turn from one layer to the next.

```python
from padua4d_stack import stack4d_points

p = stack4d_points(8)
print(p.shape)
```

This prints `(495, 4)`: 495 points with four coordinates each. The counts add up because the layers of degrees 0 to n contain exactly C(n+4, 4) points together.

In the figure at the top of the page: each cube holds the points that share one value of the fourth coordinate, the height. The cubes are ordered by height, and the degree of the layer in each one comes from the order of the Leja sequence, not from the height: the two ends, -1 and +1, carry the most points. Inside a cube the points lie on horizontal sheets, and the line on a sheet is a curve that passes through its Padua points. Colour shows the third coordinate. The figure is drawn by `python scripts/padua_points/padua4d_figure.py`.

## Step 2: interpolate a function

The polynomial is written in a product Chebyshev basis, `basis4d`, one column per basis function. Its coefficients solve a square linear system whose right-hand side is the function at the points.

```python
import numpy as np
from padua4d_stack import stack4d_points, basis4d

f = lambda q: np.exp(q.sum(axis=1))
p = stack4d_points(8)
c = np.linalg.solve(basis4d(p, 8), f(p))
t = np.random.default_rng(3).uniform(-1, 1, (500, 4))
print(f"{np.abs(basis4d(t, 8) @ c - f(t)).max():.1e}")
```

This prints `7.8e-02`: the largest error at 500 random points for exp(x + y + z + u), a function that reaches about 55 on the hypercube. The table below gives the same error at the other degrees.

| n | points | stack, rotations | QR-Fekete |
|---|---|---|---|
| 2 | 15 | 1.4e+01 | 1.8e+01 |
| 4 | 70 | 6.5e+00 | 8.6e+00 |
| 6 | 210 | 1.0e+00 | 3.7e-01 |
| 8 | 495 | 7.8e-02 | 2.5e-02 |

## Step 3: the Lebesgue constant

The Lebesgue function at a point is the sum of the absolute values of the Lagrange basis there, and the constant is its maximum on the hypercube. The maximum is searched at test points: the Chebyshev-Lobatto grid of order n, 3000 random points (seed 7) and the grid of order 2n.

```python
from padua4d_stack import stack4d_points, test_points, lebesgue4d

print(f"{lebesgue4d(stack4d_points(8), 8, test_points(8)):.1f}")
```

This prints `283.7`.

## Step 4: the comparison with QR-Fekete

QR-Fekete starts from the grid of (n + 1)⁴ candidates and keeps, one after the other, the point that increases the volume of the interpolation matrix the most.

```python
from padua4d_stack import qr_fekete4d, test_points, lebesgue4d

print(f"{lebesgue4d(qr_fekete4d(8), 8, test_points(8)):.1f}")
```

This prints `123.1` on the machine used for this page (see the limits below).

## Results

| n | N | stack, rotations | stack, rotations and permutations | stack, permutations | stack, neither | QR-Fekete |
|---|---|---|---|---|---|---|
| 2 | 15 | 10.00 | 11.75 | 9.49 | 12.10 | 4.69 |
| 4 | 70 | 46.83 | 48.98 | 51.58 | 57.52 | 28.63 |
| 6 | 210 | 121.26 | 174.64 | 189.03 | 184.14 | 63.14 |
| 8 | 495 | 283.75 | 625.53 | 759.80 | 388.38 | 123.13 |

![Lebesgue constant against the degree for the four stacks and for QR-Fekete, logarithmic scale](assets/padua_points_4d/convergence.png)

The four stacks differ only in how each layer is placed. **Rotations** turn the two-variable sets by a quarter of a turn from one layer to the next. **Permutations** exchange the three coordinates of a layer from one height to the next, with the cycle (x, y, z), (y, z, x), (z, x, y), (x, z, y).

- Rotations alone give the smallest constant of the four stacks from n = 4 on. At n = 2 permutations alone are slightly better (9.49 against 10.00).
- Adding the permutations to the rotations makes the constant larger at every degree measured: 625.5 against 283.7 at n = 8.
- QR-Fekete is better than every stack at every degree measured.

## Limits

1. **Lower bounds.** Every constant is the largest value found at the test points. The true constant can be larger, and a set that looks better here is not proved better everywhere.
2. **Four degrees only, up to n = 8.** They are not enough to state a growth law.
3. **QR-Fekete depends on the linear algebra library.** The grid is symmetric, so several candidates can tie in the pivoting; this is the likely reason, not a proven one, for the following. Two runs of the same selection gave 4.69 and 4.88 at n = 2, and 111.2 and 116.7 at n = 8 with the test points without the grid of order 2n.

## Details

The stacks are built from `Stack` in `padua3d_stack.py` and the heights from `leja_heights` in `padua3d.py`. The table of the constants is `scripts/padua_points/padua4d_lebesgue.csv`; `python scripts/padua_points/padua4d_stack.py` writes it again, with the figure. The computation is in double precision. The condition numbers of the interpolation matrices of the stack with rotations are 14, 52, 120 and 300 for n = 2, 4, 6 and 8.

The construction with permutations was the first one tried. The ablation in the table above showed that the permutations increase the constant, so the rotations alone became the main construction.
