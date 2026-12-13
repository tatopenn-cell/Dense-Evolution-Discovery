# Interpolation points in the cube: approximate Fekete points and the Lebesgue constant

A teaching note, and the measurements behind it. In two variables the Padua points ([Padua points](padua_points.md)) give a set of (n+1)(n+2)/2 points of the square with a Lebesgue constant that grows like log² n. This page asks the same question in three variables: which N = (n+1)(n+2)(n+3)/6 points of the cube [-1, 1]³ interpolate polynomials of total degree n with the smallest Lebesgue constant, and how does that constant grow with n?

Drag the plot to rotate it and scroll to zoom. It shows the points for n = 10 (286 points), coloured by the height z. The buttons switch between the stack of Padua curves with Leja heights (with the curve of each layer), the same stack with Lobatto heights (Step 2), the parity lattice, QR-Fekete and the permutation-symmetric selection; the last section explains the first and the third construction. The plot loads Plotly from a CDN, so it needs a connection.

<iframe src="../assets/padua_points_3d/cube_geometric.html" width="100%" height="560" style="border: 1px solid #ccc;" title="Interactive 3D plot of the point sets for n = 10"></iframe>

**What is on this page.**

- Steps 1 to 5: what the Lebesgue constant is in the cube, the obvious construction (Padua points in each horizontal layer), a selection by QR factorisation with column pivoting (approximate Fekete points), the same selection forced to be symmetric, and the way every number was measured.
- Results: the Lebesgue constant for n = 2 to 16 (up to 969 points) for five point sets, with the picture of the points and the convergence plot.
- An ablation study of seven constructions, including curves in the cube and layers whose heights come from the zeros of the Riemann zeta function, with the table and the plot.
- Geometric constructions with a visible pattern (parity lattices and stacks of Padua curves with Leja heights), an interactive plot of them and the comparison with QR-Fekete.

**Results in short.**

| What | Result |
|---|---|
| Stacked Padua layers, n = 16 (969 points) | Lebesgue constant 2.70e+06, 11 times the value at n = 14 |
| QR-Fekete points, n = 16 | 185.7, which is 14,530 times smaller than the stacked layers |
| QR-Fekete growth | like n^1.9 between n = 4 and 8, like n^2.1 between n = 8 and 16 |
| Symmetric selections, n = 16 | 242 (permutations), 560 (signs), 928 (signs and permutations); at most 93.4 %, 91.7 % and 90.9 % of the points are in complete orbits, the others are single points |
| Layers at the heights of the zeros of zeta, n = 16 | 2.7e+09 (hourglass), 1.8e+14 and 1.1e+14 (the other two), against 2.7e+06 for Lobatto heights |
| Stack of Padua curves with Leja heights, n = 16 | 192.0 with the cycle of four rotations, 3 % above QR-Fekete; 213 with one family; 2.7e+06 with Lobatto heights |
| Parity lattices, best rule, n = 16 | 6.5e+09 |
| Curves in the cube (cosine thread, Moebius curve) | the matrix of the thread is singular in double precision at every n tested, the one of the Moebius curve from n = 6; in 200 bits both constants are 7e+11 or more from n = 4 |

Every value is a lower bound of the Lebesgue constant, taken at 300 test points per set and computed in 200 bits (Step 5). A set that is better here is not proved better everywhere.

Save the module of this page as `padua3d.py` (it is in `scripts/padua_points/`); the figures come from `padua3d_figures.py`, and the measured tables are the two csv files next to them.

## Step 1: the interpolation problem in the cube

A polynomial of total degree at most n in three variables has N = C(n+3, 3) coefficients. For n = 16 this is 969. To interpolate at N points the matrix of the monomials at the points must be invertible, and it is better to use a basis that is well conditioned on the cube: the product of Chebyshev polynomials, scaled to be orthonormal for the Chebyshev measure,

$$\varphi_0 = 1, \qquad \varphi_k = \sqrt{2}\, T_k \quad (k \ge 1), \qquad \Phi_{ijk}(x, y, z) = \varphi_i(x)\,\varphi_j(y)\,\varphi_k(z), \quad i + j + k \le n.$$

For N points $p_1, \dots, p_N$ the interpolation matrix is $V_{a m} = \Phi_m(p_a)$, with one row per point and one column per basis function. The Lagrange functions $\ell_a$ satisfy $\ell_a(p_b) = \delta_{ab}$ and are found from $V^{\mathsf T} \ell(x) = \Phi(x)$. The Lebesgue function is the sum of their absolute values, and its maximum on the cube is the Lebesgue constant:

$$\Lambda_n = \max_{x \in [-1,1]^3} \sum_{a=1}^{N} \bigl| \ell_a(x) \bigr| .$$

The interpolation error is at most $(1 + \Lambda_n)$ times the error of the best polynomial of degree n, so a small $\Lambda_n$ means that the points are a good choice and that the interpolation does not amplify the data errors by more than that factor.

The module computes $\Lambda_n$ in double precision with `basis3d` and `lebesgue_constant`; the values of this page were recomputed in 200 bits (Step 5).

## Step 2: the obvious construction, Padua layers

The first idea is to stack the two-dimensional construction: a polynomial of degree n in three variables is a sum, over the degree k in z, of $\varphi_k(z)$ times a polynomial of degree $n - k$ in (x, y). One takes n + 1 heights $z_0, \dots, z_n$ and, at height $z_i$, the Padua points of degree $n - i$, which gives $\sum_{i=0}^{n} (n - i + 1)(n - i + 2)/2 = N$ points. The heights are the Chebyshev-Lobatto points $\cos(i\pi/n)$, ordered by decreasing $|z|$, so the layer of degree n is at z = 1 and the layer of degree 0, a single point, is at the height with the smallest $|z|$.

```python
from padua3d import fekete_points, stacked_points, lebesgue_constant

n = 8
s = stacked_points(n)
print(len(s), lebesgue_constant(s, n))
```

For n = 8 the set has 165 points and the Lebesgue constant is 907.8 (as in the table below). The set is the direct extension of the two-dimensional construction; the next steps show what a general selection gains over it.

## Step 3: approximate Fekete points by QR with column pivoting

A Fekete set maximises $|\det V|$ over all sets of N points of the cube. Its Lebesgue function is at most N, but finding it is a hard optimisation. A well-known approximation is to take a fine grid of candidates, here the Chebyshev-Lobatto grid with $(n+1)^3$ points, and to choose N of them greedily: the QR factorisation of $V^{\mathsf T}$ with column pivoting picks, at each step, the candidate whose column is the longest after projecting out the ones already chosen, which is a greedy volume maximisation.

```python
from padua3d import fekete_points, lebesgue_constant

n = 8
p = fekete_points(n)
print(len(p), lebesgue_constant(p, n))
```

For n = 8 this gives 165 points and a Lebesgue constant of 43.7, which is 20.8 times smaller than the stacked layers (907.8). The first rows of `fekete_points(4)` are the vertices (1, 1, 1), (1, -1, -1) and (-1, 1, -1) of the cube, and the points are all on the grid: no point is optimised continuously.

![The point sets for n = 8: stacked Padua layers, QR-Fekete points and the QR-Fekete points forced to be symmetric under permutations of the coordinates; each set has 165 points](assets/padua_points_3d/points_n8.png)

The interactive plot at the top of the page shows the same sets for n = 10 (286 points).

## Step 4: symmetric selections

The cube is invariant under the 48 maps that change the sign of a coordinate (8 ways) and permute the three coordinates (6 ways). A set that is invariant under a group of these maps has the same Lebesgue function on every image of a region, so the Lebesgue constant is the same in every image of a region. The greedy selection above does not give an invariant set. Here the candidates are grouped in orbits under the group (only signs, only permutations, or both), and at each step the selection takes the orbit that adds the most volume per point (the sum of the logarithms of the eigenvalues of the Gram matrix of the projected columns, divided by the size of the orbit), as long as the orbit is not larger than the number of points still missing. When no complete orbit is admissible the selection takes one single point, which breaks the symmetry.

```python
from padua3d import symmetric_fekete, orbit_fraction

n = 8
p, singles = symmetric_fekete(n, "perm")
print(len(p), singles, orbit_fraction(p, "perm"))
```

For n = 8 this gives 165 points, of which 11 are single points, and 93.3 % of the points are in complete orbits under the six permutations. The selection never produced a fully symmetric set: the fraction of points in complete orbits at n = 16 is 93.4 % for permutations, 91.7 % for signs and 90.9 % for both, and the number of single points grows with n (Results).

## Step 5: how the Lebesgue constants were measured

The maximum of the Lebesgue function cannot be found exactly, so the values below are lower bounds taken at test points, and the conditioning of V is poor for the bad sets, so the double precision value can be wrong. The measurement was done as follows.

1. The point set is built in double precision, and the node coordinates are used exactly as they are in double: the 200-bit computation is of the interpolation problem at those nodes, not at the ideal ones.
2. For each set, the Lebesgue function is computed in double precision on the Chebyshev-Lobatto grid with $(2n+1)^3$ points, and the 150 worst points of that grid are kept, with 150 random points of the cube. Every set is tested at its own worst points.
3. The Lebesgue function at these 300 points is computed again with python-flint (arb) in 200 bits, from the solution of $V^{\mathsf T} \ell = \Phi$, and the largest value is reported.

The double and the 200-bit values of the five sets agree to a relative 1.4e-12 at worst (the stacked set at n = 14), and to 4e-14 or less for the QR-Fekete and the symmetric sets. For the constructions of the ablation, whose matrices are nearly singular in double precision, only the 200-bit values are used.

## Results

The Lebesgue constant, 200 bits, at the 300 test points of each set (N is the number of points):

| n | N | QR-Fekete | permutations | signs | signs and permutations | stacked Padua layers |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 10 | 7.0 | 7.0 | 9.5 | 23.0 | 6.4 |
| 4 | 35 | 11.7 | 11.5 | 18.7 | 21.9 | 31.1 |
| 6 | 84 | 25.3 | 25.2 | 39.2 | 48.8 | 166 |
| 8 | 165 | 43.7 | 49.0 | 70.3 | 77.5 | 908 |
| 10 | 286 | 80.7 | 84.1 | 143 | 164 | 4805 |
| 12 | 455 | 99.1 | 174 | 174 | 172 | 2.70e+04 |
| 14 | 680 | 162 | 208 | 303 | 266 | 2.42e+05 |
| 16 | 969 | 186 | 242 | 560 | 928 | 2.70e+06 |

![The Lebesgue constant of the five sets against n, with a reference line 0.7 n²](assets/padua_points_3d/convergence.png)

The QR-Fekete constant grows like a power of n: the exponent measured between n = 4 and 8 is 1.90 and between n = 8 and 16 is 2.09. The stacked layers grow much faster, with a local exponent of 4.9 and then 11.5: their constant is 11 times larger at n = 16 than at n = 14. The symmetric sets stay within a factor 1.3 of the QR-Fekete set for permutations (242 against 186 at n = 16), and are worse for signs (560) and for both (928), where the local exponent between n = 8 and 16 is 3.0 and 3.6.

The Lebesgue function itself, on the plane z = 0 of the cube, for n = 8 (165 points), computed in double precision on a grid of 61 × 61 points. The stacked layers have a smooth surface that rises to 907.8 at a corner of the plane, which is also their maximum over the cube; the QR-Fekete surface is rough, with many peaks of similar height, and its maximum on this plane is 28.2, against 43.7 over the cube.

![The Lebesgue function on the plane z = 0 for n = 8: stacked Padua layers (maximum 907.8) and QR-Fekete points (maximum 28.2 on the plane)](assets/padua_points_3d/lebesgue_function_n8.png)

The symmetric selections are not symmetric sets. The fraction of the points in complete orbits and the number of single points that fill the rest:

| n | permutations: in complete orbits | single points | signs: in complete orbits | single points | signs and permutations: in complete orbits | single points |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 80.0 % | 2 | 70.0 % | 3 | 70.0 % | 3 |
| 4 | 94.3 % | 2 | 77.1 % | 8 | 77.1 % | 8 |
| 6 | 94.0 % | 5 | 82.1 % | 15 | 82.1 % | 15 |
| 8 | 93.3 % | 11 | 85.5 % | 24 | 83.0 % | 28 |
| 10 | 96.5 % | 10 | 87.8 % | 35 | 87.8 % | 35 |
| 12 | 93.6 % | 29 | 89.5 % | 48 | 86.8 % | 60 |
| 14 | 95.1 % | 33 | 90.7 % | 63 | 90.7 % | 63 |
| 16 | 93.4 % | 64 | 91.7 % | 80 | 90.9 % | 88 |

## Ablation study

The ablation compares seven constructions of N points, all measured as in Step 5, each at its own worst points (when the double precision matrix is not usable, the 150 test points are random points of the fine grid, and 150 random points of the cube). The first six are not selections from a grid:

1. a thread: N points on the curve $(\cos(n t), \cos((n+1) t), \cos((n+2) t))$, with t equally spaced in $[0, \pi]$;
2. a Moebius-like curve: $(\cos((n+1)t + \mu), \cos((n+3)t - \mu), \cos((2n+1)t + \mu/2))$ with $\mu = 0.35 \sin t$ and $t = \pi(1 + s)/2$, where s runs over the N Chebyshev nodes;
3. layers (Padua points of degree $n - i$ at height $z_i$) with $z_i$ from the first n + 1 non-trivial zeros $\gamma_k$ of the Riemann zeta function, $z_i = \cos(\pi (\gamma_k - \gamma_1)/(\gamma_{n+1} - \gamma_1))$;
4. the same layers with $z_i = \pm\gamma_k / \gamma_{\max}$: the first n/2 zeros with both signs, and 0 when n is even, on a linear scale;
5. the hourglass: the same n + 1 values with both signs, mapped by $z = \cos(\pi u)$, with $u$ the position of the value normalised to [0, 1], and the layers ordered by decreasing $|z|$;
6. the control: Lobatto heights, which is the stacked set of Step 2;
7. the QR-Fekete selection of Step 3.

The Lebesgue constant, 200 bits (the interpolation matrix of the first two is singular in double precision, and the one of the thread at n ≥ 12 is exactly singular in 200 bits):

| n | 1 cosine thread | 2 Moebius curve | 3 zeros +t_k, cosine | 4 zeros ±t_k, linear | 5 hourglass ±t_k, cosine | 6 Lobatto z layers | 7 QR-Fekete |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 9.20e+17 | 629 | 9.4 | 12.0 | 6.4 | 6.4 | 7.0 |
| 4 | 4.81e+17 | 7.11e+11 | 147 | 348 | 60.1 | 31.1 | 11.5 |
| 6 | 2.88e+18 | 1.90e+19 | 3445 | 1.02e+04 | 1632 | 166 | 25.3 |
| 8 | 6.05e+32 | 4.91e+27 | 1.01e+05 | 5.67e+05 | 1.20e+04 | 908 | 43.7 |
| 10 | 1.61e+34 | 6.02e+35 | 8.69e+06 | 4.25e+07 | 5.79e+05 | 4805 | 80.7 |
| 12 | singular | 5.66e+39 | 8.79e+08 | 5.74e+09 | 1.40e+06 | 2.70e+04 | 99.1 |
| 14 | singular | 5.23e+46 | 1.01e+11 | 1.05e+12 | 2.51e+07 | 2.42e+05 | 162 |
| 16 | singular | 8.00e+52 | 1.80e+14 | 1.11e+14 | 2.70e+09 | 2.70e+06 | 186 |

![The Lebesgue constant of the seven constructions against n; the thread has no point at n ≥ 12, where its matrix is singular in 200 bits](assets/padua_points_3d/ablation.png)

The condition number of V in double precision, for the same sets:

| n | 1 cosine thread | 2 Moebius curve | 3 zeros +t_k, cosine | 4 zeros ±t_k, linear | 5 hourglass ±t_k, cosine | 6 Lobatto z layers | 7 QR-Fekete |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2.52e+17 | 6.51e+02 | 4.96e+00 | 5.63e+00 | 5.55e+00 | 5.55e+00 | 5.44e+00 |
| 4 | 3.67e+16 | 1.90e+12 | 1.35e+02 | 1.78e+02 | 4.67e+01 | 2.02e+01 | 1.03e+01 |
| 6 | 6.09e+17 | 5.41e+17 | 2.20e+03 | 6.28e+03 | 1.39e+03 | 9.48e+01 | 1.74e+01 |
| 8 | 3.97e+17 | 5.70e+17 | 5.82e+04 | 3.38e+05 | 1.05e+04 | 5.07e+02 | 2.71e+01 |
| 10 | 1.10e+18 | 7.80e+18 | 1.26e+07 | 2.41e+07 | 6.38e+05 | 2.72e+03 | 6.37e+01 |
| 12 | 7.23e+18 | 1.80e+18 | 1.26e+09 | 3.04e+09 | 1.20e+06 | 1.41e+04 | 6.52e+01 |
| 14 | 1.45e+18 | 4.32e+18 | 1.49e+11 | 6.07e+11 | 2.27e+07 | 1.22e+05 | 9.31e+01 |
| 16 | 1.43e+19 | 1.29e+19 | 2.71e+14 | 6.35e+13 | 3.31e+09 | 1.97e+06 | 1.06e+02 |

What the study shows:

- A curve through N points is the worst choice: the points on a thread or on a Moebius-like curve are almost dependent for the polynomial space, and the Lebesgue constant is 7e+11 or more from n = 4 on, and the matrix of the thread is exactly singular in 200 bits from n = 12.
- Putting the layers at the heights given by the zeros of zeta makes the stacked set worse, not better: against the Lobatto heights (2.70e+06 at n = 16) the hourglass is 1000 times larger (2.70e+09), and the layers at +γ_k or ±γ_k are 7e+07 and 4e+07 times larger.
- QR-Fekete is 14,530 times better than the control at n = 16. The layered structure is not what makes the control bad: with Leja heights the layers get within 3 % of QR-Fekete (next section).
- The two kernels of this study draw different test points, so the same set can differ in the second digit between the tables (QR-Fekete at n = 4 is 11.7 here and 11.5 in the ablation); both are lower bounds.

## Geometric constructions: a stack of Padua curves

QR-Fekete points are a numerical selection: they have no pattern that one can read from the picture. In two variables the Padua points are the opposite: they are the points where a generating curve, $(-\cos((n+1)t), -\cos(nt))$ for $t \in [0, \pi]$, meets the grid of Chebyshev-Lobatto points, so the curve is the pattern. This section looks for a set in three variables that keeps such a pattern and measures how much of the Lebesgue constant of QR-Fekete it gives up. Two families of constructions with exactly N points were measured, both from a rule and not from a selection among numbers.

**Construction 1: parity lattices.** The direct extension of "j + k odd" to three indices: the grid with $\cos(i\pi/a)$, $\cos(j\pi/b)$, $\cos(k\pi/c)$, where (a, b, c) is a permutation of (n, n+1, n+2), and the points with $\alpha i + \beta j + \gamma k \equiv r \pmod M$ for M in 2, 3, 4, 6, 12. Every combination of coefficients from 1 to M − 1 and of r was scanned and only those with exactly N points were kept; the sets that differ by a permutation or a sign change of the axes were identified. Of the 25 to 27 different sets with N points for each n from 4 to 16, only 4 to 6 are unisolvent for the polynomials of degree n, and the best of them (almost always $i + j + k \equiv 0 \pmod 6$) has a Lebesgue constant of 1.7e+03 at n = 4 and 6.5e+09 at n = 16 (table below). The lattice is nicely ordered and useless for interpolation. A single curve through such a lattice was not searched for.

**Construction 2: a stack of Padua curves.** In the layer i the points are the Padua points of degree n − i at the height $z_i$, that is the points of the curve $(-\cos((n-i+1)t), -\cos((n-i)t))$ on the grid; the layers have (n+1)(n+2)/2, n(n+1)/2, ..., 1 points and N in total (Step 2 is the case with Lobatto heights). A point of a layer lies on the curve of that layer to within 1.2e-4, the resolution of the sampled curve, checked for degrees 1 to 12. The construction has three choices: the set of heights, which layer gets which height, and the family (rotation by 90 degrees) of each layer. Heights tested: Lobatto, Gauss-Chebyshev, and a Leja sequence, each with the layer of degree n at the height of largest $|z|$ first (outward) or last (inward); for Leja the order of the sequence is the order of the layers, or its reverse. A Leja sequence starts at $z = 1$ and takes each next height where the product of the distances to the previous ones is largest, on 4001 Chebyshev-spaced candidates; for n = 10 it is 1, −1, 0, −0.5776, 0.6590, −0.8392, 0.8702, 0.3060, −0.3217, −0.9430, 0.9527. Families: one family for all the layers, alternating between the first and the second, or the cycle of the four.

The Lebesgue constant, 200 bits, each set at its own worst points (Step 5):

| n | N | Leja, cycle of 4 | Leja, alternating | Leja, one family | Leja reversed | Gauss-Chebyshev, outward | Gauss-Chebyshev, inward | Lobatto, outward | Lobatto, inward |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 10 | 6.1 | 6.1 | 6.4 | 9.5 | 6.5 | 10.7 | 6.4 | 9.5 |
| 4 | 35 | 13.0 | 15.8 | 18.8 | 39.0 | 26.0 | 62.2 | 31.1 | 41.8 |
| 6 | 84 | 27.2 | 31.6 | 37.0 | 66.1 | 137 | 379 | 166 | 239 |
| 8 | 165 | 53.0 | 53.2 | 60.4 | 382 | 558 | 2282 | 908 | 1340 |
| 10 | 286 | 83.2 | 82.2 | 91.7 | 135 | 2669 | 1.18e+04 | 4805 | 7745 |
| 12 | 455 | 105 | 108 | 121 | 376 | 1.36e+04 | 1.17e+05 | 2.70e+04 | 5.53e+04 |
| 14 | 680 | 148 | 149 | 173 | 3263 | 9.12e+04 | 9.81e+05 | 2.42e+05 | 2.82e+05 |
| 16 | 969 | 192 | 193 | 213 | 4534 | 6.85e+05 | 1.00e+07 | 2.70e+06 | 3.32e+06 |

The heights are the choice that matters: at n = 16 the Lobatto and the Gauss-Chebyshev heights give 2.7e+06 and 6.8e+05 against 213 for Leja with one family, and the same Leja heights in the reverse order give 4534, 21 times more. The rotation of the layers changes the value by at most 11 % at n = 16 (213, 193 and 192 for one family, alternating and the cycle of four) and by a factor 1.45 at most at the other degrees (n = 4: 18.8 against 13.0). Compared with QR-Fekete (the values of the table of the Results, measured with other random test points):

| n | QR-Fekete | Leja layers, cycle of 4 | ratio | parity lattice |
|---:|---:|---:|---:|---:|
| 2 | 7.0 | 6.1 | 0.87 | not run |
| 4 | 11.7 | 13.0 | 1.11 | 1696 |
| 6 | 25.3 | 27.2 | 1.07 | 9.51e+04 |
| 8 | 43.7 | 53.0 | 1.21 | 2.75e+05 |
| 10 | 80.7 | 83.2 | 1.03 | 3.33e+06 |
| 12 | 99.1 | 105 | 1.06 | 6.79e+07 |
| 14 | 162 | 148 | 0.92 | 5.67e+08 |
| 16 | 186 | 192 | 1.03 | 6.45e+09 |

![The Lebesgue constant of the geometric constructions against n, with QR-Fekete in black; the stacks with Leja heights follow it, the Lobatto and Gauss-Chebyshev heights and the parity lattice do not](assets/padua_points_3d/geometric_convergence.png)

The stack with Leja heights and the cycle of four rotations is at most 1.21 times QR-Fekete from n = 4 to 16 (1.03 at n = 16), and is below it at n = 2 and 14 (ratio 0.92 at n = 14), and its local exponent is 2.0 between n = 4 and 8 and 1.9 between n = 8 and 16, like QR-Fekete. At n = 16 the 969 points are 192.0 against 185.7, and the pattern is complete: the plot below shows the curve of each layer and the points on it. Use the buttons for the other constructions of this section.

<iframe src="../assets/padua_points_3d/cube_geometric.html" width="100%" height="560" style="border: 1px solid #ccc;" title="Interactive 3D plot of the stack of Padua curves, n = 10"></iframe>

The set of the plot is the one for n = 10 (286 points): the layers of degree 10, 9, ..., 0 at the Leja heights above, with the family fixed; the buttons show the same construction with the Lobatto heights, the parity lattice $i + j + k \equiv 0 \pmod 6$ (on the grids of n + 1, n + 2 and n + 3 points, 3.3e+06), QR-Fekete and the permutation-symmetric selection. The Leja stack drawn is the one with one family (91.7 at n = 10); the cycle of four, 83.2 at n = 10, is the best of the table.

What the measurements say, and do not say:

- A geometric set with a structure as simple as the stack of Padua curves has a Lebesgue constant at most 21 % above that of QR-Fekete for n from 4 to 16 (8 % below it at n = 14, and below it at n = 2), when the heights are a Leja sequence and the layers rotate in a cycle of four, and 14,000 times larger when they are Lobatto points (n = 16).
- The order of the heights matters as much as the set: the same Leja heights in the reverse order are 21 times worse at n = 16.
- The choice of Leja heights and of the rotation cycle was made by measuring; nothing here explains it, and no other sequence of heights was tried than Lobatto, Gauss-Chebyshev, Leja and the zeros of zeta of the ablation. The best value of each degree in the first kernel, selected among 18 variants by a screening at random points, is not used in the tables: they are the values of the second kernel, where every set was measured.

## Details

**What was not measured.** The values are lower bounds taken at 300 points per set (the 150 worst points of the grid of step π/(2n) and 150 random points), not the maximum over the cube, and no theorem is used. The exponents quoted are measured between two degrees, not fitted. The degrees above 16 were not run: the 200-bit measurement takes 44 to 74 s per set at n = 16. The symmetric selection is a greedy heuristic, and the choice of the order of the orbits (the largest volume per point) is one of several; the fraction of points in complete orbits is a measure of how far it is from a symmetric set, not of the quality of the interpolation. In the layers of Steps 2 and the ablation the Padua points are those of the first family; the rotated families were tried only in the last section.

**What the numbers say about the stacked layers.** The two-dimensional Padua set is good because the constant grows like log² n in the square. Stacking them does not preserve that: the layer at height $z_i$ has degree $n - i$ and the layers near $z = \pm 1$ have few points, and the constant measured at n = 16 is 2.7e+06. With Lobatto heights this holds; the last section shows that the same layers with Leja heights are close to QR-Fekete, so the heights are the cause and the layers are not.

**How it was run.** Python 3.13 with NumPy, SciPy and python-flint, on Kaggle (CPU), for the 200-bit values; the figure of the points (n = 8) and the double precision values quoted for n = 4 and 8 in Steps 2 to 4 were computed locally. The tables come from `padua3d_sets.csv` and `padua3d_ablation.csv`, which are the printed outputs of the two Kaggle kernels with the columns renamed; the random test points use the seed 7 (point sets), 11 (ablation) and 5 (geometric constructions) of the kernels; the geometric constructions are in `padua3d_geometric.csv` and `padua3d_lattice.csv`, and `padua3d.py` has `leja_heights`, `layered_points`, `padua_curve` and `lattice_points`. A first run of the point sets used the worst points of the QR-Fekete set for every set, which understated the others; it was discarded and the table above is the run with the worst points of each set.
