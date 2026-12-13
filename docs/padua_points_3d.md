# Interpolation points in the cube: approximate Fekete points and the Lebesgue constant

A teaching note, and the measurements behind it. In two variables the Padua points ([Padua points](padua_points.md)) give a set of (n+1)(n+2)/2 points of the square with a Lebesgue constant that grows like log² n. This page asks the same question in three variables: which N = (n+1)(n+2)(n+3)/6 points of the cube [-1, 1]³ interpolate polynomials of total degree n with the smallest Lebesgue constant, and how does that constant grow with n?

Drag the plot to rotate it and scroll to zoom. It shows the points for n = 10 (286 points), coloured by the height z. The buttons switch between the stack of Padua curves with Leja heights (with the curve of each layer), the same stack with Lobatto heights (Step 2), the parity lattice, QR-Fekete and the permutation-symmetric selection; the last section explains the first and the third construction. The plot loads Plotly from a CDN, so it needs a connection.

<iframe src="../assets/padua_points_3d/cube_geometric.html" width="100%" height="560" style="border: 1px solid #ccc;" title="Interactive 3D plot of the point sets for n = 10"></iframe>

**What is on this page.**

- Steps 1 to 5: what the Lebesgue constant is in the cube, the obvious construction (Padua points in each horizontal layer), a selection by QR factorisation with column pivoting (approximate Fekete points), the same selection forced to be symmetric, and the way every number was measured.
- Results: the Lebesgue constant for n = 2 to 16 (up to 969 points) for five point sets, with the picture of the points and the convergence plot.
- An ablation study of seven constructions, including curves in the cube and layers whose heights come from the zeros of the Riemann zeta function, with the table and the plot.
- Geometric constructions with a visible pattern (parity lattices and stacks of Padua curves with Leja heights), an interactive plot of them and the comparison with QR-Fekete up to n = 30.
- The cubature weights of the stack, computed layer by layer, and the integral of exp(x + y + z) to the machine epsilon.

**Results in short.**

| What | Result |
|---|---|
| Stacked Padua layers, n = 16 (969 points) | Lebesgue constant 2.70e+06, 11 times the value at n = 14 |
| QR-Fekete points, n = 16 | 185.7, which is 14,530 times smaller than the stacked layers |
| QR-Fekete growth | like n^1.9 between n = 4 and 8, like n^2.1 between n = 8 and 16 |
| Symmetric selections, n = 16 | 242 (permutations), 560 (signs), 928 (signs and permutations); at most 93.4 %, 91.7 % and 90.9 % of the points are in complete orbits, the others are single points |
| Layers at the heights of the zeros of zeta, n = 16 | 2.7e+09 (hourglass), 1.8e+14 and 1.1e+14 (the other two), against 2.7e+06 for Lobatto heights |
| Stack of Padua curves with Leja heights, n = 16 | 192.0 with the cycle of four rotations, 3 % above QR-Fekete; 219 with one family; 2.7e+06 with Lobatto heights |
| The same stack, n = 30 (5456 points) | 737 with the cycle of four, 831 with one family, against 784 for QR-Fekete, all at the same candidate points |
| Cubature weights of the stack, integral of exp(x+y+z) | 3.6e-15 (2.7e-16 relative) at n = 20 with one family, 7e-15 at n = 30; 0.14 s at n = 30 against 4.1 s for the dense solve; the sum of the absolute weights is 27 to 61 for n from 20 |
| Parity lattices, best rule, n = 16 | 6.5e+09 |
| Curves in the cube (cosine thread, Moebius curve) | the matrix of the thread is singular in double precision at every n tested, the one of the Moebius curve from n = 6; in 200 bits both constants are 7e+11 or more from n = 4 |

Every value is a lower bound of the Lebesgue constant, taken at test points (Step 5). A set that is better here is not proved better everywhere.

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

**A second, larger set of test points.** The 200-bit values of the tables of the Results and of the ablation use the 150 worst points of the grid of $(2n+1)^3$ points in double precision and 150 random points. For the comparison of the geometric constructions and for the degrees above 16 the maximum was searched on a larger candidate set $C_n$ in double precision: for n up to 16 the whole grid of $(2n+1)^3$ points, 3000 random points of the cube and the 12 edges at $4n + 1$ points each; for n above 16 the grid of $(n+1)^3$ points, the boundary of the grid of $(2n+1)^3$ points, 3000 random points and the 12 edges. For n up to 16 the new set contains the old one, so its values are never smaller. Where the same points are used, the double and the 200-bit values agree (192.040 and 192.04 for the cycle of four at n = 16; 52.9647 and 52.9647 at n = 8).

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

**Construction 1: parity lattices.** The direct extension of "j + k odd" to three indices: the grid with $\cos(i\pi/a)$, $\cos(j\pi/b)$, $\cos(k\pi/c)$, where (a, b, c) is a permutation of (n, n+1, n+2), and the points with $\alpha i + \beta j + \gamma k \equiv r \pmod M$ for M in 2, 3, 4, 6, 12. Every combination of coefficients from 1 to M − 1 and of r was scanned and only those with exactly N points were kept; the sets that differ by a permutation or a sign change of the axes were identified. Of the 25 to 27 different sets with N points for each n from 4 to 16, only 4 to 6 are unisolvent for the polynomials of degree n, and the best of them (almost always $i + j + k \equiv 0 \pmod 6$) has a Lebesgue constant of 1.7e+03 at n = 4 and 6.5e+09 at n = 16 (the table after this paragraph). The lattice is nicely ordered and useless for interpolation. A single curve through such a lattice was not searched for.

| n | N | rules with N points | different sets | unisolvent sets | Lebesgue constant of the best, 200 bits |
|---:|---:|---:|---:|---:|---:|
| 4 | 35 | 1800 | 27 | 6 | 1696 |
| 6 | 84 | 1728 | 25 | 4 | 9.51e+04 |
| 8 | 165 | 1728 | 25 | 5 | 2.75e+05 |
| 10 | 286 | 1800 | 27 | 6 | 3.33e+06 |
| 12 | 455 | 1728 | 25 | 4 | 6.79e+07 |
| 14 | 680 | 1728 | 25 | 5 | 5.67e+08 |
| 16 | 969 | 1800 | 27 | 4 | 6.45e+09 |

The 200-bit values of the lattices use the earlier test points (150 worst points of the grid and 150 random points).

**Construction 2: a stack of Padua curves.** In the layer i the points are the Padua points of degree n − i at the height $z_i$, that is the points of the curve $(-\cos((n-i+1)t), -\cos((n-i)t))$ on the grid; the layers have (n+1)(n+2)/2, n(n+1)/2, ..., 1 points and N in total (Step 2 is the case with Lobatto heights). A point of a layer lies on the curve of that layer to within 1.2e-4, the resolution of the sampled curve, checked for degrees 1 to 12. The construction has three choices: the set of heights, which layer gets which height, and the family (rotation by 90 degrees) of each layer. Heights tested: Lobatto, Gauss-Chebyshev, and a Leja sequence, each with the layer of degree n at the height of largest $|z|$ first (outward) or last (inward); for Leja the order of the sequence is the order of the layers, or its reverse. A Leja sequence starts at $z = 1$ and takes each next height where the product of the distances to the previous ones is largest, on 4001 Chebyshev-spaced candidates; for n = 10 it is 1, −1, 0, −0.5776, 0.6590, −0.8392, 0.8702, 0.3060, −0.3217, −0.9430, 0.9527. Families: one family for all the layers, alternating between the first and the second, or the cycle of the four.

The Lebesgue constant in double precision, each set at the same candidate points (Step 5, second rule):

| n | N | Leja, cycle of 4 | Leja, alternating | Leja, one family | Leja reversed | Gauss-Chebyshev, outward | Lobatto, outward |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 10 | 6.1 | 6.1 | 6.6 | 9.5 | 6.6 | 6.6 |
| 4 | 35 | 13.1 | 16.2 | 19.1 | 39.0 | 26.6 | 31.8 |
| 6 | 84 | 28.3 | 32.0 | 37.9 | 66.1 | 137 | 170 |
| 8 | 165 | 53.0 | 53.2 | 60.4 | 382 | 566 | 924 |
| 10 | 286 | 83.2 | 84.2 | 93.1 | 135 | 2693 | 4872 |
| 12 | 455 | 112 | 113 | 127 | 376 | 1.37e+04 | 2.72e+04 |
| 14 | 680 | 157 | 149 | 181 | 3263 | 9.12e+04 | 2.42e+05 |
| 16 | 969 | 192 | 193 | 219 | 4534 | 6.85e+05 | 2.70e+06 |

The heights are the choice that matters: at n = 16 the Lobatto and the Gauss-Chebyshev heights give 2.7e+06 and 6.8e+05 against 219 for Leja with one family, and the same Leja heights in the reverse order give 4534, 21 times more. The rotation of the layers changes the value by a factor 1.14 at n = 16 (219 for one family, 193 alternating and 192 for the cycle of four) and by 1.46 at most over the degrees measured (n = 4: 19.1 against 13.1). Compared with QR-Fekete, which was selected and measured with the same candidate points, and extended to n = 30:

| n | N | QR-Fekete | Leja, cycle of 4 | ratio | Leja, one family | ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 35 | 12.0 | 13.1 | 1.09 | 19.1 | 1.59 |
| 6 | 84 | 25.7 | 28.3 | 1.10 | 37.9 | 1.48 |
| 8 | 165 | 44.6 | 53.0 | 1.19 | 60.4 | 1.36 |
| 10 | 286 | 80.7 | 83.2 | 1.03 | 93.1 | 1.15 |
| 12 | 455 | 99.1 | 112 | 1.13 | 127 | 1.29 |
| 14 | 680 | 162 | 157 | 0.97 | 181 | 1.12 |
| 16 | 969 | 186 | 192 | 1.03 | 219 | 1.18 |
| 18 | 1330 | 262 | 219 | 0.83 | 275 | 1.05 |
| 20 | 1771 | 286 | 306 | 1.07 | 337 | 1.18 |
| 22 | 2300 | 465 | 311 | 0.67 | 368 | 0.79 |
| 24 | 2925 | 519 | 430 | 0.83 | 443 | 0.85 |
| 26 | 3654 | 596 | 496 | 0.83 | 556 | 0.93 |
| 28 | 4495 | 680 | 624 | 0.92 | 681 | 1.00 |
| 30 | 5456 | 784 | 737 | 0.94 | 831 | 1.06 |

![The Lebesgue constant of the geometric constructions against n, with QR-Fekete in black; the stacks with Leja heights follow it, the Lobatto and Gauss-Chebyshev heights and the parity lattice do not](assets/padua_points_3d/geometric_convergence.png)

The stack with Leja heights and the cycle of four rotations is between 0.97 and 1.19 times QR-Fekete for n from 4 to 16 (1.03 at n = 16, 1.19 at n = 8, 0.97 at n = 14), and between 0.67 and 1.07 times it for n from 18 to 30: it is below it at six of these seven degrees, and above it at n = 20. Its local exponent is 2.0 between n = 4 and 8, 1.9 between n = 8 and 16 and 2.1 between n = 16 and 30; QR-Fekete has 1.9, 2.1 and 2.3. At n = 30 the 5456 points give 737 against 784, and the pattern is complete.

The plot at the top of the page shows this stack: the curve of each layer and the points on it. Its buttons give the other constructions of this section.

The set of the plot is the one for n = 10 (286 points): the layers of degree 10, 9, ..., 0 at the Leja heights above, with the family fixed; the buttons show the same construction with the Lobatto heights, the parity lattice $i + j + k \equiv 0 \pmod 6$ (on the grids of n + 1, n + 2 and n + 3 points, 3.3e+06), QR-Fekete and the permutation-symmetric selection. The Leja stack drawn is the one with one family (93.1 at n = 10); the cycle of four, 83.2 at n = 10, is the best of the table.

What the measurements say, and do not say:

- A geometric set with a structure as simple as the stack of Padua curves has a Lebesgue constant at most 19 % above that of QR-Fekete for n from 4 to 16 and at most 7 % above it for n from 18 to 30, when the heights are a Leja sequence and the layers rotate in a cycle of four; with Lobatto points it is 14,500 times larger at n = 16.
- The order of the heights matters as much as the set: the same Leja heights in the reverse order are 21 times worse at n = 16.
- The choice of Leja heights and of the rotation cycle was made by measuring; nothing here explains it, and no other sequence of heights was tried than Lobatto, Gauss-Chebyshev, Leja and the zeros of zeta of the ablation. The first measurement of these sets, in 200 bits, used 150 worst points of the grid and 150 random points; with the larger candidate set of Step 5 the constants of the Leja stacks are up to 7 % higher (for instance 112.4 against 105.4 at n = 12 for the cycle of four, 157.4 against 148.3 at n = 14), so the earlier statement that the stack is below QR-Fekete at n = 14 by 8 % was a difference of test points; the comparison of record is the table above.

## Cubature on the stack, and the layer-by-layer reconstruction

The integral of the interpolant over the cube is a cubature formula with its nodes at the N points of the stack. Its weights are the integrals of the Lagrange functions: with $V$ the interpolation matrix of Step 1 and $m_k = \int \Phi_k$, the vector of the weights solves $V^{\mathsf T} w = m$, which costs $O(N^3)$ operations with a dense solver, and N = 5456 at n = 30. The stack allows a faster way. Write the interpolant in the Newton form in z, $p(x, y, z) = \sum_{i=0}^{n} \omega_i(z)\, r_i(x, y)$, with $\omega_i(z) = \prod_{l<i}(z - z_l)$ and $r_i$ a polynomial of total degree $n - i$ in (x, y). The layer i has $\omega_l(z_i) = 0$ for $l > i$, so the values of the layer i give $r_i$ once the lower terms are subtracted:

$$ r_i = \frac{1}{\omega_i(z_i)}\, \mathcal{P}_{n-i}\Bigl[ f(\cdot, \cdot, z_i) - \sum_{l<i} \omega_l(z_i)\, r_l \Bigr] , $$

where $\mathcal{P}_m$ is the two-variable Padua formula of [the page on the points in two variables](padua_points.md) (the coefficients $c'_j$ of the layer, with the correction of the coefficient $(m, 0)$). The reconstruction is a loop on the layers, each step an ordinary two-variable interpolation. The weights come from the same recursion run backwards: the integral is $\sum_i \int\omega_i \cdot \sum_j m_j c^{(i)}_j$, and the adjoint of each step (the transposed matrices of $\mathcal{P}_m$ and of the evaluation of $r_l$ at the points of the layer i) gives the weight of each point. The cost is a few matrix products per pair of layers, $O(n^6)$ operations in the worst case but with small matrices, against $O(n^9)$ for the dense solve. The code is `padua3d_stack.py`: the class `Stack` has `reconstruct`, `evaluate` and `cubature_weights`, and `dense_weights` is the reference.

Measured with the stack of Leja heights and one family, double precision (the dense solve is `numpy.linalg.solve` on the matrix of Step 1, with the time of building it):

| n | N | layer by layer (s) | dense solve (s) | largest difference of the weights | error of the integral, layer by layer | error, dense solve | relative error, layer by layer | sum of the absolute weights | smallest weight |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 35 | 0.010 | 0.003 | 1.3e-15 | 3.06e-01 | 3.06e-01 | 2.36e-02 | 18.4 | -1.27 |
| 6 | 84 | 0.003 | 0.001 | 1.1e-15 | 6.61e-04 | 6.61e-04 | 5.09e-05 | 20.2 | -0.61 |
| 8 | 165 | 0.008 | 0.003 | 3.3e-15 | 1.88e-04 | 1.88e-04 | 1.45e-05 | 39.9 | -0.86 |
| 10 | 286 | 0.008 | 0.007 | 1.8e-15 | 6.93e-06 | 6.93e-06 | 5.34e-07 | 29.1 | -0.36 |
| 12 | 455 | 0.010 | 0.011 | 1.8e-15 | 6.40e-08 | 6.40e-08 | 4.93e-09 | 25.7 | -0.35 |
| 14 | 680 | 0.011 | 0.025 | 8.3e-16 | 3.63e-10 | 3.63e-10 | 2.79e-11 | 25.8 | -0.26 |
| 16 | 969 | 0.017 | 0.069 | 2.0e-15 | 3.13e-12 | 3.11e-12 | 2.41e-13 | 38.9 | -0.26 |
| 18 | 1330 | 0.022 | 0.105 | 2.4e-15 | 5.33e-14 | 4.26e-14 | 4.10e-15 | 61.5 | -0.30 |
| 20 | 1771 | 0.036 | 0.215 | 2.1e-15 | 3.55e-15 | 2.13e-14 | 2.74e-16 | 44.2 | -0.12 |
| 22 | 2300 | 0.040 | 0.391 | 1.4e-15 | 5.33e-15 | 5.33e-14 | 4.10e-16 | 34.0 | -0.09 |
| 24 | 2925 | 0.086 | 0.732 | 2.1e-15 | 3.55e-15 | 6.57e-14 | 2.74e-16 | 56.0 | -0.21 |
| 26 | 3654 | 0.103 | 1.349 | 2.2e-15 | 5.33e-15 | 6.04e-14 | 4.10e-16 | 50.6 | -0.10 |
| 28 | 4495 | 0.120 | 2.468 | 3.2e-15 | 3.55e-15 | 7.10e-14 | 2.74e-16 | 53.8 | -0.12 |
| 30 | 5456 | 0.137 | 4.081 | 2.4e-15 | 7.11e-15 | 1.56e-13 | 5.47e-16 | 54.7 | -0.12 |

For the cycle of four rotations the values from n = 16 are:

| n | error of the integral, layer by layer | relative | sum of the absolute weights | smallest weight |
|---:|---:|---:|---:|---:|
| 16 | 9.72e-12 | 7.49e-13 | 33.8 | -0.20 |
| 18 | 1.74e-13 | 1.34e-14 | 63.0 | -0.36 |
| 20 | 8.88e-15 | 6.84e-16 | 39.4 | -0.21 |
| 22 | 8.88e-15 | 6.84e-16 | 27.5 | -0.08 |
| 24 | 7.11e-15 | 5.47e-16 | 50.2 | -0.23 |
| 26 | 1.42e-14 | 1.09e-15 | 50.2 | -0.12 |
| 28 | 8.88e-15 | 6.84e-16 | 57.0 | -0.19 |
| 30 | 7.11e-15 | 5.47e-16 | 60.5 | -0.16 |

![Left: the error of the integral of exp(x + y + z) over the cube against n, layer by layer and with the dense solve, for the two choices of the families; the dotted line is the machine epsilon times the integral. Right: the time of the weights against the number of points](assets/padua_points_3d/cubature.png)

What the table shows:

- The weights of the layer-by-layer algorithm and of the dense solve agree to 3.3e-15 at worst (every n and both family rules, 28 runs), so the algorithm computes the same weights.
- The error of the integral of exp(x + y + z), whose value is $(2\sinh 1)^3 = 12.9$, falls from 3e-1 at n = 4 to 3.6e-15 at n = 20 with one family, which is 2.7e-16 relative, and stays between 3.6e-15 and 7.1e-15 up to n = 30 (2.7e-16 to 5.5e-16 relative). With the cycle of four it is between 7.1e-15 and 1.4e-14 for n from 20 to 30. The function is entire, so up to about n = 18 the error is the truncation of the polynomial, and after that it is rounding.
- The layer-by-layer weights are more accurate than the dense ones, which give 2.1e-14 at n = 20 and up to 1.6e-13 at n = 30.
- The time at n = 30 is 0.14 s against 4.1 s, 30 times less; the two are equal at n = 12 and the layer-by-layer one is faster from n = 14 (N = 680). The reconstruction of the interpolant from the values takes 0.09 s at n = 30, the interpolation error of exp(x + y + z) on 500 random points is 5.7e-14, and the value at the nodes is reproduced to 7e-14.
- The cubature is not stable in the sense of the two-variable one: the sum of the absolute weights is between 18 and 63 for n from 4 to 30 (the volume of the cube is 8) and does not tend to 8, and the smallest weight is between −0.08 and −1.75. For n from 20 the sum is between 27 and 61, which fits a floor of 3e-15 to 1e-14: about $10^{-16} \times 60 \times$ the size of the values. The measured error is that of one smooth function; no bound for other functions is claimed.

## Details

**What was not measured.** The values are lower bounds taken at 300 points per set (the 150 worst points of the grid of step π/(2n) and 150 random points), not the maximum over the cube, and no theorem is used. The exponents quoted are measured between two degrees, not fitted. The 200-bit measurement was run up to n = 16 (44 to 74 s per set); the degrees 18 to 30 were measured in double precision on the larger candidate set of Step 5, only for QR-Fekete and the two Leja stacks, and the symmetric selections, the Lobatto and Gauss-Chebyshev stacks and the parity lattices were not run above n = 16. The symmetric selection is a greedy heuristic, and the choice of the order of the orbits (the largest volume per point) is one of several; the fraction of points in complete orbits is a measure of how far it is from a symmetric set, not of the quality of the interpolation. In the layers of Steps 2 and the ablation the Padua points are those of the first family; the rotated families were tried only in the last section.

**What the numbers say about the stacked layers.** The two-dimensional Padua set is good because the constant grows like log² n in the square. Stacking them does not preserve that: the layer at height $z_i$ has degree $n - i$ and the layers near $z = \pm 1$ have few points, and the constant measured at n = 16 is 2.7e+06. With Lobatto heights this holds; the last section shows that the same layers with Leja heights are close to QR-Fekete, so the heights are the cause and the layers are not.

**How it was run.** Python 3.13 with NumPy, SciPy and python-flint, on Kaggle (CPU), for the 200-bit values; the figure of the points (n = 8) and the double precision values quoted for n = 4 and 8 in Steps 2 to 4 were computed locally. The tables come from `padua3d_sets.csv` and `padua3d_ablation.csv`, which are the printed outputs of the two Kaggle kernels with the columns renamed; the random test points use the seed 7 (point sets), 11 (ablation) and 5 (geometric constructions) of the kernels; the geometric constructions are in `padua3d_geometric.csv` and `padua3d_lattice.csv`, and `padua3d.py` has `leja_heights`, `layered_points`, `padua_curve` and `lattice_points`. The comparison of the Lebesgue constants on the larger candidate set (up to n = 30) is `padua3d_unified.csv` (seed 9), the cubature weights and the timings are `padua3d_cubature.csv` (seed 3 for the 500 random points), both from Kaggle CPU kernels in double precision, and the layer-by-layer reconstruction and weights are `padua3d_stack.py`; the tests of the weights against the dense solve were also run locally for n up to 12. A first run of the point sets used the worst points of the QR-Fekete set for every set, which understated the others; it was discarded and the table above is the run with the worst points of each set.

**Historical and philosophical note: Pythagorean proportions.** For the Pythagoreans, integer numerical ratios governed both music and the cosmos. In this construction, each layer is generated by harmonic frequencies ($m$ and $m+1$, cosines of integer multiples) whose interplay traces Lissajous-like curves on the horizontal planes, stacked along the $z$-axis at the heights of a Leja sequence. Furthermore, the number of points in each layer of degree $m$, $(m+1)(m+2)/2$, is literally the sequence of triangular numbers, one of the sacred symbols of the Pythagorean school, famously embodied in the Tetraktys.
