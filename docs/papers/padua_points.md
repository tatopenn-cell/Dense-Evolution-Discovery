# The Padua points in two variables, a fast implementation, and stacks of Padua curves in three variables

Salvatore Pennacchio, December 2026.

[Download the paper as a PDF](assets/padua/padua_points.pdf)

## Abstract

The Padua points are a set of (n+1)(n+2)/2 points of the square, the first known near-optimal set for interpolating with polynomials of total degree n [1]. We implement them in a header-only C++17 file (points of the four families on any rectangle, the weights of the cubature for the Chebyshev measure and for the Lebesgue measure, the interpolant) with a construction in O(n² log n) operations by real fast Fourier transforms; against the construction by a product of three matrices it takes 2.2 times less time at n = 160 and 2.6 times less at n = 640, with the same interpolant to 1.1·10⁻¹³ relative. We measure the Lebesgue constant of the set for n up to 24: its maximum is always at a vertex of the square, it is 2 for n = 1, 3 for n = 2 and 9.87 for n = 24, and the expression (4/π²) log² n of the poster is exceeded by a factor 2.4 at n = 24. In three variables there is no known set of the same kind. We ask for N = (n+1)(n+2)(n+3)/6 points of the cube with a construction that can be read from a picture, as the generating curve of the Padua points can in two variables, and measure the Lebesgue constant of each candidate for n up to 30 (5456 points). Parity lattices on three Chebyshev-Lobatto grids reach 6.5·10⁹ at n = 16. A stack of Padua sets of degrees n, n−1, ..., 0 at heights that are a Leja sequence reaches 192.0 at n = 16 with a cycle of four rotations of the layers, against 185.7 for the approximate Fekete points selected by a QR factorisation, which have no pattern, and 737 against 784 at n = 30; with Lobatto heights the same stack reaches 2.70·10⁶ at n = 16. We compute the cubature weights of the stack layer by layer, 30 times faster than a dense solve at n = 30 and with the same weights to 3.3·10⁻¹⁵; they integrate exp(x + y + z) over the cube with an error of 3.6·10⁻¹⁵ (2.7·10⁻¹⁶ relative) at n = 20 and at most 1.4·10⁻¹⁴ up to n = 30, with a sum of the absolute weights between 27 and 61. In four variables the same stacking gives, at n = 8 (495 points), a constant of 283.7 against 123.1 for the QR-Fekete points. We state what was not measured.

## 1. The points and their generating curve

**Plan.** Sections 1 to 6 follow the poster [1] (Part I, two variables, with our implementation and measurements); Sections 7 to 11 are Part II, in three variables, in the order problem, reference for the check, result, reproduction and declared limits. Section 12 (Part III) is a shorter note on four variables.

The Chebyshev-Lobatto points of degree m are $\cos(j\pi/m)$, $j = 0, \dots, m$. The Padua points of degree n are the points of the grid of the Chebyshev-Lobatto points of degrees n and n+1 for which the sum of the two indices is odd [1],

```latex
\mathrm{Pad}_n = \Bigl\{ \bigl(\cos\tfrac{j\pi}{n},\, \cos\tfrac{k\pi}{n+1}\bigr) : 0 \le j \le n,\ 0 \le k \le n+1,\ j + k \ \text{odd} \Bigr\} ,
```

and their number is $(n+1)(n+2)/2 = \dim \mathbb{P}_n^2$, the dimension of the polynomials of total degree at most n in two variables. The same points are where the curve g below crosses itself or touches the boundary of the square

```latex
g(t) = \bigl(-\cos((n+1)t),\, -\cos(nt)\bigr), \qquad t \in [0, \pi] ,
```

so the set has a structure that can be seen on a picture (Figure 1). Applying the rotations of 90 degrees to the set gives four families [1]. We call the points $(\cos(j\pi/n), \cos(k\pi/(n+1)))$ the family 0, and the family r the rotation of r times 90 degrees. A point is a vertex of the square if both its coordinates are $\pm 1$, an edge point if one is, and an interior point otherwise. We checked numerically, for the degrees 1 to 12, that every point of the family 0 lies on the curve g, within the resolution of the sampled curve (1.2·10⁻⁴).

![The Padua points for n = 12 and n = 13 on the generating curve, interior points as circles, edge points as squares, vertices as triangles](assets/padua/padua_points.png)

*Figure 1. The set for n = 12 and n = 13 with the curve that passes through it.*

## 2. The interpolant and its basis

The weights of the cubature for the Chebyshev measure $d\mu = dx_1 dx_2 / (\pi^2 \sqrt{(1-x_1^2)(1-x_2^2)})$ are [1]

```latex
w_\xi = \frac{1}{n(n+1)} \cdot \begin{cases} 1/2 & \xi \ \text{a vertex} \\ 1 & \xi \ \text{an edge point} \\ 2 & \xi \ \text{an interior point,} \end{cases}
```

and the formula is exact for the polynomials of total degree at most 2n that are orthogonal to $T_{2n}(x_1)$ for $\mu$ [1]. Let $T^*_0 = 1$, $T^*_k = \sqrt{2}\,T_k$ and $\Theta_j(x) = T^*_{j_1}(x_1)\,T^*_{j_2}(x_2)$ for $j = (j_1, j_2)$ with $j_1 + j_2 \le n$: the basis of $\mathbb{P}_n^2$ orthonormal for $\mu$. The set is unisolvent, and the Lagrange polynomials are [1]

```latex
L_\xi(x) = w_\xi \bigl( K_n(\xi, x) - T_n(\xi_1) T_n(x_1) \bigr), \qquad K_n(x, y) = \sum_{|j| \le n} \Theta_j(x) \Theta_j(y) .
```

The interpolant is $\mathcal{L}_n f = \sum_{|j| \le n} c'_j \Theta_j$, with

```latex
c_j = \sum_{\xi \in \mathrm{Pad}_n} w_\xi\, f(\xi)\, \Theta_j(\xi), \qquad c'_j = c_j \ \ (j \ne (n, 0)), \qquad c'_{(n,0)} = \tfrac{1}{2}\, c_{(n,0)} .
```

For a rectangle $[a_1, b_1] \times [a_2, b_2]$ the points are the images of those of the square by the affine map of the rectangle, the weights for the Chebyshev measure are the same, and the interpolant is evaluated at the argument mapped back to the square.

## 3. The Lebesgue constant

The norm of the interpolation operator on the continuous functions of the square, the Lebesgue constant, is

```latex
\Lambda_n = \max_{x \in [-1,1]^2} \sum_{\xi \in \mathrm{Pad}_n} |L_\xi(x)| ,
```

and the interpolation error is at most $(1 + \Lambda_n)$ times the error of the best polynomial of degree n [1]. The poster states that $\Lambda_n = O(\log^2 n)$, citing [2], that this is the optimal order of growth [3], and conjectures that $\Lambda_n \lesssim (4/\pi^2) \log^2 n$, reached at a vertex of the square [1].

We measured it. For each n from 1 to 24 and the families 0 and 1, we evaluated $\sum_\xi |L_\xi(x)|$ on the grid $x = (\cos(a\pi/(3n)), \cos(b\pi/(3n)))$, $0 \le a, b \le 3n$, with the interpolants of the unit vectors in the code of Section 4; the formula of Section 2, in the program of Appendix A, gives the same values. The maximum on the grid is always at a vertex of the square and it is the same for the two families.

| n | measured maximum (family 0 and 1) | at a vertex | $(2\log(n+1)/\pi + 1.1)^2$ | $(4/\pi^2)\log^2 n$ | measured / poster |
|---:|---:|---|---:|---:|---:|
| 1 | 2.0000 | yes | 2.3755 | 0 | - |
| 2 | 3.0000 | yes | 3.2378 | 0.1947 | 15.41 |
| 3 | 3.7761 | yes | 3.9305 | 0.4892 | 7.72 |
| 4 | 4.4097 | yes | 4.5139 | 0.7789 | 5.66 |
| 6 | 5.4175 | yes | 5.4700 | 1.3011 | 4.16 |
| 8 | 6.2135 | yes | 6.2440 | 1.7525 | 3.54 |
| 12 | 7.4494 | yes | 7.4687 | 2.5025 | 2.98 |
| 16 | 8.4074 | yes | 8.4314 | 3.1155 | 2.70 |
| 20 | 9.1971 | yes | 9.2307 | 3.6372 | 2.53 |
| 24 | 9.8725 | yes | 9.9175 | 4.0934 | 2.41 |

*Table 1. The Lebesgue constant of the Padua points, family 0 and 1 (the same value), on the grid of step $\pi/(3n)$.*

![The Lebesgue constant of the Padua points against n, measured, with the expression of the poster and a fitted expression](assets/padua/lebesgue_2d.png)

*Figure 2. The Lebesgue constant of the Padua points.*

The values are 2 at n = 1 and 3 at n = 2, they stay below $(2\log(n+1)/\pi + 1.1)^2$ for every n measured, an expression that we fitted to these values and that is not proved, and they exceed $(4/\pi^2)\log^2 n$ at every n measured, by a factor that falls from 15.4 at n = 2 to 2.4 at n = 24. The expression of the poster describes the growth, and the measured values are not below it. The measurement is a maximum over a grid, not over the whole square.

## 4. Numerical implementation

The coefficients $c_j$ of Section 2 are sums over the points, and the points are on a grid: $\xi = (\cos(j\pi/n), \cos(k\pi/(n+1)))$ with $j + k$ odd, so that

```latex
\Theta_{(j_1, j_2)}(\xi) = s(j_1)\, s(j_2) \cos\frac{\pi j_1 j}{n} \cos\frac{\pi j_2 k}{n+1}, \qquad s(0) = 1, \ s(q) = \sqrt{2} \ (q \ge 1) .
```

Let $F_{jk} = w_\xi f(\xi)$ at the points and 0 where $j + k$ is even. Then $c_{(j_1, j_2)} = s(j_1) s(j_2) \sum_k \cos(\pi j_2 k/(n+1)) \sum_j F_{jk} \cos(\pi j_1 j/n)$: a cosine sum along j for each k, then a cosine sum along k for each $j_1$. A cosine sum of length $m+1$, $y_q = \sum_{j=0}^{m} g_j \cos(\pi j q/m)$, is half the real part of the discrete Fourier transform of length 2m of the sequence $g_0, \dots, g_m, g_{m-1}, \dots, g_1$ with the two end values doubled. The construction takes $n + 2$ transforms of length $2n$ and $n + 1$ of length $2(n+1)$, that is $O(n^2 \log n)$ operations, against $O(n^3)$ for the product of three matrices. This is the fast algorithm that the poster names [1].

We implemented it in the header `boost/math/interpolators/padua.hpp` of Boost.Math [4] (C++17, header only), using the real FFT of the library. The header has `padua_points`, `padua_lebesgue_weights` and the class `padua_interpolant`, with the family and the rectangle as options, with the policy of the library for the errors, and Python bindings. The evaluation of the interpolant at one point takes $O(n^2)$ operations, by Clenshaw's recurrence in each variable with no memory allocation, and `integrate()` returns the integral of the interpolant over the rectangle in $O(n^2)$ operations from the coefficients. Table 2 gives the time of the construction in double precision against the product of three matrices, on one machine.

| n | points | product of three matrices (ms) | real FFT (ms) | largest relative difference of the interpolants |
|---:|---:|---:|---:|---:|
| 10 | 66 | 0.005 | 0.013 | 2.5e-15 |
| 20 | 231 | 0.024 | 0.033 | 3.3e-15 |
| 40 | 861 | 0.126 | 0.126 | 6.8e-15 |
| 80 | 3321 | 0.908 | 0.651 | 1.0e-14 |
| 160 | 13041 | 5.69 | 2.57 | 2.3e-14 |
| 320 | 51681 | 39.8 | 27.4 | 6.0e-14 |
| 640 | 205761 | 285 | 110 | 1.1e-13 |

*Table 2. The time of the construction of the interpolant, double precision, gcc 13 with -O2, one session on a cloud CPU; the last column is the largest relative difference between the two interpolants on a set of points.*

The two constructions break even at n = 40; the transform is slower for the small degrees and 2.2 and 2.6 times faster at n = 160 and 640. The times of a second session differed by up to 60 % at n = 320 (17 and 27 ms). The weights for the Lebesgue measure are still computed in $O(n^3)$ operations.

## 5. Accuracy of the interpolant

The coordinates and the weights for the Chebyshev measure of the four families, n = 1 to 40 (49,360 points), differ from the value computed in 300 bits by at most 1.382 ulp and 0.495 ulp. A polynomial of degree n is reproduced by the interpolant to 4.4·10⁻¹³ at worst for n up to 40, and $\exp(x_1 + x_2)$ is interpolated to 4·10⁻¹⁴ at n = 20, on the four families. The interpolant on the rectangle $[0, 2] \times [-1, 3]$ was tested on the four families, in double and in 100 digits. Table 3 is a function analytic on the square, $\mathrm{Re}\,{}_2F_1(2.5, 3.5; 4.5; z)$ with $z = 0.4 x_1 + 0.4 i x_2$, and the largest error on 500 random points against a reference computed in arbitrary precision (the Python implementation of the same algorithm).

| n | Padua points | tensor grid (n+1)² | largest error |
|---:|---:|---:|---:|
| 4 | 15 | 25 | 1.5e-1 |
| 8 | 45 | 81 | 8.2e-3 |
| 12 | 91 | 169 | 2.3e-4 |
| 16 | 153 | 289 | 5.6e-6 |
| 20 | 231 | 441 | 1.6e-7 |
| 36 | 703 | 1369 | 9.4e-14 |

*Table 3. The error of the interpolant of an analytic function against the number of points.*

The error falls by a constant factor for each step of n down to about 2·10⁻¹⁴, where it is flat from n = 38 to n = 40. A use where the interpolant is the reason for the set: the function ${}_2F_1(1.5, 120.5; 110.25; z)$ on the patch $[1.3, 1.7] \times [0.3, 0.7]$ of the complex plane cannot be evaluated in double precision at the centre by the routine we tried, which returns `nan`. It was evaluated only at the nodes, with an arbitrary-precision evaluator, one interpolant was built for the real part and one for the imaginary part, and the relative error against the reference on 301 points is 9.5·10⁻¹² at worst with n = 20 (231 nodes) and 7.1·10⁻¹⁵ with n = 28, on each of the four families. The interpolant does not repair a node where the evaluation fails: it inherits the error.

## 6. Nontensorial Clenshaw-Curtis cubature

The integral of the interpolant over the square is a cubature formula for the Lebesgue measure $dx_1 dx_2$ with its nodes at the Padua points [1, 5],

```latex
\int_{[-1,1]^2} \mathcal{L}_n f \, dx = \sum_{|j| \le n} c'_j\, m_j = \sum_{\xi \in \mathrm{Pad}_n} \lambda_\xi f(\xi), \qquad \lambda_\xi = w_\xi \sum_{|j| \le n} m'_j\, \Theta_j(\xi) ,
```

where $m_j = m(j_1)\,m(j_2)$ with the Chebyshev moments $m(0) = 2$, $m(k) = 0$ for odd k and $m(k) = 2\sqrt{2}/(1 - k^2)$ for even k, and $m'_j = m_j$ except that $m'_{(n,0)}$ is halved. The formula is exact for the polynomials of total degree at most n. Some of the weights are negative, and the sum of their absolute values tends to 4, the area of the square [5]. Measured, in double precision:

| What | Result |
|---|---|
| sum of $\lambda_\xi$ | 4 to 12 digits, n = 15 and 40 |
| sum of $\lvert\lambda_\xi\rvert$ | 4.000886 at n = 15, 4.000020 at n = 40 |
| error of the integral of $\exp(x_1 + x_2)$ over the square | 8.9·10⁻¹⁶ at n = 15, 1.8·10⁻¹⁵ at n = 40 |
| weights against the solution of the linear system that integrates every monomial of degree at most n exactly, n = 1 to 12, four families | 1.8·10⁻⁸⁴ (300 bits) |
| weights against the formula in 300 bits, n up to 40 | 1.6·10⁻¹⁴ of $1/(n(n+1))$ |

*Table 4. The cubature for the Lebesgue measure.*

The weights are the nodes and the weights of a discretisation of an integral equation on a rectangle: a Fredholm equation of the second kind with the kernel $\exp(x_1 y_1 + x_2 y_2)$ on $[0, 1] \times [0, 2]$, discretised at n = 16 (153 nodes), has the error 4.1·10⁻¹⁰ at the nodes and 9.9·10⁻¹¹ relative on a 21 by 21 grid for the interpolant of the solution.

## 7. Problem: the same question in three variables

The polynomials of total degree at most n in three variables have dimension $N = \binom{n+3}{3} = (n+1)(n+2)(n+3)/6$. We look for N points of the cube $[-1, 1]^3$ that interpolate them with a small Lebesgue constant, and, as in two variables, with a construction that can be read from a picture. We use the basis $\Phi_{ijk}(x, y, z) = \varphi_i(x)\varphi_j(y)\varphi_k(z)$, $i + j + k \le n$, with $\varphi_0 = 1$ and $\varphi_k = \sqrt{2}\,T_k$. For points $p_1, \dots, p_N$ the interpolation matrix is $V_{am} = \Phi_m(p_a)$, the Lagrange functions are found from $V^{\mathsf{T}} \ell(x) = \Phi(x)$, and

```latex
\Lambda_n = \max_{x \in [-1,1]^3} \sum_{a=1}^{N} |\ell_a(x)| .
```

The poster has no three-variable result, and we found none in the sources we read; we do not know whether a three-variable set with the properties of the Padua points exists. We compare constructions by measuring $\Lambda_n$.

**Proposition.** Let $z_0, \dots, z_n$ be distinct. The N points $(x, y, z_i)$, $(x, y) \in \mathrm{Pad}_{n-i}$, $i = 0, \dots, n$ (with $\mathrm{Pad}_0$ the single point $(0, 0)$), are unisolvent for the polynomials of total degree at most n, for every choice of the family of each layer.

*Proof.* The number of points is $\sum_{m=0}^{n} (m+1)(m+2)/2 = N$. Let p of degree at most n vanish on the points. Then $p(\cdot, \cdot, z_0)$ has degree at most n in (x, y) and vanishes on $\mathrm{Pad}_n$, which is unisolvent [1], so it is zero, and $p = (z - z_0) p_1$ with $p_1$ of degree at most n−1. As $z_i \ne z_0$, $p_1$ vanishes on the layers $i \ge 1$, and the same argument applies to $p_1$ and the layer 1, then to the next. After n + 1 steps p = 0. ∎

## 8. Reference for the check

**How the constants were measured.** The maximum of the Lebesgue function cannot be found exactly, so every value is a lower bound taken at test points. For each set: (1) the set is built in double precision and its coordinates are used as they are; (2) the Lebesgue function is computed in double precision on the Chebyshev-Lobatto grid with $(2n+1)^3$ points, and the 150 worst points of that grid are kept, with 150 random points of the cube; (3) the Lebesgue function at these 300 points is computed again in 200 bits (ball arithmetic) from the solution of $V^{\mathsf{T}} \ell = \Phi$, and its largest value is reported. Every set is tested at its own worst points. A first run of the point sets used the worst points of the QR-Fekete set for every set, which understated the others; it was discarded. The two kernels that measured the sets and the ablation drew different random points, so the same set can differ in the second digit between two tables.

**The reference set.** The approximate Fekete points are chosen among the Chebyshev-Lobatto grid with $(n+1)^3$ points by the QR factorisation of $V^{\mathsf{T}}$ with column pivoting, which takes at each step the candidate whose column is longest after projecting out the ones already chosen, a greedy maximisation of $|\det V|$. A Fekete set maximises $|\det V|$ and its Lebesgue function is at most N. The QR-Fekete points are the reference because they are numerical and have the smallest constants of the sets we measured, not because they are optimal. **The symmetric variants** take the grid points in orbits of a group of the cube (signs of the coordinates, permutations of the coordinates, or both), choose at each step the orbit that adds the most volume per point among those that fit in the number of points still missing, and take a single point when none does.

**The baseline.** The stack of Padua sets with Lobatto heights: the layer $i$ has the Padua points of degree $n - i$ at the height $z_i$, with the heights $\cos(i\pi/n)$ taken by decreasing $|z|$.

**A second rule for the test points.** The values of Tables 5, 6 and 9 use the rule above. For the comparison of the geometric constructions and for the degrees above 16, the maximum was searched in double precision on a larger candidate set $C_n$: for n up to 16 the whole grid of $(2n+1)^3$ Chebyshev-Lobatto points, 3000 random points of the cube and the 12 edges at $4n + 1$ points each; for n above 16 the grid of $(n+1)^3$ points, the boundary of the grid of $(2n+1)^3$ points, 3000 random points and the 12 edges. For n up to 16 the new set contains the old one, so its values are never smaller: with it the constants of the Leja stacks are up to 7 % higher than with the first rule (112.4 against 105.4 at n = 12 and 157.4 against 148.3 at n = 14, for the cycle of four). Where the same points are used, double precision and 200 bits agree (192.040 and 192.04 for the cycle of four at n = 16; 52.9647 and 52.9647 at n = 8). Tables 7 and 8 and Figure 7 use the second rule, with the symmetric selections of the module `padua3d.py`.

## 9. Result

### 9.1 The approximate Fekete points and their symmetric variants

The Lebesgue constant, 200 bits, each set at its own worst points (N is the number of points):

| n | N | QR-Fekete | permutations | signs | signs and permutations | stack, Lobatto heights |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 10 | 7.0 | 7.0 | 9.5 | 23.0 | 6.4 |
| 4 | 35 | 11.7 | 11.5 | 18.7 | 21.9 | 31.1 |
| 6 | 84 | 25.3 | 25.2 | 39.2 | 48.8 | 166 |
| 8 | 165 | 43.7 | 49.0 | 70.3 | 77.5 | 908 |
| 10 | 286 | 80.7 | 84.1 | 143 | 164 | 4805 |
| 12 | 455 | 99.1 | 174 | 174 | 172 | 2.70e+04 |
| 14 | 680 | 162 | 208 | 303 | 266 | 2.42e+05 |
| 16 | 969 | 186 | 242 | 560 | 928 | 2.70e+06 |

*Table 5. The Lebesgue constant, 200 bits, first rule for the test points.*

![The point sets for n = 8: stacked Padua layers, QR-Fekete points and the QR-Fekete points forced to be symmetric under permutations of the coordinates; each set has 165 points](assets/padua/points_n8.png)

*Figure 3. The sets for n = 8.*

![The Lebesgue constant of the five sets against n, with a reference line 0.7 n²](assets/padua/convergence.png)

*Figure 4. The Lebesgue constant of the five sets against n.*

The QR-Fekete constant grows like a power of n: the exponent between n = 4 and 8 is 1.90 and between n = 8 and 16 is 2.09. The stack with Lobatto heights grows much faster, with local exponents 4.9 and 11.5; at n = 16 it is 14,530 times larger. The selection symmetric for permutations stays within a factor 1.3 of QR-Fekete (242 against 186 at n = 16), the other two are worse, with local exponents 3.0 and 3.6 between n = 8 and 16. The symmetric selections are not symmetric sets: at n = 16 the fraction of the points in complete orbits is 93.4 % for permutations, 91.7 % for signs and 90.9 % for both, the others being single points. Figure 5 is the Lebesgue function itself on the plane z = 0 for n = 8.

![The Lebesgue function on the plane z = 0 for n = 8: stacked Padua layers (maximum 907.8) and QR-Fekete points (maximum 28.2 on the plane)](assets/padua/lebesgue_function_n8.png)

*Figure 5. The Lebesgue function on the plane z = 0.*

### 9.2 Ablation: curves and layers at the zeros of zeta

Seven constructions of N points, each measured at its own worst points (when the double precision matrix is not usable, the 150 test points are random points of the fine grid): (1) a thread, N points on the curve $(\cos(nt), \cos((n+1)t), \cos((n+2)t))$ with t equally spaced in $[0, \pi]$; (2) a Moebius-like curve $(\cos((n+1)t + \mu), \cos((n+3)t - \mu), \cos((2n+1)t + \mu/2))$, $\mu = 0.35 \sin t$, with t at the Chebyshev nodes; (3) to (5) layers of Padua sets whose heights come from the first zeros $\gamma_k$ of the Riemann zeta function (the positive zeros mapped to $[-1, 1]$ by a cosine; the zeros with both signs on a linear scale; the same with a cosine map, "hourglass"); (6) the stack with Lobatto heights; (7) QR-Fekete.

| n | 1 thread | 2 Moebius curve | 3 zeros +t_k, cosine | 4 zeros ±t_k, linear | 5 hourglass | 6 Lobatto layers | 7 QR-Fekete |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 9.20e+17 | 629 | 9.4 | 12.0 | 6.4 | 6.4 | 7.0 |
| 4 | 4.81e+17 | 7.11e+11 | 147 | 348 | 60.1 | 31.1 | 11.5 |
| 6 | 2.88e+18 | 1.90e+19 | 3445 | 1.02e+04 | 1632 | 166 | 25.3 |
| 8 | 6.05e+32 | 4.91e+27 | 1.01e+05 | 5.67e+05 | 1.20e+04 | 908 | 43.7 |
| 10 | 1.61e+34 | 6.02e+35 | 8.69e+06 | 4.25e+07 | 5.79e+05 | 4805 | 80.7 |
| 12 | singular | 5.66e+39 | 8.79e+08 | 5.74e+09 | 1.40e+06 | 2.70e+04 | 99.1 |
| 14 | singular | 5.23e+46 | 1.01e+11 | 1.05e+12 | 2.51e+07 | 2.42e+05 | 162 |
| 16 | singular | 8.00e+52 | 1.80e+14 | 1.11e+14 | 2.70e+09 | 2.70e+06 | 186 |

*Table 6. The Lebesgue constant of the ablation, 200 bits, first rule for the test points.*

![The Lebesgue constant of the seven constructions against n](assets/padua/ablation.png)

*Figure 6. The seven constructions of the ablation.*

A curve through N points is the worst choice: the matrix of the thread is singular in double precision at every n tested, and in 200 bits its constant is $7 \cdot 10^{11}$ or more from n = 4 (a division by zero at n ≥ 12). The heights from the zeros of zeta are worse than the Lobatto heights: at n = 16 the hourglass is 1000 times larger, and the two others $7 \cdot 10^{7}$ and $4 \cdot 10^{7}$ times.

### 9.3 Geometric constructions

**Parity lattices.** The direct extension of "j + k odd": the points $(\cos(i\pi/a), \cos(j\pi/b), \cos(k\pi/c))$ of the grid with (a, b, c) a permutation of (n, n+1, n+2) for which $\alpha i + \beta j + \gamma k \equiv r \pmod M$, with M in 2, 3, 4, 6, 12, the coefficients from 1 to M − 1 and every r. We kept the combinations with exactly N points and identified the sets that differ by a permutation or a sign change of the axes. The best unisolvent set, almost always $i + j + k \equiv 0 \pmod 6$, has the constants of Table 9: the lattice is regular and useless for interpolation.

| n | N | rules with N points | different sets | unisolvent sets | Lebesgue constant of the best, 200 bits |
|---:|---:|---:|---:|---:|---:|
| 4 | 35 | 1800 | 27 | 6 | 1696 |
| 6 | 84 | 1728 | 25 | 4 | 9.51e+04 |
| 8 | 165 | 1728 | 25 | 5 | 2.75e+05 |
| 10 | 286 | 1800 | 27 | 6 | 3.33e+06 |
| 12 | 455 | 1728 | 25 | 4 | 6.79e+07 |
| 14 | 680 | 1728 | 25 | 5 | 5.67e+08 |
| 16 | 969 | 1800 | 27 | 4 | 6.45e+09 |

*Table 9. The best parity lattice for each n, first rule for the test points.*

**The stack of Padua curves.** The set of the Proposition: the layer i has the Padua points of degree $n - i$ at the height $z_i$, that is, the points of the curve $g_{n-i}$ on its grid, with the family $f(i)$. The choices are the heights, the order of the layers, and the family of each layer. The heights tested are the Lobatto points, the Gauss-Chebyshev points and a Leja sequence, $z_0 = 1$ and $z_k$ the point of $[-1, 1]$ that maximises $\prod_{i<k} |z - z_i|$ (4001 Chebyshev-spaced candidates; for n = 10: 1, −1, 0, −0.5776, 0.6590, −0.8392, 0.8702, 0.3060, −0.3217, −0.9430, 0.9527); the layer of degree n is at the first height. For the Lobatto and the Gauss-Chebyshev heights the order is by decreasing $|z|$ (outward); for Leja the order of the sequence or its reverse. The families are one for all the layers, alternating between 0 and 1, or $f(i) = i \bmod 4$.

The Lebesgue constant, double precision, each set at the candidate points of the second rule of Section 8:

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

*Table 7. The Lebesgue constant of the stacks of Padua curves, double precision, second rule.*

![The Lebesgue constant of the geometric constructions against n, with QR-Fekete in black](assets/padua/geometric_convergence.png)

*Figure 7. The geometric constructions against n.*

![A stack of Padua curves with Leja heights for n = 10: the curve of each layer and the 286 points on it](assets/padua/stack_n10.png)

*Figure 8. A stack of Padua curves, n = 10, Leja heights, one family.*

The comparison with QR-Fekete, selected and measured with the same candidate points, up to n = 30 (5456 points):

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

*Table 8. The stack with Leja heights against QR-Fekete, up to n = 30.*

The heights decide: at n = 16 the Lobatto and the Gauss-Chebyshev heights give 2.7·10⁶ and 6.8·10⁵ against 219 for Leja with one family, and the same Leja heights in the reverse order give 4534, 21 times more. The rotation of the layers changes the value by a factor 1.14 at n = 16 and by 1.46 at most over the degrees measured. The stack with Leja heights and the cycle of four rotations is between 0.97 and 1.19 times QR-Fekete for n from 4 to 16 (1.03 at n = 16) and between 0.67 and 1.07 times for n from 18 to 30, below it at six of these seven degrees; its local exponent is 2.0 between n = 4 and 8, 1.9 between n = 8 and 16 and 2.1 between n = 16 and 30, against 1.9, 2.1 and 2.3 for QR-Fekete. At n = 30 it is 737 against 784.

### 9.4 Cubature weights and the layer-by-layer reconstruction

The integral of the interpolant over the cube is a cubature formula with its nodes at the N points, whose weights solve $V^{\mathsf{T}} w = m$ with $m_k = \int \Phi_k$; a dense solver takes $O(N^3)$ operations, and N = 5456 at n = 30. The stack gives a faster way. Write the interpolant in the Newton form in z,

```latex
p(x, y, z) = \sum_{i=0}^{n} \omega_i(z)\, r_i(x, y), \qquad \omega_i(z) = \prod_{l < i} (z - z_l) ,
```

with $r_i$ a polynomial of total degree $n - i$ in (x, y). As $\omega_l(z_i) = 0$ for $l > i$, the values of the layer i determine $r_i$ once the lower terms are subtracted,

```latex
r_i = \frac{1}{\omega_i(z_i)}\, \mathcal{P}_{n-i} \Bigl[ f(\cdot, \cdot, z_i) - \sum_{l < i} \omega_l(z_i)\, r_l \Bigr] ,
```

where $\mathcal{P}_m$ is the interpolation formula of Section 2 (the coefficients $c'_j$ of the layer, with the correction of the coefficient $(m, 0)$, in the frame of the family of the layer). The reconstruction of the interpolant from the values is a loop on the layers, each step an interpolation in two variables. The integral is $\sum_i \bigl(\int \omega_i\bigr) \sum_j m_j c^{(i)}_j$, and running the recursion backwards, with the transposed matrices of $\mathcal{P}_m$ and of the evaluation of $r_l$ at the points of the layer i, gives the weight of every point. The cost is a few matrix products per pair of layers, $O(n^6)$ operations in the worst case with small matrices, against $O(n^9)$ for the dense solve. The Leja order keeps the Newton form well conditioned. Table 10 is the stack with Leja heights and one family; the dense solve is the solution of $V^{\mathsf{T}} w = m$ with the time of building V, and the integrand is $\exp(x + y + z)$, whose integral is $(2\sinh 1)^3 = 12.9$.

| n | N | layer by layer (s) | dense solve (s) | error of the integral, layer by layer | error, dense solve | sum of the absolute weights | smallest weight |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 35 | 0.010 | 0.003 | 3.06e-01 | 3.06e-01 | 18.4 | -1.27 |
| 6 | 84 | 0.003 | 0.001 | 6.61e-04 | 6.61e-04 | 20.2 | -0.61 |
| 8 | 165 | 0.008 | 0.003 | 1.88e-04 | 1.88e-04 | 39.9 | -0.86 |
| 10 | 286 | 0.008 | 0.007 | 6.93e-06 | 6.93e-06 | 29.1 | -0.36 |
| 12 | 455 | 0.010 | 0.011 | 6.40e-08 | 6.40e-08 | 25.7 | -0.35 |
| 14 | 680 | 0.011 | 0.025 | 3.63e-10 | 3.63e-10 | 25.8 | -0.26 |
| 16 | 969 | 0.017 | 0.069 | 3.13e-12 | 3.11e-12 | 38.9 | -0.26 |
| 18 | 1330 | 0.022 | 0.105 | 5.33e-14 | 4.26e-14 | 61.5 | -0.30 |
| 20 | 1771 | 0.036 | 0.215 | 3.55e-15 | 2.13e-14 | 44.2 | -0.12 |
| 22 | 2300 | 0.040 | 0.391 | 5.33e-15 | 5.33e-14 | 34.0 | -0.09 |
| 24 | 2925 | 0.086 | 0.732 | 3.55e-15 | 6.57e-14 | 56.0 | -0.21 |
| 26 | 3654 | 0.103 | 1.349 | 5.33e-15 | 6.04e-14 | 50.6 | -0.10 |
| 28 | 4495 | 0.120 | 2.468 | 3.55e-15 | 7.10e-14 | 53.8 | -0.12 |
| 30 | 5456 | 0.137 | 4.081 | 7.11e-15 | 1.56e-13 | 54.7 | -0.12 |

*Table 10. The cubature weights of the stack with Leja heights and one family: the layer-by-layer algorithm and the dense solve.*

![Left: the error of the integral of exp(x+y+z) against n, layer by layer and with the dense solve, for the two choices of the families; the dotted line is the machine epsilon times the integral. Right: the time of the weights against the number of points](assets/padua/cubature.png)

*Figure 9. The cubature on the stack: the error and the time.*

The weights of the two algorithms agree to 3.3·10⁻¹⁵ at worst (all n, both family rules, 28 runs). The error of the integral falls from 3·10⁻¹ at n = 4 to 3.6·10⁻¹⁵ at n = 20 with one family (2.7·10⁻¹⁶ relative) and stays between 3.6·10⁻¹⁵ and 7.1·10⁻¹⁵ up to n = 30; with the cycle of four it is between 7.1·10⁻¹⁵ and 1.4·10⁻¹⁴ for n from 20 to 30. The integrand is entire: up to about n = 18 the error is the truncation of the polynomial and after that it is rounding. The layer-by-layer weights are more accurate than the dense ones, which reach 2.1·10⁻¹⁴ at n = 20 and 1.6·10⁻¹³ at n = 30. At n = 30 the weights take 0.14 s against 4.1 s; the two are equal at n = 12 and the layer-by-layer one is faster from n = 14. The reconstruction of the interpolant takes 0.09 s at n = 30, its error on 500 random points for $\exp(x+y+z)$ is 5.7·10⁻¹⁴, and it reproduces the values at the nodes to 7·10⁻¹⁴.

The cubature is not stable as the two-variable one is: the sum of the absolute weights is between 18 and 63 for n from 4 to 30 (the volume is 8) and between 27 and 61 for n from 20, it does not tend to 8, and the smallest weight is between −0.08 and −1.75. A sum of that size fits the floor of 3·10⁻¹⁵ to 10⁻¹⁴ of the error. The measured error is that of one smooth function; no bound for other functions is claimed.

## 10. Reproduction

The program `reproduce_standalone.py` (Appendix A, NumPy and SciPy only) computes in double precision the checks of Part I (the weights, the Lebesgue function of Section 2, the Lebesgue constant at n = 1, 2, 12 and 24, the cubature for the Lebesgue measure), the constants of the QR-Fekete points, of the stack with Lobatto heights, with Leja heights (one family and the cycle of four) and of the parity lattice for n = 4, 8 and 10, and the layer-by-layer cubature weights of the stack against the dense solve for n = 8, 12, 16 and 20; its output is in Appendix B. It reproduces the values of the tables where the test points are the same (for instance 52.9647 and 60.3994 at n = 8, and 83.2014 for the cycle of four at n = 10), and the integrals of Section 9.4 to the last digits that the machine allows (7.1·10⁻¹⁵ and 3.6·10⁻¹⁵ at n = 20, against 3.6·10⁻¹⁵ and 8.9·10⁻¹⁵ in the table: the rounding of the last digit depends on the machine). The 200-bit values come from kernels run on a cloud CPU in 200-bit ball arithmetic and the double precision ones above n = 16 from kernels in double precision; the measured tables are the csv files of `scripts/padua_points/` of the repository (`padua3d_sets.csv`, `padua3d_ablation.csv`, `padua3d_geometric.csv`, `padua3d_lattice.csv`, `padua3d_unified.csv`, `padua3d_cubature.csv`, `padua2d_lebesgue.csv`), with the modules `padua3d.py` and `padua3d_stack.py` (the layer-by-layer reconstruction and weights) and the figures script `padua3d_figures.py`. The header of Section 4 and its tests are in the pull request 1715 of Boost.Math.

## 11. Declared limits

- The Lebesgue constants are lower bounds taken at test points, not maxima over the cube or the square, and no theorem is used. In three variables there are two rules for the test points (Section 8), and the second finds larger values than the first for the Leja stacks, by up to 7 %; we do not know how far the true maxima are above the values of the second rule. In two variables the grid has the step $\pi/(3n)$. The exponents quoted are measured between two degrees and not fitted. The expression $(2\log(n+1)/\pi + 1.1)^2$ is fitted to the values, not proved.
- Three variables: the 200-bit measurement stops at n = 16; the degrees 18 to 30 were measured in double precision, only for QR-Fekete and the two Leja stacks with one family and the cycle of four, and the symmetric selections, the Lobatto and Gauss-Chebyshev stacks and the lattices were not run there. The QR-Fekete points above n = 16 are a greedy selection on a grid, and their irregular constants (465 at n = 22 between 286 at n = 20 and 519 at n = 24) show that the selection is not stable from one degree to the next. The choice of Leja heights and of the rotation cycle was made by measuring, and nothing here explains it; no other sequence of heights was tried than Lobatto, Gauss-Chebyshev, Leja and the zeros of zeta. We do not claim that the stack of Padua curves with Leja heights is near-optimal, only that its constant is between 0.67 and 1.19 times that of QR-Fekete for the degrees measured; we have no bound for its growth.
- The cubature on the stack: the error was measured for one function, $\exp(x + y + z)$; the weights are not positive, their sum of absolute values is between 18 and 63 and does not tend to the volume, and no bound for other integrands is claimed. The timings are of one machine, one session. The layer-by-layer algorithm was written for this paper in Python and has no C++ version.
- The symmetric selection is a greedy heuristic that does not give symmetric sets. The parity lattices were searched with M up to 12 and not with other grids.
- Two variables: the cubature weights for the Lebesgue measure take $O(n^3)$ operations; the practical convergence estimate and the two-dimensional transform of the poster were not implemented in this form, the cosine sums are computed one variable at a time. The Lebesgue constants are measured on the families 0 and 1 for n up to 24, and on the four families for n up to 12 in the test.
- The comparison with the product of three matrices is on one machine and one compiler, with a timing that varies by up to 60 % between sessions. The header was tested with gcc 13 and clang, in C++17 and C++20, and with a 100-digit type; the pull request to Boost.Math (#1715) went through the CI of the library with all 55 checks passing (MSVC 2022 with `cl` and `clang-win`, macOS with `clang`, `gcc` on Windows, and the build of the documentation), and was merged into `develop` on 13 December 2026 (commit 75dfb9eb3c); the checks are those of the last state of the pull request, and no timing was taken on them.
- Only the poster was read for the facts of Part I attributed to [1]; the papers [2], [3], [5], [6] and [7] are cited as the poster cites them and were not read. No reference was checked for the selection by QR factorisation, for the Leja sequences, for the Newton form of the interpolation or for the zeros of the zeta function used in the ablation.

## 12. Four variables (Part III)

The stack can be repeated one dimension up. At each of n + 1 Leja heights of a fourth variable u one places the three-variable stack of Padua curves of degree n − i, so that the layer of degree n − i has $\dim \mathbb{P}^3_{n-i}$ points and the whole set has $N = \binom{n+4}{4}$ points, the dimension of $\mathbb{P}^4_n$ (495 for n = 8). Each three-variable stack keeps the cycle of four rotations of its layers, and the cycle starts one step later at each height. We compare it with three other placements (with a permutation of the three coordinates from one height to the next, with both, with neither) and with QR-Fekete points on the Chebyshev-Lobatto grid of $(n+1)^4$ points. The test points are the grid of order n, 3000 random points (seed 7) and the grid of order 2n.

| n | N | stack, rotations | stack, rotations and permutations | stack, permutations | stack, neither | QR-Fekete |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 15 | 10.00 | 11.75 | 9.49 | 12.10 | 4.69 |
| 4 | 70 | 46.83 | 48.98 | 51.58 | 57.52 | 28.63 |
| 6 | 210 | 121.26 | 174.64 | 189.03 | 184.14 | 63.14 |
| 8 | 495 | 283.75 | 625.53 | 759.80 | 388.38 | 123.13 |

*Table 11. Four variables: the Lebesgue constant of four stacks and of the QR-Fekete points.*

![Lebesgue constant against the degree for the four stacks and for QR-Fekete in four variables, logarithmic scale](../assets/padua_points_4d/convergence.png)

*Figure 10. Four variables: the Lebesgue constant against the degree.*

The stack with rotations only has the smallest constant of the four stacks from n = 4 on; at n = 2 the permutations alone are slightly better. Adding the permutations to the rotations makes the constant larger at every degree measured (625.5 against 283.7 at n = 8). The QR-Fekete points are better than every stack, by a factor 2.3 at n = 8: unlike in three variables, the stack does not come close to them.

**Limits of this part.** The constants are lower bounds taken at test points. Only four degrees were measured, up to n = 8, which is not enough to state a growth law. The QR-Fekete selection on the symmetric grid can depend on the linear algebra library (two runs of the same selection gave 4.69 and 4.88 at n = 2, and 111.2 and 116.7 at n = 8 without the grid of order 2n). Cubature weights and timings in four variables were not measured, and the program of Appendix A does not cover this part.

**Reproduction.** `python scripts/padua_points/padua4d_stack.py` writes the table (`padua4d_lebesgue.csv`) and the figure; see also [the four-variable note](../padua_points_4d.md).

## References

1. M. Caliari, S. De Marchi, A. Sommariva, M. Vianello. *Near-optimal interpolation and quadrature in two variables: the Padua points.* Poster, 5th European Congress of Mathematics, Amsterdam, 14-18 July 2008.
2. L. Bos, M. Caliari, S. De Marchi, M. Vianello, Y. Xu. *Bivariate Lagrange interpolation at the Padua points: the generating curve approach.* Journal of Approximation Theory 143, 2006.
3. L. Szili, P. Vertesi. *Some new theorems on multivariate projection operators.* Comptes Rendus de l'Academie Bulgare des Sciences 61, 2008.
4. Boost.Math, pull request 1715: `boost/math/interpolators/padua.hpp`, December 2026.
5. A. Sommariva, M. Vianello, R. Zanovello. *Nontensorial Clenshaw-Curtis cubature.* Numerical Algorithms, 2008.
6. L. Bos, S. De Marchi, M. Vianello, Y. Xu. *Bivariate Lagrange interpolation at the Padua points: the ideal theory approach.* Numerische Mathematik 108, 2007.
7. M. Caliari, S. De Marchi, M. Vianello. *Padua2D: Lagrange interpolation at Padua points on bivariate domains.* ACM Transactions on Mathematical Software 35(3), 2008.
