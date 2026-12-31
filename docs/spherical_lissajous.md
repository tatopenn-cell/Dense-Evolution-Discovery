# Interpolation on the sphere with one closed curve: spherical Lissajous nodes

![The spherical Lissajous curve for m1 = 7, m2 = 6 and its 38 nodes, on the sphere and unrolled in longitude and colatitude](assets/spherical_lissajous/curve.png)

## What it is for

- **3D audio in video games:** it could help to rebuild, from a limited number of measurements, the sound that reaches an ear from any direction, so that in your headphones you can hear whether an enemy is behind you or above. Tried only on a simulated head, a rigid sphere, without bounces; at 16 kHz it needed 3970 points.
- **Satellites and radar:** one sensor moved along the curve could show in which direction an antenna is transmitting, without having to build a thousand sensors. Tried only on simulated antennas: with 962 points the typical error was under 1 degree, though now and then it picked a completely wrong direction, and it did no better than spherical harmonics.
- **Hospital machines (magnetic resonance):** it could help to measure how much the head has turned during the exam. Tried only on simulated data, where it did no better than spherical harmonics.

**Move a sensor along one curve, read it at known instants, and get the whole field on the sphere.**

A quantity has to be known all over a sphere, and the sensor must travel to reach each point: the field of a sound source, of a magnet or of an antenna, or the navigator signals of magnetic resonance. Two rotations at constant speed, an arm on a turntable, take the sensor through every point needed. These uses fit the method; they were not tried here on real measurements.

If the points can be chosen freely and no sensor has to travel, well chosen points with spherical harmonics are far more accurate.

## Key results

| | |
|---|---|
| **One value at the poles** | Erb's interpolant takes several values there; with the sine basis of H.-B. Cheong on the same points it takes one (Step 3). |
| **Always solvable** | The interpolant exists and is unique for every m1 and every even m2, and no linear system is solved ([proof](#why-the-interpolant-exists-and-is-unique)). |
| **Fast on a grid** | A 4K picture of the field, 2161 x 3840 points, takes about 0.12 s on one thread (Step 8). |
| **Ready to use** | A header-only C++17 file, and a Python module (Steps 1 to 6). |
| **What it costs** | Errors in the data can be amplified up to 10 to 20 times, more than with Erb's basis. No bound for this is proved. |

The proof and the measurements are also written as [a paper](papers/spherical_lissajous.md), not peer reviewed. Neither the points nor the basis are new; their combination was not found in a short web search, which does not show that nobody has done it.

## The idea

The points are those of W. Erb on the sphere, the analogue of the [Padua points](padua_points.md): the places where the curve crosses itself, poles included. From the values of a function at those points the function is rebuilt on the whole sphere. One curve visits all of them when m1 and m2, the two integers that fix it, have no common factor.

**Interpolation** means finding the combination of given functions that takes given values at given points. **Colatitude** (theta) is the angle from the north pole, **longitude** (phi) the angle around the axis.

The module of the examples in Python is `scripts/spherical_lissajous/spherical_lissajous.py`; run them from that folder. A least squares fit with spherical harmonics can use the same points (Step 4).

## Step 1: the nodes

Two integers, m1 and m2 with m2 even, fix the curve and its nodes.

```python
from spherical_lissajous import nodes

theta, phi = nodes(7, 6)
print(len(theta))
```

This prints `38`: 36 crossings and the two poles. The colatitudes are a·pi/m1, the longitudes b·pi/m2, and only the pairs with a + b even are kept. The number of nodes is (m1 - 1)·m2 + 2.

## Step 2: interpolate a function

The function here is the field of a point source of sound at 1 kHz, sampled on a sphere of radius 0.5 m.

```python
import numpy as np
from spherical_lissajous import nodes, fit, evaluate

xyz = lambda t, p: np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], -1)
dist = lambda t, p: np.linalg.norm(0.5 * xyz(t, p) - np.array([1.7, 1.1, 0.6]), axis=-1)
f = lambda t, p: np.exp(2j * np.pi * 1000 / 343 * dist(t, p)) / dist(t, p)
c = fit(19, 20, f(*nodes(19, 20)))
t, p = np.full(5, 1.0), np.linspace(0, 6, 5)
print(f"{np.abs(evaluate(19, 20, c, t, p) - f(t, p)).max():.1e}")
```

The printed number is the largest error at five points of the sphere. `fit` takes the values at the 362 nodes and returns 362 coefficients; `evaluate` gives the interpolant anywhere.

## Step 3: the pole

All the longitudes of colatitude zero are the same point, so the interpolant must take one value there.

```python
import numpy as np
from spherical_lissajous import nodes, fit, evaluate

theta, phi = nodes(11, 12)
c = fit(11, 12, np.exp(np.cos(theta) + np.sin(theta) * np.cos(phi)))
north = evaluate(11, 12, c, np.zeros(100), np.linspace(0, 2 * np.pi, 100))
print(f"{np.ptp(north.real):.1e}")
```

The printed number is the spread of the values around the north pole, at the level of rounding. It is zero by construction: every basis function that depends on phi vanishes at theta = 0 and theta = pi.

## Step 4: spherical harmonics on the same nodes

The nodes of the curve can also carry a least squares fit with spherical harmonics up to a degree L, with fewer functions than nodes.

```python
import numpy as np
from spherical_lissajous import nodes, fit_harmonics, harmonics

theta, phi = nodes(19, 20)
values = np.exp(np.cos(theta) + np.sin(theta) * np.cos(phi))
a = fit_harmonics(19, 20, values, 14)
t, p = np.full(5, 1.0), np.linspace(0, 6, 5)
print(f"{np.abs(harmonics(14, t, p) @ a - np.exp(np.cos(t) + np.sin(t) * np.cos(p))).max():.1e}")
```

Spherical harmonics are smooth on the whole sphere, so there is no question at the poles. The degree is a choice: a higher L lowers the error on smooth data and raises the condition number, that is, the amplification of noise.

## Step 5: the measurements

Relative root mean square error at 3000 random points, for the source at 1 kHz. "Curve" columns use the nodes of the curve.

| nodes | Erb | with the sine basis | curve + harmonics, L = 0.8·sqrt(N) - 1 | harmonics, Gauss grid | harmonics, QR-Fekete points | Yin-Yang grid |
|---|---|---|---|---|---|---|
| 50 | 1.1e+00 | 1.2e+00 | 1.0e+00 | 1.1e+00 | 1.3e+00 | 1.2e+00 |
| 122 | 3.5e-01 | 3.5e-01 | 6.5e-01 | 6.9e-01 | 2.3e-01 | 7.4e-01 |
| 226 | 5.6e-02 | 5.2e-02 | 6.0e-02 | 2.4e-01 | 7.6e-03 | 3.3e-01 |
| 362 | 4.4e-03 | 4.0e-03 | 2.8e-03 | 2.0e-02 | 4.5e-05 | 9.0e-02 |

The number of points of the Gauss, QR-Fekete and Yin-Yang columns is close to, not equal to, the number of nodes; the exact counts are in `errors.csv`.

The spread of the values around the north pole, relative to the largest value of the function:

| nodes | Erb | with the sine basis |
|---|---|---|
| 122 | 4.7e-01 | 8.9e-17 |
| 226 | 3.1e-02 | 8.9e-17 |
| 362 | 6.5e-03 | 2.5e-16 |

## Step 6: in C++

The same interpolant is a header-only C++17 file in the layout of Boost.Math. It is not part of Boost.Math.

```cpp
#include <cmath>
#include <iostream>
#include <vector>
#include <boost/math/interpolators/spherical_lissajous.hpp>

int main()
{
   using namespace boost::math::interpolators;
   std::vector<double> v;
   for (const auto& p : spherical_lissajous_nodes<double>(19, 20))
      v.push_back(std::exp(p.x + p.z));
   spherical_lissajous_interpolant<double> s(19, 20, v);
   std::cout << std::abs(s(1.0, 2.0).real() - std::exp(std::sin(1.0) * std::cos(2.0) + std::cos(1.0))) << "\n";
   std::cout << s.integrate().real() << "\n";
}
```

This prints `8.81695e-12`, the error at one point, and `17.1946`, the integral of exp(x + z) over the sphere, whose exact value is 4·pi·sinh(sqrt(2))/sqrt(2) = 17.19455. No linear system is solved: the coefficients are written directly as transforms, so building the interpolant costs O(N log N) operations for N nodes. The transforms use `boost/math/tools/fft.hpp`, so a recent Boost.Math is needed.

The files are in [`scripts/spherical_lissajous/boost_math`](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/tree/main/scripts/spherical_lissajous/boost_math): the header, the tests, the compile test, a Quickbook page and `PATCHES.txt`. The tests pass with zig/clang in C++17 and C++20 with `float`, `double`, `long double` and `cpp_bin_float_50`; GCC, MSVC and the `b2` build were not tried.

## Step 7: choosing m1 and m2 automatically

When a function is costly and the number of nodes it needs is not known, both frequencies can be doubled until the result stops changing. Every node of one level is a node of the next, so no point is computed twice.

```cpp
#include <cmath>
#include <iostream>
#include <boost/math/interpolators/spherical_lissajous_adaptive.hpp>

int main()
{
   using namespace boost::math::interpolators;
   const auto f = [](double theta, double phi) { return std::cos(8 * std::sin(theta) * std::cos(phi)); };
   const auto r = spherical_lissajous_adaptive<double>(f, 1e-8);
   std::cout << r.converged << " " << r.interpolant.m1() << " " << r.interpolant.m2() << " " << r.evaluations << "\n";
   std::cout << r.error_estimate << " " << std::abs(r.interpolant(1.0, 2.0).real() - f(1.0, 2.0)) << "\n";
}
```

This prints `1 112 128 14210` and then `5.49561e-15 6.66134e-16`: the tolerance was reached, at m1 = 112 and m2 = 128, with 14210 evaluations of the function; the estimate is 5.5e-15 and the error at one point is 6.7e-16.

The estimate is the largest difference, at the new nodes of a level, between the function and the interpolant of the level before, divided by the largest sampled value. It is therefore an estimate for the coarser of the two interpolants, and can ask for one doubling more than needed. It is not a bound: a function that happens to vanish on the new nodes would deceive it. The doubling stops at `max_nodes` (20000 by default), with `converged` false.

**At scattered points it does not make a cheap function faster.** An evaluation of the interpolant adds up all its coefficients; on a whole grid there is a faster way (Step 8). The field here is the Lerch transcendent with z = radius·(x + iy) and a = 1.5, at tolerance 1e-6, measured at 3000 random points:

| radius, s | evaluations | converged | estimate | error | direct call | interpolant |
|---|---|---|---|---|---|---|
| 0.5, s = 2 | 3522 | yes | 7.6e-10 | 3.4e-15 | 3 µs | 17 µs |
| 0.5, s = 0.5 + 40i | 3522 | yes | 3.4e-08 | 3.7e-15 | 5 µs | 18 µs |
| 0.9, s = 2 | 14210 | no | 1.4e-05 | 5.4e-09 | 13 µs | 56 µs |
| 0.99, s = 2 | 14210 | no | 6.7e-03 | 1.4e-03 | 43 µs | 58 µs |

Calling the function was faster in every row. The doubling is useful to choose the resolution; at scattered points the interpolant pays only for a function that costs much more per point than it does. The times are from one run on one machine. `adaptive_lerch.cpp` writes `adaptive_lerch.csv`, with the rows at tolerance 1e-10 too; it uses the header of `scripts/lerch_transcendent/complex_a`.

## Step 8: a whole grid at once

To draw a picture the interpolant is needed on a grid of colatitudes and longitudes. `grid` computes all of it with FFTs, one in theta for each longitude frequency and one in phi for each row, instead of adding up the coefficients at every point.

```cpp
#include <cmath>
#include <iostream>
#include <vector>
#include <boost/math/interpolators/spherical_lissajous.hpp>

int main()
{
   using namespace boost::math::interpolators;
   std::vector<double> v;
   for (const auto& p : spherical_lissajous_nodes<double>(19, 20))
      v.push_back(std::exp(p.x + p.z));
   spherical_lissajous_interpolant<double> s(19, 20, v);
   const auto g = s.grid(180, 360);
   const double pi = boost::math::constants::pi<double>();
   std::cout << g.size() << " " << std::abs(g[60 * 360 + 90] - s(pi / 3, pi / 2)) << "\n";
}
```

This prints the number of values, `65160`, that is 181 rows of 360, and the difference from the point by point evaluation at one of them, `1.11461e-15`. The value at theta = i·pi/180 and phi = 2 pi j/360 is at position i·360 + j.

Times for a grid of 2161 x 3840 points, a 4K picture, with the Lerch field of Step 7 at radius 0.5 and s = 2:

| nodes | sampling and construction | `grid` | point by point | calling the function | largest error |
|---|---|---|---|---|---|
| 362 | 0.002 s | 0.12 s | 30 s | 27 s | 4.5e-07 |
| 3970 | 0.014 s | 0.12 s | 166 s | 28 s | 1.4e-15 |
| 16130 | 0.055 s | 0.12 s | 539 s | 30 s | 1.5e-15 |

The `grid` column is measured on the whole grid. The other two are estimated from about 1000 of its points, on one thread, and so is the error. On a grid the interpolant is therefore more than a hundred times faster than the direct calls, also for this function, which is faster than the interpolant at scattered points. `grid_timing.cpp` writes `grid_timing.csv`, with the smaller grids too.

![Phase and amplitude of the field of a point source on the sphere, computed on a grid of 2161 x 3840 points](assets/spherical_lissajous/grid_field.png)

The picture shows the point source of Step 2 at 1 kHz, interpolated at 3970 nodes and evaluated by `grid` on 2161 x 3840 points; the sphere is drawn from the values of that grid, seen from the side of the source and slightly above. In the run that made it, `grid` took 0.15 s and the largest error at 2000 points of the grid was 1.3e-14. `grid_field.cpp` writes the grid to a file and `figure_grid.py` draws it: `grid_field field.bin`, then `python figure_grid.py field.bin`.

## Practical uses

The case for these nodes is a sensor that must be carried over a sphere, so that the path matters and the points cannot be chosen one by one.

**The motion.** The curve needs two rotations at constant speed: the colatitude turns at speed m2 and the longitude at speed m1, as an arm that goes round on a turntable. With m1 = m2 - 1, the readings taken at the regular times t = k·pi/(m1·m2), k = 0, ..., 2·m1·m2 - 1, all fall on nodes and cover every node, most of them twice.

```python
import numpy as np
from spherical_lissajous import nodes

m1, m2 = 19, 20
t = np.arange(2 * m1 * m2) * np.pi / (m1 * m2)
point = lambda a, b: map(tuple, np.round(np.stack([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)], 1), 9) + 0.0)
print(len(t), len(set(point(m2 * t, m1 * t)) & set(point(*nodes(m1, m2)))))
```

This prints `760 362`: 760 readings, all 362 nodes.

**Where this can serve.** These are applications that fit the method. Audio, antennas and magnetic resonance were tried on simulated data only (the files are listed under Reproducing), magnetics was not tried, and none was tried on real measurements.

| field | what is measured along the curve | what is rebuilt |
|---|---|---|
| acoustics | pressure and phase of a source of fixed frequency, with a reference microphone | the field on the whole sphere |
| magnetics | one component of the field of a magnet or a coil | that component on the sphere |
| antennas | amplitude and phase of one polarisation | the pattern over all directions |
| magnetic resonance | navigator signals on a sphere of k-space | the signal on the sphere, to follow motion |

**What the simulations show.** Each picture is one case, drawn as a map of all the directions: longitude across, latitude upwards.

![Three maps of the level at the left ear of a rigid-sphere head at 8 kHz: exact, rebuilt from 962 points, and their difference](assets/spherical_lissajous/uses_audio.png)

**Audio.** The level that reaches the left ear at 8 kHz, for a source in every direction. It is high when the source is on the side of the ear (longitude 90) and has rings on the opposite side, the shadow of the head. Rebuilt from 962 points with 1 % noise, the median difference is 0.05 dB and the largest is 1.6 dB, in the shadow.

![Three maps of the power radiated by 16 dipoles: exact, rebuilt from 362 points, and their difference, with the strongest direction marked](assets/spherical_lissajous/uses_antennas.png)

**Antennas.** The power that 16 dipoles send in every direction. The circle is the strongest direction of the exact pattern, the cross the one found on the rebuilt pattern: here they are 1 degree apart. A second lobe is almost as strong as the first; with two lobes so close in strength, a small error can pick the wrong one.

![Three maps of the signal of a simulated object on a sphere: before a turn of 10 degrees, after it, and their difference](assets/spherical_lissajous/uses_rotation.png)

**Magnetic resonance.** The strength of the signal of a simulated object on a sphere, before and after the object turns by 10 degrees. The pattern moves with the object, and the size of the turn is found by looking for the rotation of the first map that gives the second. With 362 points and 1 % noise it finds 10.02 degrees, with an error of 0.05 degrees. This is one good case: the typical errors are in the files of the simulations.

**What to check before using it.**

- **One curve needs coprime frequencies.** For m1 = 6 and m2 = 6 one curve visits only 11 of the 32 nodes. The doubling of Step 7 gives frequencies with a common factor: it is for functions that can be computed anywhere, not for a moving sensor.
- **The field must not change during the scan**, or the change must be measured by a fixed reference.
- **Noise is amplified.** The Lebesgue constant of this basis, the worst-case gain, was measured between 10 and 20 for 226 to 3970 nodes. Random noise was tried only in the simulations listed under Reproducing.
- **The values are needed at the nodes.** A position error of the sensor becomes an error in the data; it was not studied.
- **If the points are free**, spherical harmonics on well chosen points are much more accurate (Step 5).

## Details

**Nodes and Erb's basis.** The curve is (sin(m2 t) cos(m1 t), sin(m2 t) sin(m1 t), cos(m2 t)). The basis is cos(g1 theta) e^(i g2 phi) for even g2 and sin(g1 theta) e^(i g2 phi) for odd g2, with g1/m1 + |g2|/m2 at most 1. For m1 = m2 - 1 this is the analogue of the Padua points. Erb notes that the interpolant is in general not constant on the lines theta = 0 and theta = pi.

**The sine basis.** For even nonzero g2 the functions cos(g1 theta) e^(i g2 phi) are replaced by sin(theta) sin(g1 theta) e^(i g2 phi), one function fewer for each such g2. There are m2 - 2 of them, exactly the difference between the m1·m2 functions of Erb and the (m1 - 1)·m2 + 2 nodes. This is the meridional basis that Cheong introduced for double Fourier series on the sphere; his paper was not read in full, and the basis is taken from the account that H. Yoshimura gives of it.

**The small systems.** At colatitude a·pi/m1 the longitudes of the nodes are spaced by 2 pi/m2, so two frequencies that differ by m2 are not told apart, up to the sign (-1)^a. A Fourier transform in phi on each row therefore separates the system into one system for each class of g2 modulo m2, of size at most m2. The Python `fit` does this and solves each small system; the C++ header writes the solution directly. `conditioning.csv` has the difference from the dense solve.

**Conditioning of the interpolation with the sine basis.** 3.2 at 50 nodes, 8.5 at 362, 17.5 at 1522, 26.5 at 3482; Erb's scheme is at 1.4 in the small cases of `small_cases.csv`.

**Harmonics on the curve.** With L = sqrt(N) - 1 the errors at 362 nodes are lower (4.0e-4 at 1 kHz) but the condition number is 4.3e6; with L = 0.8·sqrt(N) - 1 it is 3.3. Both are in `harmonics_on_curve.csv`, together with the values at 500 Hz. A least squares fit does not reproduce the values at the nodes exactly.

**Yin-Yang grid.** Two overlapping patches of latitude and longitude, turned one with respect to the other, with Chebyshev points in each patch and the best split between the two directions for each total. It has no pole, but the single curve is lost and the errors are the largest of the table. Another way of interpolating inside the patches may give other numbers.

**Not done.** No bound on the Lebesgue constant of the sine basis, that is, on how much the interpolation can amplify errors in the data. Noisy data only in the simulations of `uses/`, no real measurement, no comparison of running times with other methods, no harmonic fit in the C++ header.

### Why the interpolant exists and is unique

Let K(g) be the largest k allowed for the longitude frequency g, with the choice on the boundary k/m1 + |g|/m2 = 1 made for g <= 0.

**Count.** For 0 < r < m2 one has K(r) + K(r - m2) = m1 - 1. So the number of functions is (m1 + 1) + (m2 - 1)(m1 - 1), which is the number of nodes, and it is enough to show that any data can be interpolated.

**Separation.** On the row at colatitude a·pi/m1 the longitudes are spaced by 2 pi/m2. A discrete Fourier transform of the row separates the frequencies by their class r modulo m2. Every function with g different from zero vanishes at the poles, so the poles enter only the class r = 0.

**Class 0.** The only frequency is g = 0, and the conditions are a type I discrete cosine transform of length m1 + 1, which is invertible.

**Class r different from 0.** The frequencies are r and r - m2, of equal parity, and on row a the second one equals the first times (-1)^a. Divide the row value by sin(a·pi/m1) if r is even. Since (-1)^a sin(k a pi/m1) = -sin((m1 - k) a pi/m1), the functions of the frequency r - m2 become the sines of index m1 - k. By the count above these are exactly the indices that the frequency r leaves free. The conditions are then a type I discrete sine transform of length m1 - 1, which is invertible.

The argument gives the coefficients directly. It holds for every m1 >= 1 and every even m2 >= 2, coprime or not. It was also compared with a dense solve on the 435 pairs with 2 <= m1 <= 30 and even m2 <= 30: the largest relative difference of the coefficients was 3.0e-14.

**Reproducing.** `python tables.py` writes the five csv files (test points with seed 1, candidate points of QR-Fekete with seed 2), `python figure.py` draws the figure. `python proof_check.py` checks the count of the proof and compares the direct formula with a dense solve. `python lebesgue.py` writes `lebesgue.csv`, the Lebesgue constants of the two bases, maximised on a grid and therefore lower estimates. Python with NumPy, SciPy 1.15 and Matplotlib, double precision.

The simulations of the three uses are in `scripts/spherical_lissajous/uses/`, with seed 7. Run them from that folder. `python mri_rotation.py .. results.csv` turns a simulated object and estimates the rotation from the values on a sphere (about 5 minutes). `python uses_test.py ..` writes `audio.csv`, the field on a rigid sphere from 1 to 16 kHz, and `antennas.csv`, the direction of strongest emission of 16 dipoles (about 18 minutes). `python figures.py .. ../../../docs/assets/spherical_lissajous` draws the three pictures of the simulations. `python degree_check.py ..` repeats two audio cases with every degree of the spherical harmonics: the degree used in the tables is a cautious one, and a better one lowers their error.

**References.**

- W. Erb, A spectral interpolation scheme on the unit sphere based on the nodes of spherical Lissajous curves, [arXiv:1802.06546](https://arxiv.org/abs/1802.06546).
- H.-B. Cheong, Double Fourier series on a sphere: applications to elliptic and vorticity equations, Journal of Computational Physics 157 (2000) 327-349.
- H. Yoshimura, Improved double Fourier series on a sphere and its application to a semi-implicit semi-Lagrangian shallow-water model, [Geoscientific Model Development 15 (2022) 2561-2597](https://doi.org/10.5194/gmd-15-2561-2022).
