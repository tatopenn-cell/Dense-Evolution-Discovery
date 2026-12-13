# Parseval shearlets in 3D in the Fourier domain, with the windows cropped to 5-smooth boxes

A shearlet system covers the Fourier space of a volume with windows that are long in one direction and thin in the others, at several scales and many orientations, so that a surface in the volume (a sphere, a front) is described by few coefficients. This page shows a Parseval frame of this kind written in the Fourier domain in about 120 lines of NumPy and SciPy, with two choices that make it cheaper: the 3D directional window is a product of two 2D windows (the factorisation), and every window is cropped to the smallest box of 5-smooth size (`scipy.fft.next_fast_len`) that holds its support. It reports what the crop saves, which is less than one might hope, and what the frame does on a real test, keeping the 2 % largest coefficients of a volume with a spherical front, against keeping the 2 % largest Fourier coefficients.

The wish list of Boost.Math ([boostorg/math#303](https://github.com/boostorg/math/issues/303)) asks for further work in multidimensional harmonic analysis. This is a Python sketch, nothing is proposed to Boost.Math, and there is no C++ version.

## Step 1: the frame

For a volume `vol` of N³ samples, `v = fftshift(fftn(vol))` is its Fourier transform. A window `psi` is a real function on the same grid, and the frame is a list of windows whose squares add up to 1 at every frequency. Then, with orthonormal transforms,

```latex
\sum_\psi \big\| \mathrm{ifft}(\hat f \, \psi) \big\|^2 = \sum_\psi \sum_\xi \psi(\xi)^2 |\hat f(\xi)|^2 = \| f \|^2 ,
\qquad
f = \sum_\psi \mathrm{ifft}\big(\psi \cdot \mathrm{fft}( \mathrm{ifft}(\hat f \psi) )\big) ,
```

so the coefficients `ifftn(v * psi)` keep all the energy (a Parseval frame) and `f` is the sum of `psi * fftn(c)` over the windows. The windows are: a low-pass `w_low` for the largest scale; for each of `J` scales a band `w_band` in the max-norm of the frequency (the radii of the bands are 2⁻ᴶ, ..., 1, in steps of 2, and the edge of a band is a Meyer step between 0.75 and 1.25 times the radius), split by the three cones (the direction of largest frequency is x, y or z), and in every cone `K = 2^j` directions in each of the two slopes `fy/fx` and `fz/fx`, with `K² = 4^j` windows. With `J = 3` this makes 1 + 3 (1 + 4 + 16) = 64 windows. The edges of all the windows are the Meyer step `meyer_step`, a smooth polynomial transition, so that the squares add up exactly.

```python
import numpy as np
from shearlet3d import blocks

n = 32
tot = np.zeros((n, n, n))
for sl, psi in blocks(n, 3, False):
    tot += psi**2
print(tot.min(), tot.max())
```

```
0.9999999999999996 1.0000000000000004
```

The sum of the squares of the 64 windows is 1 to 4.4e-16 at every one of the 32³ frequencies. This is the Parseval property; everything else is bookkeeping.

## Step 2: factorising the directional windows

A 3D window in the cone of x is the product of a radial band, a cone mask and two directional factors, one in the slope `fy/fx` and one in `fz/fx`. The code builds the K windows of a slope once, on a 2D grid, and gets the 3D window by an outer product: for the cone of x, `w1[:, :, None] * w2[:, None, :]`, and for the cones of y and z the same with the axes permuted (and transposed). The memory of the windows is then K 2D arrays instead of K² 3D arrays, and the product `base * w1 * w2` is computed when the window is needed. This is the "zero memory" of the title: no window or coefficient is kept after its contribution is added.

The cones come from a smooth mask `t = meyer_step((|fb| / |fa| - 0.8) / 0.4)` of the ratio of two frequencies, with `cx = sqrt((1 - t_ab²)(1 - t_ac²))`, `cy`, `cz` such that `cx² + cy² + cz² = 1` (the sum was 1.000000 at N = 32, with both the minimum and the maximum over the cube).

## Step 3: cropping the window to a 5-smooth box

A window is zero on most of the cube. The code finds the smallest box that holds its support, and enlarges the length of the box to the next 5-smooth number (`scipy.fft.next_fast_len`), so that the FFT of the box is fast, and then transforms only the box. The first version of this crop had a bug, and its correction is the line that matters on this page. The box was placed with `start = centre - flen // 2`, `centre = (c_min + c_max) // 2`; for an even length the box missed the last index of the support. For indices 4 to 27 (24 values) the box was 3 to 26, and the window lost its last plane. At N = 32 this lost energy in 36 of the 63 band windows (the low-pass was not counted) and gave a reconstruction error of 1.6e-06; at N = 48, 1.9e-07; at N = 64 the lengths happened to be fine and the error was 6.7e-16. The box must start where the support starts, less half of the extra length:

```python
def fast_len_slice(c_min, c_max, n):
    length = int(c_max - c_min + 1)
    flen = sfft.next_fast_len(length)
    if flen >= n:
        return slice(0, n)
    start = max(0, min(n - flen, int(c_min) - (flen - length) // 2))
    return slice(start, start + flen)
```

With this line, the reconstruction error is 4e-16 at N = 32, 48 and 64 (table below).

## Step 4: the exact reconstruction, with and without the crop

```python
from shearlet3d import make_volume, roundtrip

vol = make_volume(32)
e, nb = roundtrip(vol, 3, True)
print(nb, e)
```

```
64 4.2e-16
```

The 64 windows reconstruct the volume (a Gaussian shell around radius 0.55 plus a ball of radius 0.45 with a jump of 0.5 on its surface) to 4.2e-16 in relative norm. `roundtrip` computes `ifftn(v * psi)` and then `psi * fftn(c)` for every window. **This test verifies the partition of Parseval and the crop, not the coefficients:** `psi * fftn(ifftn(v * psi))` is `psi² v`, whatever the box is, so the error is the sum of `psi²` minus 1 plus the energy that the crop loses. It is the test that found the bug of Step 3, and a test of this kind cannot say that the coefficients are sparse.

## Step 5: the coefficients, and keeping the largest 2 %

For the volume of Step 4, whose front is a sphere (the ball), we keep the largest coefficients of the frame and the largest Fourier coefficients, the same number `m` of each, `m` = 2 % of N³, and compare the relative error of what is rebuilt:

```python
from shearlet3d import make_volume, threshold_test

vol = make_volume(32)
es, ef, nc, m, en, eo, mo = threshold_test(vol, 3, 0.02)
print(m, nc, es, ef, en)
```

```
655 1288844 0.0741 0.06922 1.0
```

The frame has 1,288,844 coefficients at N = 32 (a redundancy of 39 times, because the boxes of the low scales are the whole cube), and 655 of them (the largest by modulus) give a relative error of 0.0741; the 655 largest Fourier coefficients give 0.0692. The last number, 1.0, is the energy of all the coefficients over the energy of the volume.

## Results

Kaggle, 4 CPU cores, NumPy 2.1.3 and SciPy 1.16.3, `J = 3` (64 windows), the best of 3 runs. The dense method has the same windows, the same arithmetic, and no crop and no bounding box: every window is a cube of N³ and every transform is of size N³. The memory is the peak of `tracemalloc` in a separate run.

| N | Cropped | Dense | Speed-up | Memory, cropped | Memory, dense | Error, cropped | Error, dense |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 129 ms | 186 ms | 1.44 | 5.5 MiB | 5.3 MiB | 3.8e-16 | 4.6e-16 |
| 48 | 463 ms | 569 ms | 1.23 | 18.2 MiB | 17.8 MiB | 3.9e-16 | 4.2e-16 |
| 64 | 1070 ms | 1378 ms | 1.29 | 43.0 MiB | 42.1 MiB | 7.2e-16 | 3.6e-16 |

The keep-the-largest test, `m` = 2 % of N³ coefficients for both (the Parseval frame has orthonormal coefficients, so the moduli are comparable):

| N | Coefficients of the frame | Redundancy | Kept | Error, shearlet | Error, Fourier | Energy of the coefficients over energy of the volume |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 1,288,844 | 39.3 | 655 | 7.41e-02 | 6.93e-02 | 1.000000 |
| 48 | 4,367,392 | 39.5 | 2,212 | 5.35e-02 | 5.78e-02 | 1.000000 |
| 64 | 10,539,726 | 40.2 | 5,243 | 4.25e-02 | 5.01e-02 | 1.000000 |

Keeping 2 % of the coefficients of the frame itself (210,795 at N = 64, 0.05 % of N³ times the redundancy) gives an error of 2.77e-02 at N = 32, 1.79e-02 at N = 48 and 1.25e-02 at N = 64; this uses 40 times more numbers and is not an equal comparison.

## Step 6: the same number of coefficients, against wavelets and Fourier

The test of Step 5 compared the frame with Fourier only, at one M. `curves.py` keeps the M largest coefficients of three methods on the same volume, for M = 1,000, 5,000, 10,000, 50,000 and 100,000, and gives the relative error of what is rebuilt: the frame of this page (`J = 3`), the orthogonal separable wavelet db4 of PyWavelets (`wavedecn`, mode `periodization`, 3 levels; not Meyer 3D) and the orthonormal 3D Fourier transform. Two volumes: the spherical front of Step 4 and a phantom of ten ellipsoids with jumps on their surfaces, in the manner of the Shepp–Logan phantom (its table of ellipsoids is in the script, written for this page and not copied from a standard table). A complex coefficient (frame, Fourier) counts as one, like a real coefficient of the wavelet; the second budget below counts it as two real numbers.

```python
from curves import phantom, wavelet_curve, fourier_curve, shearlet_curve

vol = phantom(64)
ms = [1000, 5000, 10000, 50000, 100000]
for c in (wavelet_curve(vol, ms), fourier_curve(vol, ms, False), shearlet_curve(vol, ms, 3, False)[0]):
    print({k: round(v, 4) for k, v in c.items()})
```

```
{1000: 0.5805, 5000: 0.3501, 10000: 0.2392, 50000: 0.0238, 100000: 0.0004}
{1000: 0.701, 5000: 0.6187, 10000: 0.5682, 50000: 0.373, 100000: 0.2407}
{1000: 0.6741, 5000: 0.5677, 10000: 0.5033, 50000: 0.3474, 100000: 0.2905}
```

The three lines are the wavelet, Fourier and the frame, N = 64, on the local machine; the Kaggle run of the table below agrees to the three digits that its log prints (for example 5.80e-01 for the wavelet at M = 1,000); the last digits of a threshold can depend on the machine.

Relative error at N = 128 (Kaggle, `J = 3`, 85,250,969 coefficients in the frame), M coefficients for every method:

| Volume | Method | M = 1,000 | 5,000 | 10,000 | 50,000 | 100,000 | Slope |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sphere | Shearlet | 6.73e-01 | 7.58e-02 | 4.05e-02 | 2.39e-02 | 1.97e-02 | -0.73 |
| Sphere | Wavelet db4 | 4.25e-01 | 3.58e-02 | 2.25e-02 | 3.09e-03 | 5.30e-04 | -1.37 |
| Sphere | Fourier | 6.54e-02 | 5.03e-02 | 4.48e-02 | 3.40e-02 | 2.99e-02 | -0.17 |
| Phantom | Shearlet | 7.41e-01 | 5.68e-01 | 5.13e-01 | 3.57e-01 | 3.00e-01 | -0.20 |
| Phantom | Wavelet db4 | 6.70e-01 | 4.39e-01 | 3.57e-01 | 1.72e-01 | 8.82e-02 | -0.43 |
| Phantom | Fourier | 7.01e-01 | 6.20e-01 | 5.74e-01 | 4.30e-01 | 3.62e-01 | -0.14 |

The slope is the slope of the log of the error against the log of M over the five points. The values at N = 64 and 96, the second budget (a complex coefficient counted as two numbers) and the points of all the curves are in `curves_64_96_128.csv`. What the table says:

- **The wavelet wins, on both volumes and at almost every M.** At N = 128 and M = 100,000 the wavelet error of the sphere is 5.3e-04, the frame's 1.97e-02 and Fourier's 2.99e-02. The only exception is M = 1,000 on the sphere, where Fourier (6.5e-02) beats both, because a smooth radial blob is a handful of Fourier modes.
- **At N = 128 the frame beats Fourier from M = 10,000 on the sphere and from M = 5,000 on the phantom, and is worse below.** At M = 1,000 and N = 128 the frame's error on the sphere is 0.67 against Fourier's 0.065. The slopes (-0.73 against -0.17 on the sphere, -0.20 against -0.14 on the phantom) are steeper for the frame, but five points of a range that depends on N are not a rate.
- **N = 64 is different.** The sphere error of the frame at M = 1,000 is 6.1e-02, below Fourier's 6.6e-02; from N = 96 on the frame loses at that M (0.32 against 0.065). The comparison with Fourier of Step 5 at "2 % of N³" holds (4.3e-02 against 5.0e-02 at N = 64), but it is a comparison with the weakest of the three methods.

Why the frame is poor at a small M is not shown by these runs. One reading is that the low-pass window of `J = 3` covers a box of about (N/4)³ coefficients, 32,768 at N = 128, in which a smooth ball is spread over thousands of positions, while the 3 levels of the wavelet leave (N/8)³ = 4,096 and Fourier needs a few modes; a larger `J` at a larger N would shrink it. This is not tested here.

## Step 7: a smaller low-pass window, at the price of redundancy

At M = 1,000 the frame is much worse than Fourier at N = 96 and 128 (Step 6). The low-pass window of `J = 3` is the ball of radius 2⁻³ of the maximum frequency, and its coefficients are the values of a smooth, subsampled copy of the volume: a ball is spread over thousands of them. In `shearlet3d.py` the radii of the bands are `2**-J, ..., 1` (the same as before for `J = 3`), so `J = 4` halves the radius of the low-pass window and adds a band. The same comparison at N = 128 and M coefficients, sphere and phantom (Kaggle, `curves.py --sizes 128 --js 3,4`; `J = 5` ended without a result: the process died silently, most likely for memory, because the frame keeps all its coefficients here and `J = 4` already has 259 million):

| Volume | Method | M = 1,000 | 5,000 | 10,000 | 50,000 | 100,000 | Coefficients of the frame |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sphere | Shearlet, `J = 3` | 6.73e-01 | 7.58e-02 | 4.05e-02 | 2.39e-02 | 1.97e-02 | 85,250,969 (redundancy 40.7) |
| Sphere | Shearlet, `J = 4` | 6.13e-02 | 4.35e-02 | 3.83e-02 | 2.71e-02 | 2.35e-02 | 259,503,006 (redundancy 123.7) |
| Sphere | Wavelet db4 | 4.25e-01 | 3.58e-02 | 2.25e-02 | 3.09e-03 | 5.30e-04 | 2,097,152 |
| Sphere | Fourier | 6.54e-02 | 5.03e-02 | 4.48e-02 | 3.40e-02 | 2.99e-02 | 2,097,152 |
| Phantom | Shearlet, `J = 3` | 7.41e-01 | 5.68e-01 | 5.13e-01 | 3.57e-01 | 3.00e-01 | 85,250,969 |
| Phantom | Shearlet, `J = 4` | 6.75e-01 | 5.77e-01 | 5.20e-01 | 3.72e-01 | 3.16e-01 | 259,503,006 |
| Phantom | Wavelet db4 | 6.70e-01 | 4.39e-01 | 3.57e-01 | 1.72e-01 | 8.82e-02 | 2,097,152 |

On the sphere the smaller low-pass window takes the error at M = 1,000 from 0.67 to 0.061, the value of Fourier (0.065), and it takes the error at M = 100,000 from 0.0197 to 0.0235, worse; on the phantom it changes little. So the reading of Step 6 holds for a small M on the sphere; for a larger M the extra band does not help, and the wavelet is better than both at M ≥ 5,000. The price is the redundancy, three times more coefficients and 2.7 times more time (102 s against 38 s) for one more band. The points are in `curves_N128_J3_J4.csv`.

## Step 8: no array of the size of the cube

The windows of Steps 1 to 4 are made from a few arrays of N³ numbers (the maximum norm of the frequency, the three cone masks, the band weight and the three grids of frequencies), and the memory of the crop does not shrink because of them: the peak of the cropped version is 43.0 MiB against 42.1 MiB of the dense one at N = 64. `blocks_lowmem` makes every window on its own box from the one-dimensional vector of the frequencies and the two-dimensional arrays of the slopes, with the box found from the support of the band (the transition of the Meyer step reaches 1.25 times its edge) and of the directional windows; it gives the same 64 windows and the same error of reconstruction.

```python
from shearlet3d import make_volume, roundtrip

vol = make_volume(64)
print(roundtrip(vol, 3, True, False))
print(roundtrip(vol, 3, True, True))
```

```
(np.float64(7.889885912848431e-16), 64)
(np.float64(7.901084792913146e-16), 64)
```

(`roundtrip` returns the error of reconstruction and the number of windows: the two versions agree to 1e-18 on the error.) The peak memory of the three versions, each in a process of its own (`memory_bench.py`, Kaggle, numpy peak of `tracemalloc` and the peak resident memory less that of the process after the volume is built):

| N | J | Version | Time | NumPy peak | Extra resident peak |
| ---: | ---: | :--- | ---: | ---: | ---: |
| 64 | 3 | dense | 1.2 s | 42.1 MiB | 36.4 MiB |
| 64 | 3 | cropped | 1.0 s | 43.0 MiB | 42.8 MiB |
| 64 | 3 | no cube array | 2.8 s | 30.2 MiB | 23.7 MiB |
| 128 | 3 | dense | 13.5 s | 336.3 MiB | 288.4 MiB |
| 128 | 3 | cropped | 10.0 s | 342.3 MiB | 318.9 MiB |
| 128 | 3 | no cube array | 24.9 s | 240.8 MiB | 190.1 MiB |
| 192 | 3 | dense | 46.8 s | 1134.6 MiB | 813.1 MiB |
| 192 | 3 | cropped | 33.3 s | 1154.4 MiB | 857.8 MiB |
| 192 | 3 | no cube array | 109.0 s | 811.9 MiB | 529.3 MiB |
| 128 | 4 | dense | 51.0 s | 336.4 MiB | 288.5 MiB |
| 128 | 4 | cropped | 28.4 s | 342.7 MiB | 341.4 MiB |
| 128 | 4 | no cube array | 75.1 s | 241.3 MiB | 206.0 MiB |
| 192 | 4 | dense | 178.7 s | 1134.9 MiB | 813.8 MiB |
| 192 | 4 | cropped | 94.4 s | 1155.1 MiB | 946.4 MiB |
| 192 | 4 | no cube array | 309.9 s | 812.9 MiB | 490.6 MiB |

The version with no array of the size of the cube has a peak 28 % lower in NumPy (241 against 336 MiB at N = 128; 812 against 1,135 MiB at N = 192) and 34 % to 48 % lower in resident memory, and takes 2.5 to 3.3 times longer than the cropped one, because every window is evaluated twice on small boxes (the first time to find its support, the second to cut it). Every version has an error of reconstruction below 8e-16. The peak does not go to the size of one box: the volume in the Fourier domain, the sum of the windows and the result are three arrays of N³ complex numbers (33.5 MiB each at N = 128, the same size as the volume), and the transforms need more; the peak at N = 128 is 7.2 of these cubes. The gain is 28 % to 48 %, not 90 %, and it is paid in time.

## Step 9: denoising against a stationary wavelet

The frame is redundant (40 times), so the fair opponent of a denoising test is not the orthogonal wavelet of Step 6 but an undecimated one of comparable redundancy. `denoise.py` adds white Gaussian noise with a standard deviation equal to 0.25, 0.5 or 1.0 times the RMS of the volume, and denoises it with three transforms, each with a hard threshold `k` times the standard deviation of the noise in the coefficient (for the frame, the standard deviation of the noise in a window is sigma times the square root of the mean of psi squared over its box; for the stationary wavelet it is measured on a separate realisation of the noise): the frame (`J = 3`, redundancy 40), the stationary wavelet db4 of PyWavelets (`pywt.swtn`, 3 levels, redundancy 22, the approximation kept) and the orthogonal wavelet db4 (redundancy 1). The threshold `k` is swept over 1, 1.5, 2, 2.5, 3, 3.5, 4 and 5 and the best value is reported for each method, with the clean volume known, so the numbers are what each method can do with an oracle choice of its threshold, the same for the three. PSNR is 20 log10 of the range of the clean volume over the RMS error, in dB (Kaggle, N = 64 and 128, the volumes of Step 6):

| Volume | N | Noise / RMS | Input PSNR | Shearlet (k) | SWT db4 (k) | DWT db4 (k) | Shearlet − SWT |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sphere | 64 | 0.25 | 20.87 dB | 36.16 (3.0) | 36.28 (3.5) | 33.79 (4.0) | -0.12 dB |
| Sphere | 64 | 0.50 | 14.85 dB | 33.34 (3.5) | 33.19 (3.5) | 31.08 (4.0) | +0.16 dB |
| Sphere | 64 | 1.00 | 8.83 dB | 29.89 (3.5) | 30.88 (4.0) | 29.29 (5.0) | -0.99 dB |
| Sphere | 128 | 0.25 | 20.78 dB | 39.11 (3.5) | 39.17 (3.5) | 36.64 (4.0) | -0.06 dB |
| Sphere | 128 | 0.50 | 14.76 dB | 35.45 (3.5) | 35.96 (4.0) | 34.02 (5.0) | -0.50 dB |
| Sphere | 128 | 1.00 | 8.74 dB | 31.31 (3.5) | 33.13 (4.0) | 31.64 (5.0) | -1.82 dB |
| Phantom | 64 | 0.25 | 25.98 dB | 31.11 (2.5) | 33.55 (3.0) | 29.75 (2.5) | -2.45 dB |
| Phantom | 64 | 0.50 | 19.96 dB | 26.91 (2.5) | 28.43 (3.0) | 24.80 (3.0) | -1.53 dB |
| Phantom | 64 | 1.00 | 13.94 dB | 23.42 (3.0) | 24.00 (3.0) | 20.69 (3.5) | -0.58 dB |
| Phantom | 128 | 0.25 | 25.88 dB | 33.47 (2.5) | 35.64 (3.0) | 31.78 (3.0) | -2.17 dB |
| Phantom | 128 | 0.50 | 19.86 dB | 29.36 (3.0) | 30.33 (3.0) | 26.70 (3.0) | -0.97 dB |
| Phantom | 128 | 1.00 | 13.84 dB | 26.15 (3.0) | 26.00 (3.0) | 22.94 (3.5) | +0.15 dB |

*Shearlet − SWT* is the difference of the best PSNR of the frame and of the stationary wavelet. The stationary wavelet is better than the frame in 10 of the 12 cases, by up to 2.45 dB (on the phantom at the lowest noise) and 1.82 dB (on the sphere at the highest noise); in two cases the frame is better by 0.15 and 0.16 dB, and in two more it is behind by 0.06 and 0.12 dB, which is a tie. The frame is better than the orthogonal wavelet in 11 of the 12 cases, by 0.6 to 3.4 dB (the exception is the sphere at N = 128 and the highest noise, where the orthogonal wavelet is 0.33 dB ahead). So the redundancy that the frame pays for is worth it against an orthogonal wavelet, and it is not worth it against a stationary wavelet with half of its redundancy. All the values for every threshold are in `denoise_64_128.csv`.

## Details

### Limits

- **The crop gains 1.2 to 1.4 times, and no memory.** The windows of the large scales fill most of the cube, and the transform of a box that is nearly the cube costs nearly the same. The peak of memory is the same (the cropped run is 2 % to 4 % above the dense one) because the arrays of the setup (the radial norm, the three cone masks, the frequency grids), all N³, are made in both. The script it came from printed "vs 3321.6 ms" next to its time; that figure is not in the code, and the dense run on the same machine of this page takes 1.4 s at N = 64.
- **Against Fourier a small advantage; against wavelets a loss.** At N = 32 the shearlets are worse than Fourier (7.4e-02 against 6.9e-02), at N = 48 better by 7 % and at N = 64 by 15 %, with M = 2 % of N³. Step 6 adds the orthogonal wavelet db4, which beats the frame on both volumes at almost every M (at N = 128 and M = 100,000, 5.3e-04 against 1.97e-02 on the sphere), and the frame with `J = 3` is worse than Fourier at M = 1,000 from N = 96. The advantage over Fourier in the first table is real and small, and it is not an advantage over the standard reference. The slopes of Step 6 do not confirm a rate: they are measured over a range of M where the wavelet already resolves the whole surface of the ball (at N = 128 the ball has about 10⁴ surface voxels).
- **The theory.** For functions that are smooth away from C² surfaces, [Guo and Labate (2010)](https://www.math.uh.edu/~dlabate/shear3D_ERA.pdf) prove, for their Parseval frame of 3D shearlets, that the N largest coefficients give an error ‖f − f_N‖² of order N⁻¹ (log N)², against N⁻¹ᐟ² for wavelets, and the paper says N⁻¹ᐟ³ for Fourier; the longer proof is in the [SIAM paper (2012)](https://www.math.uh.edu/~dlabate/shear3D_SIMA.pdf). The frame of this page (Meyer-type windows, three smooth cones, directions by slope) follows the same idea and is not their construction, so the theorem is not claimed for it, and the three sizes above neither confirm nor contradict the rate.
- **The round trip does not test the coefficients.** See Step 4: without thresholding it checks the partition of Parseval and the crop, and a mistake in the shape of a window that keeps `Σ psi² = 1` would not be seen by it. The threshold test sees the shape, but only through the error of one volume.
- **Redundancy 40 for `J = 3`, 124 for `J = 4`.** The boxes of the large scales are almost the whole cube, and the frame is the 64 windows. The coefficients are not stored by `roundtrip`, which is the zero-memory case; `analysis` stores all of them (10.5 million complex numbers at N = 64).
- **No Hermitian symmetry is used.** The windows are not symmetric under `ξ → −ξ`, so the coefficients are complex; the Fourier coefficients are counted the same way, with the same number `m`, although half of them are the conjugates of the others.
- **Denoising: the stationary wavelet wins.** Step 9: against `pywt.swtn` with db4 the frame is behind in 10 of 12 cases (by up to 2.45 dB) and ahead by 0.15 dB in two; against the orthogonal wavelet it is ahead in 11 of 12. The thresholds are an oracle choice (the clean volume is known) and a hard threshold; a rule that does not know the clean volume, or a different threshold for each direction, was not tried, and the frame has only the one construction of this page. The test does not show a case where the frame is better than the standard references, and the directional advantage that its theory predicts for the curves of the surface was not seen at these sizes, with these volumes and with this construction.
- **Python only.** The slices, the products and the transforms are NumPy and SciPy; a C++17 version is not written. Nothing here is a claim about Boost.Math.
- **Sources.** The papers of Guo and Labate were read for the abstract and the statement of the rate; Kutyniok and Labate's book and the papers on compactly supported shearlets were not read for this page, and the quantum RAG of the author has no paper on shearlets.

### Files

[scripts/shearlet3d](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/tree/main/scripts/shearlet3d): `shearlet3d.py` has the whole frame, the dense and cropped round trip, the threshold test and the benchmark (`python shearlet3d.py --sizes 32,48,64 --repeat 3`). The Kaggle run of the tables is the same file.
