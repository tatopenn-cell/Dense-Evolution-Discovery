# findfreqs: a frequency range that is symmetric for low-pass and high-pass

`scipy.signal.findfreqs` picks the frequencies at which `freqs`, `freqs_zpk`, `bode` and `freqresp` evaluate an analog filter. For a low-pass filter and its mirror-image high-pass the range it picks is not the mirror image. This page shows the problem of [scipy/scipy#18085](https://github.com/scipy/scipy/issues/18085), a rule with one decade on each side of the poles and zeros, what it fixes, and what it changes.

![Elliptic filter of order 4, cut-off 1: low-pass and high-pass, with the current range on the left and the symmetric range on the right](assets/findfreqs_symmetric_range/findfreqs_symmetric.png)

On the left the range of the current code, on the right the range of the rule below. The high-pass of the current code starts at 1e-02, a decade lower than the mirror image of the low-pass (1e-01), and spends that decade on a flat part.

## Step 1: see the problem

An elliptic filter of order 4 with cut-off 1, low-pass and high-pass.

```python
from scipy.signal import findfreqs, iirfilter

for btype in ("lp", "hp"):
    b, a = iirfilter(4, 1, 1, 30, btype, analog=True, ftype="ellip", output="ba")
    w = findfreqs(b, a, 200)
    print(btype, f"{w[0]:.0e}", f"{w[-1]:.0e}")
```

SciPy 1.18.1 prints `lp 1e-01 1e+01` and `hp 1e-02 1e+01`. The high-pass is the low-pass with `s` replaced by `1/s`, so its range should be the mirror image `1e-01` to `1e+01`, and it is not.

## Step 2: one decade from the first and the last pole or zero

The current code adds the real and imaginary parts of each pole and zero with different weights (3, 1.5, 2, 0.1) and offsets (0.5), and none of them is documented. The rule here takes the magnitude of every pole and zero, leaves out those at the origin, and goes one decade below the smallest and one decade above the largest, rounded to whole decades.

```python
import numpy as np

def span(ez):
    mag = np.abs(ez)
    mag = mag[mag >= 1e-10]
    return 10 ** np.around(np.log10(mag.min()) - 1), 10 ** np.around(np.log10(mag.max()) + 1)

print(span(np.array([-1 + 0j])))
print(span(np.array([-4 + 3j, 0j])))
```

The first call, a pole at -1, gives `(0.1, 10.0)`. The second, a pole at -4+3j and a zero at the origin, gives `(1.0, 100.0)`: the zero at the origin is left out, because it has no frequency, only a constant slope. Under NumPy 2 the numbers print as `np.float64(0.1)`.

## Step 3: measure the symmetry

140 filters at cut-off frequencies that are a power of 10 (butter, cheby1 with 1 dB, cheby2 with 30 dB, ellip with 1 dB and 30 dB, bessel; orders 1, 2, 3, 4, 5, 6 and 8; cut-offs 0.1, 1, 10 and 1000), and 140 at other cut-offs (0.3, 3, 25 and 300). The high-pass is the low-pass with `s` replaced by `f^2/s`, so its range should be the mirror image of the range of the low-pass about `f`: the lower end of the high-pass times the upper end of the low-pass should equal `f^2`, and the same for the other ends.

| | Exact mirror, cut-off a power of 10 | Largest deviation, cut-off a power of 10 | Largest deviation, other cut-offs | Same range for low-pass and high-pass |
| :--- | :---: | :---: | :---: | :---: |
| Current `findfreqs` | 14 of 140 | 6.00 decades | 4.95 decades | 10 of 140 |
| Rule of Step 2 | **140 of 140** | **0** | 0.95 decades | 112 of 140 |

The last column is not the right test: for Chebyshev and elliptic filters the poles are not at distance `f` from the origin, so the two ranges are mirror images and not equal. The Butterworth and Bessel filters (56 cases) have the same range in both.

Margin between the range and the lowest and the highest pole or zero:

| | Below the lowest pole or zero | Above the highest pole or zero |
| :--- | :---: | :---: |
| Current `findfreqs` | 0.71 to 6.50 decades | 0.18 to 2.29 decades |
| Rule of Step 2 | 0.50 to 1.50 decades | 0.50 to 1.50 decades |

With a cut-off that is not a power of 10 the deviation can reach one decade, because the ends are rounded to whole decades.

## Step 4: what changes

The default range of four public functions changes. With the rule in place of `findfreqs`, six tests of SciPy 1.18.1 fail, all of them tests of the range itself, and 25 of the tests of `freqs`, `freqs_zpk`, `bode`, `freqresp` and `nyquist` pass.

| Test | Expected by the current tests | Rule of Step 2 |
| :--- | :---: | :---: |
| `TestFreqs::test_freq_range`, `H = 1/(s+1)` | 0.01 to 10 | 0.1 to 10 |
| `TestFreqs_zpk::test_freq_range` | 0.01 to 10 | 0.1 to 10 |
| `Test_bode::test_05` | 0.01 to 10 | 0.1 to 10 |
| `Test_bode::test_06`, `Test_freqresp::test_pole_zero`, `H = 1/s` | starts at 0.01 | starts at 0.1 |
| `Test_freqresp::test_freq_range` | 0.01 to 10 | 0.1 to 10 |

The example of the docstring of `findfreqs`, `H = s/(s^2 + 8s + 25)`, goes from 1e-02 to 1e+02 to 1e+00 to 1e+02.

```python
import numpy as np
from scipy.signal import findfreqs
from benchmark_findfreqs import findfreqs_symmetric

for num, den in (([1.0], [1, 1]), ([1, 0], [1, 8, 25])):
    old = findfreqs(num, den, 9)
    new = findfreqs_symmetric(num, den, 9)
    print(f"{old[0]:.0e}", f"{old[-1]:.0e}", "->", f"{new[0]:.0e}", f"{new[-1]:.0e}")
```

It prints `1e-02 1e+01 -> 1e-01 1e+01` for `1/(s+1)` and `1e-02 1e+02 -> 1e+00 1e+02` for the example of the docstring.

## Step 5: in the style of SciPy

`findfreqs` in SciPy uses `array_namespace`, `xpx` and the helpers of `scipy._lib._array_api`. The same rule written the same way, replacing the lines from `integ = ...` to the computation of `lfreq` in the current function:

```python
import scipy._external.array_api_extra as xpx
from scipy.signal import _polyutils as _pu
from scipy.signal._filter_design import _logspace
from scipy._lib._array_api import array_namespace, is_jax, xp_float_to_complex


def findfreqs_symmetric(num, den, N, kind='ba'):
    xp = array_namespace(num, den)
    num, den = map(xp.asarray, (num, den))

    if kind == 'ba':
        ep = xpx.atleast_nd(_pu.polyroots(den, xp=xp), ndim=1, xp=xp)
        tz = xpx.atleast_nd(_pu.polyroots(num, xp=xp), ndim=1, xp=xp)
    elif kind == 'zp':
        ep = xpx.atleast_nd(den, ndim=1, xp=xp)
        tz = xpx.atleast_nd(num, ndim=1, xp=xp)
    else:
        raise ValueError("input must be one of {'ba', 'zp'}")

    ep = xp_float_to_complex(ep, xp=xp)
    tz = xp_float_to_complex(tz, xp=xp)

    if ep.shape[0] == 0:
        ep = xp.asarray([-1000], dtype=ep.dtype)

    ez = xp.concat((
        ep[xp.imag(ep) >= 0],
        tz[(xp.abs(tz) < 1e5) & (xp.imag(tz) >= 0)]
    ))

    mag = xp.abs(ez)
    mag = mag[mag >= 1e-10]
    if mag.shape[0] == 0:
        mag = xp.asarray([1.0], dtype=mag.dtype)

    # the fudge factor is for backwards compatibility: round(-1.5) can be -1 or -2
    # depending on the floating-point jitter in -1.5
    fudge = 1e-14 if is_jax(xp) else 0
    hfreq = xp.round(xp.log10(xp.max(mag)) + 1)
    lfreq = xp.round(xp.log10(xp.min(mag)) - 1 - fudge)

    w = _logspace(lfreq, hfreq, N, xp=xp)
    return w
```

Against the NumPy version of the program below it gives the same array on 560 filters (the 280 filters of Step 3, low-pass and high-pass). With this function in place of `findfreqs` the six tests of Step 4 fail and the 25 others pass. Only the NumPy backend was tried; torch, jax and cupy were not, and the fudge factor for jax is kept as it is in the current code without having been run.

## Details

### Limits

- One decade is a choice: after rounding to whole decades the margin is between 0.5 and 1.5 decades. The issue says the original idea seems to have been about one decade from the last pole or zero; it is not documented in the code.
- Poles and zeros at the origin are left out. A system with a zero at the origin starts one decade below its smallest pole (rounded), not two as before, and shows less of the rising slope.
- The measure covers 280 designs: five filter types, orders up to 8, eight cut-offs. It does not cover band-pass and band-stop filters or other families of systems.
- The mirror image is exact when the cut-off is a power of 10; for other cut-offs the ends are rounded to decades and the deviation is up to 0.95 decades.
- The figure shows one filter.
- A change of the default range of `freqs`, `freqs_zpk`, `bode` and `freqresp` needs the decision of the maintainers of SciPy, and changes six tests and the docstring example.

### The Python program

Save as `benchmark_findfreqs.py` (needs `numpy`, `scipy` and, for the figure, `matplotlib`) and run `python benchmark_findfreqs.py`. It prints the ranges of the example of Step 1 for two cut-offs, the table of Step 3 and writes `findfreqs_symmetric.png`.

```python
import itertools

import numpy as np
from scipy.signal import findfreqs, iirfilter, tf2zpk


def findfreqs_symmetric(num, den, N, kind='ba'):
    if kind == 'ba':
        ep = np.atleast_1d(np.roots(den)) + 0j
        tz = np.atleast_1d(np.roots(num)) + 0j
    elif kind == 'zp':
        ep = np.atleast_1d(den) + 0j
        tz = np.atleast_1d(num) + 0j
    else:
        raise ValueError("input must be one of {'ba', 'zp'}")

    if len(ep) == 0:
        ep = np.atleast_1d(-1000) + 0j

    ez = np.r_['-1',
               np.compress(ep.imag >= 0, ep, axis=-1),
               np.compress((np.abs(tz) < 1e5) & (tz.imag >= 0), tz, axis=-1)]

    mag = np.abs(ez)
    mag = mag[mag >= 1e-10]
    if mag.size == 0:
        mag = np.array([1.0])

    hfreq = np.around(np.log10(np.max(mag)) + 1)
    lfreq = np.around(np.log10(np.min(mag)) - 1)
    return np.logspace(lfreq, hfreq, N)


TYPES = [("butter", {}), ("cheby1", {"rp": 1}), ("cheby2", {"rs": 30}), ("ellip", {"rp": 1, "rs": 30}), ("bessel", {})]
ORDERS = [1, 2, 3, 4, 5, 6, 8]
F_POW10 = [0.1, 1.0, 10.0, 1000.0]
F_OTHER = [0.3, 3.0, 25.0, 300.0]


def design(ft, kw, n, f, btype):
    return iirfilter(n, f, btype=btype, analog=True, ftype=ft, output="ba", **kw)


def margins(b, a, w):
    z, p, _ = tf2zpk(b, a)
    ez = np.r_[p[p.imag >= 0], z[(np.abs(z) < 1e5) & (z.imag >= 0)]]
    ez = np.abs(ez[np.abs(ez) >= 1e-10])
    return np.log10(ez.min()) - np.log10(w[0]), np.log10(w[-1]) - np.log10(ez.max())


def measure():
    for name, fn in (("current", findfreqs), ("symmetric", findfreqs_symmetric)):
        exact = same = total = 0
        worst10 = worst_other = 0.0
        lo, hi = [], []
        for (ft, kw), n in itertools.product(TYPES, ORDERS):
            for f in F_POW10 + F_OTHER:
                r = {}
                for bt in ("lp", "hp"):
                    b, a = design(ft, kw, n, f, bt)
                    w = fn(b, a, 50)
                    r[bt] = (np.log10(w[0]), np.log10(w[-1]))
                    m = margins(b, a, w)
                    lo.append(m[0])
                    hi.append(m[1])
                err = max(abs(r["hp"][0] + r["lp"][1] - 2 * np.log10(f)),
                          abs(r["hp"][1] + r["lp"][0] - 2 * np.log10(f)))
                if f in F_POW10:
                    total += 1
                    exact += err < 1e-9
                    same += bool(np.allclose(r["lp"], r["hp"]))
                    worst10 = max(worst10, err)
                else:
                    worst_other = max(worst_other, err)
        print(f"{name}: mirror image about f exact for {exact} of {total} (f a power of 10), "
              f"largest deviation {worst10:.2f} decades; other f: {worst_other:.2f} decades; "
              f"same range for LP and HP: {same} of {total}")
        print(f"   margin below the lowest pole or zero: {min(lo):.2f} to {max(lo):.2f} decades; "
              f"above the highest: {min(hi):.2f} to {max(hi):.2f} decades")


def plot(path="findfreqs_symmetric.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 2, figsize=(9, 6), sharey=True)
    cols = (("current findfreqs", findfreqs), ("symmetric range", findfreqs_symmetric))
    for i, bt in enumerate(("lp", "hp")):
        b, a = design("ellip", {"rp": 1, "rs": 30}, 4, 1.0, bt)
        for j, (title, fn) in enumerate(cols):
            w = fn(b, a, 200)
            h = np.polyval(b, 1j * w) / np.polyval(a, 1j * w)
            axs[i, j].semilogx(w, 20 * np.log10(np.abs(h)))
            axs[i, j].axvline(1.0, color="0.6", lw=0.8)
            axs[i, j].set_title(f"{title}, {bt.upper()}, f = 1")
            axs[i, j].grid(True, which="both", alpha=0.3)
            axs[i, j].set_xlabel("w (rad/s)")
        axs[i, 0].set_ylabel("|H| (dB)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)


if __name__ == "__main__":
    for f in [1, 1000]:
        for btype in ["lp", "hp"]:
            b, a = design("ellip", {"rp": 1, "rs": 30}, 4, f, btype)
            w_old = findfreqs(b, a, 200)
            w_new = findfreqs_symmetric(b, a, 200)
            print(f"f={f:4d} {btype} | current: [{w_old[0]:.0e}, {w_old[-1]:.0e}] | symmetric: [{w_new[0]:.0e}, {w_new[-1]:.0e}]")
    measure()
    plot()
```
