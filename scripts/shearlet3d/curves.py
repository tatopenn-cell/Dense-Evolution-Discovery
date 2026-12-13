"""Error against the number of kept coefficients M, for three methods on the same volume, with the same M:

  shearlet  the Parseval frame of shearlet3d.py (the M largest of its coefficients, ifftn of the windowed spectrum, orthonormal);
  wavelet   the orthogonal separable wavelet db4 of PyWavelets (pywt.wavedecn, mode periodization, level 3), the M largest coefficients;
  fourier   the isotropic Fourier basis: the M largest coefficients of the orthonormal fftn.

Two volumes: a spherical front (a Gaussian shell and a ball, as in shearlet3d.py) and a phantom of ellipsoids with jumps on their
surfaces, written below, in the manner of the Shepp-Logan phantom (the table of the ellipsoids is this script's own).

    python curves.py --sizes 64,128 --out curves.csv
"""

import argparse
import time

import numpy as np
import pywt
import scipy.fft as sfft

import shearlet3d as S

ELLIPSOIDS = [
    (1.0, 0.0, 0.0, 0.0, 0.69, 0.92, 0.81),
    (-0.8, 0.0, -0.0184, 0.0, 0.6624, 0.874, 0.78),
    (-0.2, 0.22, 0.0, 0.0, 0.11, 0.31, 0.22),
    (-0.2, -0.22, 0.0, 0.0, 0.16, 0.41, 0.28),
    (0.1, 0.0, 0.35, -0.15, 0.21, 0.25, 0.41),
    (0.1, 0.0, 0.1, 0.25, 0.046, 0.046, 0.05),
    (0.1, 0.0, -0.1, 0.25, 0.046, 0.046, 0.05),
    (0.1, -0.08, -0.605, 0.0, 0.046, 0.023, 0.05),
    (0.1, 0.0, -0.606, 0.0, 0.023, 0.023, 0.02),
    (0.1, 0.06, -0.605, 0.0, 0.023, 0.046, 0.02),
]


def phantom(n):
    g = np.linspace(-1, 1, n)
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    vol = np.zeros((n, n, n))
    for val, cx, cy, cz, a, b, c in ELLIPSOIDS:
        vol += val * (((x - cx) / a) ** 2 + ((y - cy) / b) ** 2 + ((z - cz) / c) ** 2 <= 1.0)
    return vol


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def shearlet_curve(vol, ms, j_max, real_budget):
    items = S.analysis(vol, j_max, True)
    mags = np.concatenate([np.abs(c).ravel() for _, _, c in items])
    out = {}
    for m in ms:
        mm = m // 2 if real_budget else m
        thr = np.partition(mags, mags.size - mm)[mags.size - mm]
        rec = S.synthesis([(sl, psi, np.where(np.abs(c) >= thr, c, 0)) for sl, psi, c in items], vol.shape)
        out[m] = rel(rec, vol)
    return out, mags.size


def fourier_curve(vol, ms, real_budget):
    v = sfft.fftn(vol, norm="ortho")
    mags = np.abs(v).ravel()
    out = {}
    for m in ms:
        mm = m // 2 if real_budget else m
        thr = np.partition(mags, mags.size - mm)[mags.size - mm]
        out[m] = rel(sfft.ifftn(np.where(np.abs(v) >= thr, v, 0), norm="ortho").real, vol)
    return out


def wavelet_curve(vol, ms, wave="db4", level=3):
    coeffs = pywt.wavedecn(vol, wave, mode="periodization", level=level)
    arr, slices = pywt.coeffs_to_array(coeffs)
    mags = np.abs(arr).ravel()
    out = {}
    for m in ms:
        thr = np.partition(mags, mags.size - m)[mags.size - m]
        c2 = pywt.array_to_coeffs(np.where(np.abs(arr) >= thr, arr, 0), slices, output_format="wavedecn")
        out[m] = rel(pywt.waverecn(c2, wave, mode="periodization"), vol)
    return out


def slope(ms, errs):
    return float(np.polyfit(np.log(ms), np.log(errs), 1)[0])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="64,128")
    ap.add_argument("--j", type=int, default=3)
    ap.add_argument("--out", default="curves.csv")
    a = ap.parse_args()
    ms = [10**3, 5 * 10**3, 10**4, 5 * 10**4, 10**5]
    f = open(a.out, "w")
    f.write("volume,N,method,budget,M,rel_error" + chr(10))
    for n in (int(x) for x in a.sizes.split(",")):
        for name, vol in (("sphere", S.make_volume(n)), ("phantom", phantom(n))):
            t = time.time()
            res = {}
            for rb in (False, True):
                sh, ncoef = shearlet_curve(vol, ms, a.j, rb)
                fo = fourier_curve(vol, ms, rb)
                res[("shearlet", rb)], res[("fourier", rb)] = sh, fo
            wv = wavelet_curve(vol, ms)
            res[("wavelet", False)] = wv
            res[("wavelet", True)] = wv
            for (meth, rb), d in res.items():
                for m in ms:
                    f.write("%s,%d,%s,%s,%d,%.4e%s" % (name, n, meth, "real numbers" if rb else "coefficients", m, d[m], chr(10)))
                print("CURVE %s N=%d %s budget=%s: " % (name, n, meth, "real" if rb else "coef") + " ".join("%.2e" % d[m] for m in ms) + " | slope %.2f" % slope(ms, [d[m] for m in ms]), flush=True)
            print("TIME %s N=%d %.0f s, shearlet coefficients %d" % (name, n, time.time() - t, ncoef), flush=True)
    f.close()
