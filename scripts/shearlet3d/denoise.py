"""3D denoising with three transforms, with the threshold swept and the best value reported for each:

  shearlet  the Parseval frame of shearlet3d.py (J = 3, redundancy about 41), hard threshold k * sigma_w on every coefficient, sigma_w the
            standard deviation of the noise in the window (sigma times the square root of the mean of psi squared over its box);
  swt       the stationary (undecimated) wavelet db4 of PyWavelets, pywt.swtn, 3 levels (redundancy 22), hard threshold k * sigma_s on the
            detail coefficients, sigma_s the standard deviation measured on a separate realisation of the noise, the approximation kept;
  dwt       the orthogonal wavelet db4 (pywt.wavedecn, 3 levels, redundancy 1), hard threshold k * sigma on the details.

The noise is Gaussian white, with the standard deviation sigma = r times the RMS of the volume. "Best" is the best k of the list for
each method with the clean volume known (an oracle choice, the same for the three methods).

    python denoise.py --sizes 64,128 --noise 0.25,0.5,1.0 --out denoise.csv
"""

import argparse
import time

import numpy as np
import pywt
import scipy.fft as sfft

import shearlet3d as S
from curves import phantom

KS = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]


def psnr(est, ref):
    rng = float(ref.max() - ref.min())
    rmse = float(np.sqrt(np.mean((est - ref) ** 2)))
    return 20.0 * np.log10(rng / rmse)


def rel(est, ref):
    return float(np.linalg.norm(est - ref) / np.linalg.norm(ref))


def shearlet_denoise(noisy, sigma, ks, j=3):
    items = S.analysis(noisy, j, True)
    sw = [sigma * np.sqrt(np.mean(psi**2)) for _, psi, _ in items]
    out = {}
    for k in ks:
        kept = [np.where(np.abs(c) >= k * s, c, 0) for (_, _, c), s in zip(items, sw)]
        out[k] = S.synthesis([(sl, psi, c) for (sl, psi, _), c in zip(items, kept)], noisy.shape)
    return out, sum(c.size for _, _, c in items) / noisy.size


def swt_denoise(noisy, sigma, ks, level=3, wave="db4"):
    noise = np.random.default_rng(12345).normal(0.0, sigma, noisy.shape)
    ref = pywt.swtn(noise, wave, level=level)
    sig = [{key: float(np.std(v)) for key, v in lev.items()} for lev in ref]
    co = pywt.swtn(noisy, wave, level=level)
    out = {}
    for k in ks:
        new = []
        for lev, sg in zip(co, sig):
            new.append({key: (v if key == "a" * 3 else np.where(np.abs(v) >= k * sg[key], v, 0)) for key, v in lev.items()})
        out[k] = pywt.iswtn(new, wave)
    return out, 7.0 * level + 1.0


def dwt_denoise(noisy, sigma, ks, level=3, wave="db4"):
    arr, slices = pywt.coeffs_to_array(pywt.wavedecn(noisy, wave, mode="periodization", level=level))
    approx = np.zeros(arr.shape, dtype=bool)
    approx[slices[0]] = True
    out = {}
    for k in ks:
        thr = np.where(approx | (np.abs(arr) >= k * sigma), arr, 0)
        out[k] = pywt.waverecn(pywt.array_to_coeffs(thr, slices, output_format="wavedecn"), wave, mode="periodization")
    return out, 1.0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="64")
    ap.add_argument("--noise", default="0.25,0.5,1.0")
    ap.add_argument("--out", default="denoise.csv")
    a = ap.parse_args()
    f = open(a.out, "w")
    f.write("volume,N,noise_over_rms,method,redundancy,k,psnr,rel_error" + chr(10))
    for n in (int(x) for x in a.sizes.split(",")):
        for name, vol in (("sphere", S.make_volume(n)), ("phantom", phantom(n))):
            rms = float(np.sqrt(np.mean(vol**2)))
            for r in (float(x) for x in a.noise.split(",")):
                sigma = r * rms
                noisy = vol + np.random.default_rng(777).normal(0.0, sigma, vol.shape)
                print("INPUT %s N=%d noise %.2f: PSNR %.2f dB, relative error %.3f" % (name, n, r, psnr(noisy, vol), rel(noisy, vol)), flush=True)
                for meth, fn in (("shearlet", shearlet_denoise), ("swt", swt_denoise), ("dwt", dwt_denoise)):
                    t = time.time()
                    res, red = fn(noisy, sigma, KS)
                    best = max(KS, key=lambda k: psnr(res[k], vol))
                    for k in KS:
                        f.write("%s,%d,%.2f,%s,%.1f,%.1f,%.3f,%.4f%s" % (name, n, r, meth, red, k, psnr(res[k], vol), rel(res[k], vol), chr(10)))
                    f.flush()
                    print("BEST %s N=%d noise %.2f %-8s redundancy %5.1f: k=%.1f PSNR %.2f dB, relative error %.4f (%.0f s)" % (name, n, r, meth, red, best, psnr(res[best], vol), rel(res[best], vol), time.time() - t), flush=True)
    f.close()
