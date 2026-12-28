import os
import shlex
import subprocess
import tempfile
import time

import gmpy2
import matplotlib
import numpy as np
from gmpy2 import mpc, mpfr

from finder import use

matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
work = tempfile.mkdtemp(prefix="deep_")
exe = os.path.join(work, "deep.exe")


def build():
    cxx = shlex.split(os.environ.get("CXX", "g++"), posix=False)
    src = os.path.join(here, "deep.cpp")
    subprocess.run(cxx + ["-std=c++17", "-O3", "-march=native", "-ffp-contract=fast", "-pthread", src, "-o", exe], check=True)


def read(name):
    with open(os.path.join(here, name), encoding="utf-8") as f:
        d = dict(line.split(" ", 1) for line in f.read().splitlines())
    use(int(d["digits"]))
    centre = mpc(mpfr(d["re"]), mpfr(d["im"]))
    size = mpc(mpfr(d["size_re"]), mpfr(d["size_im"]))
    return int(d["period"]), centre, size


def prepare(name):
    period, c, size = read(name)
    exponent = max(int(gmpy2.ceil(gmpy2.log2(abs(v)))) for v in (size.real, size.imag) if v != 0)
    mantissa = (float(size.real * mpfr(2) ** -exponent), float(size.imag * mpfr(2) ** -exponent))
    z, orbit = mpc(0), np.zeros(period, complex)
    for n in range(period):
        orbit[n] = complex(z)
        z = z * z + c
    path = os.path.join(work, name + ".ref")
    orbit.tofile(path)
    return path, mantissa, exponent, period


def escapes(info, centre, half, width, height, cycles=40):
    path, mantissa, exponent, _ = info
    out = os.path.join(work, "field.bin")
    args = [exe, path, repr(mantissa[0]), repr(mantissa[1]), str(exponent), repr(centre[0]), repr(centre[1]),
            repr(half), str(width), str(height), str(cycles), out]
    t = time.time()
    subprocess.run(args, check=True)
    val = np.fromfile(out, np.float32).reshape(height, width).astype(float)
    os.remove(out)
    val[val < 0] = np.nan
    return val, time.time() - t


def colour(val, cmap, turns, shift, path):
    ok = np.isfinite(val)
    order = np.sort(val[ok])
    rank = np.zeros(val.shape)
    rank[ok] = np.searchsorted(order, val[ok]) / max(1, order.size)
    u = turns * rank + shift
    u = np.abs(u % 2.0 - 1.0) if turns > 1 else u % 1.0
    rgb = plt.get_cmap(cmap)(u)[..., :3]
    rgb[~ok] = 0
    plt.imsave(path, rgb, pil_kwargs={"quality": 90})
