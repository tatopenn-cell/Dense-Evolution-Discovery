import cmath
import csv
import math
import os
import sys

import gmpy2
import matplotlib
import numpy as np
from gmpy2 import log10, mpc, mpfr

from deep import build, escapes, here, prepare
from finder import level, use

matplotlib.use("Agg")
import matplotlib.pyplot as plt

assets = os.path.join(here, "..", "..", "docs", "assets", "mandelbrot_deep")


def child(parent, number):
    p, c, s, digits = parent[:4]
    use(digits * 3 + 50)
    size = gmpy2.sqrt(s.real ** 2 + s.imag ** 2)
    reach = size ** mpfr("0.875")
    first = number % 4
    for index in range(8):
        turn = (first if index < 4 else (first + 2) % 4) + 4 * (index % 4)
        for stretch in ("0.45", "0.3", "0.7"):
            distance = reach * mpfr(stretch)
            try:
                got = level(c + distance * mpc(cmath.exp(2j * math.pi * turn / 16)), distance / 20, 100000)
            except RuntimeError:
                continue
            if got and got[0] == got[5] and log10(gmpy2.sqrt(got[2].real ** 2 + got[2].imag ** 2)) < log10(size) - 2:
                return got
    raise RuntimeError("no child found")


def points(count=4):
    use(1200)
    out = [level(mpc(mpfr("-0.7453983606667815"), mpfr("0.1125046349959942")), mpfr("1.76e-12"), 200000)]
    while len(out) < count:
        out.append(child(out[-1], len(out)))
    return out


def save(point, name):
    p, c, s, digits = point[:4]
    use(digits)
    with open(os.path.join(here, name), "w", encoding="utf-8", newline="\n") as f:
        f.write(f"period {p}\ndigits {digits}\nsize_re {s.real}\nsize_im {s.imag}\nre {c.real}\nim {c.imag}\n")


def paint(val, cmap, step):
    ok = np.isfinite(val)
    u = np.where(ok, np.sqrt(np.where(ok, val - np.nanmin(val) + 1, 1)), 0)
    rgb = plt.get_cmap(cmap)(np.abs((u / step) % 2.0 - 1.0))[..., :3]
    rgb[~ok] = 0
    h, w = val.shape
    return rgb.reshape(h // 2, 2, w // 2, 2, 3).mean(axis=(1, 3))


def main():
    side = int(sys.argv[1]) if len(sys.argv) > 1 else 1600
    build()
    rows = []
    for number, point in enumerate(points(), start=1):
        name = f"spiral_{number}.txt"
        save(point, name)
        s = point[2]
        size = gmpy2.sqrt(s.real ** 2 + s.imag ** 2)
        exponent = float(log10(size))
        rows.append([number, point[0], f"{exponent:.1f}", point[3]])
        print(*rows[-1], flush=True)
        if number == 1:
            continue
        info = prepare(name)
        half = float(size ** mpfr("0.875") / size)
        val, _ = escapes(info, (0.0, 0.0), half, 2 * side, 2 * side)
        for cmap, step, tag in (("gray", 1.5, "grey"), ("magma", 2.0, "fire")):
            plt.imsave(os.path.join(assets, f"spiral_{number}_{tag}.jpg"), paint(val, cmap, step), pil_kwargs={"quality": 88})
    with open(os.path.join(here, "spirals.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["level", "period", "log10_size", "digits"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
