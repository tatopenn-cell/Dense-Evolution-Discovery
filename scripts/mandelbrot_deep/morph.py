import os

import gmpy2
import numpy as np

from deep import build, colour, escapes, here, prepare, read

assets = os.path.join(here, "..", "..", "docs", "assets", "mandelbrot_deep")


def main():
    build()
    info = prepare("point_155.txt")
    _, _, size = read("point_155.txt")
    depth = -float(gmpy2.log10(abs(size.real) + abs(size.imag)))
    for name, part in (("halfway", 0.5), ("three_quarters", 0.25)):
        val, seconds = escapes(info, (0.0, 0.0), 10.0 ** (depth * part), 1600, 900)
        colour(val, "inferno", 3, 0.15, os.path.join(assets, f"1e-155_{name}_fire.jpg"))
        colour(val, "twilight_shifted", 2, 0.1, os.path.join(assets, f"1e-155_{name}_ice.jpg"))
        width = gmpy2.mpfr(10.0 ** (depth * part)) * gmpy2.sqrt(size.real ** 2 + size.imag ** 2)
        e = int(gmpy2.floor(gmpy2.log10(width)))
        print(f"{name}: half width {float(width / gmpy2.mpfr(10) ** e):.3f}e{e}, escape {np.nanmin(val):.0f}..{np.nanmax(val):.0f}, {seconds:.0f} s")


if __name__ == "__main__":
    main()
