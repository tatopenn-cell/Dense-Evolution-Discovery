import time

import gmpy2
import numpy as np
from gmpy2 import mpc, mpfr

from deep import build, escapes, prepare, read


def main():
    build()
    val, _ = escapes(prepare("point_1048.txt"), (-0.5, 0.0), 1.6, 16, 16)
    ok = np.where(np.isfinite(val), val, np.inf)
    row, col = np.unravel_index(np.argmin(ok), val.shape)
    _, c0, size = read("point_1048.txt")
    tx = -0.5 + 1.6 * (2 * (col + 0.5) / 16 - 1)
    ty = -1.6 * (2 * (row + 0.5) / 16 - 1)
    c = c0 + size * mpc(mpfr(tx), mpfr(ty))
    t = time.time()
    z, n = mpc(0), 0
    while n < int(val[row, col]) + 100:
        z = z * z + c
        n += 1
        if abs(z.real) > 1000 or abs(z.imag) > 1000:
            break
    smooth = n + 1 - np.log2(np.log(float(gmpy2.sqrt(gmpy2.norm(z)))))
    print(f"pixel row {row} col {col}: renderer {val[row, col]:.2f}, direct iteration {smooth:.2f}, {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
