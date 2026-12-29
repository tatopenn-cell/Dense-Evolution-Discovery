import csv
import os
from multiprocessing import Pool

import matplotlib
import numpy as np
import scipy
import scipy.special as sc
from flint import acb, ctx

from hyp2f1_dd import hyp2f1_dd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "..", "..", "docs", "assets", "hyp2f1_large_parameters")
a, c, side, half = 20, 70, 300, 6.0


def point(z):
    if abs(z) <= 1.05:
        return np.nan, np.nan
    for bits in (600, 2400, 9600):
        ctx.prec = bits
        w = acb(z.real, z.imag)
        ref = w.hypgeom_2f1(a, a, c)
        if ref.rel_accuracy_bits() > 80:
            break
    else:
        raise RuntimeError(f"no reference at {z}")
    errors = []
    for value in (complex(sc.hyp2f1(a, a, c, z)), hyp2f1_dd(a, c, z)):
        if not np.isfinite(value):
            errors.append(np.inf)
        else:
            errors.append(float((abs(acb(value.real, value.imag) - ref) / abs(ref)).mid()))
    return tuple(errors)


def main():
    axis = -half + (np.arange(side) + 0.5) * 2 * half / side
    zs = [complex(x, y) for y in axis for x in axis]
    with Pool(8) as pool:
        both = np.array(pool.map(point, zs, chunksize=50)).reshape(side, side, 2)
    with open(os.path.join(here, "error_map.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["method", "scipy_version", "points", "below_1e-10", "above_1", "median", "largest"])
        for name, k in (("scipy", 0), ("double-double", 1)):
            e = both[..., k][~np.isnan(both[..., k])]
            row = [name, scipy.__version__, e.size, int((e < 1e-10).sum()), int((e > 1).sum()), f"{np.median(e):.1e}", f"{e.max():.1e}"]
            w.writerow(row)
            print(*row)
    cmap = plt.get_cmap("turbo").copy()
    cmap.set_bad("#05070f")
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.2), facecolor="#05070f", layout="constrained")
    titles = (f"SciPy {scipy.__version__}", "both sums of DLMF 15.8.8, double-double")
    for k, (ax, title) in enumerate(zip(axes, titles)):
        with np.errstate(divide="ignore"):
            logs = np.clip(np.log10(both[..., k]), -16, 4)
        image = ax.imshow(logs, origin="lower", extent=(-half, half, -half, half), cmap=cmap, vmin=-16, vmax=4, interpolation="nearest")
        ax.set_title(title, color="white", fontsize=14)
        ax.set_xlabel("Re z", color="white")
        ax.set_ylabel("Im z", color="white")
        ax.tick_params(colors="white")
    bar = fig.colorbar(image, ax=axes, shrink=0.85)
    bar.set_label("log10 of the relative error", color="white")
    bar.ax.tick_params(colors="white")
    fig.suptitle(f"2F1({a}, {a}; {c}; z) outside the unit disc", color="white", fontsize=17)
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "error_map.png"), dpi=150, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
