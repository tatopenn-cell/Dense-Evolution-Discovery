import csv
import os
from multiprocessing import Pool

import matplotlib
import numpy as np
import scipy
import scipy.special as sc
from flint import acb, ctx

from ariadne_python import ariadne, order

matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "..", "..", "docs", "assets", "hyp2f1_ariadne")
a, b, c = -57.25, 3.2e-8, -60.249999968
radius, columns, lines = 1.1, 260, 520
xs = -radius + (np.arange(columns) + 0.5) * radius / columns
ys = -radius + (np.arange(lines) + 0.5) * 2 * radius / lines


def point(z):
    if abs(z) > radius:
        return [np.nan] * 4
    for bits in (600, 2400):
        ctx.prec = bits
        ref = acb(z.real, z.imag).hypgeom_2f1(a, b, c)
        if ref.rel_accuracy_bits() > 80:
            break
    else:
        raise RuntimeError(f"no reference at {z}")

    def error(value):
        if not np.isfinite(value):
            return np.inf
        return float((abs(acb(value.real, value.imag) - ref) / abs(ref)).mid())

    return [order(a, b, c, z, "full")[1], order(b, a, c, z, "full")[1], error(complex(sc.hyp2f1(a, b, c, z))), error(ariadne(a, b, c, z)[0])]


def main():
    zs = [complex(x, y) for y in ys for x in xs]
    with Pool(8) as pool:
        data = np.array(pool.map(point, zs, chunksize=100)).reshape(lines, columns, 4)
    inside = ~np.isnan(data[..., 0])
    rows = []
    for name, k in (("kappa_order_ab", 0), ("kappa_order_ba", 1), (f"error_scipy_{scipy.__version__}", 2), ("error_hyp2f1_ariadne", 3)):
        v = data[..., k][inside]
        rows.append([name, v.size, f"{np.median(v):.1e}", f"{v.max():.1e}", int((v > 1e-10).sum()) if k > 1 else ""])
        print(*rows[-1])
    with open(os.path.join(here, "maps.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["quantity", "points", "median", "largest", "above_1e-10"])
        w.writerows(rows)
    fig = plt.figure(figsize=(17, 9.5), facecolor="#05070f", layout="constrained")
    axes = fig.subplots(1, 4)
    titles = ("κ of order (a, b)", "κ of order (b, a)", f"error of SciPy {scipy.__version__}", "error of hyp2f1_ariadne")
    for k, (ax, title) in enumerate(zip(axes, titles)):
        cmap = plt.get_cmap("magma" if k < 2 else "turbo").copy()
        cmap.set_bad("#05070f")
        low, high = (0, 18) if k < 2 else (-16, 4)
        with np.errstate(divide="ignore"):
            logs = np.clip(np.log10(data[..., k]), low, high)
        image = ax.imshow(logs, origin="lower", extent=(-radius, 0, -radius, radius), cmap=cmap, vmin=low, vmax=high, interpolation="nearest")
        ax.set_title(title, color="white", fontsize=14)
        ax.set_xlabel("Re z", color="white")
        ax.tick_params(colors="white")
        if k in (1, 3):
            bar = fig.colorbar(image, ax=axes[k - 1 : k + 1], orientation="horizontal", shrink=0.8, pad=0.02)
            bar.set_label("log10 of κ (digits thrown away)" if k == 1 else "log10 of the relative error", color="white")
            bar.ax.tick_params(colors="white")
    axes[0].set_ylabel("Im z", color="white")
    fig.suptitle("2F1(-57.25, 3.2e-8; -60.249999968; z) on the left half-disc", color="white", fontsize=17)
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "maps.png"), dpi=130, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
