import csv
import os
import sys
from multiprocessing import Pool

import matplotlib
import numpy as np
from flint import acb, ctx

import saddle

matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "..", "..", "docs", "assets", "hyp2f1_large_parameters")
a, c, side, half = 20, 70, 300, 6.0
axis = -half + (np.arange(side) + 0.5) * 2 * half / side


def point(z):
    if abs(z) <= 1.05:
        return np.nan, np.nan, 0
    value, cancel, count = saddle.value(a, a, c, z)
    if not np.isfinite(value):
        return np.inf, cancel, count
    for bits in (600, 2400, 9600):
        ctx.prec = bits
        ref = acb(z.real, z.imag).hypgeom_2f1(a, a, c)
        if ref.rel_accuracy_bits() > 80:
            break
    else:
        raise RuntimeError(f"no reference at {z}")
    return float((abs(acb(value.real, value.imag) - ref) / abs(ref)).mid()), cancel, count


def main(step):
    zs = [complex(x, y) for y in axis[side // 2 :: step] for x in axis[::step]]
    with Pool(8) as pool:
        data = np.array(pool.map(point, zs, chunksize=20))
    errors, cancel, count = data.T
    inside = ~np.isnan(errors)
    e = errors[inside]
    weight = 2 * step * step
    row = ["saddle-float64", inside.sum() * weight, int((e < 1e-10).sum()) * weight, int((e < 1e-13).sum()) * weight,
           int((e > 1).sum()) * weight, int(np.isinf(e).sum()) * weight, f"{np.median(e):.1e}", f"{e.max():.1e}",
           f"{cancel[inside][np.isfinite(cancel[inside])].max():.2f}", int(count.max())]
    names = ["method", "points", "below_1e-10", "below_1e-13", "above_1", "no_path", "median", "largest", "largest_cancellation", "most_segments"]
    print(dict(zip(names, row)))
    worst = np.argsort(np.where(inside, np.where(np.isinf(errors), 1e300, errors), -1))[-5:]
    print("worst:", [(zs[i], f"{errors[i]:.1e}") for i in worst])
    if step > 1:
        return
    with open(os.path.join(here, "saddle_map.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(names)
        w.writerow(row)
    upper = errors.reshape(side // 2, side)
    grid = np.concatenate([upper[::-1], upper])
    cmap = plt.get_cmap("turbo").copy()
    cmap.set_bad("#05070f")
    with np.errstate(divide="ignore"):
        logs = np.clip(np.log10(grid), -16, 4)
    fig, ax = plt.subplots(figsize=(9, 7.6), facecolor="#05070f", layout="constrained")
    image = ax.imshow(logs, origin="lower", extent=(-half, half, -half, half), cmap=cmap, vmin=-16, vmax=4, interpolation="nearest")
    ax.set_title("2F1(20, 20; 70; z): Euler integral through the saddle, float64", color="white", fontsize=13)
    ax.set_xlabel("Re z", color="white")
    ax.set_ylabel("Im z", color="white")
    ax.tick_params(colors="white")
    bar = fig.colorbar(image, ax=ax, shrink=0.85)
    bar.set_label("log10 of the relative error", color="white")
    bar.ax.tick_params(colors="white")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "saddle_map.png"), dpi=150, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
