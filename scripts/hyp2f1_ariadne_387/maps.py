import csv
import os
import shlex
import subprocess
import tempfile
from multiprocessing import Pool

import matplotlib
import numpy as np
import scipy
import scipy.special as sc
from flint import acb, arb, ctx

matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "..", "..", "docs", "assets", "hyp2f1_ariadne_387")
A, B, C = 4.3, 4.4, -4.2
side, half, inner = 400, 3.0, 1.1
axis = -half + (np.arange(side) + 0.5) * 2 * half / side


def errors(job):
    z, value = job
    for bits in (600, 2400):
        ctx.prec = bits
        ref = acb(z.real, z.imag).hypgeom_2f1(arb(A), arb(B), arb(C))
        if ref.rel_accuracy_bits() > 80:
            break
    else:
        raise RuntimeError(f"no reference at {z}")
    return [float((abs(acb(v.real, v.imag) - ref) / abs(ref)).mid()) if np.isfinite(v) else np.inf
            for v in (complex(sc.hyp2f1(A, B, C, z)), value)]


def main():
    zs = [complex(x, y) for y in axis for x in axis]
    inside = np.array([abs(z) >= inner for z in zs])
    wanted = [z for z, keep in zip(zs, inside) if keep]
    with tempfile.TemporaryDirectory() as folder:
        exe = os.path.join(folder, "maps.exe")
        cxx = shlex.split(os.environ.get("CXX", "g++"), posix=False)
        subprocess.run(cxx + ["-std=c++11", "-O2", os.path.join(here, "maps_cli.cpp"), "-o", exe], check=True)
        text = "".join(f"{z.real!r} {z.imag!r}\n" for z in wanted)
        lines = subprocess.run([exe], input=text, capture_output=True, text=True, check=True).stdout.split("\n")
    values = np.array([line.split() for line in lines if line], float)
    with Pool(8) as pool:
        found = np.array(pool.map(errors, [(z, complex(v[2], v[3])) for z, v in zip(wanted, values)], chunksize=100))
    data = np.full((side * side, 4), np.nan)
    data[inside] = np.column_stack([values[:, 0], values[:, 1], found])
    rows = []
    for name, k in (("kappa_direct", 0), ("kappa_euler", 1), (f"error_scipy_{scipy.__version__}", 2), ("error_ariadne_387", 3)):
        v = data[inside, k]
        rows.append([name, v.size, f"{np.median(v):.1e}", f"{v.max():.1e}", int((v > 1e-10).sum()) if k > 1 else ""])
        print(*rows[-1])
    with open(os.path.join(here, "maps.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["quantity", "points", "median", "largest", "above_1e-10"])
        w.writerows(rows)
    data = data.reshape(side, side, 4)
    fig = plt.figure(figsize=(13, 13), facecolor="#05070f", layout="constrained")
    axes = fig.subplots(2, 2).ravel()
    titles = ("κ of the direct form", "κ of the Euler form", f"error of SciPy {scipy.__version__}", "error of the method (C++)")
    for k, (ax, title) in enumerate(zip(axes, titles)):
        cmap = plt.get_cmap("magma" if k < 2 else "turbo").copy()
        cmap.set_bad("#05070f")
        low, high = (0, 16) if k < 2 else (-16, 0)
        with np.errstate(divide="ignore"):
            logs = np.clip(np.log10(data[..., k]), low, high)
        image = ax.imshow(logs, origin="lower", extent=(-half, half, -half, half), cmap=cmap, vmin=low, vmax=high, interpolation="nearest")
        ax.set_title(title, color="white", fontsize=14)
        ax.tick_params(colors="white")
        if k in (1, 3):
            bar = fig.colorbar(image, ax=axes[k - 1 : k + 1], shrink=0.85)
            bar.set_label("log10 of κ" if k == 1 else "log10 of the relative error", color="white")
            bar.ax.tick_params(colors="white")
    fig.suptitle("2F1(4.3, 4.4; -4.2; z) for abs(z) ≥ 1.1", color="white", fontsize=17)
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "maps.png"), dpi=130, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
