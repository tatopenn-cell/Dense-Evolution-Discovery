import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "histogram.csv"), encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
x = [float(r["error_u2_from"]) for r in rows]


def times(name):
    with open(os.path.join(here, name), encoding="utf-8") as f:
        return [float(r["ns"]) for r in csv.DictReader(f)]


fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
for ax, op, title in zip(axes, ("mul", "add"), ("x * y", "x + y")):
    ax.step(x, [int(r[op + "_current"]) for r in rows], where="post", label="2 limbs by 2 limbs")
    ax.step(x, [int(r[op + "_limb"]) for r in rows], where="post", linestyle="--", label="2 limbs by 1 limb")
    ax.set_yscale("log")
    ax.set_title(title)
    ax.set_xlabel("relative error in units of u²")
    ax.set_ylabel("points")
    ax.legend()
a, b = times("timing.csv"), times("library_timing.csv")
ax = axes[2]
for shift, values, label in ((-0.27, [a[0], a[2]], "2 limbs by 2 limbs"), (0.0, [b[1], b[3]], "1 limb, inside the library"), (0.27, [a[1], a[3]], "1 limb, no checks")):
    bars = ax.bar([shift, 1 + shift], values, width=0.27, label=label)
    ax.bar_label(bars, fmt="%.1f", fontsize=8)
ax.set_xticks([0, 1], ["x * y", "x + y"])
ax.set_ylim(0, 16)
ax.set_title("time")
ax.set_ylabel("ns")
ax.legend(fontsize=8)
out = os.path.join(here, "..", "..", "docs", "assets", "double_limb")
os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, "errors.png"), dpi=300)
