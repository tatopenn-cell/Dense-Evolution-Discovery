import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "histogram.csv"), encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
x = [float(r["error_u2_from"]) for r in rows]
fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
for ax, op, title in zip(axes, ("mul", "add"), ("x * y", "x + y")):
    ax.step(x, [int(r[op + "_current"]) for r in rows], where="post", label="2 limbs by 2 limbs")
    ax.step(x, [int(r[op + "_limb"]) for r in rows], where="post", linestyle="--", label="2 limbs by 1 limb")
    ax.set_yscale("log")
    ax.set_title(title)
    ax.set_xlabel("relative error in units of u²")
    ax.set_ylabel("points")
    ax.legend()
out = os.path.join(here, "..", "..", "docs", "assets", "double_limb")
os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, "errors.png"), dpi=110)
