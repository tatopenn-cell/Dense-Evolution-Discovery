import csv
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = pathlib.Path(__file__).parent
rows = list(csv.DictReader(open(here / "figure.csv", encoding="utf-8")))
curve = [r for r in rows if r["set"] == "curve"]
x = np.array([float(r["x"]) for r in curve])
blue, aqua, yellow, ink, grey = "#2a78d6", "#1baf7a", "#eda100", "#1f1f1e", "#e6e5e1"
plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": ink, "axes.edgecolor": "#b5b4ae",
                     "xtick.color": ink, "ytick.color": ink, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(2, 2, figsize=(10, 6.4), dpi=160)

a = -3.0
primitive = lambda t: np.sin(4 * t) / 16 - t * np.cos(4 * t) / 4
exact = {"value": x * np.sin(4 * x), "derivative": np.sin(4 * x) + 4 * x * np.cos(4 * x),
         "primitive": primitive(x) - primitive(a)}
titles = {"value": "f(x) = x sin 4x", "derivative": "derivative", "primitive": "primitive, zero at -3"}
for axis, key in zip((ax[0, 0], ax[0, 1], ax[1, 0]), exact):
    axis.plot(x, [float(r[key]) for r in curve], color=blue, lw=2, label="from the series")
    axis.plot(x[::20], exact[key][::20], "o", ms=4.5, mfc="none", mec=ink, mew=1, label="exact")
    axis.set_title(titles[key], loc="left", fontsize=11)
    axis.grid(color=grey, lw=0.6)
ax[0, 0].legend(frameon=False, loc="upper center", ncol=2, fontsize=9)
ax[0, 0].set_ylim(-3.2, 4.6)

c = ax[1, 1]
for name, colour, mark, label in (("exp", blue, "o", "exp x"), ("runge", aqua, "s", "1/(1+25x²)"),
                                  ("abs_float", yellow, "^", "|x| in float")):
    part = [(int(r["x"]) + 1, float(r["value"])) for r in rows if r["set"] == name and float(r["value"]) > 1e-18]
    if name != "exp":
        part = [q for q in part if (q[0] - 1) % 2 == 0]
    k, v = zip(*part)
    c.plot(k, v, mark, ms=3, color=colour, label=label)
c.set_xscale("log")
c.set_yscale("log")
c.set_title("size of the coefficient c_k, against k + 1", loc="left", fontsize=11)
c.grid(color=grey, lw=0.6)
c.legend(frameon=False, fontsize=9, markerscale=2)

fig.tight_layout(h_pad=2, w_pad=2.5)
out = here.resolve().parents[1] / "docs" / "assets" / "legendre_series"
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "overview.png")
error = max(np.max(np.abs(np.array([float(r[k]) for r in curve]) - exact[k]) / np.max(np.abs(exact[k]))) for k in exact)
print("coefficients", curve[0]["size"], "largest relative error of the three curves %.1e" % error)
