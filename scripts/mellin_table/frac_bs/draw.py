import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = [l.strip().split(",") for l in open("prices.csv")][1:]
curves = {g: [(float(r[1]), float(r[2])) for r in rows if r[0] == g] for g in ("1", "0.8", "0.6")}
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
for g, pts in curves.items():
    k = [p[0] for p in pts]
    a.plot(k, [p[1] for p in pts], label="γ = " + g)
    b.plot(k, [p[1] - q[1] for p, q in zip(pts, curves["1"])], label="γ = " + g)
a.set_title("call price")
b.set_title("difference from γ = 1")
for x in (a, b):
    x.set_xlabel("strike")
    x.legend()
    x.grid(alpha=0.3)
fig.tight_layout()
out = "../../../docs/assets/fractional_black_scholes"
os.makedirs(out, exist_ok=True)
fig.savefig(out + "/curves.png", dpi=150)
