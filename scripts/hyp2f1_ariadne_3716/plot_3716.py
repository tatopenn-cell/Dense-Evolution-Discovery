import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import hyp2f1
from hyp2f1_3716 import hyp2f1_3716
from bench_3716 import exact, rel

a, b, c = 0.25, -160.5, -150.5
r = np.linspace(0.9, 0.995, 20)
t = np.linspace(-np.pi, np.pi, 120, endpoint=False)
zs = [complex(x * np.cos(y), x * np.sin(y)) for x in r for y in t]
es, em = [], []
for z in zs:
    ref = exact(a, b, c, z)
    es.append(max(rel(hyp2f1(a, b, c, z), ref), 1e-17))
    em.append(max(rel(hyp2f1_3716(a, b, c, z), ref), 1e-17))
x = np.array([z.real for z in zs])
y = np.array([z.imag for z in zs])
fig, ax = plt.subplots(1, 2, figsize=(10, 4.8), sharex=True, sharey=True)
th = np.linspace(0, 2 * np.pi, 400)
for k, (e, name) in enumerate(((es, "SciPy"), (em, "two-branch method"))):
    sc = ax[k].scatter(x, y, c=np.log10(np.minimum(e, 1e3)), s=7, cmap="viridis_r", vmin=-17, vmax=3)
    ax[k].plot(1 + 0.98 * np.cos(th), 0.98 * np.sin(th), "k--", lw=1)
    ax[k].set_title(name)
    ax[k].set_xlim(-1.05, 1.05)
    ax[k].set_ylim(-1.05, 1.05)
    ax[k].set_aspect("equal")
    ax[k].set_xlabel("Re z")
ax[0].set_ylabel("Im z")
fig.colorbar(sc, ax=ax, label="log10 relative error")
fig.suptitle("2F1(0.25, -160.5; -150.5; z), 0.9 <= |z| <= 0.995; dashed: |1 - z| = 0.98")
fig.savefig("../../docs/assets/hyp2f1_ariadne_3716/error_surface.png", dpi=130)
print("wrong SciPy", sum(e > 1e-10 for e in es), "method", sum(e > 1e-10 for e in em), "of", len(zs), "max method", max(em))
