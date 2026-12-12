import numpy as np
from scipy import special
from flint import acb, ctx
from padua_points import padua_table, basis, interpolate


def cheb(k, x):
    return np.cos(k * np.arccos(np.clip(x, -1, 1)))


def arb(a, b, c, z):
    for prec in (128, 256, 512, 1024, 2048):
        ctx.prec = prec
        r = acb(z.real, z.imag).hypgeom_2f1(acb(a), acb(b), acb(c))
        if r.is_finite() and r.rel_accuracy_bits() >= 80:
            return complex(float(r.real.mid()), float(r.imag.mid()))


def f152(a, b, c, z, tmax=4000):
    m = int(round(b - a))
    a, c, z = complex(a), complex(c), complex(z)
    lm = np.log(-z)
    iz = 1.0 / z
    lt = (special.loggamma(c) + special.loggamma(m) - special.loggamma(a + m)
          - special.loggamma(c - a) - a * lm)
    s1 = np.exp(lt)
    for k in range(m - 1):
        lt += np.log(((a + k) * (a - c + 1.0 + k)) / ((k + 1.0) * (1.0 - m + k)) * iz)
        s1 += np.exp(lt)
    lc = (special.loggamma(c) - special.loggamma(a) - special.loggamma(c - a - m)
          - special.loggamma(m + 1) - (a + m) * lm)
    br = (lm + special.digamma(1.0 + m) + special.digamma(1.0)
          - special.digamma(a + m) - special.digamma(c - a - m))
    s2 = 0j
    for k in range(tmax):
        t = (-1.0) ** m * np.exp(lc) * br
        s2 += t
        if k > 15 and abs(t) <= 1e-17 * max(abs(s2), 1e-300):
            break
        lc += np.log((a + m + k) * (a + m - c + 1.0 + k) * iz / ((k + 1.0) * (m + k + 1.0)))
        br += (1.0 / (m + k + 1.0) + 1.0 / (k + 1.0) - 1.0 / (a + m + k)
               + 1.0 / (c - a - m - k - 1.0))
    return s1 + s2


print("structure, n = 1..40")
bad = []
ws = []
for n in range(1, 41):
    d = padua_table(n)
    ws.append(abs(d["w"].sum() - 1.0))
    if len(d) != (n + 1) * (n + 2) // 2 or len(d.drop_duplicates(subset=["x1", "x2"])) != len(d):
        bad.append(n)
print("wrong size or duplicates:", bad, "| max |sum w - 1| = %.2e" % max(ws))

print("cubature: sum w T_i(x1) T_j(x2) - delta, i + j <= 2n")
for n in (4, 8, 13, 20):
    d = padua_table(n)
    x1, x2, w = d["x1"].values, d["x2"].values, d["w"].values
    dev, last = 0.0, None
    for i in range(2 * n + 1):
        for j in range(2 * n + 1 - i):
            v = float((w * cheb(i, x1) * cheb(j, x2)).sum()) - (1.0 if i == 0 and j == 0 else 0.0)
            if (i, j) == (2 * n, 0):
                last = v
            else:
                dev = max(dev, abs(v))
    print("n=%d: max deviation %.2e | at (2n,0): %.4f" % (n, dev, last))

print("polynomials of total degree n")
rng = np.random.default_rng(1)
for n in (4, 8, 13, 20, 32):
    d = padua_table(n)
    co = {(i, j): rng.standard_normal() for i in range(n + 1) for j in range(n + 1 - i)}
    poly = lambda u, v: sum(c * cheb(i, u) * cheb(j, v) for (i, j), c in co.items())
    d["f"] = poly(d["x1"].values, d["x2"].values)
    xe, ye = rng.uniform(-1, 1, 400), rng.uniform(-1, 1, 400)
    e1 = np.max(np.abs(interpolate(d, n, xe, ye) - poly(xe, ye)))
    e2 = np.max(np.abs(interpolate(d, n, d["x1"].values, d["x2"].values) - d["f"].values))
    sh = d.sample(frac=1.0, random_state=n).reset_index(drop=True)
    e3 = np.max(np.abs(interpolate(sh, n, xe, ye) - interpolate(d, n, xe, ye)))
    print("n=%2d: reproduction %.2e | at the nodes %.2e | shuffled rows %.2e" % (n, e1, e2, e3))

print("test function Re 2F1(2.5, 3.5; 4.5; 0.4 x1 + 0.4i x2), 500 random points")
g = lambda u, v: np.real(special.hyp2f1(2.5, 3.5, 4.5, 0.4 * u + 0.4j * v))
rng = np.random.default_rng(42)
u, v = rng.uniform(-1, 1, 500), rng.uniform(-1, 1, 500)
ref = np.array([arb(2.5, 3.5, 4.5, 0.4 * p + 0.4j * q).real for p, q in zip(u, v)])
print("SciPy against the reference: max difference %.2e" % np.max(np.abs(g(u, v) - ref)))
curve = {}
for n in range(4, 41, 2):
    d = padua_table(n)
    d["f"] = g(d["x1"].values, d["x2"].values)
    curve[n] = np.max(np.abs(interpolate(d, n, u, v) - ref))
    if n in (4, 8, 12, 16, 20, 36):
        print("n=%2d | nodes %4d | grid %4d | max error %.2e" % (n, len(d), (n + 1) ** 2, curve[n]))

print("patch [1.3, 1.7] x [0.3, 0.7], 2F1(1.5, 120.5; 110.25; z), 300 random points")
a, b, c = 1.5, 120.5, 110.25
rng = np.random.default_rng(5)
u, v = rng.uniform(-1, 1, 300), rng.uniform(-1, 1, 300)
zs = (1.5 + 0.2 * u) + 1j * (0.5 + 0.2 * v)
ref = np.array([arb(a, b, c, z) for z in zs])
rc = arb(a, b, c, 1.5 + 0.5j)
print("centre: reference", rc, "| SciPy", special.hyp2f1(a, b, c, 1.5 + 0.5j))
for n in (6, 10, 14, 20, 28):
    d = padua_table(n)
    zn = (1.5 + 0.2 * d["x1"].values) + 1j * (0.5 + 0.2 * d["x2"].values)
    vals = np.array([f152(a, b, c, z) for z in zn])
    d["f"] = vals.real
    re = interpolate(d, n, u, v)
    rec = interpolate(d, n, np.array([0.0]), np.array([0.0]))[0]
    d["f"] = vals.imag
    im = interpolate(d, n, u, v)
    imc = interpolate(d, n, np.array([0.0]), np.array([0.0]))[0]
    err = np.max(np.abs(re + 1j * im - ref) / np.abs(ref))
    print("n=%2d | nodes %3d | patch max relative error %.2e | centre %.2e" % (n, len(d), err, abs(rec + 1j * imc - rc) / abs(rc)))

print("table n = 4")
d = padua_table(4)
print("| x1 | x2 | type | w |")
print("|---:|---:|---|---:|")
for _, r in d.iterrows():
    print("| %.6f | %.6f | %s | %.6f |" % (r["x1"], r["x2"], r["type"], r["w"]))
print("type counts", d["type"].value_counts().to_dict(), "sum w = %.12f" % d["w"].sum())

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axs = plt.subplots(1, 2, figsize=(10.5, 5.2))
for ax, n in zip(axs, (12, 13)):
    d = padua_table(n)
    t = np.linspace(0, np.pi, 2000)
    ax.plot(-np.cos((n + 1) * t), -np.cos(n * t), color="#9aa0a6", lw=0.8, zorder=1)
    for ty, mk, col in (("interior", "o", "#1f77b4"), ("edge", "s", "#d95f02"), ("vertex", "^", "#2ca02c")):
        s = d[d["type"] == ty]
        ax.scatter(s["x1"], s["x2"], marker=mk, c=col, s=30, label="%s (%d)" % (ty, len(s)), zorder=2)
    ax.set_title("Pad_%d: %d points" % (n, len(d)))
    ax.set_aspect("equal")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.legend(loc="upper center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.12))
fig.tight_layout()
fig.savefig("/kaggle/working/padua_points.png", dpi=140)

fig, ax = plt.subplots(figsize=(6, 4.2))
ax.semilogy(list(curve), list(curve.values()), "o-", color="#1f77b4", ms=4)
ax.set_xlabel("degree n")
ax.set_ylabel("maximum error on 500 random points")
ax.set_title("Padua interpolation of Re 2F1(2.5, 3.5; 4.5; z)")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("/kaggle/working/padua_convergence.png", dpi=140)
print("done")
