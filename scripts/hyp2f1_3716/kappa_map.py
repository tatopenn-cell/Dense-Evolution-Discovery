import math
import numpy as np
import hyp2f1_3716 as H


def series_kappa(pa, pb, pc, w, tol, max_terms=100000):
    term = (H.ONE, H.ZERO)
    acc = (H.ONE, H.ZERO)
    sum_abs = 1.0
    min_k = int(math.ceil(max(abs(pa[0]), abs(pb[0]), abs(pc[0])))) + 2
    streak = 0
    for k in range(max_terms):
        kf = (float(k), 0.0)
        r = H.ddiv(H.dmul(H.dadd(pa, kf), H.dadd(pb, kf)), H.dmul(H.dadd(pc, kf), (k + 1.0, 0.0)))
        term = H.cmul(term, (H.dmul(r, w[0]), H.dmul(r, w[1])))
        acc = (H.dadd(acc[0], term[0]), H.dadd(acc[1], term[1]))
        at = math.hypot(term[0][0], term[1][0])
        sum_abs += at
        if k >= min_k and at < tol * max(math.hypot(acc[0][0], acc[1][0]), 1e-300) and at < tol * sum_abs:
            streak += 1
            if streak >= 5:
                break
        elif k >= min_k:
            streak = 0
    return sum_abs / max(math.hypot(acc[0][0], acc[1][0]), 1e-300)


def kappas(a, b, c, z):
    da, db, dc = (a, 0.0), (b, 0.0), (c, 0.0)
    kd = series_kappa(da, db, dc, ((z.real, 0.0), (z.imag, 0.0)), 1e-16)
    w = (H.ts(1.0, -z.real), (-z.imag, 0.0))
    ca, cb = H.dsub(dc, da), H.dsub(dc, db)
    cab = H.dsub(ca, db)
    k1 = series_kappa(da, db, H.dsub(H.ONE, cab), w, 1e-16)
    k2 = series_kappa(ca, cb, H.dadd(cab, H.ONE), w, 1e-16)
    return kd, max(k1, k2)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sets = [(0.25, -160.5, -150.5), (0.44, -86.5, -82.1), (0.5, -95.5, -95.25)]
    r = np.linspace(0.9, 0.995, 12)
    t = np.linspace(-np.pi, np.pi, 72, endpoint=False)
    zs = [complex(x * np.cos(y), x * np.sin(y)) for x in r for y in t]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    out = []
    for k, (a, b, c) in enumerate(sets):
        ks = [kappas(a, b, c, z) for z in zs]
        x = np.array([z.real for z in zs])
        d = np.array([abs(1 - z) for z in zs])
        kd = np.log10([q[0] for q in ks])
        kc = np.log10([q[1] for q in ks])
        ax[k].scatter(x, kd, s=5, c="tab:red", label="direct series in z")
        ax[k].scatter(x, kc, s=5, c="tab:blue", label="inner series of 15.8.4")
        ax[k].axvline(0.5, color="k", ls="--", lw=1)
        ax[k].set_title(f"a={a}, b={b}, c={c}")
        ax[k].set_xlabel("Re z")
        m = d > 0.98
        out.append((a, b, c, float(np.median(kd[m])), float(np.median(kc[m])), float(np.median(kd[~m])), float(np.median(kc[~m]))))
    ax[0].set_ylabel("log10 kappa")
    ax[0].legend(loc="upper left", markerscale=3)
    fig.savefig("../../docs/assets/hyp2f1_3716/kappa_map.png", dpi=130, bbox_inches="tight")
    for o in out:
        print("a=%g b=%g c=%g | |1-z|>0.98: median log10 kappa direct %.1f, 15.8.4 %.1f | |1-z|<=0.98: direct %.1f, 15.8.4 %.1f" % o)
