import numpy as np
from scipy import signal
import mpmath as mp


def reference(w_test, omegas, zeta):
    z = mp.mpf(zeta)
    out = []
    for w in w_test:
        s = mp.mpc(0, mp.mpf(float(w)))
        acc = mp.mpf(0)
        for wn in omegas:
            x = s / mp.mpf(float(wn))
            acc -= mp.log10(abs(1 + 2 * z * x + x * x))
        out.append(float(20 * acc))
    return np.array(out)


def by_blocks(w_test, omegas, zeta):
    m = np.zeros_like(w_test)
    for wn in omegas:
        t = 1.0 + 2j * zeta * (w_test / wn) - (w_test / wn) ** 2
        m -= 20.0 * np.log10(np.abs(t))
    return m


def zeros_poles_gain(omegas, zeta):
    d = np.lib.scimath.sqrt(zeta ** 2 - 1.0)
    poles = []
    gain = 1.0
    for wn in omegas:
        poles.extend([wn * (-zeta + d), wn * (-zeta - d)])
        gain *= wn ** 2
    return poles, gain


def scipy_zpk(w_test, poles, gain):
    with np.errstate(all="ignore"):
        return signal.bode(([], poles, gain), w=w_test)[1]


def scipy_poly(w_test, poles, gain):
    try:
        with np.errstate(all="ignore"):
            num, den = signal.zpk2tf([], poles, gain)
            return signal.bode((num, den), w=w_test)[1]
    except Exception:
        return None


ROWS = [
    (30, np.linspace(10, 150, 15), 0.05, (0, 3), 500, 200, True),
    (60, np.linspace(10, 500, 30), 0.05, (0, 3), 500, 200, True),
    (30, np.linspace(10, 150, 15), 1e-5, (0, 3), 500, 200, True),
    (30, np.linspace(10, 150, 15), 1e-12, (0, 3), 500, 200, True),
    (120, np.linspace(50, 1000, 60), 0.01, (0, 4), 500, 200, True),
    (200, np.linspace(100, 2000, 100), 0.01, (0, 4), 500, 200, True),
    (2000, np.linspace(50, 1000, 1000), 0.01, (0, 4), 60, 100, False),
    (10000, np.linspace(50, 1000, 5000), 0.01, (0, 4), 60, 100, False),
]

if __name__ == "__main__":
    print("order | zeta | max |dB| | gain | by blocks | zpk | polynomials")
    for order, om, zeta, (lo, hi), n, dps, with_poly in ROWS:
        mp.mp.dps = dps
        w = np.logspace(lo, hi, n)
        r = reference(w, om, zeta)
        poles, gain = zeros_poles_gain(om, zeta)
        eb = np.max(np.abs(by_blocks(w, om, zeta) - r))
        ez = np.max(np.abs(scipy_zpk(w, poles, gain) - r))
        if with_poly:
            p = scipy_poly(w, poles, gain)
            ep = "no result" if p is None else f"{np.max(np.abs(p - r)):.2e}"
        else:
            ep = "not run"
        print(f"{order} | {zeta:g} | {np.max(np.abs(r)):.0f} | {gain:.1e} | {eb:.2e} | {ez:.2e} | {ep}", flush=True)
