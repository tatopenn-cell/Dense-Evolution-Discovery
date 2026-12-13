"""Accuracy of the double-double functions of lerch_phi.py against mpmath at 60 digits (seed 1, 200 points each)."""

import math
import random

import mpmath as mp

import lerch_phi as L

mp.mp.dps = 60


def value(d):
    return mp.mpf(d[0]) + mp.mpf(d[1])


rnd = random.Random(1)
worst = {"exp": 0.0, "log": 0.0, "sin": 0.0, "cos": 0.0}
for _ in range(200):
    x = rnd.uniform(-200, 50)
    r = mp.exp(mp.mpf(x))
    worst["exp"] = max(worst["exp"], float(abs(value(L.dd_exp((x, 0.0))) - r) / r))
    x = math.exp(rnd.uniform(-3, 6))
    r = mp.log(mp.mpf(x))
    worst["log"] = max(worst["log"], float(abs(value(L.dd_log((x, 0.0))) - r) / abs(r)))
    x = rnd.uniform(-300, 300)
    sn, cs = L.dd_sincos((x, 0.0))
    for name, got, ref in (("sin", sn, mp.sin(mp.mpf(x))), ("cos", cs, mp.cos(mp.mpf(x)))):
        worst[name] = max(worst[name], float(abs(value(got) - ref) / max(abs(ref), mp.mpf("1e-3"))))
print({k: "%.1e" % v for k, v in worst.items()})
