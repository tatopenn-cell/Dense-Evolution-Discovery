"""Checks map_near_one_full.txt (written by lerch_near_one_map.cpp, compiled against lerch_phi.hpp after the
euler_maclaurin branch was added): the points it answers that were NaN before, their accuracy against arb, and
whether every point still NaN is on the branch cut [1, inf) and so not answerable at all.

    python check_euler_maclaurin.py map_near_one_full.txt

Needs python-flint. Same grid as check_near_one_map.py: a in {0.3, 1, 5, 50}, s in {0.5, -3.2, 2.5+i, -3.2+5i,
20+2i, 1.5-0.3i}, abs(z) in [0.80, 1.20] (21 steps), arg(z) in [-180, 180] degrees (37 steps), 18,648 points.
"""

import cmath
import math
import sys

import pandas as pd
from flint import acb, ctx

ctx.prec = 400

cols = ["a", "s_re", "s_im", "z_abs", "z_arg_deg", "branch", "v_re", "v_im", "est"]
rows = [l.split() for l in open(sys.argv[1], encoding="utf-8").read().strip().split("\n")]
df = pd.DataFrame(rows, columns=cols)
for c in ("a", "s_re", "s_im", "z_abs", "z_arg_deg", "v_re", "v_im", "est"):
    df[c] = pd.to_numeric(df[c], errors="coerce")

print("points:", len(df), " branch counts:")
print(df["branch"].value_counts().to_string())

em = df[df["branch"] == "euler_maclaurin"]
print()
print("answered by euler_maclaurin (NaN before this branch):", len(em))

worst = 0.0
bad = 0
for _, row in em.iterrows():
    s = complex(row["s_re"], row["s_im"])
    z = cmath.rect(row["z_abs"], math.radians(row["z_arg_deg"]))
    v = complex(row["v_re"], row["v_im"])
    truth = complex(acb(z.real, z.imag).lerch_phi(acb(s.real, s.imag), acb(row["a"])))
    err = abs(v - truth) / abs(truth) if truth != 0 else float("nan")
    worst = max(worst, err)
    bad += err > 1e-10

print("largest relative error against arb:", "%.3e" % worst, " points above 1e-10:", bad, "/", len(em))

nan = df[df["branch"] == "none"]
on_cut = ((nan["z_arg_deg"] == 0) & (nan["z_abs"] >= 1.0)).all() if len(nan) else True
print()
print("still NaN:", len(nan), " all of them on the cut [1, inf) (z real, abs(z) >= 1, where Phi is undefined):", on_cut)
